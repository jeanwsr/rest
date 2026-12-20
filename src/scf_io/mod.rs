#![warn(unused_imports)]
use crate::basis_io::ecp::ghost_effective_potential_matrix;
use self::force_state_occupation::adapt_occupation_with_force_projection;
use self::occupation::{generate_occupation_frac_occ, generate_occupation_integer, generate_occupation_sad, OCCType};
use crate::dft::gen_grids::prune::{prune_by_rho_dense};
use crate::dft::{DFTType, Grids};
use crate::geom_io::{calc_nuc_energy, calc_nuc_energy_with_ext_field, calc_nuc_energy_with_point_charges};
#[cfg(feature = "mpi")]
use crate::mpi_io::{mpi_broadcast, mpi_broadcast_matrixfull, mpi_broadcast_vector, mpi_reduce};
use crate::mpi_io::MPIOperator;
use crate::utilities::{self, TimeRecords};
use crate::utilities::memory_batch::*;
use crate::ctrl_io::ri_jk_io::*;

#[cfg(test)]
mod ao2mo_kernel_tests;
mod fchk;
pub mod print;
mod pyrest_scf_io;
pub mod scfrecord;
#[cfg(feature = "experimental-cuda-ri-k")]
mod cuda_ri_k;
pub mod smear;
pub mod util;
pub mod occupation;
pub mod force_state_occupation;
/// PEXSI-based SCF solve layer: preconditioning, frozen pattern, driver loop
/// and state restore. See the module documentation for the contract and the
/// scope (LDA/GGA only).
#[cfg(feature = "pexsi")]
pub mod pexsi_solver;

#[cfg(feature = "mpi")]
use mpi::collective::SystemOperation;
use pyo3::{pyclass};
use tensors::matrix_blas_lapack::{_dgemm, _dgemm_full, _dgemv, _dspgvx, _dsymm, _dsyrk, _hamiltonian_fast_solver, _power_rayon_for_symmetric_matrix, _dsyevd};
use tensors::{map_upper_to_full, BasicMatrix, ERIFold4, MathMatrix, MatrixFull, MatrixFullSlice, MatrixUpper, MatrixUpperSlice, RIFull, TensorSliceMut};
use tensors::{TensorOpt,TensorSlice};
use itertools::{Itertools};
use rayon::prelude::*;
use std::collections::HashMap;
use crossbeam::{channel::{unbounded},thread::{scope}};
use std::sync::mpsc::{channel};
use crate::isdf::{prepare_m_isdf, prepare_m_isdf_dm_v2, set_isdf_k};
use crate::molecule_io::{Molecule};
use crate::initial_guess::{initial_guess, update_basis_from_hdf5chk};
use crate::initial_guess::sad::initial_guess_from_sad;
use crate::dftd::energy::dftd;
use crate::constants::{SQRT_THRESHOLD};
use crate::solvent::{PcmObject, PcmScf, solvent_prepare, debug_print_pcm};
pub mod incremental;
use crate::x2c::RelativisticMethod;
use crate::ri_jk;
use tensors::matrix_blas_lapack::{omp_get_num_threads_wrapper,omp_set_num_threads_wrapper};
use log::{debug, info, trace, warn};
use scfrecord::ScfTraceRecord;
use self::util::occupied_orbital_count;
use self::util::norm;
use smear::apply_smearing;
use smear::annealed_sigma;

#[cfg(feature = "scalapack")]
use tensors::distributedmatrixfull::{_hamiltonian_distributed_solver, _hamiltonian_distributed_solver_inv};
#[allow(unused_imports)]
use tensors::BasicMatUp;

#[pyclass]
#[derive(Clone)]
pub struct SCF {
    #[cfg(feature = "experimental-cuda-ri-k")]
    cuda_ri_k: cuda_ri_k::CudaRiKState,
    #[pyo3(get,set)]
    pub mol: Molecule,
    pub ovlp: MatrixUpper<f64>,
    pub h_core: MatrixUpper<f64>,
    //pub ijkl: Option<ERIFull<f64>>,
    pub ijkl: Option<ERIFold4<f64>>,
    pub ri3fn: Option<RIFull<f64>>,
    pub ri3fn_sr: Option<RIFull<f64>>,
    pub ri3fn_isdf: Option<RIFull<f64>>,
    pub tab_ao: Option<MatrixFull<f64>>,
    pub m: Option<MatrixFull<f64>>,
    pub rimatr: Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
    pub rimatr_sr: Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
    pub ri3mo: Option<Vec<(RIFull<f64>,std::ops::Range<usize> , std::ops::Range<usize>)>>,
    pub ri3mo_full:Option<Vec<(RIFull<f64>,std::ops::Range<usize> , std::ops::Range<usize>)>>,
    pub ri3fn_bse: Option<RIFull<f64>>,
    pub rimatr_bse: Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
    pub num_auxbas_bse: Option<usize>,
    #[pyo3(get,set)]
    pub eigenvalues: [Vec<f64>;2],
    //pub eigenvectors: Vec<Tensors<f64>>,
    pub eigenvectors: [MatrixFull<f64>;2],
    //pub density_matrix: Vec<Tensors<f64>>,
    //pub density_matrix: [MatrixFull<f64>;2],
    pub density_matrix: Vec<MatrixFull<f64>>,
    //pub hamiltonian: Vec<Tensors<f64>>,
    pub hamiltonian: [MatrixUpper<f64>;2],
    pub roothaan_hamiltonian: Option<MatrixUpper<f64>>,
    /// Columns (a, b) of the eigenvectors stashed by the last Roothaan
    /// Fock build, kept to pin the degenerate open-shell pair across
    /// diagonalizations by maximum overlap (restricted open-shell singlet).
    pub oss_prev_ab: Option<MatrixFull<f64>>,
    /// Cached open-shell singlet pair quantities computed by
    /// `store_oss_energies` right after the SCF loop:
    /// (k_ab, j_ab, <aa|ab>, <bb|ab>, (F_a)(a,b), (F_b)(a,b)).
    /// Reused by the OSS report block instead of rebuilding the K matrices.
    pub oss_pair_cache: Option<(f64, f64, f64, f64, f64, f64)>,
    /// Cached same-orbital triplet quantities of the KS path (Step 5'),
    /// evaluated by `store_oss_energies` while the DFT grids are alive;
    /// see the doc comment of `OssTripletCache` and
    /// `docs/oss_rohf_phase2_framework.md` §0b.
    pub oss_triplet_cache: Option<OssTripletCache>,
    /// Re-entrancy guard for the OSS Fock builder. `generate_hf_hamiltonian`
    /// is called recursively by the variational-ROKS branch (to get F^T on
    /// the swapped triplet density) and by every post-SCF routine that needs
    /// an extra Fock build; with this flag set the inner call takes the
    /// plain E_mix block table instead of recursing. NOT a debug switch:
    /// clearing it makes the SCF recurse until the stack overflows.
    pub oss_variational_inner_build: bool,
    pub semi_eigenvalues: Option<[Vec<f64>; 2]>,
    pub semi_eigenvectors: Option<[MatrixFull<f64>; 2]>,
    pub semi_fock: Option<[MatrixFull<f64>; 2]>,
    pub scftype: SCFType,
    #[pyo3(get,set)]
    pub occupation: [Vec<f64>;2],
    #[pyo3(get,set)]
    pub homo: [usize;2],
    #[pyo3(get,set)]
    pub lumo: [usize;2],
    #[pyo3(get,set)]
    pub nuc_energy: f64,
    #[pyo3(get,set)]
    pub scf_energy: f64,
    pub smearing_entropy: f64,
    pub current_smear_sigma: f64,
    pub grad_dm: [MatrixFull<f64>; 2],
    pub grids: Option<Grids>,
    pub nlc_grids: Option<Grids>,
    pub empirical_dispersion_energy: f64,
    pub energies: HashMap<String,Vec<f64>>,
    pub ref_eigenvectors: HashMap<String, ([MatrixFull<f64>;2], [usize;4])>,
    /// Rolling maximum-overlap reference of `force_state_occupation` (MOM): the
    /// converged orbitals of the previous geometry step, committed by
    /// [`SCF::mom_commit_reference`] when `[ctrl] mom_strategy = "step"`.
    ///
    /// `ref_eigenvectors` holds the wavefunction read from the chkfile/guessfile
    /// and never changes, so a geometry optimization would keep comparing every
    /// step against the first (Franck-Condon) geometry, i.e. it would run the
    /// *initial* maximum overlap method. Rolling the reference keeps the overlap
    /// comparison local along the path. See docs/dscf_s1_geomopt_plan.md, A2.
    pub mom_running_ref: Option<force_state_occupation::MomRunningRef>,
    /// Number of committed rolling references (diagnostics: the geometry step).
    pub mom_commit_count: usize,
    /// `<S^2>` of the first converged step of a MOM job: the spin signature of the
    /// state that was asked for. `mom_state_check` compares against it
    /// (docs/dscf_s1_geomopt_plan.md, A3).
    pub mom_s2_ref: Option<f64>,
    /// Report of the most recent [`SCF::mom_state_check`].
    pub mom_last_report: Option<MomStateReport>,
    pub renormalized_singles_particles:Vec<f64>,
    pub gwqp:(Vec<f64>,Vec<f64>),
    /// Spin-resolved quasiparticle energies: (G energies, W energies), indexed [spin].
    pub gwqp_spin:([Vec<f64>;2],[Vec<f64>;2]),
    pub algorithm_jk: AlgorithmJK,
    /// Per-geometry engine of the `ri-schwartz` RI-J algorithm, built in
    /// `prepare_necessary_integrals` when `algorithm_j = ri-schwartz` is set.
    pub schwartz_rij_engine: Option<std::sync::Arc<ri_jk::RIJSchwartzEngine>>,
    /// Static per-pair bounds of the in-core RI-J/RI-K screening, built in
    /// `prepare_necessary_integrals` when `[ctrl.ri_jk] pair_screen_threshold` is positive.
    ///
    /// These bounds belong to the **full** pair space and are the input of the storage-level
    /// pruning; the screening kernels themselves work on `rimatr_pair_map`.
    pub rimatr_pair_screen: Option<ri_jk::RIMatrPairScreen>,
    /// Row description of the storage-level pruned `rimatr` (and of every other tensor that
    /// shares its AO-pair space), built in `prepare_necessary_integrals` when
    /// `[ctrl.ri_jk] pair_screen_threshold` is positive.
    ///
    /// `None` means the stored tensors keep the full pair space, and the J/K contractions then
    /// take the unscreened kernels. The full-space tables `basbas2baspar` / `baspar2basbas`
    /// keep their meaning in both cases, so only the consumers that read the compacted rows have
    /// to go through this map.
    pub rimatr_pair_map: Option<ri_jk::PairMap>,
    pub solvent_static_obj: Option<PcmObject>,
    pub solvent_scf: Option<PcmScf>,
    /// Whether the last SCF procedure converged (set by `scf_without_build` after
    /// the iteration loop; also read by the MD driver). The MOM reference
    /// lifecycle ([`SCF::mom_commit_reference`]: never commit a half-converged
    /// state) and the force driver (`eval_force`: never differentiate a state
    /// the SCF did not settle on) rely on it as well. `[ctrl] noiter` leaves it
    /// `false`. See docs/dscf_s1_geomopt_plan.md, A2.
    pub scf_converged: bool,
    /// Raw TDDFT eigenvectors from the last `tddft_main` call:
    /// `(excitation energy, eigenvector)` in the solver's ordering.  Used by
    /// the TDDFT analytic-gradient driver.
    pub tddft_excitations: Option<Vec<(f64, Vec<f64>)>>,
    /// Total relaxed (response) density of the most recent analytic double-hybrid (PT2-family)
    /// force evaluation, prepared for the fchk density dump: the section matrices in
    /// `[Total MP2 Density]` (restricted) / `[Total, Spin MP2 Density]` (unrestricted) order.
    /// Written out by the `outputs` pass when it writes the fchk (`post_scf_output`); `None`
    /// otherwise.
    pub dh_rdm1_resp: Option<Vec<MatrixFull<f64>>>,
    /// State restored from a GW/evGW checkpoint when
    /// `resume_from_checkpoint = true` (see `crate::fileop::gw_checkpoint`).
    ///
    /// `None` means "no checkpoint is being resumed".  When it is `Some`, the
    /// post-SCF flow uses it to decide what may be skipped: a
    /// [`crate::fileop::gw_checkpoint::GwCheckpointStage::GwFinished`] state
    /// means the GW/evGW work is already done (go straight into BSE), while a
    /// [`crate::fileop::gw_checkpoint::GwCheckpointStage::EvgwRound`] state
    /// makes `scgw::evgw` continue from the saved round with the restored DIIS
    /// history.
    pub gw_checkpoint_state: Option<crate::fileop::gw_checkpoint::GwCheckpointState>,
    /// Root of the BSE spectrum selected by the previous excited-state
    /// geometry-optimization step (0 = lowest root).  `None` before the first
    /// step.
    pub bse_tracked_state: Option<usize>,
    /// BSE amplitudes `(X, Y)` of [`Self::bse_tracked_state`] at the previous
    /// geometry, flattened in the active `nocc * nvir` ordering.
    pub bse_tracked_x: Vec<f64>,
    pub bse_tracked_y: Vec<f64>,
    /// Active-space shape of the stored amplitudes: `(nocc, nvir)`.
    pub bse_tracked_nocc: usize,
    pub bse_tracked_nvir: usize,
    /// AO-basis transition density `T_{mu nu}` of the tracked state at the
    /// previous geometry (column-major `[nao, nao]`).
    pub bse_tracked_t_ao: Vec<f64>,
    /// `nao` of [`Self::bse_tracked_t_ao`] (0 when no AO state is stored).
    pub bse_tracked_nao: usize,
    /// Nuclear geometry (bohr) at which `bse_tracked_t_ao` was computed.
    pub bse_tracked_geom_bohr: Vec<[f64; 3]>,
}

#[derive(Clone,Copy,PartialEq)]
pub enum SCFType {
    RHF,
    ROHF,
    UHF
}

mod oss_roks;
pub use self::oss_roks::oss_homo_lumo_scan;
pub use self::oss_roks::OssTripletCache;
mod mom_guard;
pub use self::mom_guard::MomStateReport;

impl SCF {
    pub fn init_scf(mol: &Molecule) -> SCF {
        let mut scf_data = SCF {
            #[cfg(feature = "experimental-cuda-ri-k")]
            cuda_ri_k: Default::default(),
            mol: mol.clone(),
            ovlp: MatrixUpper::new(1,0.0),
            h_core: MatrixUpper::new(1,0.0),
            ijkl: None,
            ri3fn: None,
            ri3fn_sr: None,
            ri3fn_isdf: None,
            tab_ao: None,
            m: None,
            rimatr: None,
            rimatr_sr: None,
            ri3mo: None,
            ri3mo_full:None,
            ri3fn_bse: None,
            rimatr_bse: None,
            num_auxbas_bse: None,
            eigenvalues: [vec![],vec![]],
            hamiltonian: [MatrixUpper::empty(),
                          MatrixUpper::empty()],
            roothaan_hamiltonian: None,
            oss_prev_ab: None,
            oss_pair_cache: None,
            oss_triplet_cache: None,
            oss_variational_inner_build: false,
            semi_eigenvalues: None,
            semi_eigenvectors: None,
            semi_fock: None,
            eigenvectors: [MatrixFull::empty(),
                           MatrixFull::empty()],
            ref_eigenvectors: HashMap::new(),
            mom_running_ref: None,
            mom_commit_count: 0,
            mom_s2_ref: None,
            mom_last_report: None,
            //density_matrix: [MatrixFull::new([1,1],0.0),
            //                     MatrixFull::new([1,1],0.0)],
            density_matrix: vec![MatrixFull::empty(),
                                 MatrixFull::empty()],
            scftype: SCFType::RHF,
            occupation: [vec![],vec![]],
            homo: [0,0],
            lumo: [0,0],
            nuc_energy: 0.0,
            scf_energy: 0.0,
            smearing_entropy: 0.0,
            current_smear_sigma: 0.0,
            grad_dm: [MatrixFull::empty(), MatrixFull::empty()],
            empirical_dispersion_energy: 0.0,
            grids: None,
            nlc_grids: None,
            energies: HashMap::new(),
            renormalized_singles_particles:Vec::new(),
            gwqp:(Vec::new(),Vec::new()),
            gwqp_spin:([Vec::new(),Vec::new()],[Vec::new(),Vec::new()]),
            algorithm_jk: AlgorithmJK::Default,
            schwartz_rij_engine: None,
            rimatr_pair_screen: None,
            rimatr_pair_map: None,
            solvent_static_obj: None,
            solvent_scf: None,
            scf_converged: false,
            tddft_excitations: None,
            dh_rdm1_resp: None,
            gw_checkpoint_state: None,
            bse_tracked_state: None,
            bse_tracked_x: Vec::new(),
            bse_tracked_y: Vec::new(),
            bse_tracked_nocc: 0,
            bse_tracked_nvir: 0,
            bse_tracked_t_ao: Vec::new(),
            bse_tracked_nao: 0,
            bse_tracked_geom_bohr: Vec::new(),
        };

        // at first check the scf type: RHF, ROHF or UHF
        // Use the spin multiplicity (ctrl.spin) rather than num_elec[1]/[2] so the
        // detection is valid even when the basis is loaded from a chkfile
        // (basis_path='chkfile'), where num_elec is [0,0,0] until update_basis_from_hdf5chk.
        // num_elec[1] != num_elec[2]  <=>  ctrl.spin > 1.0, so this is equivalent.
        scf_data.scftype = if mol.ctrl.oss_roks {
            // restricted open-shell singlet: force the ROHF path even when
            // n_alpha == n_beta (the open-shell orbitals a and b differ)
            if mol.ctrl.spin_polarization {
                panic!("ERROR: oss_roks is incompatible with spin_polarization=true");
            }
            if mol.ctrl.spin > 1.0 {
                panic!("ERROR: oss_roks requires a singlet state (n_alpha = n_beta)");
            }
            SCFType::ROHF
        } else if mol.ctrl.spin <= 1.0 && ! mol.ctrl.spin_polarization {
            SCFType::RHF
        } else if mol.ctrl.spin > 1.0 && ! mol.ctrl.spin_polarization {
            SCFType::ROHF
        } else {
            SCFType::UHF
        };
        match &scf_data.scftype {
            SCFType::RHF => {
                info!("Restricted Hartree-Fock (or Kohn-Sham) algorithm is invoked.")},
            SCFType::ROHF => {
                info!("Restricted open shell Hartree-Fock (or Kohn-Sham) algorithm is invoked.");
                // In ROHF, although the Roothaan Fock matrix is not separated into alpha and beta spin channels, 
                // it is derived based on the density matrices of the alpha and beta spin channels. 
                // Therefore, even though "spin_polarization=False" is specified as input, we handle it as "spin_channel=2".
                scf_data.mol.ctrl.spin_channel=2;
                scf_data.mol.spin_channel=2;
                scf_data.mol.spin_channel=2;
            },
            SCFType::UHF => {
                info!("Unrestricted Hartree-Fock (or Kohn-Sham) algorithm is invoked.")
            },
        };

        scf_data
    }

    /// Determine the J/K algorithms based on user input and memory requirement.
    /// 
    /// Only in effective when
    /// 
    /// - Some user input is not given (i.e. field `algorithm_jk` is not specified).
    /// - Some user input is not a determined algorithm (i.e. field `algorithm_jk` is set to `ri`
    ///   instead of more-determined `ri-incore` or `ri-direct`).
    /// 
    /// The memory consumption for RI integrals is estimated as (nao, nao, naux) * 8 bytes.
    /// This estimation is twice larger than the actual memory consumption, to be conservative.
    pub fn update_jk_algorithms(&mut self) {
        self.update_jk_algorithms_with_mpi(&None);
    }

    fn update_jk_algorithms_with_mpi(&mut self, mpi_operator: &Option<MPIOperator>) {
        let mol = &self.mol;
        #[cfg(feature = "mpi")]
        let cuda_mpi = mol.ctrl.ri_jk.cuda_mpi && mol.ctrl.ri_jk.cuda_device.is_some()
            && mpi_operator.as_ref().map_or(false, |op| op.size > 1);
        #[cfg(not(feature = "mpi"))]
        let cuda_mpi = false;
        #[cfg(feature = "mpi")]
        if cuda_mpi {
            crate::utilities::ri_host_preflight::check_distributed(mol, mpi_operator.as_ref().unwrap());
        }

        // check algorithms of J/K
        let algorithm_jk = mol.ctrl.algorithm_jk;
        // by default, we will let it be RI
        let algorithm_jk = match algorithm_jk {
            AlgorithmJK::Default => AlgorithmJK::RI,
            AlgorithmJK::Separated(algorithm_j, algorithm_k) => {
                let new_algorithm_j = if algorithm_j == AlgorithmJ::Default { AlgorithmJ::RI } else { algorithm_j };
                let new_algorithm_k = if algorithm_k == AlgorithmK::Default { AlgorithmK::RI } else { algorithm_k };
                AlgorithmJK::Separated(new_algorithm_j, new_algorithm_k)
            },
            _ => algorithm_jk,
        };
        // check memory requirement for RI
        let has_ri_non_specified = match algorithm_jk {
            AlgorithmJK::RI => true,
            AlgorithmJK::Separated(algorithm_j, algorithm_k) => algorithm_j == AlgorithmJ::RI || algorithm_k == AlgorithmK::RI,
            _ => false,
        };
        let algorithm_jk = if has_ri_non_specified {
            info!("Checking memory requirement for RI J/K algorithms...");
            let nao = mol.num_basis;
            let naux = mol.num_auxbas;
            // range-separate hybrid functionals requires double memory for RI integrals due to the need of both standard RI and short-range RI integrals.
            let scale_rsh = if mol.dfadef.is_rsh() { 2.0 } else { 1.0 };
            // TODO: for safety, we add factor 1.5 to the memory requirement
            let mem_cderi_mb = 1.5 * scale_rsh * 8.0 * (0.5 * (nao * nao * naux) as f64) / 1024.0 / 1024.0;
            let mem_avail_mb = mol.ctrl.max_memory.map(|max_memory| {
                max_memory - detect_used_memory_mb("proc")
            }).unwrap_or_else(detect_available_memory_mb);
            let algorithm_jk = if !cuda_mpi && mem_avail_mb < mem_cderi_mb {
                info!("Memory available for 1.5 times of RI integrals ({:.2} MB) is less than required ({:.2} MB).", mem_avail_mb, mem_cderi_mb);
                info!("Switch to direct RI-J/K algorithms.");
                if algorithm_jk == AlgorithmJK::RI {
                    AlgorithmJK::RIDirect
                } else if let AlgorithmJK::Separated(algorithm_j, algorithm_k) = algorithm_jk {
                    let new_algorithm_j = if algorithm_j == AlgorithmJ::RI { AlgorithmJ::RIDirect } else { algorithm_j };
                    let new_algorithm_k = if algorithm_k == AlgorithmK::RI { AlgorithmK::RIDirect } else { algorithm_k };
                    AlgorithmJK::Separated(new_algorithm_j, new_algorithm_k)
                } else {
                    algorithm_jk
                }
            } else {
                if !cuda_mpi {
                    info!("Memory available for 1.5 times of RI integrals ({:.2} MB) is more than required ({:.2} MB).", mem_avail_mb, mem_cderi_mb);
                }
                info!("Using standard incore RI-J/K algorithms.");
                if algorithm_jk == AlgorithmJK::RI {
                    AlgorithmJK::RIIncore
                } else if let AlgorithmJK::Separated(algorithm_j, algorithm_k) = algorithm_jk {
                    let new_algorithm_j = if algorithm_j == AlgorithmJ::RI { AlgorithmJ::RIIncore } else { algorithm_j };
                    let new_algorithm_k = if algorithm_k == AlgorithmK::RI { AlgorithmK::RIIncore } else { algorithm_k };
                    AlgorithmJK::Separated(new_algorithm_j, new_algorithm_k)
                } else {
                    algorithm_jk
                }
            };
            algorithm_jk
        } else {
            algorithm_jk
        };

        // reassign the algorithm_jk to disable any ambiguity
        self.algorithm_jk = algorithm_jk;
    }


    pub fn prepare_necessary_integrals(&mut self, mpi_operator: &Option<MPIOperator>) {
        #[cfg(feature = "experimental-cuda-ri-k")]
        self.invalidate_cuda_ri_k_cache();
        // prepare standard two, three, and four-center integrals.
        // for ISDF integrals, they needs density grids, and thus should be prepared after the grid initialization

        let print_level = self.mol.ctrl.print_level;

        //========================================
        // For nuclear energy, includin the interaction with the ghost atoms with point charges
        self.nuc_energy = calc_nuc_energy(&self.mol.geom, &self.mol.basis4elem);

        let nuc_energy_pc = calc_nuc_energy_with_point_charges(&self.mol.geom, &self.mol.basis4elem);
        let nuc_energy_ext_field = calc_nuc_energy_with_ext_field(&self.mol.geom, &self.mol.basis4elem);
        self.nuc_energy += nuc_energy_pc;
        self.nuc_energy += nuc_energy_ext_field;

        info!("Nuc_energy: {:16.8} Hartree",self.nuc_energy);
        if nuc_energy_pc.abs() > 1.0e-4 {
            info!("External potential due to point charges exists: {:16.8} Hartree", &nuc_energy_pc);
        }
        if nuc_energy_ext_field.abs() > 1.0e-10 {
            info!("External dipole field contribution to nuc energy exists: {:16.8} Hartree", &nuc_energy_ext_field);
        }
        //========================================
        // For emperial dispersion correction
        let disp_from_parse_xc = self.mol.dfadef.has_dispersion();
        let disp_from_ctrl = self.mol.ctrl.empirical_dispersion.is_some();
        if disp_from_ctrl || disp_from_parse_xc {
            // (energy, grad, sigma); fallback to this default value if dftd evaluation fails
            let default_disp = (0.0, None, None);
            let (engy_disp, grad_disp, sigma_disp) = dftd(&self.mol).unwrap_or(default_disp);

            let disp_name = if disp_from_parse_xc {
                self.mol.dfadef.get_dispersion().unwrap().func.clone()
            } else {
                self.mol.ctrl.empirical_dispersion.clone().unwrap()
            };
            debug!("The empirical dispersion energy of {} is {}.", disp_name.to_uppercase(), engy_disp);
            trace!("{:?}, {:?}", &grad_disp, &sigma_disp);
            self.empirical_dispersion_energy = engy_disp;
            
            // empirical dispersion energy added to the nuc_energy
            self.nuc_energy += engy_disp;
        }
        if !disp_from_ctrl && !disp_from_parse_xc {
            debug!("no empirical dispersion correction is employed");
        }
        //========================================
        // For two-center integrals
        self.ovlp = self.mol.int_ij_matrixupper(String::from("ovlp"));
        match self.mol.ctrl.rel {
            RelativisticMethod::SFX2C => {
                self.h_core = self.mol.generate_sfx2c_hamiltonian();
            }
            _ => {
                self.h_core = self.mol.int_ij_matrixupper(String::from("hcore"));
            }
        }
        //========================================
        // For ghost effective potential
        if self.mol.geom.ghost_ep_path.len() > 0 {
            let tmp_matr = ghost_effective_potential_matrix(
                &self.mol.cint_env, &self.mol.cint_atm, &self.mol.cint_bas,&self.mol.cint_type, self.mol.num_basis,
                &self.mol.geom.ghost_ep_path, &self.mol.geom.ghost_ep_pos
            );
            self.h_core.iter_mut().zip(tmp_matr.iter()).for_each(|(a,b)| *a += *b);
        } else {
            info!("No ghost effective potential");
        }

        // ========================================
        // For the external field
        if let Some(ext_field_dipole) = &self.mol.geom.ext_field.dipole {
            use crate::external_field::ExtField;
            let mut ext_field = ExtField::empty();
            ext_field.dipole = ext_field_dipole.clone().try_into().unwrap();
            let tmp_matr = ext_field.contribution_2c(&self.mol);
            let tmp_matr = tmp_matr.to_matrixupper();
            self.h_core.iter_mut().zip(tmp_matr.iter()).for_each(|(a,b)| *a += *b);
        }

        // For the ghost point charge term
        if self.mol.geom.ghost_pc_chrg.len() > 0 {
            info!("There are {} point charges specified", self.mol.geom.ghost_pc_chrg.len());
            let tmp_matr = self.mol.int_ij_matrixupper(String::from("point charge"));
            self.h_core.iter_mut().zip(tmp_matr.iter()).for_each(|(a,b)| *a += *b);
        } else {
            info!("No ghost point charges");
        }

        //========================================
        // For four-center integrals
        // eri_type = analytic: keep the four-center tensor in memory only on explicit request;
        // the default is the on-the-fly J (no O(N^4) storage).
        let keep_stored_4c = std::env::var("REST_ERIFOLD4_STORED").is_ok();
        self.ijkl = if self.mol.ctrl.use_auxbas || !keep_stored_4c {
            None
        } else {
            Some(self.mol.int_ijkl_erifold4())
        };
        //========================================
        if self.mol.ctrl.print_level>3 {
            println!("The S matrix:");
            self.ovlp.formated_output(5, "lower");
            let mut kin = self.mol.int_ij_matrixupper(String::from("kinetic"));
            println!("The Kinetic matrix:");
            kin.formated_output(5, "lower");
            println!("The H-core matrix:");
            self.h_core.formated_output(5, "lower");
        }

        if self.mol.ctrl.print_level>4 {
            //(ij|kl)
            if let Some(tmp_eris) = &self.ijkl {
                println!("The four-center ERIs:");
                let mut tmp_num = 0;
                let (i_len,j_len) =  (self.mol.num_basis,self.mol.num_basis);
                let (k_len,l_len) =  (self.mol.num_basis,self.mol.num_basis);
                (0..k_len).into_iter().for_each(|k| {
                    (0..k+1).into_iter().for_each(|l| {
                        (0..i_len).into_iter().for_each(|i| {
                            (0..i+1).into_iter().for_each(|j| {
                                if let Some(tmp_value) = tmp_eris.get(&[i,j,k,l]) {
                                    if tmp_value.abs()>1.0e-1 {
                                        println!("I= {:2} J= {:2} K= {:2} L= {:2} Int= {:16.8}",i+1, j+1, k+1,l+1, tmp_value);
                                        tmp_num+= 1;
                                    }
                                } else {
                                    println!("Error: unknown value for eris[{},{},{},{}]",i,j,k,l)
                                };
                            })
                        })
                    })
                });
                println!("Print out {} ERIs", tmp_num);
            }
        }

        // update use_eri if some RI algorithms are specified
        let use_eri_jk = match self.algorithm_jk {
            AlgorithmJK::RIIncore => true,
            AlgorithmJK::Separated(algorithm_j, algorithm_k) => {
                let use_eri_j = algorithm_j == AlgorithmJ::RIIncore;
                let use_eri_k = algorithm_k == AlgorithmK::RIIncore;
                use_eri_j || use_eri_k
            },
            _ => false,
        };
        //let use_eri = true;
        let isdf = if use_eri_jk {self.mol.ctrl.eri_type.eq("ri_v") && self.mol.ctrl.use_isdf} else {false};
        let ri3fn_full = if use_eri_jk {self.mol.ctrl.use_auxbas && !self.mol.ctrl.use_ri_symm} else {false};
        let ri3fn_symm = if use_eri_jk {self.mol.ctrl.use_auxbas && self.mol.ctrl.use_ri_symm} else{false};

        let is_rsh = self.mol.dfadef.is_rsh();

        // For RSH: J uses on-the-fly shell-based ERI (generate_vj_on_the_fly_par).
        // K_full still needs standard rimatr (generate_vk_ri_direct has unresolved RSTSR bug).
        // K_erfc uses rimatr_sr.
        // TODO: when generate_vk_ri_direct is fixed, add `if !is_rsh` to skip standard rimatr for RSH.

        // A-priori AO-pair pre-screen of the in-core RI tensor: assigned in the block below,
        // before the build, and consumed again by the storage-level pruning after it.
        let mut prescreen_keep: Option<Vec<usize>> = None;
        // The row space the finished tensor actually lives on: `Some(outer)` when the builder
        // compacted it onto the pre-screen, `None` when the tensor still covers every AO pair
        // (no pre-screen at all, or the distributed builder, which keeps the shape and only
        // skips the metric solve). The storage-level pruning needs to know which one it holds.
        let mut prescreen_compacted: Option<&[usize]> = None;
        // Number of packed AO pairs: a tensor with fewer rows than this lived on a compacted
        // row space (see the `prescreen_compacted` assignment below).
        let nbaspar_full = self.mol.num_basis * (self.mol.num_basis + 1) / 2;

        {
            // preparing the three-center integrals in the full format
            self.ri3fn = if ri3fn_full && !isdf {
                Some(self.mol.prepare_ri3fn_for_ri_v_full_rayon())
            } else if self.mol.ctrl.isdf_k_only {
                Some(self.mol.prepare_ri3fn_for_ri_v_full_rayon())
            } else {
                None
            };

            // A-priori AO-pair pre-screen of the in-core RI tensor.
            //
            // The storage-level pruning below runs on the finished tensor, so the three-centre
            // integration and the metric transformation would otherwise pay for every AO pair.
            // The rows it will keep are a subset of the ones whose *Schwarz* bound clears the same
            // relative threshold, and that bound is available before any three-centre integral, so
            // the tensor can be built on the smaller row space directly. The pruning still runs
            // afterwards on the compacted tensor, so the resulting `PairMap` and the row layout
            // that the SCF, the gradient and the post-SCF consumers see are exactly the ones of the
            // unprescreened path.
            //
            // MPI runs the same pre-screen. The auxiliary columns are distributed over the
            // ranks, but the selection is geometry-only and rank-local, and the distributed
            // builder carries it into the metric solve while keeping the local block shape,
            // so no collective is added (see `Molecule::prepare_rimatr_for_ri_v_mpi_rayon`).
            // The cut is deliberately loose (the safety factor below the pruning threshold) because
            // the Schwarz bound bounds the untransformed block while the pruning acts on the
            // metric-transformed row maximum.
            let prescreen_safety = crate::utilities::opt_flags::prescreen_safety();
            prescreen_keep = if self.mol.ctrl.ri_jk.pair_screen_threshold > 0.0 && ri3fn_symm {
                let cint_mol = ri_jk::util::get_cint_mol(&self.mol);
                let (basbas2baspar, _) = ri_jk::generate_baspar(self.mol.num_basis);
                let nao = self.mol.num_basis;
                let keep = ri_jk::prescreen_pair_keep(
                    &cint_mol,
                    nao,
                    &basbas2baspar,
                    self.mol.ctrl.ri_jk.schwartz_overlap_tol2,
                    self.mol.ctrl.ri_jk.pair_screen_threshold / prescreen_safety,
                );
                info!(
                    "In-core RI pair pre-screen: {} of {} AO pairs kept for the build \
                     (threshold {:.1e}, safety factor {:.0}).",
                    keep.len(),
                    nao * (nao + 1) / 2,
                    self.mol.ctrl.ri_jk.pair_screen_threshold,
                    prescreen_safety
                );
                Some(keep)
            } else {
                None
            };

            // preparing the three-center integrals using the symmetry
            self.rimatr = if ri3fn_symm && !isdf {
                // initialize the mpi distribution information for num_auxbas and num_baspar
                if let Some(local_mpi) = &mut self.mol.mpi_data {
                    let num_auxbas = self.mol.num_auxbas;
                    let num_basis = self.mol.num_basis;
                    let cint_bas = self.mol.cint_fdqc.clone();
                    local_mpi.distribute_rimatr_tasks(num_auxbas, num_basis, cint_bas);
                }
                let (rimatr, basbas2baspar, baspar2basbas) = self
                    .mol
                    .prepare_rimatr_for_ri_v_mpi_rayon(None, prescreen_keep.as_deref(), mpi_operator);
                Some((rimatr, basbas2baspar, baspar2basbas))
            } else if ri3fn_symm && isdf {
                None
            } else {
                None
            };

            // Did the builder COMPACT the tensor onto the pre-screen? The local prescreened
            // builder returns the selected rows alone; the distributed one cannot (the
            // redistribution places rows by contiguous packed range) and keeps the full row
            // space with the pre-screened rows zeroed. Instead of re-deriving which builder
            // ran, read it off the tensor: only a compacted tensor has fewer rows than the
            // full packed pair count. Every full-row-space tensor, pre-screened or not, goes
            // through the plain pruning, which is also the only variant that takes the global
            // maximum of the row bounds across the ranks.
            if let Some((rimatr, _, _)) = self.rimatr.as_ref() {
                if rimatr.size[0] != nbaspar_full {
                    prescreen_compacted = prescreen_keep.as_deref();
                }
            }
        }

        // build short-range 3c RI integrals for range-separated hybrid (RSH) functionals
        if is_rsh && use_eri_jk {
            let omega = self.mol.dfadef.omega().unwrap();
            info!("Building short-range 3c RI integrals for RSH (omega = {:.4})", omega);
            if ri3fn_symm {
                // Note: SR RI omega is negative in libcint's convention.
                self.rimatr_sr = Some(self.mol.prepare_rimatr_for_ri_v_mpi_rayon(Some(-omega), None, mpi_operator));
            } else {
                self.ri3fn_sr = Some(self.mol.prepare_ri3fn_sr_rayon(omega));
            }
            info!("  SR 3c integrals built.");
        }

        // build the per-geometry engine of the Schwartz-screened RI-J algorithm
        // (all static data: shell-pair Schwarz bounds, aux-shell bounds, decomposed 2c-2e metric)
        if let AlgorithmJK::Separated(AlgorithmJ::RISchwartz, _) = self.algorithm_jk {
            let mol = ri_jk::util::get_cint_mol(&self.mol);
            let aux = ri_jk::util::get_cint_aux(&self.mol);
            let ri_jk_opt = self.mol.ctrl.ri_jk;
            let engine =
                ri_jk::RIJSchwartzEngine::build(mol, aux, ri_jk_opt.schwartz_threshold, ri_jk_opt.schwartz_overlap_tol2, self.mol.ctrl.j2c_decomp);
            info!("Schwartz-screened RI-J engine built ({} shell pairs).", engine.pairs.pairs.len());
            self.schwartz_rij_engine = Some(std::sync::Arc::new(engine));
        }

        // storage-level AO-pair pruning of the in-core RI tensor: the rows of the stored
        // (metric-transformed) three-center tensor whose static row bound is negligible are
        // dropped, and the compacted tensor is described by `rimatr_pair_map`.
        //
        // The J/K contractions then read the tensor through that map, so the full-space tables
        // `basbas2baspar` / `baspar2basbas` of the tuple keep their meaning for every other
        // consumer. The paths that still index the tensor with the full tables (post-SCF,
        // derivatives, response, the density-based K variants) are pinned down by the guard in
        // `main_driver`.
        let pair_screen_threshold = self.mol.ctrl.ri_jk.pair_screen_threshold;
        if pair_screen_threshold > 0.0 {
            if let Some((rimatr, basbas2baspar, baspar2basbas)) = self.rimatr.take() {
                let nao = basbas2baspar.size()[0];
                let num_baspar_full = nao * (nao + 1) / 2;
                let (pruned, screen) = match prescreen_compacted {
                    // The tensor was built on the row space of the a-priori pre-screen, so its own
                    // row bounds are the ones the storage level selects on. The map is built back
                    // in the full packed pair space of `baspar2basbas`, and the diagonal-pair flags
                    // of the full-space diagnostic screen are recovered from the pair table.
                    Some(outer) => {
                        let bounds = ri_jk::row_bounds(&rimatr);
                        info!(
                            "In-core RI pair screening enabled (threshold {:.1e}, {} AO pairs, \
                             pre-screened build of {} rows).",
                            pair_screen_threshold,
                            num_baspar_full,
                            bounds.len()
                        );
                        let num_auxbas = rimatr.size()[1];
                        let pruned = ri_jk::prune_rimatr_prescreened(
                            rimatr, &bounds, outer, num_baspar_full, &baspar2basbas, pair_screen_threshold);
                        let mut bounds_full = vec![0.0_f64; num_baspar_full];
                        for (r, &p) in outer.iter().enumerate() {
                            bounds_full[p] = bounds[r];
                        }
                        let mut is_diagonal = vec![false; num_baspar_full];
                        for i in 0..nao {
                            let p = basbas2baspar[[i, i]];
                            if p < num_baspar_full {
                                is_diagonal[p] = true;
                            }
                        }
                        let screen = ri_jk::RIMatrPairScreen { bounds: bounds_full, is_diagonal, num_auxbas };
                        (pruned, screen)
                    }
                    None => {
                        let mut screen = ri_jk::RIMatrPairScreen::build(&rimatr, &basbas2baspar, nao);
                        // In MPI the auxiliary functions are distributed over the ranks, so the
                        // local row maxima are only partial: without the global maximum every rank
                        // would keep a different pair set and the reduced J/K would miss the
                        // dropped contributions.
                        #[cfg(feature = "mpi")]
                        if let Some(mpi_op) = mpi_operator {
                            let mut global = mpi_reduce(&mpi_op.world, &screen.bounds, 0, &SystemOperation::max());
                            mpi_broadcast_vector(&mpi_op.world, &mut global, 0);
                            screen.bounds = global;
                        }
                        info!(
                            "In-core RI pair screening enabled (threshold {:.1e}, {} AO pairs).",
                            pair_screen_threshold,
                            screen.bounds.len()
                        );

                        let pruned = ri_jk::prune_rimatr(rimatr, &screen, &baspar2basbas, pair_screen_threshold);
                        (pruned, screen)
                    }
                };
                let num_kept = pruned.map.len();
                info!(
                    "Storage-level AO-pair pruning: {} of {} AO-pair rows stored ({:.2}%), \
                     the full-space pair tables are unchanged.",
                    num_kept,
                    num_baspar_full,
                    100.0 * num_kept as f64 / num_baspar_full.max(1) as f64
                );
                // The short-range 3c tensor of a range-separated hybrid is indexed by the same AO
                // pairs, so it is compacted onto the very same rows: one shared selection keeps
                // the in-core tensors of the SCF on one layout.
                if let Some((rimatr_sr, basbas2baspar_sr, baspar2basbas_sr)) = self.rimatr_sr.take() {
                    let pruned_sr = ri_jk::prune_rimatr_to_map(
                        rimatr_sr, &pruned.map, &basbas2baspar_sr);
                    info!(
                        "Storage-level AO-pair pruning of the short-range (RSH) 3c tensor: \
                         {} rows stored.",
                        pruned_sr.map.len()
                    );
                    self.rimatr_sr = Some((pruned_sr.ri3fn, basbas2baspar_sr, baspar2basbas_sr));
                }
                self.rimatr = Some((pruned.ri3fn, basbas2baspar, baspar2basbas));
                self.rimatr_pair_screen = Some(screen);
                self.rimatr_pair_map = Some(pruned.map);
            }
        }

        // Overlap-matrix conditioning probe.
        //
        // The previous code ran a *full* dense symmetric eigendecomposition of
        // the overlap matrix (`dspevx` with jobz='V', range='A') here and used
        // only `eigenvalues[0]` for a log message: the eigenvectors were
        // dropped, and with range='A' the returned `n_found` is always
        // `num_basis`.  That cost ~3.6 s for ts2 (1956^2, O(n^3)).
        //
        // A short Lanczos run on the same stored overlap matrix gives the
        // lowest eigenvalue at O(m*n^2) with m=20, i.e. ~1 % of the cost.  The
        // exact `n_found`/eigenvalue pair from the dense path is still
        // computed when the probe finds the overlap to be (near-)singular, so
        // the `n_found < num_basis` branch keeps its original semantics.
        let (lowest_eig, n_found) = if crate::utilities::opt_flags::eig_legacy() {
            let (_eigvec, eigval, nf) = self.ovlp.to_matrixupperslicemut().lapack_dspevx().unwrap();
            (eigval[0], nf)
        } else {
            let lam_min = crate::utilities::ovlp_probe::lowest_eigenvalue(&self.ovlp, self.mol.fdqc_bas.len());
            if lam_min > 1.0e-8 {
                (lam_min, self.mol.fdqc_bas.len() as i32)
            } else {
                let (_eigvec, eigval, nf) = self.ovlp.to_matrixupperslicemut().lapack_dspevx().unwrap();
                (eigval[0], nf)
            }
        };
        let eigenvalues = [lowest_eig];

        if (n_found as usize) < self.mol.fdqc_bas.len() {
            info!("Overlap matrix is singular:");
            info!("  Using {} out of a possible {} specified basis functions",n_found, self.mol.fdqc_bas.len());
            info!("  Lowest remaining eigenvalue: {:16.8}",eigenvalues[0]);
            self.mol.num_state = n_found as usize;
        } else {
            info!("Overlap matrix is nonsigular:");
            info!("  Lowest eigenvalue: {:16.8} with the total number of basis functions: {:6}",eigenvalues[0],self.mol.num_state);
        };



    }

    pub fn prepare_bse_integrals(&mut self, mpi_operator: &Option<MPIOperator>) {
        // Check if BSE-specific auxiliary basis is set
        let bse_auxbas_path = if let Some(qp) = &self.mol.ctrl.quasiparticle_methods {
            if let Some(path) = &qp.bse_auxbas_path {
                path.clone()
            } else {
                return; // No BSE-specific auxiliary basis set
            }
        } else {
            return;
        };

        info!("Preparing BSE-specific RI integrals with auxiliary basis: {}", bse_auxbas_path);

        // Save original auxiliary basis information
        let original_auxbas_path = self.mol.ctrl.auxbas_path.clone();
        let original_num_auxbas = self.mol.num_auxbas;

        // Switch to BSE auxiliary basis
        self.mol.reload_auxbas(bse_auxbas_path);
        self.num_auxbas_bse = Some(self.mol.num_auxbas);

        // Generate BSE-specific RI integrals
        if self.mol.ctrl.use_ri_symm {
            // Initialize MPI distribution for BSE integrals if needed
            if let Some(local_mpi) = &mut self.mol.mpi_data {
                let num_auxbas = self.mol.num_auxbas;
                let num_basis = self.mol.num_basis;
                let cint_bas = self.mol.cint_fdqc.clone();
                local_mpi.distribute_rimatr_tasks(num_auxbas, num_basis, cint_bas);
            }

            let (rimatr, basbas2baspar, baspar2basbas) =
                self.mol.prepare_rimatr_for_ri_v_mpi_rayon(None, None, mpi_operator);
            self.rimatr_bse = Some((rimatr, basbas2baspar, baspar2basbas));
        } else {
            self.ri3fn_bse = Some(self.mol.prepare_ri3fn_for_ri_v_full_rayon());
        }

        // Restore original auxiliary basis
        self.mol.reload_auxbas(original_auxbas_path);

        info!("BSE-specific RI integrals prepared successfully");
        info!("BSE auxiliary basis size: {}, Regular auxiliary basis size: {}",
                 self.num_auxbas_bse.unwrap(), original_num_auxbas);
    }

    pub fn prepare_density_grids(&mut self) {
        if self.mol.ctrl.use_isdf {
            // make a single branch
            // always generate dense grids first
            // generate ao only
            self.grids = {
                let grids = Grids::build(&mut self.mol);
                if self.mol.ctrl.print_level > 0 {
                    println!("Grid size: {:}",grids.coordinates.len());
                }
                Some(grids)
            };
            if let Some(grids) = &mut self.grids {
                grids.prepare_tabulated_ao(&self.mol);
                grids.aop = None;
            }
        } else {
            self.grids = if self.mol.dfadef.is_dfa_scf() || self.mol.ctrl.initial_guess == "vsap" {
                let grids = Grids::build(&mut self.mol);
                info!("Grid size: {:}", grids.coordinates.len());
                Some(grids)
            } else {None};

            if let Some(grids) = &mut self.grids {
                grids.ao_cutoff = self.mol.ctrl.ao_cutoff;
                if grids.ao_cutoff > 0.0 {
                    // sparse path: two-pass batch scan → compressed directly, no dense allocation
                    grids.prepare_tabulated_ao_sparse(&self.mol);
                } else {
                    // dense path: allocate full AO/AOP, then optionally build non0tab + compressed
                    grids.prepare_tabulated_ao(&self.mol);
                    grids.build_non0tab(&self.mol);
                    grids.build_compressed_storage();
                }
                if self.mol.ctrl.drop_dense_ao && grids.ao_compressed.is_some() {
                    if self.mol.ctrl.print_level >= 1 {
                        let (dense_bytes, comp_bytes, _) = grids.memory_footprint();
                        let ratio = if dense_bytes > 0 { comp_bytes as f64 / dense_bytes as f64 * 100.0 } else { 0.0 };
                        info!(" [non0tab] dropping dense ao/aop, dense={:.1}GB, compressed={:.1}GB ({:.1}%)",
                            dense_bytes as f64 / 1e9, comp_bytes as f64 / 1e9, ratio);
                    }
                    grids.ao = None;
                    grids.aop = None;
                }
            }
        }

        if self.mol.dfadef.is_nlc() && self.nlc_grids.is_none() {
            let mut nlc_grids = Grids::build_with_level(&self.mol, self.mol.ctrl.grid_gen_level);
            nlc_grids.prepare_tabulated_ao(&self.mol);
            if self.mol.ctrl.print_level > 0 {
                info!("NLC (VV10) grid size: {}", nlc_grids.coordinates.len());
            }
            self.nlc_grids = Some(nlc_grids);
        }
    }

    fn evaluate_nlc_vv10(&self) -> Option<(f64, Vec<MatrixUpper<f64>>)> {
        let (b, c) = self.mol.dfadef.vv10_params()?;
        let grids = self.nlc_grids.as_ref()?;
        Some(crate::dft::nlc::vv10_exc_vxc(
            &self.mol,
            grids,
            &self.density_matrix,
            b,
            c,
        ))
    }

    fn add_nlc_vv10(&self, exc_total: &mut f64, vxc: &mut [MatrixUpper<f64>]) {
        if let Some((nlc_exc, nlc_vxc)) = self.evaluate_nlc_vv10() {
            *exc_total += nlc_exc;
            for (vxc_s, nlc_s) in vxc.iter_mut().zip(nlc_vxc.iter()) {
                vxc_s.data
                    .iter_mut()
                    .zip(nlc_s.data.iter())
                    .for_each(|(v, n)| *v += n);
            }
        }
    }

    pub fn prepare_isdf(&mut self, mpi_operator: &Option<MPIOperator>) {

        let use_eri = true;
        let isdf = if use_eri {self.mol.ctrl.eri_type.eq("ri_v") && self.mol.ctrl.use_isdf} else {false};
        let ri3fn_full = if use_eri {self.mol.ctrl.use_auxbas && !self.mol.ctrl.use_ri_symm} else {false};
        let ri3fn_symm = if use_eri {self.mol.ctrl.use_auxbas && self.mol.ctrl.use_ri_symm} else{false};

        if ! isdf {return}
        if self.grids.is_none() {
            panic!("SCF grids should be initialized before the preparation of ISDF");
        } else {
            if self.mol.ctrl.use_isdf {
                set_isdf_k(&mut self.mol);
                // generate initial guess(sad) here
                self.density_matrix = initial_guess_from_sad(&self.mol, mpi_operator);
                // apply a low memory version
                // assume the extra memory is same as 0.5*N_IP^2
                let nip = self.mol.num_auxbas * self.mol.ctrl.isdf_k.unwrap();
                let batch_size: usize = (nip * nip).div_ceil(self.mol.num_basis * 2);
                prune_by_rho_dense(&mut self.grids.as_mut().unwrap(), &self.density_matrix, self.mol.spin_channel, Some(batch_size));
            };
            (self.tab_ao, self.m) = if isdf && self.mol.ctrl.isdf_new {
                if self.grids.is_some() {
                    let nip: usize = self.mol.num_auxbas * self.mol.ctrl.isdf_k.unwrap();
                    // here assume the extra memory is same as N_IP^2
                    // as the number of grids is much smaller
                    let batch_size: usize = self.mol.num_auxbas * self.mol.ctrl.isdf_k.unwrap();
                    let isdf = match self.mol.ctrl.isdf_type.as_str() {
                        "udd" => {
                            prepare_m_isdf_dm_v2(self.mol.ctrl.isdf_k.unwrap(), &mut self.mol, &mut self.grids, &self.density_matrix, Some(batch_size))
                        }
                        "cvt" => {
                            panic!("CVT is not supported in this version. If you really need, please contact us.");
                            prepare_m_isdf(self.mol.ctrl.isdf_k.unwrap(), &self.mol, &self.grids.as_ref().unwrap())
                        }
                        _ => {
                            panic!("Unknown isdf_type: {}",self.mol.ctrl.isdf_type);
                            (MatrixFull::empty(), MatrixFull::empty())
                        }
                    };
                    (Some(isdf.0), Some(isdf.1))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };
        }
    }

    pub fn prepare_solvent_calculation(&mut self) {
        if self.mol.ctrl.solvent_enabled {
            self.solvent_static_obj = Some(solvent_prepare(&self.mol));

        }
    }

    pub fn build(mol: Molecule, mpi_operator: &Option<MPIOperator>) -> SCF {

        let mut new_scf = SCF::init_scf(&mol);
        //new_scf.generate_occupation();

        initialize_scf(&mut new_scf, mpi_operator);

        new_scf

    }


    pub fn generate_occupation(&mut self) {
        // `self` is already the `&mut SCF` binding (reborrowed for the call).
        (self.occupation, self.homo, self.lumo) = generate_occupation_outside(self);
        // For the restricted open-shell singlet, persist the open-shell
        // orbital indices (a, b) once the occupation has been generated for
        // the first time (automatic choice: a = nc, b = nc + 1). The fixed
        // indices are shared by every SCF iteration and by the Roothaan
        // Fock builder (the fixed-index scheme). A guess-file import sets
        // oss_pair directly in update_scf_from_hdf5chk, and is kept as-is.
        if self.mol.ctrl.oss_roks && self.mol.ctrl.oss_pair.is_none() {
            let nc = self.mol.num_elec[2] as usize - 1; // number of closed-shell orbitals
            self.mol.ctrl.oss_pair = Some([nc, nc + 1]);
        }
    }
    
    pub fn generate_density_matrix(&mut self) {
        // OSS: do not pin the open-shell pair during the SCF iterations.
        // The pair orientation on a degenerate manifold is a gauge degree
        // of freedom; pinning it inside the SCF loop can inject a
        // constraint that DIIS cannot satisfy, producing a limit cycle in
        // the spin-density convergence criterion.  Post-SCF code calls
        // pin_oss_pair explicitly when a density-consistent pair is needed.
        if !self.mol.ctrl.oss_roks {
            self.pin_oss_pair();
        }
        self.density_matrix = generate_density_matrix_outside(&self);
    }

    pub fn generate_vj_with_erifold4(&mut self, scaling_factor: f64) -> Vec<MatrixUpper<f64>> {
        let num_basis = self.mol.num_basis;
        let npair = num_basis*(num_basis+1)/2;
        let spin_channel = self.mol.spin_channel;
        let mut vj: Vec<MatrixUpper<f64>> = vec![MatrixUpper::new(1,0.0f64),MatrixUpper::new(1,0.0f64)];
        let dm = &self.density_matrix;
        if let Some(ijkl) = &self.ijkl {
            for i_spin in (0..spin_channel) {
                vj[i_spin] = MatrixUpper::new(npair,0.0f64);
                for jc in (0..num_basis) {
                    for ic in (0..jc) {
                        let dm_ij = dm[i_spin].get1d(ic*num_basis + jc).unwrap() + 
                                        dm[i_spin].get1d(jc*num_basis + ic).unwrap();
                        let ijkl_start = (jc*(jc+1)/2+ic)*npair;
                        let reduce_ij = ijkl.get1d_slice(ijkl_start,npair).unwrap();
                        //let reduce_ij = ijkl.get4d_slice([0,0,ic,jc],npair).unwrap();
                        //unsafe{daxpy(npair as i32, dm_ij, reduce_ij, 1, vj[i_spin].to_slice_mut(), 1)};
                        vj[i_spin].data.iter_mut().zip(reduce_ij.iter()).for_each(|(vj_ij,eri_ij)| {
                            *vj_ij += eri_ij*dm_ij
                        });
                        // Rayon parallellism. 
                        //vj[i_spin].data.par_iter_mut().zip(reduce_ij.par_iter()).for_each(|(vj_ij,eri_ij)| {
                        //    *vj_ij += eri_ij*dm_ij
                        //});
                    }
                }
                for jc in (0..num_basis) {
                    let dm_ij = dm[i_spin].get1d(jc*num_basis + jc).unwrap(); 
                    let ijkl_start = (jc*(jc+1)/2+jc)*npair;
                    let reduce_ij = ijkl.get1d_slice(ijkl_start,npair).unwrap();
                    //let reduce_ij = ijkl.get4d_slice([0,0,jc,jc],npair).unwrap();
                    //unsafe{daxpy(npair as i32, *dm_ij, reduce_ij, 1, vj[i_spin].to_slice_mut(), 1)};
                    vj[i_spin].data.iter_mut().zip(reduce_ij.iter()).for_each(|(vj_ij,eri_ij)| {
                        *vj_ij += eri_ij*dm_ij
                    });
                    //vj[i_spin].data.par_iter_mut().zip(reduce_ij.par_iter()).for_each(|(vj_ij,eri_ij)| {
                    //    *vj_ij += eri_ij*dm_ij
                    //});
                }
            }
        }
        if scaling_factor!=1.0f64 {
            for i_spin in (0..spin_channel) {
                vj[i_spin].data.par_iter_mut().for_each(|f| *f = *f*scaling_factor)
            }
        };

        //let i_spin:usize = 0;
        //for j in (0..num_basis) {
        //    for i in (0..j+1) {
        //        println!("i: {}, j: {}, vj_ij: {}", i,j, vj[0].get2d([i,j]).unwrap());
        //    }
        //}

        vj
    }
    pub fn generate_vj_with_erifold4_sync(&mut self, scaling_factor: f64) -> Vec<MatrixUpper<f64>> {
        let num_basis = self.mol.num_basis;
        let npair = num_basis*(num_basis+1)/2;
        let spin_channel = self.mol.spin_channel;
        let mut vj: Vec<MatrixUpper<f64>> = vec![MatrixUpper::new(1,0.0f64),MatrixUpper::new(1,0.0f64)];
        let dm = &self.density_matrix;
        let num_para: usize = if let Some(num_para) = self.mol.ctrl.num_threads {
            num_para
        } else {
            1
        };
        let num_chunck = if num_basis%num_para==0 {
            (num_basis/num_para,num_basis/num_para)
        } else {
            (num_basis/num_para+1,num_basis-(num_basis/num_para+1)*(num_para-1))
        };
        if let Some(ijkl) = &self.ijkl {
            for i_spin in (0..spin_channel) {
                vj[i_spin] = MatrixUpper::new(npair,0.0f64);
                scope(|s_thread| {
                    let (tx_jc,rx_jc) = unbounded();
                    for f in (0..num_para-1) {
                        let jc_start_thread = f*num_chunck.0;
                        let jc_end_thread = jc_start_thread + num_chunck.0;
                        let tx_jc_thread = tx_jc.clone();
                        let handle = s_thread.spawn(move |_| {
                            let mut vj_thread = MatrixUpper::new(npair,0.0f64);
                            for jc in (jc_start_thread..jc_end_thread) {
                                for ic in (0..jc) {
                                    let dm_ij = dm[i_spin].get1d(ic*num_basis + jc).unwrap() + 
                                                    dm[i_spin].get1d(jc*num_basis + ic).unwrap();
                                    let ijkl_start = (jc*(jc+1)/2+ic)*npair;
                                    let reduce_ij = ijkl.get1d_slice(ijkl_start,npair).unwrap();
                                    vj_thread.data.iter_mut().zip(reduce_ij.iter()).for_each(|(vj_ij,eri_ij)| {
                                        *vj_ij += eri_ij*dm_ij
                                    });
                                }
                                let dm_ij = dm[i_spin].get1d(jc*num_basis + jc).unwrap(); 
                                let ijkl_start = (jc*(jc+1)/2+jc)*npair;
                                let reduce_ij = ijkl.get1d_slice(ijkl_start,npair).unwrap();
                                vj_thread.data.iter_mut().zip(reduce_ij.iter()).for_each(|(vj_ij,eri_ij)| {
                                    *vj_ij += eri_ij*dm_ij
                                });
                            }
                            tx_jc_thread.send(vj_thread).unwrap();
                        });
                    }
                    let jc_start_thread = (num_para-1)*num_chunck.0;
                    let jc_end_thread = jc_start_thread + num_chunck.1;
                    let tx_jc_thread = tx_jc;
                    let handle = s_thread.spawn(move |_| {
                        let mut vj_thread = MatrixUpper::new(npair,0.0f64);
                        for jc in (jc_start_thread..jc_end_thread) {
                            for ic in (0..jc) {
                                let dm_ij = dm[i_spin].get1d(ic*num_basis + jc).unwrap() + 
                                                dm[i_spin].get1d(jc*num_basis + ic).unwrap();
                                let ijkl_start = (jc*(jc+1)/2+ic)*npair;
                                let reduce_ij = ijkl.get1d_slice(ijkl_start,npair).unwrap();
                                vj_thread.data.iter_mut().zip(reduce_ij.iter()).for_each(|(vj_ij,eri_ij)| {
                                    *vj_ij += eri_ij*dm_ij
                                });
                            }
                            let dm_ij = dm[i_spin].get1d(jc*num_basis + jc).unwrap(); 
                            let ijkl_start = (jc*(jc+1)/2+jc)*npair;
                            let reduce_ij = ijkl.get1d_slice(ijkl_start,npair).unwrap();
                            vj_thread.data.iter_mut().zip(reduce_ij.iter()).for_each(|(vj_ij,eri_ij)| {
                                *vj_ij += eri_ij*dm_ij
                            });
                        }
                        tx_jc_thread.send(vj_thread).unwrap();
                    });
                    for received in rx_jc {
                        vj[i_spin].data.iter_mut()
                            .zip(received.data).for_each(|(i,j)| {*i += j});
                    }

                }).unwrap();
            }
        }
        if scaling_factor!=1.0f64 {
            for i_spin in (0..spin_channel) {
                vj[i_spin].data.par_iter_mut().for_each(|f| *f = *f*scaling_factor)
            }
        };

        vj
    }

    pub fn generate_vj_on_the_fly(&self) -> Vec<MatrixUpper<f64>>{
        let num_shell = self.mol.cint_bas.len();
        //let num_shell = self.mol.cint_fdqc.len();
        let num_basis = self.mol.num_basis;
        let spin_channel = self.mol.spin_channel;
        let dm = &self.density_matrix;
        let mut vj: Vec<MatrixUpper<f64>> = vec![];
        let mol = &self.mol;
        for i_spin in 0..spin_channel{
            let mut vj_i = MatrixFull::new([num_basis, num_basis], 0.0);
            let mut dm_s = &self.density_matrix[i_spin];
            for k in 0..num_shell{
                let bas_start_k = mol.cint_fdqc[k][0];
                let bas_len_k = mol.cint_fdqc[k][1];

                for l in 0..num_shell{
                    let bas_start_l = mol.cint_fdqc[l][0];
                    let bas_len_l = mol.cint_fdqc[l][1];
                    let mut klij = &mol.int_ijkl_given_kl(k, l);
                    
                    // ao_k & ao_l are index of ao
                    let mut sum =0.0;
                    for ao_k in bas_start_k..bas_start_k+bas_len_k{
                        for ao_l in bas_start_l..bas_start_l+bas_len_l{
                            let mut sum =0.0;
                            let mut index_k = ao_k-bas_start_k;
                            let mut index_l = ao_l-bas_start_l;
                            let mut eri_cd = &klij[index_l * bas_len_k + index_k];
                            let eri_full = eri_cd.to_matrixupper().to_matrixfull().unwrap();
                            let mut v_cd = MatrixFull::new([num_basis, num_basis], 0.0);
                            v_cd.data.iter_mut().zip(dm_s.data.iter()).zip(eri_full.data.iter()).for_each(|((v,p),eri)|{
                                *v = *p * *eri
                            });

                            v_cd.data.iter().for_each(|x|{
                                sum += *x
                            });
                            vj_i[(ao_k,ao_l)] = sum;
                        }
                    }
                }
            }

            vj.push(vj_i.to_matrixupper());
        }
        if spin_channel == 1{
            vj.push(MatrixUpper::new(1, 0.0));       
        }
        vj
    }

    pub fn generate_vj_on_the_fly_par_old(&self) -> Vec<MatrixUpper<f64>>{
        //utilities::omp_set_num_threads_wrapper(1);
        let num_shell = self.mol.cint_bas.len();
        let num_basis = self.mol.num_basis;
        let spin_channel = self.mol.spin_channel;
        let dm = &self.density_matrix;
        let mut vj: Vec<MatrixUpper<f64>> = vec![];
        let mol = &self.mol;
        for i_spin in 0..spin_channel{
            let mut vj_i = MatrixFull::new([num_basis, num_basis], 0.0);
            let mut dm_s = &self.density_matrix[i_spin];
            let par_tasks = utilities::balancing(num_shell*num_shell, rayon::current_num_threads());
            let (sender, receiver) = channel();
            let mut index = vec![0usize; num_shell*num_shell];
            for i in 0..num_shell*num_shell{index[i] = i};
            index.par_iter().for_each_with(sender,|s,i|{
                let k = i/num_shell;
                let bas_start_k = mol.cint_fdqc[k][0];
                let bas_len_k = mol.cint_fdqc[k][1];
                let l = i%num_shell;
                let bas_start_l = mol.cint_fdqc[l][0];
                let bas_len_l = mol.cint_fdqc[l][1];
                let mut klij = &mol.int_ijkl_given_kl(k, l);
                let mut sum =0.0;
                //let mut out = vec![(0.0, 0usize, 0usize); ];
                let mut out:Vec<(f64, usize, usize)> = Vec::new();
                    for ao_k in bas_start_k..bas_start_k+bas_len_k{
                        for ao_l in bas_start_l..bas_start_l+bas_len_l{
                            let mut sum =0.0;
                            let mut index_k = ao_k-bas_start_k;
                            let mut index_l = ao_l-bas_start_l;
                            let mut eri_cd = &klij[index_l * bas_len_k + index_k];
                            let eri_full = eri_cd.to_matrixupper().to_matrixfull().unwrap();
                            let mut v_cd = MatrixFull::new([num_basis, num_basis], 0.0);
                            v_cd.data.iter_mut().zip(dm_s.data.iter()).zip(eri_full.data.iter()).for_each(|((v,p),eri)|{
                                *v = *p * *eri
                            });

                            v_cd.data.iter().for_each(|x|{
                                sum += *x
                            });
                            out.push((sum, ao_k, ao_l));
                        }
                    }
                s.send(out).unwrap();
            });
            receiver.into_iter().for_each(|out_vec| {
                out_vec.iter().for_each(|(value,index_k,index_l)|{
                    vj_i[(*index_k, *index_l)] = *value
                })
            });


            vj.push(vj_i.to_matrixupper());
        }
        if spin_channel == 1{
            vj.push(MatrixUpper::new(1, 0.0));
        }
        vj

    }

    pub fn generate_vj_on_the_fly_par_new(&self) -> Vec<MatrixUpper<f64>>{
        let num_shell = self.mol.cint_bas.len();
        let num_basis = self.mol.num_basis;
        let spin_channel = self.mol.spin_channel;
        let dm = &self.density_matrix;
        let mut vj: Vec<MatrixUpper<f64>> = vec![];
        let mol = &self.mol;
        //utilities::omp_set_num_threads_wrapper(1);
        for i_spin in 0..spin_channel{
            let mut vj_i = MatrixFull::new([num_basis, num_basis], 0.0);
            let dm_s = &self.density_matrix[i_spin];
            let par_tasks = utilities::balancing(num_shell*num_shell, rayon::current_num_threads());
            let (sender, receiver) = channel();
            let mut index = Vec::new();
            for l in 0..num_shell {
                for k in 0..l+1 {
                    index.push((k,l))
                }
            };
            index.par_iter().for_each_with(sender,|s,(k,l)|{
                let bas_start_k = mol.cint_fdqc[*k][0];
                let bas_len_k = mol.cint_fdqc[*k][1];
                let bas_start_l = mol.cint_fdqc[*l][0];
                let bas_len_l = mol.cint_fdqc[*l][1];

                let klij = mol.int_ijkl_given_kl_v02(*k, *l);
                let mut sum =0.0;
                //let mut out = vec![(0.0, 0usize, 0usize); ];
                //let mut out:Vec<(f64, usize, usize)> = Vec::new();
                let mut out = MatrixFull::new([bas_len_k, bas_len_l],0.0);
                //for ao_k in bas_start_k..bas_start_k+bas_len_k{
                //    for ao_l in bas_start_l..bas_start_l+bas_len_l{
                out.iter_columns_full_mut().enumerate().for_each(|(loc_l,x)|{
                    x.iter_mut().enumerate().for_each(|(loc_k,elem)|{
                        let ao_k = loc_k + bas_start_k;
                        let ao_l = loc_l + bas_start_l;
                        let eri_cd = klij.get(&[loc_k, loc_l]).unwrap();
                        let mut sum = dm_s.iter_matrixupper().unwrap()
                            .zip(eri_cd.iter_matrixupper().unwrap())
                            .fold(0.0,|sum, (p,eri)| {
                            sum + *p * *eri
                        });

                        let mut diagonal = dm_s.iter_diagonal().unwrap().zip(eri_cd.iter_diagonal().unwrap()).fold(0.0,|diagonal, (p,eri)| {
                            diagonal + *p * *eri
                        });

                        sum = sum*2.0 - diagonal;

                        *elem = sum;
                    })
                });
                s.send((out,*k,*l)).unwrap();
            });
            receiver.into_iter().for_each(|(out,k,l)| {
                let bas_start_k = mol.cint_fdqc[k][0];
                let bas_len_k = mol.cint_fdqc[k][1];
                let bas_start_l = mol.cint_fdqc[l][0];
                let bas_len_l = mol.cint_fdqc[l][1];
                vj_i.copy_from_matr(bas_start_k..bas_start_k+bas_len_k, bas_start_l..bas_start_l+bas_len_l, 
                    &out, 0..bas_len_k,0..bas_len_l);
                //vj_i.iter_submatrix_mut(bas_start_k..bas_start_k+bas_len_k, bas_start_l..bas_start_l+bas_len_l).zip(out.iter())
                //    .for_each(|(to, from)| {*to = *from});
            });
            

            vj.push(vj_i.to_matrixupper());
        }
        if spin_channel == 1{
            vj.push(MatrixUpper::new(1, 0.0));       
        }
        vj
    }

    pub fn generate_vj_on_the_fly_par(&self) -> Vec<MatrixUpper<f64>> {
        vj_on_the_fly_par(&self.mol, &self.density_matrix)
        // IGOR MARK: still has bugs in the batch_by_batch version
        //vj_on_the_fly_par_batch_by_batch(&self.mol, &self.density_matrix)
    }


    pub fn generate_vk_with_erifold4(&mut self, scaling_factor: f64) -> Vec<MatrixFull<f64>> {
        let num_basis = self.mol.num_basis;
        let npair = num_basis*(num_basis+1)/2;
        let spin_channel = self.mol.spin_channel;
        let mut vk: Vec<MatrixFull<f64>> = vec![MatrixFull::new([1,1],0.0f64),MatrixFull::new([1,1],0.0f64)];
        let dm = &self.density_matrix;
        if let Some(ijkl) = &self.ijkl {
            for i_spin in (0..spin_channel) {
                vk[i_spin] = MatrixFull::new([num_basis,num_basis],0.0f64);
                for jc in (0..num_basis) {
                    for ic in (0..jc) {
                        let ijkl_start = (jc*(jc+1)/2+ic)*npair;
                        let reduce_ij = ijkl.get1d_slice(ijkl_start,npair).unwrap();
                        //let reduce_ij = ijkl.get4d_slice([0,0,ic,jc],npair).unwrap();
                        let dm_ic = dm[i_spin].get1d_slice(ic*num_basis,num_basis).unwrap();
                        let dm_jc = dm[i_spin].get1d_slice(jc*num_basis,num_basis).unwrap();
                        let mut vk_ic = vk[i_spin].get1d_slice_mut(ic*num_basis,num_basis).unwrap();
                        let mut kl = 0_usize;
                        for k in (0..num_basis) {
                            // The psuedo-code for the next several ten lines
                            //for l in (0..k) {
                            //    vk_ic[l] += reduce_ij[kl] *dm_jc[k];
                            //    vk_ic[k] += reduce_ij[kl] *dm_jc[l];
                            //    kl += 1;
                            //}
                            vk_ic[..k].iter_mut()
                                .zip(reduce_ij[kl..kl+k].iter())
                                .for_each(|(i,j)| {*i += j*dm_jc[k]});
                            vk_ic[k] += reduce_ij[kl..kl+k]
                                .iter()
                                .zip(dm_jc[..k].iter()).fold(0.0, |acc,(i,j)| acc+i*j);
                            kl += k;
                            //============================================
                            vk_ic[k] += reduce_ij[kl] *dm_jc[k];
                            kl += 1;
                        }
                        let mut vk_jc = vk[i_spin].get1d_slice_mut(jc*num_basis,num_basis).unwrap();
                        let mut kl = 0_usize;
                        for k in (0..num_basis) {
                            // The psuedo-code for the next several ten lines
                            //for l in (0..k) {
                            //    vk_jc[l] += reduce_ij[kl] *dm_ic[k];
                            //    vk_jc[k] += reduce_ij[kl] *dm_ic[l];
                            //    kl += 1;
                            //}
                            vk_jc[..k].iter_mut()
                                .zip(reduce_ij[kl..kl+k].iter())
                                .for_each(|(i,j)| {*i += j*dm_ic[k]});
                            vk_jc[k] += reduce_ij[kl..kl+k]
                                .iter()
                                .zip(dm_ic[..k].iter()).fold(0.0, |acc,(i,j)| acc+i*j);
                            kl += k;
                            //============================================
                            vk_jc[k] += reduce_ij[kl] *dm_ic[k];
                            kl += 1;
                        }
                    }
                }
                for ic in (0..num_basis) {
                    let ijkl_start = (ic*(ic+1)/2+ic)*npair;
                    let reduce_ij = ijkl.get1d_slice(ijkl_start,npair).unwrap();
                    let dm_ic = dm[i_spin].get1d_slice(ic*num_basis,num_basis).unwrap();
                    let mut vk_ic = vk[i_spin].get1d_slice_mut(ic*num_basis,num_basis).unwrap();
                    let mut kl = 0_usize;
                    for k in (0..num_basis) {
                        // The psuedo-code for the next several ten lines
                        //for l in (0..k) {
                        //    vk_ic[l] += reduce_ij[kl] *dm_ic[k];
                        //    vk_ic[k] += reduce_ij[kl] *dm_ic[l];
                        //    kl += 1;
                        //}
                        vk_ic[..k].par_iter_mut()
                            .zip(reduce_ij[kl..kl+k].par_iter())
                            .for_each(|(i,j)| {*i += j*dm_ic[k]});
                        vk_ic[k] += reduce_ij[kl..kl+k]
                            .iter()
                            .zip(dm_ic[..k].iter()).fold(0.0, |acc,(i,j)| acc+i*j);
                        kl += k;
                        //=================================================
                        vk_ic[k] += reduce_ij[kl] *dm_ic[k];
                        kl += 1;
                    }
                }
            }
        }
        if scaling_factor!=1.0f64 {
            for i_spin in (0..spin_channel) {
                vk[i_spin].data.par_iter_mut().for_each(|f| *f = *f*scaling_factor)
            }
        };
        vk
    }
    pub fn generate_vk_with_erifold4_v02(&mut self, scaling_factor: f64) -> Vec<MatrixUpper<f64>> {
        let num_basis = self.mol.num_basis;
        let npair = num_basis*(num_basis+1)/2;
        let spin_channel = self.mol.spin_channel;
        let mut vk: Vec<MatrixUpper<f64>> = vec![MatrixUpper::new(1,0.0f64),MatrixUpper::new(1,0.0f64)];
        let dm = &self.density_matrix;
        if let Some(ijkl) = &self.ijkl {
            for i_spin in (0..spin_channel) {
                vk[i_spin] = MatrixUpper::new(npair,0.0f64);
                for jc in (0..num_basis) {
                    for ic in (0..jc) {
                        let ijkl_start = (jc*(jc+1)/2+ic)*npair;
                        let reduce_ij = ijkl.get1d_slice(ijkl_start,npair).unwrap();
                        //let reduce_ij = ijkl.get4d_slice([0,0,ic,jc],npair).unwrap();
                        let dm_ic = dm[i_spin].get1d_slice(ic*num_basis,num_basis).unwrap();
                        let dm_jc = dm[i_spin].get1d_slice(jc*num_basis,num_basis).unwrap();
                        let mut vk_ic = vk[i_spin].get1d_slice_mut(ic*(ic+1)/2,ic+1).unwrap();
                        let mut kl = 0_usize;
                        // The psuedo-code for the next several ten lines
                        //for k in (0..num_basis) {
                        //    for l in (0..k) {
                        //        vk_ic[l] += reduce_ij[kl] *dm_jc[k];
                        //        vk_ic[k] += reduce_ij[kl] *dm_jc[l];
                        //        kl += 1;
                        //    }
                        //}
                        //    vk_ic[k] += reduce_ij[kl] *dm_jc[k];
                        //    kl += 1;
                        //==============================================
                        for k in (0..num_basis) {
                            if k<=ic {
                                vk_ic[..k].iter_mut()
                                    .zip(reduce_ij[kl..kl+k].iter())
                                    .for_each(|(i,j)| {*i += j*dm_jc[k]});
                                vk_ic[k] += reduce_ij[kl..kl+k]
                                    .iter()
                                    .zip(dm_jc[..k].iter()).fold(0.0, |acc,(i,j)| acc+i*j);
                                kl += k;
                                vk_ic[k] += reduce_ij[kl] *dm_jc[k];
                                kl += 1;
                            } else {
                                vk_ic[..ic+1].iter_mut()
                                    .zip(reduce_ij[kl..kl+ic+1].iter())
                                    .for_each(|(i,j)| {*i += j*dm_jc[k]});
                                kl += k+1;
                            }
                            //if ic==4 && k==35 {println!("{}",kl)};
                        }
                        //=================================================
                        // try rayon parallel version
                        //for k in (0..num_basis) {
                        //    if k<=ic {
                        //        vk_ic[..k].iter_mut()
                        //            .zip(reduce_ij[kl..kl+k].iter())
                        //            .for_each(|(i,j)| {*i += j*dm_jc[k]});
                        //        vk_ic[k] += reduce_ij[kl..kl+k]
                        //            .par_iter()
                        //            .zip(dm_jc[..k].par_iter()).map(|(i,j)| i*j).sum::<f64>();
                        //        kl += k;
                        //        vk_ic[k] += reduce_ij[kl] *dm_jc[k];
                        //        kl += 1;我们的描述子是1*10
                        //    } else {
                        //        vk_ic[..ic+1].iter_mut()
                        //            .zip(reduce_ij[kl..kl+ic+1].iter())
                        //            .for_each(|(i,j)| {*i += j*dm_jc[k]});
                        //        kl += k+1;
                        //    }
                        //}
                        //=================================================
                        let mut vk_jc = vk[i_spin].get1d_slice_mut(jc*(jc+1)/2,jc+1).unwrap();
                        let mut kl = 0_usize;
                        // The psuedo-code for the next several ten lines
                        //for k in (0..num_basis) {
                        //    for l in (0..k) {
                        //        vk_jc[l] += reduce_ij[kl] *dm_ic[k];
                        //        vk_jc[k] += reduce_ij[kl] *dm_ic[l];
                        //        kl += 1;
                        //    }
                        //    vk_jc[k] += reduce_ij[kl] *dm_ic[k];
                        //    kl += 1;
                        //}
                        for k in (0..num_basis) {
                            if k<=jc {
                                vk_jc[..k].iter_mut()
                                    .zip(reduce_ij[kl..kl+k].iter())
                                    .for_each(|(i,j)| {*i += j*dm_ic[k]});
                                vk_jc[k] += reduce_ij[kl..kl+k]
                                    .iter()
                                    .zip(dm_ic[..k].iter()).fold(0.0, |acc,(i,j)| acc+i*j);
                                kl += k;
                                vk_jc[k] += reduce_ij[kl] *dm_ic[k];
                                kl += 1;
                            } else {
                                vk_jc[..jc+1].iter_mut()
                                    .zip(reduce_ij[kl..kl+jc+1].iter())
                                    .for_each(|(i,j)| {*i += j*dm_ic[k]});
                                kl += k+1;
                            }
                        }
                        //=================================================
                    }
                }
                for ic in (0..num_basis) {
                    let ijkl_start = (ic*(ic+1)/2+ic)*npair;
                    let reduce_ij = ijkl.get1d_slice(ijkl_start,npair).unwrap();
                    //let reduce_ij = ijkl.get4d_slice([0,0,ic,ic],npair).unwrap();
                    let dm_ic = dm[i_spin].get1d_slice(ic*num_basis,num_basis).unwrap();
                    let mut vk_ic = vk[i_spin].get1d_slice_mut(ic*(ic+1)/2,ic+1).unwrap();
                    let mut kl = 0_usize;
                    // The psuedo-code for the next several ten lines
                    //for k in (0..num_basis) {
                    //    for l in (0..k) {
                    //        vk_ic[l] += reduce_ij[kl] *dm_ic[k];
                    //        vk_ic[k] += reduce_ij[kl] *dm_ic[l];
                    //        kl += 1;
                    //    }
                    //    vk_ic[k] += reduce_ij[kl] *dm_ic[k];
                    //    kl += 1;
                    //}
                    for k in (0..num_basis) {
                        if k<=ic {
                            vk_ic[..k].iter_mut()
                                .zip(reduce_ij[kl..kl+k].iter())
                                .for_each(|(i,j)| {*i += j*dm_ic[k]});
                            vk_ic[k] += reduce_ij[kl..kl+k]
                                .iter()
                                .zip(dm_ic[..k].iter()).fold(0.0, |acc,(i,j)| acc+i*j);
                            kl += k;
                            vk_ic[k] += reduce_ij[kl] *dm_ic[k];
                            kl += 1;
                        } else {
                            vk_ic[..ic+1].iter_mut()
                                .zip(reduce_ij[kl..kl+ic+1].iter())
                                .for_each(|(i,j)| {*i += j*dm_ic[k]});
                            kl += k+1;
                        }
                    }
                    //=================================================
                }
            }
        }
        if scaling_factor!=1.0f64 {
            for i_spin in (0..spin_channel) {
                vk[i_spin].data.par_iter_mut().for_each(|f| *f = *f*scaling_factor)
            }
        };
        vk
    }
    pub fn generate_vk_with_erifold4_sync(&mut self, scaling_factor: f64) -> Vec<MatrixUpper<f64>> {
        let num_basis = self.mol.num_basis;
        let npair = num_basis*(num_basis+1)/2;
        let spin_channel = self.mol.spin_channel;
        let mut vk: Vec<MatrixUpper<f64>> = vec![MatrixUpper::new(1,0.0f64),MatrixUpper::new(1,0.0f64)];
        let dm = &self.density_matrix;
        let num_para: usize = if let Some(num_para) = self.mol.ctrl.num_threads {
            num_para
        } else {
            1
        };
        let num_chunck = if num_basis%num_para==0 {
            (num_basis/num_para,num_basis/num_para)
        } else {
            (num_basis/num_para+1,num_basis-(num_basis/num_para+1)*(num_para-1))
        };
        println!("num_threads: ({},{}),num_chunck: ({},{})",
                num_para,num_basis,
                num_chunck.0,
                num_chunck.1);
                //if num_basis%num_para==0 {num_chunck.0} else {num_basis%num_para});
        if let Some(ijkl) = &self.ijkl {
            for i_spin in (0..spin_channel) {
                vk[i_spin] = MatrixUpper::new(npair,0.0f64);
                for jc in (0..num_basis) {
                    for ic in (0..jc) {
                        scope(|s_thread| {
                            let ijkl_start = (jc*(jc+1)/2+ic)*npair;
                            let reduce_ij = ijkl.get1d_slice(ijkl_start,npair).unwrap();
                            //let reduce_ij = ijkl.get4d_slice([0,0,ic,jc],npair).unwrap();
                            let dm_ic = dm[i_spin].get1d_slice(ic*num_basis,num_basis).unwrap();
                            let dm_jc = dm[i_spin].get1d_slice(jc*num_basis,num_basis).unwrap();
                            let (tx_ic,rx_ic) = unbounded();
                            let (tx_jc,rx_jc) = unbounded();
                            //println!("Main thread: {:?}",thread::current().id());
                            for f in (0..num_para-1) {
                                let ic_thread = ic;
                                let jc_thread = jc;
                                let k_start_thread = f*num_chunck.0;
                                let k_end_thread = k_start_thread + num_chunck.0;
                                let tx_ic_thread = tx_ic.clone();
                                let tx_jc_thread = tx_jc.clone();
                                let mut kl_thread = k_start_thread*(k_start_thread+1)/2;
                                let handle = s_thread.spawn(move |_| {
                                    let mut vk_ic_thread = vec![0.0;ic_thread+1];
                                    let mut vk_jc_thread = vec![0.0;jc_thread+1];
                                    //let handle_thread = thread::current();
                                    //if ic_thread == 4 {println!("Fork thread: {:?}, kl: {}, k: ({}, {})",handle_thread.id(),kl_thread, k_start_thread, k_end_thread)};
                                    for k in (k_start_thread..k_end_thread) {
                                        let mut kl_jc_thread = kl_thread;
                                        if k<=ic_thread {
                                            vk_ic_thread[..k].iter_mut()
                                                .zip(reduce_ij[kl_thread..kl_thread+k].iter())
                                                .for_each(|(i,j)| {*i += j*dm_jc[k]});
                                            vk_ic_thread[k] += reduce_ij[kl_thread..kl_thread+k]
                                                .iter()
                                                .zip(dm_jc[..k].iter()).fold(0.0, |acc,(i,j)| acc+i*j);
                                            kl_thread += k;
                                            vk_ic_thread[k] += reduce_ij[kl_thread] *dm_jc[k];
                                            kl_thread += 1;
                                        } else {
                                            vk_ic_thread[..ic+1].iter_mut()
                                                .zip(reduce_ij[kl_thread..kl_thread+ic+1].iter())
                                                .for_each(|(i,j)| {*i += j*dm_jc[k]});
                                            kl_thread += k+1;
                                        }
                                        if k<=jc_thread {
                                            vk_jc_thread[..k].iter_mut()
                                                .zip(reduce_ij[kl_jc_thread..kl_jc_thread+k].iter())
                                                .for_each(|(i,j)| {*i += j*dm_ic[k]});
                                            vk_jc_thread[k] += reduce_ij[kl_jc_thread..kl_jc_thread+k]
                                                .iter()
                                                .zip(dm_ic[..k].iter()).fold(0.0, |acc,(i,j)| acc+i*j);
                                            kl_jc_thread += k;
                                            vk_jc_thread[k] += reduce_ij[kl_jc_thread] *dm_ic[k];
                                            kl_jc_thread += 1;
                                        } else {
                                            vk_jc_thread[..jc+1].iter_mut()
                                                .zip(reduce_ij[kl_jc_thread..kl_jc_thread+jc_thread+1].iter())
                                                .for_each(|(i,j)| {*i += j*dm_ic[k]});
                                            kl_jc_thread += k+1;
                                        }
                                    }
                                    //if ic_thread == 4 {println!("Fork thread: {:?}, kl: {}, k: ({}, {})",handle_thread.id(),kl_thread, k_start_thread, k_end_thread)};
                                    tx_ic_thread.send(vk_ic_thread).unwrap();
                                    tx_jc_thread.send(vk_jc_thread).unwrap();
                                });
                                //handles.push(handle);
                            }
                            let ic_thread = ic;
                            let jc_thread = jc;
                            let k_start_thread = (num_para-1)*num_chunck.0;
                            let k_end_thread = k_start_thread+num_chunck.1;
                            //let reduce_ij_thread = reduce_ij.clone();
                            //let dm_ic_thread = dm_ic.clone();
                            //let dm_jc_thread = dm_jc.clone();
                            let mut kl_thread = k_start_thread*(k_start_thread+1)/2;
                            let tx_ic_thread = tx_ic;
                            let tx_jc_thread = tx_jc;
                            let handle = s_thread.spawn(move |_| {
                                let mut vk_ic_thread = vec![0.0;ic_thread+1];
                                let mut vk_jc_thread = vec![0.0;jc_thread+1];
                                //let handle_thread = thread::current();
                                //if ic_thread == 4 {println!("Fork thread: {:?}, kl: {}, k: ({}, {})",handle_thread.id(),kl_thread, k_start_thread, k_end_thread)};
                                for k in (k_start_thread..k_end_thread) {
                                    let mut kl_jc_thread = kl_thread;
                                    if k<=ic_thread {
                                        vk_ic_thread[..k].iter_mut()
                                            .zip(reduce_ij[kl_thread..kl_thread+k].iter())
                                            .for_each(|(i,j)| {*i += j*dm_jc[k]});
                                        vk_ic_thread[k] += reduce_ij[kl_thread..kl_thread+k]
                                            .iter()
                                            .zip(dm_jc[..k].iter()).fold(0.0, |acc,(i,j)| acc+i*j);
                                        kl_thread += k;
                                        vk_ic_thread[k] += reduce_ij[kl_thread] *dm_jc[k];
                                        kl_thread += 1;
                                    } else {
                                        vk_ic_thread[..ic+1].iter_mut()
                                            .zip(reduce_ij[kl_thread..kl_thread+ic+1].iter())
                                            .for_each(|(i,j)| {*i += j*dm_jc[k]});
                                        kl_thread += k+1;
                                    }
                                    if k<=jc_thread {
                                        vk_jc_thread[..k].iter_mut()
                                            .zip(reduce_ij[kl_jc_thread..kl_jc_thread+k].iter())
                                            .for_each(|(i,j)| {*i += j*dm_ic[k]});
                                        vk_jc_thread[k] += reduce_ij[kl_jc_thread..kl_jc_thread+k]
                                            .iter()
                                            .zip(dm_ic[..k].iter()).fold(0.0, |acc,(i,j)| acc+i*j);
                                        kl_jc_thread += k;
                                        vk_jc_thread[k] += reduce_ij[kl_jc_thread] *dm_ic[k];
                                        kl_jc_thread += 1;
                                    } else {
                                        vk_jc_thread[..jc+1].iter_mut()
                                            .zip(reduce_ij[kl_jc_thread..kl_jc_thread+jc_thread+1].iter())
                                            .for_each(|(i,j)| {*i += j*dm_ic[k]});
                                        kl_jc_thread += k+1;
                                    }
                                }
                                //if ic_thread == 4 {println!("Fork thread: {:?}, kl: {}, k: ({}, {})",handle_thread.id(),kl_thread, k_start_thread, k_end_thread)};
                                tx_ic_thread.send(vk_ic_thread).unwrap();
                                tx_jc_thread.send(vk_jc_thread).unwrap();
                            });
                            //handles.push(handle);
                            {
                                let mut vk_ic = vk[i_spin].get1d_slice_mut(ic*(ic+1)/2,ic+1).unwrap();
                                for received in rx_ic {
                                    vk_ic.iter_mut()
                                        .zip(received)
                                        .for_each(|(i,j)| {*i += j});
                                }
                            }
                            {
                                let mut vk_jc = vk[i_spin].get1d_slice_mut(jc*(jc+1)/2,jc+1).unwrap();
                                for received in rx_jc {
                                    vk_jc.iter_mut()
                                        .zip(received)
                                        .for_each(|(i,j)| {*i += j});
                                }
                            }
                        }).unwrap();
                    }
                }
                for ic in (0..num_basis) {
                    let ijkl_start = (ic*(ic+1)/2+ic)*npair;
                    let reduce_ij = ijkl.get1d_slice(ijkl_start,npair).unwrap();
                    //let reduce_ij = ijkl.get4d_slice([0,0,ic,ic],npair).unwrap();
                    let dm_ic = dm[i_spin].get1d_slice(ic*num_basis,num_basis).unwrap();
                    let mut vk_ic = vk[i_spin].get1d_slice_mut(ic*(ic+1)/2,ic+1).unwrap();
                    let mut kl = 0_usize;
                    // The psuedo-code for the next several ten lines
                    //for k in (0..num_basis) {
                    //    for l in (0..k) {
                    //        vk_ic[l] += reduce_ij[kl] *dm_ic[k];
                    //        vk_ic[k] += reduce_ij[kl] *dm_ic[l];
                    //        kl += 1;
                    //    }
                    //    vk_ic[k] += reduce_ij[kl] *dm_ic[k];
                    //    kl += 1;
                    //}
                    for k in (0..num_basis) {
                        if k<=ic {
                            vk_ic[..k].iter_mut()
                                .zip(reduce_ij[kl..kl+k].iter())
                                .for_each(|(i,j)| {*i += j*dm_ic[k]});
                            vk_ic[k] += reduce_ij[kl..kl+k]
                                .iter()
                                .zip(dm_ic[..k].iter()).fold(0.0, |acc,(i,j)| acc+i*j);
                            kl += k;
                            vk_ic[k] += reduce_ij[kl] *dm_ic[k];
                            kl += 1;
                        } else {
                            vk_ic[..ic+1].iter_mut()
                                .zip(reduce_ij[kl..kl+ic+1].iter())
                                .for_each(|(i,j)| {*i += j*dm_ic[k]});
                            kl += k+1;
                        }
                    }
                    //=================================================
                }
            }
        }
        if scaling_factor!=1.0f64 {
            for i_spin in (0..spin_channel) {
                vk[i_spin].data.par_iter_mut().for_each(|f| *f = *f*scaling_factor)
            }
        };
        vk
    }
    pub fn generate_vk_with_erifold4_sync_v02(&mut self, scaling_factor: f64) -> Vec<MatrixUpper<f64>> {
        let num_basis = self.mol.num_basis;
        let npair = num_basis*(num_basis+1)/2;
        let spin_channel = self.mol.spin_channel;
        let mut vk: Vec<MatrixUpper<f64>> = vec![MatrixUpper::new(1,0.0f64),MatrixUpper::new(1,0.0f64)];
        let dm = &self.density_matrix;
        let num_para: usize = if let Some(num_para) = self.mol.ctrl.num_threads {
            num_para
        } else {
            1
        };
        let num_chunck = if num_basis%num_para==0 {
            (num_basis/num_para,num_basis/num_para)
        } else {
            (num_basis/num_para+1,num_basis-(num_basis/num_para+1)*(num_para-1))
        };
        //println!("num_threads: ({},{}),num_chunck: ({},{})",
        //        num_para,num_basis,
        //        num_chunck.0,
        //        num_chunck.1);
        if let Some(ijkl) = &self.ijkl {
            for i_spin in (0..spin_channel) {
                vk[i_spin] = MatrixUpper::new(npair,0.0f64);
                scope(|s_thread| {
                    let (tx_jc,rx_jc) = unbounded();
                    for f in (0..num_para-1) {
                        let jc_start_thread = f*num_chunck.0;
                        let jc_end_thread = jc_start_thread + num_chunck.0;
                        let tx_jc_thread = tx_jc.clone();
                        let handle = s_thread.spawn(move |_| {
                            let mut vk_thread =  MatrixUpper::new(npair,0.0f64);
                            for jc in (jc_start_thread..jc_end_thread) {
                                for ic in (0..jc) {
                                    let ijkl_start = (jc*(jc+1)/2+ic)*npair;
                                    let reduce_ij = ijkl.get1d_slice(ijkl_start,npair).unwrap();
                                    //let reduce_ij = ijkl.get4d_slice([0,0,ic,jc],npair).unwrap();
                                    let dm_ic = dm[i_spin].get1d_slice(ic*num_basis,num_basis).unwrap();
                                    let dm_jc = dm[i_spin].get1d_slice(jc*num_basis,num_basis).unwrap();
                                    let mut vk_ic = vk_thread.get1d_slice_mut(ic*(ic+1)/2,ic+1).unwrap();
                                    let mut kl = 0_usize;
                                    for k in (0..num_basis) {
                                        if k<=ic {
                                            vk_ic[..k].iter_mut()
                                                .zip(reduce_ij[kl..kl+k].iter())
                                                .for_each(|(i,j)| {*i += j*dm_jc[k]});
                                            vk_ic[k] += reduce_ij[kl..kl+k]
                                                .iter()
                                                .zip(dm_jc[..k].iter()).fold(0.0, |acc,(i,j)| acc+i*j);
                                            kl += k;
                                            vk_ic[k] += reduce_ij[kl] *dm_jc[k];
                                            kl += 1;
                                        } else {
                                            vk_ic[..ic+1].iter_mut()
                                                .zip(reduce_ij[kl..kl+ic+1].iter())
                                                .for_each(|(i,j)| {*i += j*dm_jc[k]});
                                            kl += k+1;
                                        }
                                    }
                                    //=================================================
                                    let mut vk_jc = vk_thread.get1d_slice_mut(jc*(jc+1)/2,jc+1).unwrap();
                                    let mut kl = 0_usize;
                                    for k in (0..num_basis) {
                                        if k<=jc {
                                            vk_jc[..k].iter_mut()
                                                .zip(reduce_ij[kl..kl+k].iter())
                                                .for_each(|(i,j)| {*i += j*dm_ic[k]});
                                            vk_jc[k] += reduce_ij[kl..kl+k]
                                                .iter()
                                                .zip(dm_ic[..k].iter()).fold(0.0, |acc,(i,j)| acc+i*j);
                                            kl += k;
                                            vk_jc[k] += reduce_ij[kl] *dm_ic[k];
                                            kl += 1;
                                        } else {
                                            vk_jc[..jc+1].iter_mut()
                                                .zip(reduce_ij[kl..kl+jc+1].iter())
                                                .for_each(|(i,j)| {*i += j*dm_ic[k]});
                                            kl += k+1;
                                        }
                                    }
                                    //=================================================
                                }
                                let ijkl_start = (jc*(jc+1)/2+jc)*npair;
                                let reduce_ij = ijkl.get1d_slice(ijkl_start,npair).unwrap();
                                //let reduce_ij = ijkl.get4d_slice([0,0,ic,ic],npair).unwrap();
                                let dm_jc = dm[i_spin].get1d_slice(jc*num_basis,num_basis).unwrap();
                                let mut vk_jc = vk_thread.get1d_slice_mut(jc*(jc+1)/2,jc+1).unwrap();
                                let mut kl = 0_usize;
                                for k in (0..num_basis) {
                                    if k<=jc {
                                        vk_jc[..k].iter_mut()
                                            .zip(reduce_ij[kl..kl+k].iter())
                                            .for_each(|(i,j)| {*i += j*dm_jc[k]});
                                        vk_jc[k] += reduce_ij[kl..kl+k]
                                            .iter()
                                            .zip(dm_jc[..k].iter()).fold(0.0, |acc,(i,j)| acc+i*j);
                                        kl += k;
                                        vk_jc[k] += reduce_ij[kl] *dm_jc[k];
                                        kl += 1;
                                    } else {
                                        vk_jc[..jc+1].iter_mut()
                                            .zip(reduce_ij[kl..kl+jc+1].iter())
                                            .for_each(|(i,j)| {*i += j*dm_jc[k]});
                                        kl += k+1;
                                    }
                                }
                            }
                            tx_jc_thread.send(vk_thread);
                        });
                    }
                    let jc_start_thread = (num_para-1)*num_chunck.0;
                    let jc_end_thread = jc_start_thread + num_chunck.1;
                    let tx_jc_thread = tx_jc;
                    let handle = s_thread.spawn(move |_| {
                        let mut vk_thread =  MatrixUpper::new(npair,0.0f64);
                        for jc in (jc_start_thread..jc_end_thread) {
                            for ic in (0..jc) {
                                let ijkl_start = (jc*(jc+1)/2+ic)*npair;
                                let reduce_ij = ijkl.get1d_slice(ijkl_start,npair).unwrap();
                                //let reduce_ij = ijkl.get4d_slice([0,0,ic,jc],npair).unwrap();
                                let dm_ic = dm[i_spin].get1d_slice(ic*num_basis,num_basis).unwrap();
                                let dm_jc = dm[i_spin].get1d_slice(jc*num_basis,num_basis).unwrap();
                                let mut vk_ic = vk_thread.get1d_slice_mut(ic*(ic+1)/2,ic+1).unwrap();
                                let mut kl = 0_usize;
                                for k in (0..num_basis) {
                                    if k<=ic {
                                        vk_ic[..k].iter_mut()
                                            .zip(reduce_ij[kl..kl+k].iter())
                                            .for_each(|(i,j)| {*i += j*dm_jc[k]});
                                        vk_ic[k] += reduce_ij[kl..kl+k]
                                            .iter()
                                            .zip(dm_jc[..k].iter()).fold(0.0, |acc,(i,j)| acc+i*j);
                                        kl += k;
                                        vk_ic[k] += reduce_ij[kl] *dm_jc[k];
                                        kl += 1;
                                    } else {
                                        vk_ic[..ic+1].iter_mut()
                                            .zip(reduce_ij[kl..kl+ic+1].iter())
                                            .for_each(|(i,j)| {*i += j*dm_jc[k]});
                                        kl += k+1;
                                    }
                                }
                                //=================================================
                                let mut vk_jc = vk_thread.get1d_slice_mut(jc*(jc+1)/2,jc+1).unwrap();
                                let mut kl = 0_usize;
                                for k in (0..num_basis) {
                                    if k<=jc {
                                        vk_jc[..k].iter_mut()
                                            .zip(reduce_ij[kl..kl+k].iter())
                                            .for_each(|(i,j)| {*i += j*dm_ic[k]});
                                        vk_jc[k] += reduce_ij[kl..kl+k]
                                            .iter()
                                            .zip(dm_ic[..k].iter()).fold(0.0, |acc,(i,j)| acc+i*j);
                                        kl += k;
                                        vk_jc[k] += reduce_ij[kl] *dm_ic[k];
                                        kl += 1;
                                    } else {
                                        vk_jc[..jc+1].iter_mut()
                                            .zip(reduce_ij[kl..kl+jc+1].iter())
                                            .for_each(|(i,j)| {*i += j*dm_ic[k]});
                                        kl += k+1;
                                    }
                                }
                                //=================================================
                            }
                            let ijkl_start = (jc*(jc+1)/2+jc)*npair;
                            let reduce_ij = ijkl.get1d_slice(ijkl_start,npair).unwrap();
                            //let reduce_ij = ijkl.get4d_slice([0,0,ic,ic],npair).unwrap();
                            let dm_jc = dm[i_spin].get1d_slice(jc*num_basis,num_basis).unwrap();
                            let mut vk_jc = vk_thread.get1d_slice_mut(jc*(jc+1)/2,jc+1).unwrap();
                            let mut kl = 0_usize;
                            for k in (0..num_basis) {
                                if k<=jc {
                                    vk_jc[..k].iter_mut()
                                        .zip(reduce_ij[kl..kl+k].iter())
                                        .for_each(|(i,j)| {*i += j*dm_jc[k]});
                                    vk_jc[k] += reduce_ij[kl..kl+k]
                                        .iter()
                                        .zip(dm_jc[..k].iter()).fold(0.0, |acc,(i,j)| acc+i*j);
                                    kl += k;
                                    vk_jc[k] += reduce_ij[kl] *dm_jc[k];
                                    kl += 1;
                                } else {
                                    vk_jc[..jc+1].iter_mut()
                                        .zip(reduce_ij[kl..kl+jc+1].iter())
                                        .for_each(|(i,j)| {*i += j*dm_jc[k]});
                                    kl += k+1;
                                }
                            }
                        }
                        tx_jc_thread.send(vk_thread);
                    });
                    for received in rx_jc {
                        vk[i_spin].data.iter_mut()
                            .zip(received.data)
                            .for_each(|(i,j)| {*i += j});
                    }
                }).unwrap();
            }
        }
        if scaling_factor!=1.0f64 {
            for i_spin in (0..spin_channel) {
                vk[i_spin].data.par_iter_mut().for_each(|f| *f = *f*scaling_factor)
            }
        };
        vk
    }

    pub fn generate_vk_with_isdf_new(&self, scaling_factor: f64) -> Vec<MatrixUpper<f64>>{
        let num_basis = self.mol.num_basis;
        let num_state = self.mol.num_state;
        //let npair = num_basis*(num_basis+1)/2;
        let spin_channel = self.mol.spin_channel;
        let mut vk: Vec<MatrixUpper<f64>> = vec![];
        let spin_channel = self.mol.spin_channel;
        // Borrowed, not cloned. Both are read-only here, and the ISDF interpolation matrix is
        // [n_ip, n_ip] with n_ip = isdf_k * naux: cloning it would copy hundreds of MB to GBs once
        // per SCF iteration and raise the peak by the same amount.
        let m = self.m.as_ref().expect("ISDF interpolation matrix is not built");
        let tab_ao = self.tab_ao.as_ref().expect("tabulated AO is not built");
        let n_ip = m.size[0];

        for i_spin in 0..spin_channel{
            let mut dm_s = &self.density_matrix[i_spin];
            let nw = occupied_orbital_count(&self.occupation[i_spin]);
            let mut kernel_mid = MatrixFull::new([n_ip,num_basis], 0.0);
            _dgemm(tab_ao,(0..num_basis, 0..n_ip),'T',
                dm_s,(0..num_basis,0..num_basis),'N',
                &mut kernel_mid, (0..n_ip, 0..num_basis),
                1.0,0.0);

            let mut kernel = MatrixFull::new([n_ip,n_ip], 0.0);
            _dgemm(&kernel_mid,(0..n_ip, 0..num_basis),'N',
            tab_ao, (0..num_basis, 0..n_ip),'N',
            &mut kernel, (0..n_ip,0..n_ip),
            1.0, 0.0);

            kernel.data.iter_mut().zip(m.data.iter()).for_each(|(x,y)|{
                *x *= *y * scaling_factor
            });

            let mut tmp = MatrixFull::new([num_basis, n_ip], 0.0);
            _dgemm(tab_ao,(0..num_basis,0..n_ip),'N',
            &kernel,(0..n_ip,0..n_ip),'N',
            &mut tmp, (0..num_basis,0..n_ip),
            1.0, 0.0);
            let mut vk_i = MatrixFull::new([num_basis, num_basis], 0.0);
            _dgemm(&tmp,(0..num_basis,0..n_ip),'N',
            tab_ao,(0..num_basis,0..n_ip),'T',
            &mut vk_i, (0..num_basis,0..num_basis),
            1.0, 0.0);
            vk.push(vk_i.to_matrixupper());
        }
        vk
    }

    pub fn generate_vk_with_isdf_dm_only(&mut self) -> Vec<MatrixUpper<f64>>{
        let num_basis = self.mol.num_basis;
        let num_state = self.mol.num_state;
        //let npair = num_basis*(num_basis+1)/2;
        let spin_channel = self.mol.spin_channel;
        let mut vk: Vec<MatrixUpper<f64>> = vec![];
        let eigv = &self.eigenvectors;
        let spin_channel = self.mol.spin_channel;
        // Borrowed, not cloned. Both are read-only here, and the ISDF interpolation matrix is
        // [n_ip, n_ip] with n_ip = isdf_k * naux: cloning it would copy hundreds of MB to GBs once
        // per SCF iteration and raise the peak by the same amount.
        let m = self.m.as_ref().expect("ISDF interpolation matrix is not built");
        let tab_ao = self.tab_ao.as_ref().expect("tabulated AO is not built");
        let n_ip = m.size[0];

        for i_spin in 0..spin_channel{
            let occ_s =  &self.occupation[i_spin];
            let nw = occupied_orbital_count(occ_s);

            let mut tab_mo = MatrixFull::new([nw,n_ip], 0.0);
            _dgemm(&eigv[i_spin],(0..num_basis, 0..nw),'T',
                tab_ao,(0..num_basis,0..n_ip),'N',
                &mut tab_mo, (0..nw, 0..n_ip),
                1.0,0.0);

            let mut zip_m_mo = MatrixFull::new([n_ip,n_ip], 0.0);
            _dgemm(&tab_mo,(0..nw, 0..n_ip),'T',
            &tab_mo, (0..nw, 0..n_ip),'N',
            &mut zip_m_mo, (0..n_ip,0..n_ip),
            1.0, 0.0);

            zip_m_mo.data.iter_mut().zip(m.data.iter()).for_each(|(x,y)|{
                *x *= *y * (-1.0)
            });

            let mut tmp = MatrixFull::new([num_basis, n_ip], 0.0);
            _dgemm(tab_ao,(0..num_basis,0..n_ip),'N',
            &zip_m_mo,(0..n_ip,0..n_ip),'N',
            &mut tmp, (0..num_basis,0..n_ip),
            1.0, 0.0);

            let mut vk_i = MatrixFull::new([num_basis, num_basis], 0.0);
            _dgemm(&tmp,(0..num_basis,0..n_ip),'N',
            tab_ao,(0..num_basis,0..n_ip),'T',
            &mut vk_i, (0..num_basis,0..num_basis),
            1.0, 0.0);

            vk.push(vk_i.to_matrixupper());

        }
        vk
    }
    pub fn generate_hf_hamiltonian_erifold4(&mut self) {
        let num_basis = self.mol.num_basis;
        let num_state = self.mol.num_state;
        let spin_channel = self.mol.spin_channel;
        let dm_ready = self.density_matrix.len() >= spin_channel
            && self.density_matrix.iter().take(spin_channel)
                .all(|d| d.size()[0] == num_basis && d.size()[1] == num_basis)
            && self.density_matrix.iter().take(spin_channel)
                .any(|d| d.data.iter().any(|&x| x != 0.0));
        if !dm_ready {
            println!("[erifold4] empty/zero density matrix during initialization; using the core Hamiltonian");
            for i_spin in 0..spin_channel { self.hamiltonian[i_spin] = self.h_core.clone(); }
            return;
        }
        //let homo = &self.homo;
        //let vj = if self.mol.ctrl.num_threads>1 {
        //    self.generate_vj_with_erifold4_sync(1.0);
        //} else {
        //    self.generate_vj_with_erifold4(1.0)
        //};
        //let vk = if self.mol.ctrl.num_threads>1 {
        //    self.generate_vk_with_erifold4_sync_v02(-0.5);
        //} else {
        //    self.generate_vk_with_erifold4_v02(-0.5)
        //};
        let vj = if self.ijkl.is_some() {
            self.generate_vj_with_erifold4_sync(1.0)
        } else {
            let dm_for_j: Vec<MatrixFull<f64>> = if spin_channel == 2 {
                let mut d = self.density_matrix[0].clone();
                for (a, b) in d.data.iter_mut().zip(self.density_matrix[1].data.iter()) { *a += *b; }
                vec![d.clone(), d]
            } else {
                vec![self.density_matrix[0].clone()]
            };
            vj_on_the_fly_par(&self.mol, &dm_for_j)
        };
        let scaling_factor = match self.scftype {
            SCFType::RHF => -0.5,
            _ => -1.0,
        };
        let vk = if self.ijkl.is_some() {
            self.generate_vk_with_erifold4_sync(scaling_factor)
        } else {
            println!("[erifold4] eri_type=analytic without stored 4-center tensor: K is skipped (use RI for hybrid functionals)");
            Vec::new()
        };
        // let tmp_matrix = &self.h_core;
        // let mut tmp_num = 0;
        // let (i_len,j_len) =  (self.mol.num_basis,self.mol.num_basis);
        // let (k_len,l_len) =  (self.mol.num_basis,self.mol.num_basis);
        // tmp_matrix.data.iter().enumerate().for_each(|value| {
        //     if value.1.abs()>1.0e-1 {
        //         println!("I= {:2} Value= {:16.8}",value.0,value.1);
        //     }
        // });
        for i_spin in (0..spin_channel) {
            self.hamiltonian[i_spin] = self.h_core.clone();
            self.hamiltonian[i_spin].data
                            .par_iter_mut()
                            .zip(vj[0].data.par_iter())
                            .for_each(|(h_ij,vj_ij)| {
                                *h_ij += vj_ij
                            });
            if self.ijkl.is_some() {
                // stored path: vj[i_spin] is the per-spin Coulomb; vj[0]+vj[1] = J(D_total)
                self.hamiltonian[i_spin].data
                                .par_iter_mut()
                                .zip(vj[1].data.par_iter())
                                .for_each(|(h_ij,vj_ij)| {
                                    *h_ij += vj_ij
                                });
            }
            self.hamiltonian[i_spin].data
                            .par_iter_mut()
                            .zip(vk[i_spin].data.par_iter())
                            .for_each(|(h_ij,vk_ij)| {
                                *h_ij += vk_ij
                            });
        };

        if let SCFType::ROHF = self.scftype {
            self.roothaan_hamiltonian = Some(self.generate_roothaan_fock(&None));
        }
    }
    pub fn generate_hf_hamiltonian_ri_v(&mut self, mpi_operator: &Option<MPIOperator>) { self.try_generate_hf_hamiltonian_ri_v(mpi_operator).expect("RI-K Fock build failed"); }
    pub fn try_generate_hf_hamiltonian_ri_v(&mut self, mpi_operator: &Option<MPIOperator>) -> anyhow::Result<()> {
        let num_basis = self.mol.num_basis;
        let num_state = self.mol.num_state;
        let spin_channel = self.mol.spin_channel;
        let dt1 = std::time::Instant::now();
        let vj = if self.mol.ctrl.isdf_new {
            self.generate_vj_ri_direct(None)
        } else {
            match self.algorithm_jk {
                AlgorithmJK::RIIncore | AlgorithmJK::Separated(AlgorithmJ::RIIncore, _) => if self.mol.ctrl.incremental_fock { incremental::cached_vj(self, mpi_operator) } else { self.try_generate_vj_with_ri_v_sync(1.0, mpi_operator)? },
                AlgorithmJK::RIDirect | AlgorithmJK::Separated(AlgorithmJ::RIDirect, _) => self.generate_vj_ri_direct(None),
                AlgorithmJK::Separated(AlgorithmJ::RISchwartz, _) => self.generate_vj_ri_schwartz(),
                _ => unreachable!("Other cases of algorithm_jk ({:?}) should have been ruled out. If this happens, it is a bug.", self.algorithm_jk),
            }
        };

        let dt2 = std::time::Instant::now();
        let scaling_factor = match self.scftype {
            SCFType::RHF => -0.5,
            _ => -1.0,
        };

        let use_dm_only = self.mol.ctrl.use_dm_only;
        let vk = if self.mol.ctrl.use_isdf && !self.mol.ctrl.isdf_new {
            self.generate_vk_with_isdf(scaling_factor, use_dm_only)
        } else if self.mol.ctrl.isdf_new {
            self.generate_vk_with_isdf_new(scaling_factor)
        } else {
            match self.algorithm_jk {
                AlgorithmJK::RIIncore | AlgorithmJK::Separated(_, AlgorithmK::RIIncore) => if self.mol.ctrl.incremental_fock { incremental::cached_vk(self, scaling_factor, mpi_operator) } else { self.try_generate_vk_with_ri_v(scaling_factor, use_dm_only, mpi_operator)? },
                AlgorithmJK::RIDirect | AlgorithmJK::Separated(_, AlgorithmK::RIDirect) => self.generate_vk_ri_direct(scaling_factor, use_dm_only, None, None),
                _ => unreachable!("Other cases of algorithm_jk ({:?}) should have been ruled out. If this happens, it is a bug.", self.algorithm_jk),
            }
        };


        let dt3 = std::time::Instant::now();
        let timecost1 = (dt2 - dt1).as_secs_f64();
        let timecost2 = (dt3 - dt2).as_secs_f64();
        if std::env::var("REST_XC_TIME").is_ok() {
            println!("[jk-time] J {:.3}s | K {:.3}s (wall per iteration)", timecost1, timecost2);
        }
        if self.mol.ctrl.print_level>2 {
            println!("The evaluation of Vj and Vk matrices cost {:10.2} and {:10.2} seconds, respectively",
                      timecost1,timecost2);
        }
        for i_spin in (0..spin_channel) {
            self.hamiltonian[i_spin] = self.h_core.clone();
            self.hamiltonian[i_spin].data
                            .par_iter_mut()
                            .zip(vj[0].data.par_iter())
                            .for_each(|(h_ij,vj_ij)| {
                                *h_ij += vj_ij
                            });
            self.hamiltonian[i_spin].data
                            .par_iter_mut()
                            .zip(vj[1].data.par_iter())
                            .for_each(|(h_ij,vj_ij)| {
                                *h_ij += vj_ij
                            });
            self.hamiltonian[i_spin].data
                            .par_iter_mut()
                            .zip(vk[i_spin].data.par_iter())
                            .for_each(|(h_ij,vk_ij)| {
                                *h_ij += vk_ij
                            });
        };

        if let SCFType::ROHF = self.scftype {
            self.roothaan_hamiltonian = Some(self.generate_roothaan_fock(mpi_operator));
        }
        Ok(())
    }
    pub fn generate_hf_hamiltonian_ri_v_dm_only(&mut self, mpi_operator: &Option<MPIOperator>) {
        let num_basis = self.mol.num_basis;
        let num_state = self.mol.num_state;
        let spin_channel = self.mol.spin_channel;
        //let homo = &self.homo;
        let dt1 = time::Local::now();
        let vj = if self.mol.ctrl.isdf_new || self.mol.ctrl.ri_k_only {
            self.generate_vj_ri_direct(None)
        } else {
            self.generate_vj_with_ri_v_sync(1.0, mpi_operator)
        };
        let dt2 = time::Local::now();
        let scaling_factor = match self.scftype {
            SCFType::RHF => -0.5,
            _ => -1.0,
        };
        let vk = self.generate_vk_with_ri_v(scaling_factor, true, mpi_operator);
        let dt3 = time::Local::now();
        let timecost1 = (dt2.timestamp_millis()-dt1.timestamp_millis()) as f64 /1000.0;
        let timecost2 = (dt3.timestamp_millis()-dt2.timestamp_millis()) as f64 /1000.0;
        if self.mol.ctrl.print_level>2 {
            println!("The evaluation of Vj and Vk matrices cost {:10.2} and {:10.2} seconds, respectively",
                      timecost1,timecost2);
        }
        for i_spin in (0..spin_channel) {
            self.hamiltonian[i_spin] = self.h_core.clone();
            self.hamiltonian[i_spin].data
                            .par_iter_mut()
                            .zip(vj[0].data.par_iter())
                            .for_each(|(h_ij,vj_ij)| {
                                *h_ij += vj_ij
                            });
            self.hamiltonian[i_spin].data
                            .par_iter_mut()
                            .zip(vj[1].data.par_iter())
                            .for_each(|(h_ij,vj_ij)| {
                                *h_ij += vj_ij
                            });
            self.hamiltonian[i_spin].data
                            .par_iter_mut()
                            .zip(vk[i_spin].data.par_iter())
                            .for_each(|(h_ij,vk_ij)| {
                                *h_ij += vk_ij
                            });
        };

        if let SCFType::ROHF = self.scftype {
            self.roothaan_hamiltonian = Some(self.generate_roothaan_fock(mpi_operator));
        }
    }

    pub fn generate_ks_hamiltonian_erifold4(&mut self) -> (f64,f64) {
        let num_basis = self.mol.num_basis;
        let num_state = self.mol.num_state;
        let spin_channel = self.mol.spin_channel;
        let dm_ready = self.density_matrix.len() >= spin_channel
            && self.density_matrix.iter().take(spin_channel)
                .all(|d| d.size()[0] == num_basis && d.size()[1] == num_basis)
            && self.density_matrix.iter().take(spin_channel)
                .any(|d| d.data.iter().any(|&x| x != 0.0));
        if !dm_ready {
            println!("[erifold4] empty/zero density matrix during initialization; using the core Hamiltonian");
            for i_spin in 0..spin_channel { self.hamiltonian[i_spin] = self.h_core.clone(); }
            return (0.0, 0.0);
        }
        let mut exc_total = 0.0;
        let mut vxc_total = 0.0;
        //let homo = &self.homo;
        for i_spin in (0..spin_channel) {
            self.hamiltonian[i_spin] = self.h_core.clone();
        }
        let dt1 = time::Local::now();
        //let vj = self.generate_vj_with_ri_v_sync(1.0);
        let vj = if self.ijkl.is_some() {
            self.generate_vj_with_erifold4_sync(1.0)
        } else {
            let dm_for_j: Vec<MatrixFull<f64>> = if spin_channel == 2 {
                let mut d = self.density_matrix[0].clone();
                for (a, b) in d.data.iter_mut().zip(self.density_matrix[1].data.iter()) { *a += *b; }
                vec![d.clone(), d]
            } else {
                vec![self.density_matrix[0].clone()]
            };
            vj_on_the_fly_par(&self.mol, &dm_for_j)
        };
        for i_spin in (0..spin_channel) {
            if i_spin >= vj.len() { continue; }
            self.hamiltonian[i_spin].data
                .par_iter_mut()
                .zip(vj[i_spin].data.par_iter())
                .for_each(|(h_ij,vj_ij)| {
                    *h_ij += vj_ij
                });
        }
        let dt2 = time::Local::now();
        let scaling_factor = match self.scftype {
            SCFType::RHF => -0.5,
            _ => -1.0,
        }*self.mol.dfadef.dfa_hybrid_scf ;
        if ! scaling_factor.eq(&0.0) {
            //let vk = self.generate_vk_with_ri_v(scaling_factor);
                let vk = if self.ijkl.is_some() {
                self.generate_vk_with_erifold4_sync(scaling_factor)
            } else {
                println!("[erifold4] eri_type=analytic without stored 4-center tensor: K is skipped (use RI for hybrid functionals)");
                Vec::new()
            };
            for i_spin in (0..spin_channel) {
                self.hamiltonian[i_spin].data
                    .par_iter_mut()
                    .zip(vk[i_spin].data.par_iter())
                    .for_each(|(h_ij,vk_ij)| {
                        *h_ij += vk_ij
                    });
            };
        }
        let dt3 = time::Local::now();
        if std::env::var("REST_XC_TIME").is_ok() {
            let j_s = (dt2.timestamp_millis() - dt1.timestamp_millis()) as f64 / 1000.0;
            let k_s = (dt3.timestamp_millis() - dt2.timestamp_millis()) as f64 / 1000.0;
            println!("[jk-time] J {:.3}s | K {:.3}s (wall per iteration)", j_s, k_s);
        }
        if self.mol.dfadef.is_dfa_scf() {
            // use_dm_only (initial-guess phase): MOs / grids.ao are not ready yet,
            // so the XC terms must come from the density-only kernel.
            // NOTE: the XC kernels return (total_elec: [f64;2], exc: f64, vxc: Vec<MatrixUpper>).
            let (exc, vxc) = if self.mol.ctrl.use_dm_only {
                let (_total_elec, exc, vxc) = self.generate_vxc_rayon_dm_only(1.0);
                (exc, vxc)
            } else {
                let (_total_elec, exc, vxc) = self.generate_vxc_rayon(1.0);
                (exc, vxc)
            };
            for i_spin in (0..spin_channel) {
                self.hamiltonian[i_spin].data
                                .par_iter_mut()
                                .zip(vxc[i_spin].data.par_iter())
                                .for_each(|(h_ij,vk_ij)| {
                                    *h_ij += vk_ij
                                });
            };
            exc_total = exc;
            for i_spin in (0..spin_channel) {
                let dm_s = &self.density_matrix[i_spin];
                let dm_upper = dm_s.to_matrixupper();
                vxc_total += SCF::par_energy_contraction(&dm_upper, &vxc[i_spin]);
            }
        }

        let dt4 = time::Local::now();
        
        let timecost1 = (dt2.timestamp_millis()-dt1.timestamp_millis()) as f64 /1000.0;
        let timecost2 = (dt3.timestamp_millis()-dt2.timestamp_millis()) as f64 /1000.0;
        let timecost3 = (dt4.timestamp_millis()-dt3.timestamp_millis()) as f64 /1000.0;
        if self.mol.ctrl.print_level>2 {
            println!("The evaluation of Vj, Vk and Vxc matrices cost {:10.2}, {:10.2} and {:10.2} seconds, respectively",
                      timecost1,timecost2, timecost3);
        };

        if let SCFType::ROHF = self.scftype {
            self.roothaan_hamiltonian = Some(self.generate_roothaan_fock(&None));
        }
        (exc_total, vxc_total)

    }
    pub fn generate_ks_hamiltonian_ri_v(&mut self, mpi_operator: &Option<MPIOperator>) -> (f64,f64) { self.try_generate_ks_hamiltonian_ri_v(mpi_operator).expect("RI-K Fock build failed") }
    pub fn try_generate_ks_hamiltonian_ri_v(&mut self, mpi_operator: &Option<MPIOperator>) -> anyhow::Result<(f64,f64)> {
        let num_basis = self.mol.num_basis;
        let num_state = self.mol.num_state;
        let spin_channel = self.mol.spin_channel;
        let mut exc_total = 0.0;
        let mut vxc_total = 0.0;
        let mut vk_total = 0.0;

        let t_entry = std::time::Instant::now();

        for i_spin in (0..spin_channel) {
            self.hamiltonian[i_spin] = self.h_core.clone();
        }

        // Coulomb J
        let dt1 = std::time::Instant::now();
        // UKS in-core RI: J is linear in the density, so one contraction of the summed
        // density replaces two (the callers add every vj[..] to every spin channel).
        let j_from_summed_density = spin_channel == 2
            && !self.mol.ctrl.isdf_new
            && !self.mol.ctrl.incremental_fock
            && matches!(self.algorithm_jk,
                AlgorithmJK::RIIncore | AlgorithmJK::Separated(AlgorithmJ::RIIncore, _));
        let vj = if j_from_summed_density {
            let mut dm_sum = self.density_matrix[0].clone();
            dm_sum.data.par_iter_mut()
                .zip(self.density_matrix[1].data.par_iter())
                .for_each(|(a, b)| *a += *b);
            let vj_one = self.generate_vj_with_ri_v_sync_dm(1.0, mpi_operator, &vec![dm_sum]);
            let mut out = vec![MatrixUpper::new(1, 0.0_f64), MatrixUpper::new(1, 0.0_f64)];
            out[0] = vj_one[0].clone();
            out
        } else if self.mol.ctrl.isdf_new {
            self.generate_vj_ri_direct(None)
        } else {
            match self.algorithm_jk {
            AlgorithmJK::RIIncore | AlgorithmJK::Separated(AlgorithmJ::RIIncore, _) => if self.mol.ctrl.incremental_fock { incremental::cached_vj(self, mpi_operator) } else { self.try_generate_vj_with_ri_v_sync(1.0, mpi_operator)? },
            AlgorithmJK::RIDirect | AlgorithmJK::Separated(AlgorithmJ::RIDirect, _) => self.generate_vj_ri_direct(None),
            AlgorithmJK::Separated(AlgorithmJ::RISchwartz, _) => self.generate_vj_ri_schwartz(),
            _ => unreachable!("Other cases of algorithm_jk ({:?}) should have been ruled out. If this happens, it is a bug.", self.algorithm_jk),
            }
        };

        for i_spin in (0..spin_channel) {
            self.hamiltonian[i_spin].data.par_iter_mut()
                .zip(vj[0].data.par_iter()).for_each(|(h,v)| *h += v);
            self.hamiltonian[i_spin].data.par_iter_mut()
                .zip(vj[1].data.par_iter()).for_each(|(h,v)| *h += v);
        }

        let dt2 = std::time::Instant::now();

        // Standard hybrid exchange: K_total = hyb * K_full + (alpha-hyb) * K_erf
        // Since we have K_erfc (from SR rimatr), K_erf = K_full - K_erfc
        // So: K_total = alpha * K_full - (alpha-hyb) * K_erfc
        // F_ex = base_scaling * alpha * K_full + (-base_scaling) * (alpha-hyb) * K_erfc
        let base_scaling = match self.scftype { SCFType::RHF => -0.5, _ => -1.0 };

        if let Some((omega, alpha, _)) = self.mol.dfadef.rsh_params_scf() {
            let hyb = self.mol.dfadef.dfa_hybrid_scf;
            let scaling_kfull = base_scaling * alpha;           // alpha * K_full
            let scaling_ksr = -base_scaling * (alpha - hyb);    // - (alpha-hyb) * K_erfc  (note: sign flipped)

            // Full K: alpha * K_full
            if scaling_kfull.abs() > 1e-10 {
                let use_dm_only = self.mol.ctrl.use_dm_only;
                let vk_full = match self.algorithm_jk {
                    AlgorithmJK::RIIncore | AlgorithmJK::Separated(_, AlgorithmK::RIIncore) => self.try_generate_vk_with_ri_v(scaling_kfull, use_dm_only, mpi_operator)?,
                    AlgorithmJK::RIDirect | AlgorithmJK::Separated(_, AlgorithmK::RIDirect) => self.generate_vk_ri_direct(scaling_kfull, use_dm_only, None, None),
                    _ => unreachable!("Other cases of algorithm_jk ({:?}) should have been ruled out. If this happens, it is a bug.", self.algorithm_jk),
                };
                for i_spin in 0..spin_channel {
                    self.hamiltonian[i_spin].data.par_iter_mut()
                        .zip(vk_full[i_spin].data.par_iter()).for_each(|(h,v)| *h += v);
                }
            }

            // SR correction: -(alpha-hyb) * K_erfc → scaling_ksr * K_erfc where scaling_ksr = -base_scaling*(alpha-hyb)
            // For ri-direct, pass omega so libcint computes erfc(ωr)/r integrals on the fly.
            // For ri-incore, use the pre-built rimatr_sr / ri3fn_sr.
            if scaling_ksr.abs() > 1e-10 {
                let vk_sr = match self.algorithm_jk {
                    AlgorithmJK::RIDirect | AlgorithmJK::Separated(_, AlgorithmK::RIDirect) => {
                        self.generate_vk_ri_direct(scaling_ksr, self.mol.ctrl.use_dm_only, None, Some(-omega))
                    }
                    _ => {
                        if self.rimatr_sr.is_some() {
                            let dm = &self.density_matrix;
                            // rimatr_sr is aux-column-distributed under MPI: use the
                            // MPI-aware kernel (per-rank partial contraction + reduce).
                            // Under storage pruning the short-range tensor is compacted onto the
                            // rows of rimatr_pair_map, so the same map addresses it.
                            match &self.rimatr_pair_map {
                                Some(map) => vk_upper_with_rimatr_use_dm_only_pruned_mpi(
                                    &self.rimatr_sr,
                                    map,
                                    dm,
                                    spin_channel,
                                    scaling_ksr,
                                    mpi_operator,
                                ),
                                None => vk_upper_with_rimatr_use_dm_only_sync_mpi(
                                    &self.rimatr_sr,
                                    dm,
                                    spin_channel,
                                    scaling_ksr,
                                    mpi_operator,
                                ),
                            }
                        } else if self.ri3fn_sr.is_some() {
                            let dm = &self.density_matrix;
                            vk_upper_with_ri_v_use_dm_only_sync(&self.ri3fn_sr, dm, spin_channel, scaling_ksr)
                        } else {
                            vec![MatrixUpper::empty(); spin_channel]
                        }
                    }
                };
                for i_spin in 0..spin_channel {
                    if !vk_sr[i_spin].data.is_empty() {
                        self.hamiltonian[i_spin].data.par_iter_mut()
                            .zip(vk_sr[i_spin].data.par_iter()).for_each(|(h,v)| *h += v);
                    }
                }
            }
        } else {
            let scaling_factor = base_scaling * self.mol.dfadef.dfa_hybrid_scf;
            if ! scaling_factor.eq(&0.0) {
                let use_dm_only = self.mol.ctrl.use_dm_only;
                let vk = if self.mol.ctrl.use_isdf && !self.mol.ctrl.isdf_new {
                    self.generate_vk_with_isdf(scaling_factor, use_dm_only)
                } else if self.mol.ctrl.isdf_new {
                    self.generate_vk_with_isdf_new(scaling_factor)
                } else {
                    match self.algorithm_jk {
                    AlgorithmJK::RIIncore | AlgorithmJK::Separated(_, AlgorithmK::RIIncore) => if self.mol.ctrl.incremental_fock { incremental::cached_vk(self, scaling_factor, mpi_operator) } else { self.try_generate_vk_with_ri_v(scaling_factor, use_dm_only, mpi_operator)? },
                    AlgorithmJK::RIDirect | AlgorithmJK::Separated(_, AlgorithmK::RIDirect) => self.generate_vk_ri_direct(scaling_factor, use_dm_only, None, None),
                    _ => unreachable!("Other cases of algorithm_jk ({:?}) should have been ruled out. If this happens, it is a bug.", self.algorithm_jk),
                    }
                };
                for i_spin in (0..spin_channel) {
                    self.hamiltonian[i_spin].data.par_iter_mut()
                        .zip(vk[i_spin].data.par_iter()).for_each(|(h,v)| *h += v);
                };
            }
        }
        let dt3 = std::time::Instant::now();
        let profile = std::env::var("REST_XC_TIME").is_ok();
        if profile {
            let j_s = (dt2 - dt1).as_secs_f64();
            let k_s = (dt3 - dt2).as_secs_f64();
            println!("[jk-time] J {:.3}s | K {:.3}s (wall per iteration)", j_s, k_s);
        }
        if self.mol.dfadef.is_dfa_scf() {
            //let (exc,vxc) = self.generate_vxc_rayon_dm_only(1.0);
            let vxc_start = std::time::Instant::now();
            let (_, exc,vxc) = if self.mol.ctrl.use_dm_only {
                self.generate_vxc_mpi_rayon_dm_only(1.0, mpi_operator)
            } else {
                self.generate_vxc_mpi_rayon(1.0, mpi_operator)
            };
            //let (exc,vxc) = self.generate_vxc(1.0);
            if profile {
                let vxc_wall = vxc_start.elapsed().as_secs_f64();
                println!("[vxc-wall] {:.3}s (wall per iteration)", vxc_wall);
                println!("[hf-span] pre {:.3}s | j {:.3}s | k {:.3}s | vxc {:.3}s",
                    (dt1 - t_entry).as_secs_f64(), (dt2 - dt1).as_secs_f64(),
                    (dt3 - dt2).as_secs_f64(), vxc_wall);
            }
            if let Some((t_den, t_elem, t_gemm, t_scat, t_call, t_wmo, t_tmo, t_rhod, t_rhopg, t_rhopd, t_sig, t_libxc)) = crate::dft::xc_timing::report_and_reset() {
                let skip_info = match crate::dft::batch_rho_cache::take_stats() {
                    Some((s, t)) => format!(" | batch-skip {}/{} ({:.1}%)", s, t, 100.0 * s as f64 / t as f64),
                    None => String::new(),
                };
                println!("[xc-time] density {:.3}s | elem {:.3}s | gemm {:.3}s | scatter {:.3}s | contract_total {:.3}s | den_wmo {:.3}s | den_tmo {:.3}s | den_rho {:.3}s | den_rhopg {:.3}s | den_rhopd {:.3}s | sigma {:.3}s | libxc {:.3}s{} (thread-seconds; rank-local sums)",
                    t_den, t_elem, t_gemm, t_scat, t_call, t_wmo, t_tmo, t_rhod, t_rhopg, t_rhopd, t_sig, t_libxc, skip_info);
            }
            for i_spin in (0..spin_channel) {
                self.hamiltonian[i_spin].data
                                .par_iter_mut()
                                .zip(vxc[i_spin].data.par_iter())
                                .for_each(|(h_ij,vk_ij)| {
                                    *h_ij += vk_ij
                                });
            };
            exc_total = exc;
            for i_spin in (0..spin_channel) {
                let dm_s = &self.density_matrix[i_spin];
                let dm_upper = dm_s.to_matrixupper();
                vxc_total += SCF::par_energy_contraction(&dm_upper, &vxc[i_spin]);
            }

        };

        let dt4 = std::time::Instant::now();

        if let SCFType::ROHF = self.scftype {
            self.roothaan_hamiltonian = Some(self.generate_roothaan_fock(mpi_operator));
            let dt5 = std::time::Instant::now();
            let timecost4 = (dt5 - dt4).as_secs_f64();
            if self.mol.ctrl.print_level > 2 {
                println!("The evaluation of Roothaan effective Fock Matrix costs {:10.2} seconds.", timecost4);
            }
        }
        
        let dt_solv0 = time::Local::now();
        //let mut esolv_total = 0.0;
        if self.mol.ctrl.solvent_enabled{
            if self.solvent_scf.is_some() {
                if let Some(solvent_scf) = self.solvent_scf.as_ref() {
                    for i_spin in 0..spin_channel {
                        self.hamiltonian[i_spin].data
                            .par_iter_mut()
                            .zip(solvent_scf.veff.data.par_iter())
                            .for_each(|(h_ij, veff_ij)| {
                                *h_ij += veff_ij;
                            });

                        let dm_s = &self.density_matrix[i_spin];
                        let dm_upper = dm_s.to_matrixupper();
                        //esolv_total -=  SCF::par_energy_contraction(&dm_upper, &solvent_scf.veff)
                    }
                    
                }
            }
        }
        //exc_total += esolv_total;
        
        let dt_solv1 = time::Local::now();
        let timecost_solv = (dt_solv1.timestamp_millis()-dt_solv0.timestamp_millis()) as f64 /1000.0;
        if self.mol.ctrl.solvent_enabled && self.mol.ctrl.print_level > 2 {
            println!("The evaluation of Solvent potential costs {:10.2} seconds.", timecost_solv);
        }

        let timecost1 = (dt2 - dt1).as_secs_f64();
        let timecost2 = (dt3 - dt2).as_secs_f64();
        let timecost3 = (dt4 - dt3).as_secs_f64();
        if self.mol.ctrl.print_level>2 {
            println!("The evaluation of Vj, Vk and Vxc matrices cost {:10.2}, {:10.2} and {:10.2} seconds, respectively",
                      timecost1,timecost2, timecost3);
        };
        Ok((exc_total, vxc_total))


    }

    /// Recompute PcmScf (veff, q_sym, solvent energy) from the current density matrix.
    /// Called both before the first Fock build (solvent-consistent initial guess /
    /// chkfile restart) and once per SCF iteration.
    pub fn refresh_solvent(&mut self) {
        self.refresh_solvent_with_mpi(&None)
    }

    pub fn refresh_solvent_with_mpi(&mut self, mpi_operator: &Option<MPIOperator>) {
        // Prototype (2.1): reuse the resident, metric-solved RI tensor for the two
        // nao²·naux PCM contractions instead of re-evaluating the 3c integrals.
        // Opt-in via `REST_PCM_RI_REUSE=1`; requires the tensor to be readable through
        // `pairs`/`PairMap`, the matching metric factor and a known auxiliary layout.
        //
        // Under MPI the distributed builder splits the auxiliary dimension over the ranks
        // and keeps every packed AO pair on every rank, so both contractions are completed
        // by one sum per rank (`solvent::reduce_aux_contribution`). The metric factor is
        // replicated, so the reduced result is identical on the ranks.
        let ri_reuse = if std::env::var("REST_PCM_RI_REUSE").map(|v| v == "1").unwrap_or(false) {
            let nao = self.mol.num_basis;
            let nbaspar = nao * (nao + 1) / 2;
            match (&self.rimatr, &self.solvent_static_obj) {
                (Some((cderi, _, pairs)), Some(st)) => {
                    // `rimatr` holds either all packed pairs or, for a storage-level pruned
                    // tensor, the retained rows only — in which case the compact indexing
                    // comes from `PairMap` (`scf_io` stores the pruned tensor in `rimatr`,
                    // see the `pair_screen_threshold` block in `prepare_necessary_integrals`).
                    let map = self.rimatr_pair_map.as_ref();
                    let rows_ok = match map {
                        None => cderi.size[0] == nbaspar,
                        Some(m) => cderi.size[0] == m.len(),
                    };
                    // Auxiliary columns: the whole space in serial, the rank's slice of
                    // `mpi_data.auxbas` under MPI. Either way the column count of the
                    // tensor has to match, otherwise the contractions would silently read
                    // the wrong auxiliary block.
                    let naux_full = self.mol.num_auxbas;
                    let aux_cols = match (&mpi_operator, &self.mol.mpi_data) {
                        (Some(op), Some(mpi_data)) => mpi_data
                            .auxbas
                            .as_ref()
                            .and_then(|d| d.get(op.rank).cloned()),
                        _ => Some(0..naux_full),
                    };
                    let cols_ok = aux_cols.as_ref().map_or(false, |c| c.len() == cderi.size[1]);
                    if rows_ok && cols_ok {
                        let aux_cols = aux_cols.unwrap();
                        st.pstatic.j2c_factor.as_ref().map(|m| {
                            crate::solvent::PcmRiReuse { cderi, pairs, map, m, aux_cols, naux_full }
                        })
                    } else {
                        None
                    }
                }
                _ => None,
            }
        } else {
            None
        };
        if let Some(ri) = ri_reuse.as_ref() {
            if mpi_operator.as_ref().map_or(true, |op| op.rank == 0) {
                println!(
                    "RI-PCM: reusing the resident 3c tensor for the solvent contractions \
                     ({} stored AO-pair rows, auxiliary columns {}..{} of {}, {} rank(s)).",
                    ri.cderi.size[0],
                    ri.aux_cols.start,
                    ri.aux_cols.end,
                    ri.naux_full,
                    mpi_operator.as_ref().map_or(1, |op| op.size)
                );
            }
        }
        if let Some(solvent_static) = self.solvent_static_obj.as_ref() {
            let s_static = PcmScf::get_pcm_refresh(
                &solvent_static.surface,
                &self.mol,
                &self.density_matrix,
                &solvent_static.pstatic.K,
                &solvent_static.pstatic.K_ipiv,
                &solvent_static.pstatic.R,
                &solvent_static.pstatic.v_grids_n,
                &solvent_static.pstatic.v_pq_chol,
                ri_reuse.as_ref(),
                solvent_static.pstatic.pg.as_ref(),
                &self.mol.spin_channel,
                &self.mol.ctrl.max_memory,
                &self.mol.ctrl.solv_chunk,
                self.mol.ctrl.solvent_ri,
                mpi_operator
            );
            // SMD: CDS energy from PcmStatic (computed once in solvent_prepare)
            let e_cds = solvent_static.pstatic.e_cds.unwrap_or(0.0);
            self.energies.insert(String::from("solvent_energy"), vec![s_static.eng + e_cds]);
            self.solvent_scf = Some(s_static);
        }
    }

    pub fn compute_ghost_charge_forces(&self) -> Option<MatrixFull<f64>> {
        let geom = &self.mol.geom;
        if geom.ghost_pc_chrg.is_empty() {
            return None;
        }

        let num_ghosts = geom.ghost_pc_chrg.len();
        let ghost_pc_chrg = &geom.ghost_pc_chrg;
        let ghost_pc_pos = &geom.ghost_pc_pos;
        let mut matr_force = MatrixFull::new([3, num_ghosts], 0.0);
        let nao = self.mol.num_basis;

        let is_sp = self.mol.ctrl.spin_polarization;
        let dm = &self.density_matrix;
        let use_double_dm = is_sp && dm.len() > 1 && dm[1].size == [nao, nao];

        let nuclear_charges = crate::geom_io::get_charge(&geom.elem);
        let qm_position = &geom.position;
        let mut temp_mol = self.mol.clone();

        for i in 0..num_ghosts {
            let q_i = ghost_pc_chrg[i];
            let pos_i = [
                ghost_pc_pos[[0, i]],
                ghost_pc_pos[[1, i]],
                ghost_pc_pos[[2, i]],
            ];

            let mut deriv_hcore = vec![0.0; 3 * nao * nao];

            temp_mol.with_rinv_origin(pos_i, |mol_mut| {
                let cint = mol_mut.initialize_cint(false);
                let iprinv_out = cint.integrate("int1e_iprinv", "s1", None);
                
                if let Some(out_vec) = iprinv_out.out {
                    for t in 0..3 {
                        for nu in 0..nao {
                            for mu in 0..nao {
                                let idx = mu + nu * nao + t * (nao * nao);
                                if let Some(&val) = out_vec.get(idx) {
                                    deriv_hcore[t * nao * nao + mu * nao + nu] += q_i * val;
                                }
                            }
                        }
                    }
                }
            });

            let mut electron_force = [0.0; 3];
            for t in 0..3 {
                let mut sum_val = 0.0;
                for mu in 0..nao {
                    for nu in 0..nao {
                        let h_val = deriv_hcore[t * nao * nao + mu * nao + nu];
                        let dm_val = if !use_double_dm { 
                            dm[0][[mu, nu]] 
                        } else { 
                            dm[0][[mu, nu]] + dm[1][[mu, nu]] 
                        };
                        sum_val += h_val * dm_val;
                    }
                }
                electron_force[t] = 2.0 * sum_val;
            }
            let mut nuclear_force = [0.0; 3];
            for a in 0..nuclear_charges.len() {
                let pos_a = [qm_position[[0, a]], qm_position[[1, a]], qm_position[[2, a]]];
                let r_vec = [pos_i[0] - pos_a[0], pos_i[1] - pos_a[1], pos_i[2] - pos_a[2]];
                let r_sq = r_vec.iter().map(|&x| x * x).sum::<f64>();
                
                if r_sq > 1e-12 {
                    let prefactor = (nuclear_charges[a] * q_i) / (r_sq * r_sq.sqrt());
                    for t in 0..3 {
                        nuclear_force[t] += prefactor * r_vec[t];
                    }
                }
            }

            for t in 0..3 {
                matr_force[[t, i]] = electron_force[t] + nuclear_force[t];
            }
        }

        Some(matr_force)
    }
//    pub fn generate_ks_hamiltonian_ri_v_dm_only(&mut self, mpi_operator: &Option<MPIOperator>) -> (f64,f64) {
//        let num_basis = self.mol.num_basis;
//        let num_state = self.mol.num_state;
//        let spin_channel = self.mol.spin_channel;
//        let mut exc_total = 0.0;
//        let mut vxc_total = 0.0;
//        let mut vk_total = 0.0;
//        //let homo = &self.homo;
//        for i_spin in (0..spin_channel) {
//            self.hamiltonian[i_spin] = self.h_core.clone();
//        }
//        let dt1 = time::Local::now();
//        let vj = self.generate_vj_with_ri_v_sync(1.0);
//        for i_spin in (0..spin_channel) {
//            self.hamiltonian[i_spin].data
//                .par_iter_mut()
//                .zip(vj[0].data.par_iter())
//                .for_each(|(h_ij,vj_ij)| {
//                    *h_ij += vj_ij
//                });
//            self.hamiltonian[i_spin].data
//                .par_iter_mut()
//                .zip(vj[1].data.par_iter())
//                .for_each(|(h_ij,vj_ij)| {
//                    *h_ij += vj_ij
//                });
//        }
//        let dt2 = time::Local::now();
//        let scaling_factor = match self.scftype {
//            SCFType::RHF => -0.5,
//            _ => -1.0,
//        }*self.mol.dfadef.dfa_hybrid_scf ;
//        if ! scaling_factor.eq(&0.0) {
//            let use_dm_only = self.mol.ctrl.use_dm_only;
//            let vk = if self.mol.ctrl.use_isdf{
//                self.generate_vk_with_isdf(scaling_factor, use_dm_only)
//            }else{
//                self.generate_vk_with_ri_v(scaling_factor, use_dm_only)
//            };
//            for i_spin in (0..spin_channel) {
//                self.hamiltonian[i_spin].data
//                    .par_iter_mut()
//                    .zip(vk[i_spin].data.par_iter())
//                    .for_each(|(h_ij,vk_ij)| {
//                        *h_ij += vk_ij
//                    });
//            };
//        }
//        let dt3 = time::Local::now();
//        if self.mol.dfadef.is_dfa_scf() {
//            let (_, exc,vxc) = self.generate_vxc_mpi_rayon_dm_only(1.0, mpi_operator);
//            //let (exc,vxc) = self.generate_vxc(1.0);
//            let _ = utilities::timing(&dt3, Some("evaluate vxc total"));
//            for i_spin in (0..spin_channel) {
//                self.hamiltonian[i_spin].data
//                                .par_iter_mut()
//                                .zip(vxc[i_spin].data.par_iter())
//                                .for_each(|(h_ij,vk_ij)| {
//                                    *h_ij += vk_ij
//                                });
//            };
//            exc_total = exc;
//            for i_spin in (0..spin_channel) {
//                let dm_s = &self.density_matrix[i_spin];
//                let dm_upper = dm_s.to_matrixupper();
//                vxc_total += SCF::par_energy_contraction(&dm_upper, &vxc[i_spin]);
//            }
//        }
//
//        let dt4 = time::Local::now();
//        
//        let timecost1 = (dt2.timestamp_millis()-dt1.timestamp_millis()) as f64 /1000.0;
//        let timecost2 = (dt3.timestamp_millis()-dt2.timestamp_millis()) as f64 /1000.0;
//        let timecost3 = (dt4.timestamp_millis()-dt3.timestamp_millis()) as f64 /1000.0;
//        if self.mol.ctrl.print_level>2 {
//            println!("The evaluation of Vj, Vk and Vxc matrices cost {:10.2}, {:10.2} and {:10.2} seconds, respectively",
//                      timecost1,timecost2, timecost3);
//        };
//        (exc_total, vxc_total)
//
//    }

    pub fn generate_hf_hamiltonian_for_guess(&mut self) {
        if !self.mol.dfadef.is_dfa_scf() {
            if self.mol.ctrl.eri_type.eq("analytic") {
                self.generate_hf_hamiltonian_erifold4();
            } else if  self.mol.ctrl.eri_type.eq("ri_v") {
                self.generate_hf_hamiltonian_ri_v_dm_only(&None);
            }
        } else {
            if self.mol.ctrl.eri_type.eq("analytic") {
                let origin_dm_only = self.mol.ctrl.use_dm_only;
                self.mol.ctrl.use_dm_only = true;
                self.generate_ks_hamiltonian_erifold4();
                self.mol.ctrl.use_dm_only = origin_dm_only;
            } else if  self.mol.ctrl.eri_type.eq("ri_v") {
                let origin_dm_only = self.mol.ctrl.use_dm_only;
                self.mol.ctrl.use_dm_only = true;
                self.generate_ks_hamiltonian_ri_v(&None);
                self.mol.ctrl.use_dm_only = origin_dm_only;
            }
        }
    }

    pub fn evaluate_hf_total_energy(&self) -> f64 {
        let num_basis = self.mol.num_basis;
        let num_state = self.mol.num_state;
        let spin_channel = self.mol.spin_channel;
        let dm = &self.density_matrix;
        let mut total_energy = self.nuc_energy;
        match self.scftype {
            SCFType::RHF => {
                // D*(H^{core}+F)
                let dm_s = &dm[0];
                let hc = &self.h_core;
                let ht_s = &self.hamiltonian[0];
                let dm_upper = dm_s.to_matrixupper();
                let mut hc_and_ht = hc.clone();
                hc_and_ht.data.par_iter_mut().zip(ht_s.data.par_iter()).for_each(|value| {
                    *value.0 += value.1
                });
                total_energy += SCF::par_energy_contraction(&dm_upper, &hc_and_ht);
            },
            _ => {
                let dm_a = &dm[0];
                let dm_a_upper = dm_a.to_matrixupper();
                let dm_b = &dm[1];
                let dm_b_upper = dm_b.to_matrixupper();
                let mut dm_t_upper = dm_a_upper.clone();
                dm_t_upper.data.par_iter_mut().zip(dm_b_upper.data.par_iter()).for_each(|value| {*value.0+=value.1});

                // Now for D^{tot}*H^{core} term
                total_energy += SCF::par_energy_contraction(&dm_t_upper, &self.h_core);
                // Now for D^{alpha}*F^{alpha} term
                total_energy += SCF::par_energy_contraction(&dm_a_upper, &self.hamiltonian[0]);
                // Now for D^{beta}*F^{beta} term
                total_energy += SCF::par_energy_contraction(&dm_b_upper, &self.hamiltonian[1]);

            },
        }
        total_energy
    }

    pub fn generate_hf_hamiltonian(&mut self, mpi_operator: &Option<MPIOperator>) { self.try_generate_hf_hamiltonian(mpi_operator).expect("Fock build failed"); }
    pub fn try_generate_hf_hamiltonian(&mut self, mpi_operator: &Option<MPIOperator>) -> anyhow::Result<()> {
        #[cfg(feature = "experimental-cuda-ri-k")]
        if self.cuda_ri_k_enabled() { self.validate_cuda_for_collective(mpi_operator)?; }
        let num_basis = self.mol.num_basis;
        let num_state = self.mol.num_state;
        let spin_channel = self.mol.spin_channel;
        let mut exc_total = 0.0;
        let mut vxc_total = 0.0;
        if !self.mol.dfadef.is_dfa_scf() {
            if self.mol.ctrl.eri_type.eq("analytic") {
                self.generate_hf_hamiltonian_erifold4();
            } else if  self.mol.ctrl.eri_type.eq("ri_v") {
                self.try_generate_hf_hamiltonian_ri_v(mpi_operator)?;
            }
        } else {
            if self.mol.ctrl.eri_type.eq("analytic") {
                //panic!("Hybrid DFA is not implemented with analytic ERI.");
                let (tmp_exc_total,tmp_vxc_total) = self.generate_ks_hamiltonian_erifold4();
                exc_total = tmp_exc_total;
                vxc_total = tmp_vxc_total;
            } else {
                let (tmp_exc_total,tmp_vxc_total) = self.try_generate_ks_hamiltonian_ri_v(mpi_operator)?;
                exc_total = tmp_exc_total;
                vxc_total = tmp_vxc_total;
            }
        }

        let dm = &self.density_matrix;

        // The following scf energy evaluation follow the formula presented in
        // the quantum chemistry book of Szabo A. and Ostlund N.S. P 150, Formula (3.184)
        self.scf_energy = self.nuc_energy;
        // for DFT calculations, we should replace the exchange-correlation (xc) potential by the xc energy
        //if self.mol.ctrl.print_level>1 {println!("Exc: {:?}, Vxc: {:?}", exc_total, vxc_total)};
        self.scf_energy = self.scf_energy - vxc_total + exc_total;
        //if let Some(local_grids) = &self.grids {
        //    let total_elec = numerical_density(&local_grids, &self.mol, dm, mpi_operator);
        //    if self.mol.ctrl.print_level>1 {
        //        if self.mol.spin_channel==1 {
        //            println!("total electron number: {:16.8}", total_elec[0])
        //        } else {
        //            println!("electron number in alpha-channel: {:12.8}", total_elec[0]);
        //            println!("electron number in beta-channel:  {:12.8}", total_elec[1]);
        //        }
        //    };
        //}
        //println!("==== IGOR debug for Exc[HF]====");
        //let exc_hf = self.evaluate_exact_exchange_ri_v(mpi_operator);
        //println!("Exc[HF] = {:16.8}", exc_hf);
        //println!("==== IGOR debug for Exc[HF]====");
        if self.mol.ctrl.solvent_enabled {
            if let Some(solvent_scf) = self.solvent_scf.as_ref() {
                self.scf_energy += solvent_scf.eng_nuc;
            }
            // SMD: add CDS energy from PcmStatic (geometry-dependent, computed once)
            if let Some(ref pstatic) = self.solvent_static_obj.as_ref().map(|s| &s.pstatic) {
                if let Some(e_cds) = pstatic.e_cds {
                    self.scf_energy += e_cds;
                }
            }
        }
        debug!("Exc: {:16.8}, Vxc: {:16.8}", exc_total, vxc_total);
        match self.scftype {
            SCFType::RHF => {
                // D*(H^{core}+F)
                let dm_s = &dm[0];
                let hc = &self.h_core;
                let ht_s = &self.hamiltonian[0];
                let dm_upper = dm_s.to_matrixupper();
                let mut hc_and_ht = hc.clone();
                hc_and_ht.data.par_iter_mut().zip(ht_s.data.par_iter()).for_each(|value| {
                    *value.0 += value.1
                });
                self.scf_energy += SCF::par_energy_contraction(&dm_upper, &hc_and_ht);
            },
            _ => {
                let dm_a = &dm[0];
                let dm_a_upper = dm_a.to_matrixupper();
                let dm_b = &dm[1];
                let dm_b_upper = dm_b.to_matrixupper();
                let mut dm_t_upper = dm_a_upper.clone();
                dm_t_upper.data.par_iter_mut().zip(dm_b_upper.data.par_iter()).for_each(|value| {*value.0+=value.1});

                // Now for D^{tot}*H^{core} term
                self.scf_energy += SCF::par_energy_contraction(&dm_t_upper, &self.h_core);
                // Now for D^{alpha}*F^{alpha} term
                self.scf_energy += SCF::par_energy_contraction(&dm_a_upper, &self.hamiltonian[0]);
                // Now for D^{beta}*F^{beta} term
                self.scf_energy += SCF::par_energy_contraction(&dm_b_upper, &self.hamiltonian[1]);

            },
        }

        match self.mol.ctrl.xc_type {
            DFTType::DeepLearning => {
                // For the Deep-Learning DFA (DL-DFA) developed by ShenBi  -- Coded by IGOR/ 2025/3/22
                // 1) evaluate the energy_components with respect to the current xc_data.dfa_paramr_scf
                let energy_components = self.evaluate_energy_components(mpi_operator);
                // 2) evaluate the DL-DFA total energy
                let exc_dldfa = crate::dft::deep_learning::dl_hybrid_xc_energy(&energy_components);
                // 3) update the DL-DFA xc potential 
                let next_dfa_paramr_scf = crate::dft::deep_learning::dl_hybrid_xc_param(&energy_components);
                self.mol.dfadef.dfa_hybrid_scf = next_dfa_paramr_scf[1];
                for (i, comp) in self.mol.dfadef.xc_scf.as_mut().expect("DL-DFA must carry SCF components").iter_mut().enumerate() {
                    comp.factor = next_dfa_paramr_scf[2 + i];
                }
            },
            _ => {}
        }
         
        Ok(())
    }

    pub fn generate_roothaan_fock(&mut self, mpi_operator: &Option<MPIOperator>) -> MatrixUpper<f64> {
        //generate Roothaan's effective Fock matrix
        let num_basis = self.mol.num_basis;

        let hamiltonian_a: MatrixFull<f64> = self.hamiltonian[0].to_matrixfull().unwrap();
        let hamiltonian_b: MatrixFull<f64> = self.hamiltonian[1].to_matrixfull().unwrap();
        let hamiltonian_c: MatrixFull<f64> = (hamiltonian_a.clone() + hamiltonian_b.clone()) * 0.5;
        let ovlp_full = self.ovlp.to_matrixfull().unwrap();

        if self.mol.ctrl.oss_roks {
            return self.generate_roothaan_fock_oss(
                hamiltonian_a, hamiltonian_b, hamiltonian_c, ovlp_full, mpi_operator,
            );
        }

        // ======== ======== ====== =========
        // space     closed   open   virtual
        // ======== ======== ====== =========
        // closed      Fc      Fb     Fc
        // open        Fb      Fc     Fa
        // virtual     Fc      Fa     Fc
        // ======== ======== ====== =========
        // where Fc = (Fa + Fb) / 2, Roothaan's Fock matrix for core

        // Projector for core, open-shell, and virtual space
        // pc = dm_b * ovlp
        // po = (dm_a - dm_b) * ovlp
        // pv = eye - dm_a * ovlp
        let mut pc = MatrixFull::new([num_basis, num_basis], 0.0);
        let mut po = MatrixFull::new([num_basis, num_basis], 0.0);
        let mut pv = MatrixFull::new([num_basis, num_basis], 0.0);

        //_dgemm(&self.density_matrix[1], (0..num_basis,0..num_basis), 'N', &ovlp_full, (0..num_basis,0..num_basis), 'N', &mut pc, (0..num_basis,0..num_basis), 1.0, 0.0);
        _dsymm(&self.density_matrix[1], &ovlp_full, &mut pc, 'L', 'U', 1.0, 0.0);

        let dm_o = self.density_matrix[0].clone() - self.density_matrix[1].clone();
        //_dgemm(&dm_o, (0..num_basis,0..num_basis), 'N', &ovlp_full, (0..num_basis,0..num_basis), 'N', &mut po, (0..num_basis,0..num_basis), 1.0, 0.0);
        _dsymm(&dm_o, &ovlp_full, &mut po, 'L', 'U', 1.0, 0.0);

        pv.iter_diagonal_mut().unwrap().for_each(|x| *x = 1.0);
        //_dgemm(&self.density_matrix[0], (0..num_basis,0..num_basis), 'N', &ovlp_full, (0..num_basis,0..num_basis), 'N', &mut pv, (0..num_basis,0..num_basis), -1.0, 1.0);
        _dsymm(&self.density_matrix[0], &ovlp_full, &mut pv, 'L', 'U', -1.0, 1.0);

        let mut roothaan_fock = MatrixFull::new([num_basis, num_basis], 0.0);
        roothaan_fock += apply_projection_operator(&pc, &hamiltonian_c, &pc) * 0.5;
        roothaan_fock += apply_projection_operator(&po, &hamiltonian_c, &po) * 0.5;
        roothaan_fock += apply_projection_operator(&pv, &hamiltonian_c, &pv) * 0.5;
        roothaan_fock += apply_projection_operator(&po, &hamiltonian_b, &pc);
        roothaan_fock += apply_projection_operator(&po, &hamiltonian_a, &pv);
        roothaan_fock += apply_projection_operator(&pv, &hamiltonian_c, &pc);
        roothaan_fock = roothaan_fock.clone() + roothaan_fock.transpose();

        roothaan_fock.to_matrixupper()
    }

    pub fn evaluate_energy_components(&self, mpi_operator: &Option<MPIOperator>) -> Vec<f64> {
        /// 1. the ordering is given by E_noXC, Ex_HF, and a sequence of DFA components in self.xc_data.dfa_compnt_scf
        /// 2. this function should be invoked after generate_hf_hamiltonian()
        let exc_hf = if self.mol.ctrl.eri_type.eq("ri_v") {
            self.evaluate_exact_exchange_ri_v(mpi_operator)
        } else {
            panic!("Only RI_V version has been implemented for SCF::evaluate_energy_components")
        };
        //println!("Exc[HF] = {:16.8}", exc_hf);
        let funcs = self.mol.dfadef.scf_func_list(self.mol.spin_channel);
        let xc_energy_list = if let Some(grids) = &self.grids {
            crate::dft::xc_exc_list(
                &funcs, 
                self.mol.spin_channel,
                grids, 
                &self.density_matrix, 
                &self.eigenvectors, 
                &self.occupation
            )
        } else {
            vec![[0.0,0.0];funcs.len()]
        };

        let mut xc_energy_list: Vec<f64> = xc_energy_list.iter().map(|energy| energy[0]+energy[1]).collect();

        #[cfg(feature = "mpi")]
        if let Some(mpi_world) = mpi_operator {
            let mut tot_xc_list = mpi_reduce(&mpi_world.world, &xc_energy_list, 0, &SystemOperation::sum());
            mpi_broadcast(&mpi_world.world, &mut tot_xc_list, 0);
            xc_energy_list = tot_xc_list;
        }

        let mut exc_total = exc_hf * self.mol.dfadef.dfa_hybrid_scf;
        xc_energy_list.iter().zip(funcs.iter().map(|(factor, _)| factor)).for_each(|(xc_energy, &param)| {
            exc_total += xc_energy * param
        });

        let e_noxc = self.scf_energy - exc_total;
        //let mut energy_components = vec![self.scf_energy-exc_hf];

        xc_energy_list.insert(0, exc_hf);
        xc_energy_list.insert(0, e_noxc);

        xc_energy_list
    }

    /// about total energy contraction:
    /// E0 = 1/2*\sum_{i}\sum_{j}a_{ij}*b_{ij}
    /// einsum('ij,ij')
    pub fn par_energy_contraction(a:&MatrixUpper<f64>, b:&MatrixUpper<f64>) -> f64 {
        // A per-element channel send here cost ~170 ns per entry (1.55M entries
        // per call, five calls per SCF iteration): ~1.3 s of pure messaging per
        // iteration. A plain parallel reduction is a few hundred microseconds.
        let tmp_energy = 2.0_f64
            * a.data.par_iter()
                .zip(b.data.par_iter())
                .map(|(dm, hc)| dm * hc)
                .sum::<f64>();
        let a_diag = a.get_diagonal_terms().unwrap();
        let b_diag = b.get_diagonal_terms().unwrap();
        let double_count = a_diag
            .par_iter()
            .zip(b_diag.par_iter())
            .map(|(a, b)| *a * *b)
            .sum::<f64>();

        (tmp_energy - double_count) * 0.5
    }

    pub fn evaluate_exact_exchange_ri_v(&self, mpi_operator: &Option<MPIOperator>) -> f64 { self.try_evaluate_exact_exchange_ri_v(mpi_operator).expect("exact exchange build failed") }
    pub fn try_evaluate_exact_exchange_ri_v(&self, mpi_operator: &Option<MPIOperator>) -> anyhow::Result<f64> {
        #[cfg(feature = "experimental-cuda-ri-k")]
        if self.cuda_ri_k_enabled() { self.validate_cuda_for_collective(mpi_operator)?; }
        let mut x_energy = 0.0;
        let use_dm_only = self.mol.ctrl.use_dm_only;
        //let mut vk = self.generate_vk_with_ri_v(1.0, use_dm_only);
        let mut vk = if self.mol.ctrl.use_isdf{
            self.generate_vk_with_isdf_new(1.0)
        }else{
            match self.algorithm_jk {
                AlgorithmJK::RIDirect | AlgorithmJK::Separated(_, AlgorithmK::RIDirect) => self.generate_vk_ri_direct(1.0, use_dm_only, None, None),
                AlgorithmJK::RIIncore | AlgorithmJK::Separated(_, AlgorithmK::RIIncore) => self.try_generate_vk_with_ri_v(1.0, use_dm_only, mpi_operator)?,
                _ => unreachable!("Other cases of algorithm_jk ({:?}) should have been ruled out. If this happens, it is a bug.", self.algorithm_jk),
            }
        };
        let spin_channel = self.mol.spin_channel;
        for i_spin in 0..spin_channel {
            let dm_s = &self.density_matrix[i_spin];
            let dm_upper = dm_s.to_matrixupper();
            x_energy += SCF::par_energy_contraction(&dm_upper, &vk[i_spin]);
        }
        Ok(if self.mol.spin_channel==1 {
            // the factor of 0.5 is due to the use of full density matrix for the exchange energy evaluation
            x_energy*-0.5
        } else {
            x_energy*-1.0
        })

    }

    pub fn evaluate_xc_energy(&mut self, iop: usize, mpi_operator: &Option<MPIOperator>) -> f64 {
        let num_basis = self.mol.num_basis;
        let num_state = self.mol.num_state;
        let num_auxbas = self.mol.num_auxbas;
        let npair = num_basis*(num_basis+1)/2;
        let spin_channel = self.mol.spin_channel;
        //let mut vxc: MatrixUpper<f64> = MatrixUpper::new(1,0.0f64);
        let mut exc_spin:Vec<f64> = vec![];
        let dm = &mut self.density_matrix;
        let mo = &mut self.eigenvectors;
        let occ = &mut self.occupation;
        if let Some(grids) = &mut self.grids {
            // iop = 0: the SCF functional's components; iop = 1: the final-energy
            // functional's components, taken from the DFAdef (the narrowed xc_data
            // carries no post-SCF state)
            let funcs = match iop {
                0 => self.mol.dfadef.scf_func_list(spin_channel),
                1 => self.mol.dfadef.nscf_func_list(spin_channel).unwrap_or_default(),
                other => panic!("evaluate_xc_energy: unknown iop {other}"),
            };
            exc_spin = crate::dft::xc_exc(&funcs, grids, spin_channel, dm, mo, occ, mpi_operator);
        }
        let exc:f64 = exc_spin.iter().sum();
        exc
    }

    //pub fn evaluate_xc_energy


    pub fn diagonalize_hamiltonian(&mut self, mpi_operator: &Option<MPIOperator>) {
        #[cfg(feature = "scalapack")]
        {
            if diagonalize_hamiltonian_distributed_check(&self, mpi_operator) {
                (self.eigenvectors, self.eigenvalues, self.mol.num_state) = diagonalize_hamiltonian_distributed(&self, mpi_operator);
                return;
            }
        }

        let num_state_before = self.mol.num_state;
        let t_eigh = std::time::Instant::now();
        (self.eigenvectors, self.eigenvalues, self.mol.num_state) = diagonalize_hamiltonian_outside(&self, mpi_operator);
        if std::env::var("REST_XC_TIME").is_ok() {
            eprintln!("[diag-split] eigh {:.3}s", t_eigh.elapsed().as_secs_f64());
        }

        if self.mol.num_state < num_state_before {
            info!("The overlap matrix has {} linearly dependent direction(s): {} of {} basis functions carry an orbital.",
                num_state_before - self.mol.num_state, self.mol.num_state, num_state_before);
        }
    }

    pub fn semi_diagonalize_hamiltonian(&mut self) {
        (self.semi_eigenvectors, self.semi_eigenvalues, self.semi_fock, self.mol.num_state) = semi_diagonalize_hamiltonian_outside(&self);
    }

    pub fn check_scf_convergence(&self, scftracerecode: &ScfTraceRecord) -> [bool;2] {
        let spin_channel = self.mol.spin_channel;
        let num_basis = self.mol.num_basis as f64;
        let max_scf_cycle = self.mol.ctrl.max_scf_cycle;
        let scf_acc_rho   = self.mol.ctrl.scf_acc_rho;   
        let scf_acc_eev   = self.mol.ctrl.scf_acc_eev;  
        let scf_acc_etot  = self.mol.ctrl.scf_acc_etot;
        let scf_acc_g     = self.mol.ctrl.scf_acc_g;
        let scf_conv_criteria = self.mol.ctrl.scf_conv_criteria.as_str(); 

        let (cur_energy, pre_energy) = if self.mol.ctrl.smear.is_some() {
            let sigma = self.current_smear_sigma;
            (self.scf_energy - sigma * self.smearing_entropy,
             scftracerecode.scf_energy - sigma * scftracerecode.smearing_entropy)
        } else {
            (self.scf_energy, scftracerecode.scf_energy)
        };
        let diff_energy = cur_energy-pre_energy;

        let cur_energy = &self.eigenvalues;
        let pre_energy = &scftracerecode.eigenvalues;
        let mut eev_err = 0.0;
        for i_spin in 0..spin_channel {
            if self.mol.num_elec[i_spin+1] > 1.0E-5 {
                eev_err += cur_energy[i_spin].par_iter()
                    .zip(pre_energy[i_spin].par_iter())
                    .map(|(c,p)| (c-p).powf(2.0)).sum::<f64>();
            } else {
                eev_err += 0.0;
            }
        }
        eev_err = eev_err.sqrt();

        let mut dm_err = [0.0;2];
        let cur_dm = &self.density_matrix;
        let pre_dm = &scftracerecode.density_matrix[1];

        if self.mol.ctrl.oss_roks && spin_channel == 2 {
            // For OSS the alpha/beta densities can rotate within a
            // degenerate open-shell pair while the total density is
            // invariant.  The DIIS error vector uses the total density
            // (D_alpha + D_beta); use the same quantity here so that a
            // physically converged gauge orbit is accepted instead of
            // being rejected by the per-spin density criterion.
            let mut sum = 0.0_f64;
            for k in 0..cur_dm[0].data.len() {
                let d = (cur_dm[0].data[k] + cur_dm[1].data[k])
                    - (pre_dm[0].data[k] + pre_dm[1].data[k]);
                sum += d * d;
            }
            dm_err[0] = sum.sqrt() / num_basis;
            dm_err[1] = dm_err[0];
        } else {
            for i_spin in 0..spin_channel {
                dm_err[i_spin] = cur_dm[i_spin].data.par_iter()
                    .zip(pre_dm[i_spin].data.par_iter())
                    .map(|(c,p)| (c-p).powf(2.0)).sum::<f64>().sqrt()/num_basis;
            }
        }

        let mut g_err = [0.0;2];
        for i_spin in 0..spin_channel {
            g_err[i_spin] = norm(&self.grad_dm[i_spin], "l2");
        }

        match self.scftype {
            SCFType::RHF => {
                info!("SCF Change: DM {:10.5e}; eev {:10.5e} Ha; etot {:10.5e} Ha; grad {:10.5e} Ha",
                    dm_err[0], eev_err, diff_energy, g_err[0])
            }
            SCFType::ROHF => {
                info!("SCF Change: DM ({:10.5e},{:10.5e}); eev {:10.5e} Ha; etot {:10.5e} Ha; grad {:10.5e} Ha",
                    dm_err[0], dm_err[1], eev_err, diff_energy, g_err[0])
            }
            SCFType::UHF => {
                info!("SCF Change: DM ({:10.5e},{:10.5e}); eev {:10.5e} Ha; etot {:10.5e} Ha; grad ({:10.5e},{:10.5e}) Ha",
                    dm_err[0], dm_err[1], eev_err, diff_energy, g_err[0], g_err[1])
            }
        };

        if scftracerecode.num_iter<2 {
            return [false,false]
        }

        let mut flag = [true,true];
        flag[0] = diff_energy.abs()<=scf_acc_etot;
        match scf_conv_criteria {
            "g" => {
                flag[0] = flag[0] && g_err[0] <= scf_acc_g;
                if spin_channel==2 { flag[0] = flag[0] && g_err[1] <= scf_acc_g; }
            }
            "dm" => {
                flag[0] = flag[0] && dm_err[0] <= scf_acc_rho;
                if spin_channel==2 { flag[0] = flag[0] && dm_err[1] <= scf_acc_rho; }
            }
            "dm,eev" => {
                flag[0] = flag[0] && dm_err[0] <= scf_acc_rho && eev_err <= scf_acc_eev;
                if spin_channel==2 { flag[0] = flag[0] && dm_err[1] <= scf_acc_rho; }
            }
            _ => {
                panic!("unknown scf_conv_criteria '{}', must be one of: dm,eev | dm | g", scf_conv_criteria);
            }
        }

        // Now check if max_scf_cycle is reached or not
        flag[1] = scftracerecode.num_iter >= max_scf_cycle;

        flag
    }

    // relevant to RI-V
    pub fn generate_vj_with_ri_v(&mut self, scaling_factor: f64) -> Vec<MatrixUpper<f64>> {

        let spin_channel = self.mol.spin_channel;
        let dm = &self.density_matrix;

        vj_upper_with_ri_v(&self.ri3fn, dm, spin_channel, scaling_factor)
    }

    /// Screening threshold of the SCF J/K kernels.
    ///
    /// A gradient job reports the converged energy and its derivative together. The storage-level
    /// row mask is part of the energy that the analytic gradient differentiates, while the
    /// iteration-level screening of the kernels (a density- and orbital-weighted subset of the
    /// stored rows) is not: its decisions move with the geometry, and a finite difference of the
    /// reported energy then does not reproduce the reported gradient. A gradient job therefore
    /// converges its SCF on the stored rows alone, and the energy it prints is the energy whose
    /// derivative the gradient code computes.
    fn kernel_pair_screen_threshold(&self) -> f64 {
        if matches!(&self.mol.ctrl.job_type, crate::ctrl_io::JobType::Force | crate::ctrl_io::JobType::GeomOpt) {
            0.0
        } else {
            self.mol.ctrl.ri_jk.pair_screen_threshold
        }
    }

    pub fn try_generate_vj_with_ri_v_sync(&mut self, scaling_factor: f64, mpi_operator: &Option<MPIOperator>) -> anyhow::Result<Vec<MatrixUpper<f64>>> {
        #[cfg(feature = "experimental-cuda-ri-k")]
        if self.mol.ctrl.ri_jk.cuda_mpi && self.cuda_ri_k_enabled() {
            return self.try_cuda_ri_j(scaling_factor, mpi_operator);
        }
        Ok(self.generate_vj_with_ri_v_sync(scaling_factor, mpi_operator))
    }

    pub fn generate_vj_with_ri_v_sync(&mut self, scaling_factor: f64, mpi_operator: &Option<MPIOperator>) -> Vec<MatrixUpper<f64>> {

        let spin_channel = self.mol.spin_channel;
        let dm = &self.density_matrix;
        let pair_screen_threshold = self.kernel_pair_screen_threshold();

        if self.mol.ctrl.use_ri_symm {
            // A compacted tensor is always read through its map, whatever the kernel threshold
            // is: a gradient job sets that threshold to zero, which keeps every stored row but
            // still has to address the stored rows through the map.
            if self.rimatr_pair_map.is_some() {
                vj_upper_with_rimatr_screened_mpi(
                    &self.rimatr, &self.rimatr_pair_map, dm,
                    spin_channel, scaling_factor, pair_screen_threshold, mpi_operator)
            } else {
                vj_upper_with_rimatr_sync_mpi(&self.rimatr, dm, spin_channel, scaling_factor, mpi_operator)
            }
        } else {
            //vj_upper_with_ri_v_sync(&self.ri3fn, dm, spin_channel, scaling_factor)
            //if self.mol.ctrl.use_isdf && !self.mol.ctrl.isdf_k_only && !self.mol.ctrl.isdf_new{
            //    vj_upper_with_ri_v_sync(&self.ri3fn_isdf, dm, spin_channel, scaling_factor)
            //}else{
                vj_upper_with_ri_v_sync(&self.ri3fn, dm, spin_channel, scaling_factor)
            //}
        }
    }

    /// Coulomb J built from an explicit density list (see `generate_vj_with_ri_v_sync`).
    /// Passing one summed density halves the rimatr streaming traffic of the UKS J build.
    pub fn generate_vj_with_ri_v_sync_dm(&mut self, scaling_factor: f64, mpi_operator: &Option<MPIOperator>, dm: &Vec<MatrixFull<f64>>) -> Vec<MatrixUpper<f64>> {
        let spin_channel = dm.len();
        let pair_screen_threshold = self.kernel_pair_screen_threshold();
        if self.mol.ctrl.use_ri_symm {
            if self.rimatr_pair_map.is_some() {
                vj_upper_with_rimatr_screened_mpi(
                    &self.rimatr, &self.rimatr_pair_map, dm,
                    spin_channel, scaling_factor, pair_screen_threshold, mpi_operator)
            } else {
                vj_upper_with_rimatr_sync_mpi(&self.rimatr, dm, spin_channel, scaling_factor, mpi_operator)
            }
        } else {
            vj_upper_with_ri_v_sync(&self.ri3fn, dm, spin_channel, scaling_factor)
        }
    }

    pub fn generate_vj_with_isdf(&mut self, scaling_factor: f64) -> Vec<MatrixUpper<f64>> {

        let spin_channel = self.mol.spin_channel;
        let dm = &self.density_matrix;

        vj_upper_with_ri_v(&self.ri3fn_isdf, dm, spin_channel, scaling_factor)
    }

    pub fn try_generate_vk_with_ri_v(&self, scaling_factor: f64, use_dm_only: bool, mpi_operator: &Option<MPIOperator>) -> anyhow::Result<Vec<MatrixUpper<f64>>> {
        #[cfg(feature = "experimental-cuda-ri-k")]
        if self.cuda_ri_k_enabled() { return self.try_cuda_ri_k(scaling_factor, use_dm_only, mpi_operator); }
        Ok(self.generate_vk_with_ri_v_cpu(scaling_factor, use_dm_only, mpi_operator))
    }

    pub fn generate_vk_with_ri_v(&self, scaling_factor: f64, use_dm_only: bool, mpi_operator: &Option<MPIOperator>) -> Vec<MatrixUpper<f64>> {
        self.try_generate_vk_with_ri_v(scaling_factor, use_dm_only, mpi_operator).expect("RI-K build failed")
    }

    fn generate_vk_with_ri_v_cpu(&self, scaling_factor: f64, use_dm_only: bool, mpi_operator: &Option<MPIOperator>) -> Vec<MatrixUpper<f64>> {
        //let num_basis = self.mol.num_basis;
        //let num_state = self.mol.num_state;
        //let num_auxbas = self.mol.num_auxbas;
        //let npair = num_basis*(num_basis+1)/2;
        let spin_channel = self.mol.spin_channel;
        let pair_screen_threshold = self.kernel_pair_screen_threshold();

        if self.mol.ctrl.use_ri_symm {
            if use_dm_only {
                let dm = &self.density_matrix;
                // the density-based K is a consumer of the compacted rows as well: with storage
                // pruning it goes through the map, otherwise through the unpruned kernel
                match &self.rimatr_pair_map {
                    Some(map) => vk_upper_with_rimatr_use_dm_only_pruned_mpi(
                        &self.rimatr, map, dm, spin_channel, scaling_factor, mpi_operator),
                    None => vk_upper_with_rimatr_use_dm_only_sync_mpi(
                        &self.rimatr, dm, spin_channel, scaling_factor, mpi_operator),
                }
            } else {
                let eigv = &self.eigenvectors;
                let occupation = &self.occupation;
                let num_elec = &self.mol.num_elec;
                //vk_upper_with_rimatr_sync(&mut self.rimatr, eigv, num_elec, occupation, spin_channel, scaling_factor)
                if self.rimatr_pair_map.is_some() {
                    vk_upper_with_rimatr_screened_mpi(
                        &self.rimatr, &self.rimatr_pair_map, eigv, num_elec, occupation,
                        spin_channel, scaling_factor, pair_screen_threshold, mpi_operator)
                } else {
                    vk_upper_with_rimatr_sync_mpi(&self.rimatr, eigv, num_elec, occupation, spin_channel, scaling_factor,mpi_operator)
                }
            }
        } else if self.mol.ctrl.isdf_new{
            self.generate_vk_with_isdf_new(scaling_factor)
        }else{
            if use_dm_only {
                let dm = &self.density_matrix;
                vk_upper_with_ri_v_use_dm_only_sync(&self.ri3fn, dm, spin_channel, scaling_factor)
            } else {
                let eigv = &self.eigenvectors;
                vk_upper_with_ri_v_sync(&self.ri3fn, eigv, &self.mol.num_elec, &self.occupation, 
                                        spin_channel, scaling_factor)
            }
        }

    

    }

    pub fn generate_vk_with_isdf(&self, scaling_factor: f64, use_dm_only: bool) -> Vec<MatrixUpper<f64>> {
        //let num_basis = self.mol.num_basis;
        //let num_state = self.mol.num_state;
        //let num_auxbas = self.mol.num_auxbas;
        //let npair = num_basis*(num_basis+1)/2;
        let spin_channel = self.mol.spin_channel;

        if self.mol.ctrl.use_ri_symm {
            // note: with ISDF the in-core tensor `rimatr` is not built at all, so this branch
            // only ever sees `None` here; the map dispatch keeps the compacted rows readable if
            // that ever changes
            let dm = &self.density_matrix;
            match &self.rimatr_pair_map {
                Some(map) => vk_upper_with_rimatr_use_dm_only_pruned(&self.rimatr, map, dm, spin_channel, scaling_factor),
                None => vk_upper_with_rimatr_use_dm_only_sync(&self.rimatr, dm, spin_channel, scaling_factor),
            }
        } else {
            if use_dm_only {
                //println!("use isdf to generate k");
                let dm = &self.density_matrix;
                //&dm[0].formated_output_e(5, "full");
                vk_upper_with_ri_v_use_dm_only_sync(&self.ri3fn_isdf, dm, spin_channel, scaling_factor)
            } else {
                let eigv = &self.eigenvectors;
                vk_upper_with_ri_v_sync(&self.ri3fn_isdf, eigv, &self.mol.num_elec, &self.occupation, 
                                        spin_channel, scaling_factor)
            }
        }
        

    }

    pub fn generate_vxc(&self, scaling_factor: f64) -> (f64, Vec<MatrixUpper<f64>>) {
        let num_basis = self.mol.num_basis;
        let num_state = self.mol.num_state;
        let num_auxbas = self.mol.num_auxbas;
        let npair = num_basis*(num_basis+1)/2;
        let spin_channel = self.mol.spin_channel;
        //let mut vxc: MatrixUpper<f64> = MatrixUpper::new(1,0.0f64);
        let mut vxc:Vec<MatrixUpper<f64>> = vec![MatrixUpper::empty();spin_channel];
        let mut exc_spin:Vec<f64> = vec![];
        let mut exc_total:f64 = 0.0;
        let mut vxc_mf:Vec<MatrixFull<f64>> = vec![MatrixFull::empty();spin_channel];
        let dm = &self.density_matrix;
        let mo = &self.eigenvectors;
        let occ = &self.occupation;
        let print_level = self.mol.ctrl.print_level;
        if let Some(grids) = &self.grids {
            let dt0 = utilities::init_timing();
            let funcs = self.mol.dfadef.scf_func_list(spin_channel);
            let (exc,mut vxc_ao) = crate::dft::xc_exc_vxc(&funcs, grids, spin_channel,dm, mo, occ, print_level);
            let dt1 = utilities::timing(&dt0, Some("Total vxc_ao time"));
            exc_spin = exc;
            if let Some(ao) = &grids.ao {
                // Evaluate the exchange-correlation energy
                //exc_total = izip!(grids.weights.iter(),exc.data.iter()).fold(0.0,|acc,(w,e)| {
                //    acc + w*e
                //});
                for i_spin in 0..spin_channel {
                    let vxc_mf_s = vxc_mf.get_mut(i_spin).unwrap();
                    *vxc_mf_s = MatrixFull::new([num_basis,num_basis],0.0f64);
                    let vxc_ao_s = vxc_ao.get(i_spin).unwrap();
                    _dgemm_full(ao, 'N', vxc_ao_s, 'T', vxc_mf_s, 1.0, 0.0);
                    //vxc_mf_s.lapack_dgemm(ao, vxc_ao_s, 'N', 'T', 1.0, 0.0);
                }
            }
            let dt2 = utilities::timing(&dt1, Some("From vxc_ao to vxc"));
        }


        let dt0 = utilities::init_timing();
        for i_spin in (0..spin_channel) {
            let mut vxc_s = vxc.get_mut(i_spin).unwrap();
            let mut vxc_mf_s = vxc_mf.get_mut(i_spin).unwrap();

            vxc_mf_s.symmetrize_half();
            //vxc_mf_s.formated_output(10, "full");
            *vxc_s = vxc_mf_s.to_matrixupper();
        }

        utilities::timing(&dt0, Some("symmetrize vxc"));

        exc_total = exc_spin.iter().sum();

        self.add_nlc_vv10(&mut exc_total, &mut vxc);


        if scaling_factor!=1.0f64 {
            exc_total *= scaling_factor;
            for i_spin in (0..spin_channel) {
                vxc[i_spin].data.par_iter_mut().for_each(|f| *f = *f*scaling_factor)
            }
        };

        (exc_total, vxc)

    }

    pub fn generate_vxc_rayon_dm_only(&self, scaling_factor: f64) -> ([f64;2], f64, Vec<MatrixUpper<f64>>) {
        //In this subroutine, we call the lapack dgemm in a rayon parallel environment.
        //In order to ensure the efficiency, we disable the openmp ability and re-open it in the end of subroutien
        let default_omp_num_threads = self.mol.ctrl.num_threads.unwrap();

        let num_basis = self.mol.num_basis;
        let num_state = self.mol.num_state;
        let num_auxbas = self.mol.num_auxbas;
        let npair = num_basis*(num_basis+1)/2;
        let spin_channel = self.mol.spin_channel;
        //let mut vxc: MatrixUpper<f64> = MatrixUpper::new(1,0.0f64);
        let mut vxc:Vec<MatrixUpper<f64>> = vec![MatrixUpper::empty();spin_channel];
        let mut exc_spin:Vec<f64> = vec![0.0;spin_channel];
        let mut total_elec = [0.0,0.0];
        let mut exc_total:f64 = 0.0;
        let mut vxc_mf:Vec<MatrixFull<f64>> = vec![MatrixFull::new([num_basis,num_basis],0.0);spin_channel];
        let dm = &self.density_matrix;
        let mo = &self.eigenvectors;
        let occ = &self.occupation;
        if let Some(grids) = &self.grids {
            let (sender, receiver) = channel();
            // Dynamic scheduling prototype: split the grid into ~multiples of the thread
            // count at batch granularity, ordered by descending estimated cost, and let
            // rayon's work stealing balance them. Static `parallel_balancing` gives each
            // thread one contiguous range whose cost varies with the batch AO-union size.
            let xc_work: Vec<std::ops::Range<usize>> = if std::env::var("REST_XC_DYNSCHED").is_ok() {
                let n_total = grids.parallel_balancing.last().map(|r| r.end).unwrap_or(0);
                let blk = grids.ao_compressed.as_ref().map(|a| a.blksize).unwrap_or(256);
                let nb = (n_total + blk - 1) / blk.max(1);
                let nt = default_omp_num_threads;
                let mult: usize = std::env::var("REST_XC_DYNSCHED_MULT").ok()
                    .and_then(|v| v.parse().ok()).filter(|&m| m > 0).unwrap_or(2);
                let nchunk = (nt * mult).min(nb).max(1);
                let per = (nb + nchunk - 1) / nchunk;
                let mut chunks: Vec<(f64, usize, usize)> = Vec::new();
                let mut c = 0usize;
                while c < nb {
                    let e = (c + per).min(nb);
                    let mut w = 0.0f64;
                    for ib in c..e {
                        let nact = grids.ao_compressed.as_ref()
                            .and_then(|a| a.batch_ao_map.get(ib))
                            .map(|m| m.len()).unwrap_or(blk) as f64;
                        w += nact + nact * nact / 1000.0;
                    }
                    chunks.push((w, c, e));
                    c = e;
                }
                chunks.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                chunks.iter().map(|&(_w, c0, e0)| {
                    (c0 * blk)..((e0 * blk).min(n_total))
                }).collect()
            } else {
                grids.parallel_balancing.clone()
            };
            xc_work.par_iter().for_each_with(sender,|s,range_grids| {
                omp_set_num_threads_wrapper(1);
                // change the return of xc_exc_vxc, directly return vxc_mat [num_basis, num_basis]
                //exc_spin = exc;
                let funcs = self.mol.dfadef.scf_func_list(spin_channel);
                let (exc, vxc_mf, total_elec) = crate::dft::xc_exc_vxc_slots_dm_only(&funcs, range_grids.clone(), grids, spin_channel,dm, mo, occ, self.mol.ctrl.print_level, self.mol.ctrl.vxc_screen_threshold);
                // let mut vxc_mf: Vec<MatrixFull<f64>> = vec![MatrixFull::new([num_basis,num_basis],0.0f64);spin_channel];;
                // if let Some(ao) = &grids.ao {
                //     for i_spin in 0..spin_channel {

                //         let vxc_mf_s = vxc_mf.get_mut(i_spin).unwrap();
                //         let vxc_ao_s = vxc_ao.get(i_spin).unwrap();
                //         rest_tensors::matrix::matrix_blas_lapack::_dgemm(
                //             ao,(0..num_basis, range_grids.clone()),'N',
                //             vxc_ao_s,(0..num_basis,0..range_grids.len()),'T',
                //             vxc_mf_s, (0..num_basis,0..num_basis),
                //             1.0,0.0);

                //         //vxc_mf_s.to_matrixfullslicemut().lapack_dgemm(
                //         //    &ao.to_matrixfullslice(), 
                //         //    &vxc_ao_s.to_matrixfullslice(),
                //         //    'N', 'T', 1.0, 0.0);
                //     }
                // }
                s.send((vxc_mf,exc,total_elec)).unwrap()
            });
            receiver.into_iter().for_each(|(vxc_mf_local,exc_local,loc_total_elec)| {
                vxc_mf.iter_mut().zip(vxc_mf_local.iter()).for_each(|(to_matr,from_matr)| {
                    to_matr.self_add(from_matr);
                });
                exc_spin.iter_mut().zip(exc_local.iter()).for_each(|(to_exc,from_exc)| {
                    *to_exc += from_exc
                });
                total_elec.iter_mut().zip(loc_total_elec.iter()).for_each(|(to_elec, from_elec)| {
                    *to_elec += from_elec

                })
            })
        }

        //if self.mol.ctrl.print_level>1 {
        //    if spin_channel==1 {
        //        println!("total electron number: {:16.8}", total_elec[0]);
        //    } else {
        //        println!("electron number in alpha-channel: {:12.8}", total_elec[0]);
        //        println!("electron number in beta-channel:  {:12.8}", total_elec[1]);
        //    }
        //}


        let direct_done = std::env::var("REST_XC_DIRECT").is_ok()
            && self.grids.as_ref().map_or(false, |g| g.ao_compressed.is_some());
        for i_spin in (0..spin_channel) {
            let mut vxc_s = vxc.get_mut(i_spin).unwrap();
            let mut vxc_mf_s = vxc_mf.get_mut(i_spin).unwrap();

            if direct_done {
                // the direct kernel wrote the upper triangle of (C + C^T)
                vxc_mf_s.self_multiple(0.5);
            } else {
                // fused 0.5*(A + A^T): no transposed copy, single pass
                vxc_mf_s.symmetrize_half();
            }
            *vxc_s = vxc_mf_s.to_matrixupper();
        }

        exc_total = exc_spin.iter().sum();


        if scaling_factor!=1.0f64 {
            exc_total *= scaling_factor;
            for i_spin in (0..spin_channel) {
                vxc[i_spin].data.par_iter_mut().for_each(|f| *f = *f*scaling_factor)
            }
        };

        omp_set_num_threads_wrapper(default_omp_num_threads);

        (total_elec, exc_total, vxc)

    }

    pub fn generate_vxc_mpi_rayon_dm_only(&self, scaling_factor: f64, mpi_operator: &Option<MPIOperator>) -> ([f64;2], f64, Vec<MatrixUpper<f64>>) {
        #[cfg(feature = "mpi")]
        let (total_elec, tot_exc, tot_xc) = if let Some(mpi_world) = mpi_operator {

            let world = &mpi_world.world;
            let my_rank = mpi_world.rank;

            let (mut total_elec, exc, mut vxc) = self.generate_vxc_rayon_dm_only(scaling_factor);

            let mut tot_exc = mpi_reduce(world, &[exc], 0, &SystemOperation::sum())[0];
            mpi_broadcast(&world, &mut tot_exc, 0);

            let mut tot_elec = mpi_reduce(world, &total_elec, 0, &SystemOperation::sum());
            total_elec.iter_mut().zip(tot_elec.iter()).for_each(|(to, from)| *to = *from);
            mpi_broadcast(&world, &mut total_elec, 0);

            //let mut tot_xc: Vec<MatrixUpper<f64>> = vec![MatrixUpper::empty(), MatrixUpper::empty()];
            for i_spin in 0..self.mol.spin_channel {
                let mut result= mpi_reduce(world, vxc[i_spin].data_ref().unwrap(), 0, &SystemOperation::sum());
                mpi_broadcast_vector(&world, &mut result, 0);

                let mut xc_spin = vxc.get_mut(i_spin).unwrap();
                //if mpi_world.rank==0 {
                    xc_spin.data = result;
                //} 
            } 

            (total_elec, tot_exc, vxc)

        } else {
            self.generate_vxc_rayon_dm_only(scaling_factor)
        };
        #[cfg(not(feature = "mpi"))]
        let (total_elec, tot_exc, tot_xc) = self.generate_vxc_rayon_dm_only(scaling_factor);

        let mut tot_exc = tot_exc;
        let mut tot_xc = tot_xc;
        self.add_nlc_vv10(&mut tot_exc, &mut tot_xc);

        if self.mol.spin_channel==1 {
            debug!("total electron number: {:16.8}", total_elec[0]);
        } else {
            debug!("electron number in alpha-channel: {:12.8}", total_elec[0]);
            debug!("electron number in beta-channel:  {:12.8}", total_elec[1]);
        }

        (total_elec, tot_exc, tot_xc)


    }

    pub fn generate_vxc_mpi_rayon(&self, scaling_factor: f64, mpi_operator: &Option<MPIOperator>) -> ([f64;2], f64, Vec<MatrixUpper<f64>>) {

        #[cfg(feature = "mpi")]
        let (total_elec, tot_exc, tot_xc) = if let Some(mpi_world) = mpi_operator {

            let world = &mpi_world.world;
            let my_rank = mpi_world.rank;

            let (mut total_elec, exc, mut vxc) = self.generate_vxc_rayon(scaling_factor);

            let mut tot_exc = mpi_reduce(world, &[exc], 0, &SystemOperation::sum())[0];
            mpi_broadcast(&world, &mut tot_exc, 0);

            let mut tot_elec = mpi_reduce(world, &total_elec, 0, &SystemOperation::sum());
            total_elec.iter_mut().zip(tot_elec.iter()).for_each(|(to, from)| *to = *from);
            mpi_broadcast(&world, &mut total_elec, 0);

            //let mut tot_xc: Vec<MatrixUpper<f64>> = vec![MatrixUpper::empty(), MatrixUpper::empty()];
            for i_spin in 0..self.mol.spin_channel {
                let mut result= mpi_reduce(world, vxc[i_spin].data_ref().unwrap(), 0, &SystemOperation::sum());
                // the vxc matrix must be identical on all ranks: reduce to root,
                // then broadcast back (otherwise non-root ranks keep only their
                // local-grid partial vxc and the Fock/semi-canonical quantities diverge)
                mpi_broadcast_vector(&world, &mut result, 0);

                let mut xc_spin = vxc.get_mut(i_spin).unwrap();
                xc_spin.data = result;
            } 

            (total_elec, tot_exc, vxc)

        } else {
            self.generate_vxc_rayon(scaling_factor)
        };
        #[cfg(not(feature = "mpi"))]
        let (total_elec, tot_exc, tot_xc) = self.generate_vxc_rayon(scaling_factor);

        let mut tot_exc = tot_exc;
        let mut tot_xc = tot_xc;
        self.add_nlc_vv10(&mut tot_exc, &mut tot_xc);

        if self.mol.spin_channel==1 {
            debug!("total electron number: {:16.8}", total_elec[0]);
        } else {
            debug!("electron number in alpha-channel: {:12.8}", total_elec[0]);
            debug!("electron number in beta-channel:  {:12.8}", total_elec[1]);
        }

        (total_elec, tot_exc, tot_xc)

    }


    pub fn generate_vxc_rayon(&self, scaling_factor: f64) -> ([f64;2], f64, Vec<MatrixUpper<f64>>) {
        //In this subroutine, we call the lapack dgemm in a rayon parallel environment.
        let default_omp_num_threads = self.mol.ctrl.num_threads.unwrap();

        let num_basis = self.mol.num_basis;
        let num_state = self.mol.num_state;
        let num_auxbas = self.mol.num_auxbas;
        let npair = num_basis*(num_basis+1)/2;
        let spin_channel = self.mol.spin_channel;
        //let mut vxc: MatrixUpper<f64> = MatrixUpper::new(1,0.0f64);
        let mut vxc:Vec<MatrixUpper<f64>> = vec![MatrixUpper::empty();spin_channel];
        let mut exc_spin:Vec<f64> = vec![0.0;spin_channel];
        let mut total_elec = [0.0,0.0];
        let mut exc_total:f64 = 0.0;
        let mut vxc_mf:Vec<MatrixFull<f64>> = vec![MatrixFull::new([num_basis,num_basis],0.0);spin_channel];
        let dm = &self.density_matrix;
        let mo = &self.eigenvectors;
        let occ = &self.occupation;
        if let Some(grids) = &self.grids {
            let _t_par = std::time::Instant::now();
            let (sender, receiver) = channel();
            grids.parallel_balancing.par_iter().for_each_with(sender,|s,range_grids| {

                // To ensure the efficiency, we disable the openmp ability of openblas within the parallel region
                omp_set_num_threads_wrapper(1);

                // change the return value of xc_exc_vxc by vxc_mat [num_basis, num_basis]
                //exc_spin = exc;
                let funcs = self.mol.dfadef.scf_func_list(spin_channel);
                let (exc, vxc_mf, total_elec) = crate::dft::xc_exc_vxc_slots(&funcs, range_grids.clone(), grids, spin_channel, dm, mo, occ, self.mol.ctrl.print_level, self.mol.ctrl.vxc_screen_threshold);
                // let mut vxc_mf: Vec<MatrixFull<f64>> = vec![MatrixFull::new([num_basis,num_basis],0.0f64);spin_channel];;
                // if let Some(ao) = &grids.ao {
                //     for i_spin in 0..spin_channel {

                //         let vxc_mf_s = vxc_mf.get_mut(i_spin).unwrap();
                //         let vxc_ao_s = vxc_ao.get(i_spin).unwrap();
                //         rest_tensors::matrix::matrix_blas_lapack::_dgemm(
                //             ao,(0..num_basis, range_grids.clone()),'N',
                //             vxc_ao_s,(0..num_basis,0..range_grids.len()),'T',
                //             vxc_mf_s, (0..num_basis,0..num_basis),
                //             1.0,0.0);

                //         //vxc_mf_s.to_matrixfullslicemut().lapack_dgemm(
                //         //    &ao.to_matrixfullslice(), 
                //         //    &vxc_ao_s.to_matrixfullslice(),
                //         //    'N', 'T', 1.0, 0.0);
                //     }
                // }
                s.send((vxc_mf,exc,total_elec)).unwrap()
            });
            let _t_red = std::time::Instant::now();
            let _par_elapsed = _t_par.elapsed().as_secs_f64();
            receiver.into_iter().for_each(|(vxc_mf_local,exc_local,loc_total_elec)| {
                vxc_mf.iter_mut().zip(vxc_mf_local.iter()).for_each(|(to_matr,from_matr)| {
                    to_matr.self_add(from_matr);
                });
                crate::dft::VXC_BUF_POOL.lock().unwrap().push(vxc_mf_local);
                exc_spin.iter_mut().zip(exc_local.iter()).for_each(|(to_exc,from_exc)| {
                    *to_exc += from_exc
                });
                total_elec.iter_mut().zip(loc_total_elec.iter()).for_each(|(to_elec, from_elec)| {
                    *to_elec += from_elec

                })
            });
            if std::env::var("REST_XC_TIME").is_ok() {
                eprintln!("[vxc-split] par {:.3}s | reduce {:.3}s", _par_elapsed, _t_red.elapsed().as_secs_f64());
            }
        }

        //if self.mol.ctrl.print_level>1 {
        //    if spin_channel==1 {
        //        println!("total electron number: {:16.8}", total_elec[0]);
        //    } else {
        //        println!("electron number in alpha-channel: {:12.8}", total_elec[0]);
        //        println!("electron number in beta-channel:  {:12.8}", total_elec[1]);
        //    }
        //}


        let direct_done = std::env::var("REST_XC_DIRECT").is_ok()
            && self.grids.as_ref().map_or(false, |g| g.ao_compressed.is_some());
        for i_spin in (0..spin_channel) {
            let mut vxc_s = vxc.get_mut(i_spin).unwrap();
            let mut vxc_mf_s = vxc_mf.get_mut(i_spin).unwrap();

            if direct_done {
                // the direct kernel wrote the upper triangle of (C + C^T)
                vxc_mf_s.self_multiple(0.5);
            } else {
                // fused 0.5*(A + A^T): no transposed copy, single pass
                vxc_mf_s.symmetrize_half();
            }
            *vxc_s = vxc_mf_s.to_matrixupper();
        }

        exc_total = exc_spin.iter().sum();


        if scaling_factor!=1.0f64 {
            exc_total *= scaling_factor;
            for i_spin in (0..spin_channel) {
                vxc[i_spin].data.par_iter_mut().for_each(|f| *f = *f*scaling_factor)
            }
        };

        omp_set_num_threads_wrapper(default_omp_num_threads);

        (total_elec,exc_total, vxc)

    }

    /// Whether a later stage of the job still contracts the decomposed ERI.
    ///
    /// The analytic gradients (`job_type = force`/`geom_opt`) and the analdrv tasks (Hessian,
    /// multipole, together with their post-SCF response objects) read `rimatr` after the SCF,
    /// so the RI3MO generation must not release it for those jobs. A single-point job does not.
    fn rimatr_needed_after_scf(&self) -> bool {
        matches!(&self.mol.ctrl.job_type, crate::ctrl_io::JobType::Force | crate::ctrl_io::JobType::GeomOpt)
            || !self.mol.ctrl.analdrv_tasks.is_empty()
    }

    pub fn generate_ri3mo_rayon(&mut self, row_range: std::ops::Range<usize>, col_range: std::ops::Range<usize>) {
        if let SCFType::ROHF = self.scftype { //in ROHF case, generate semi-canonical eigenvectors for post SCF calculations.
            self.semi_diagonalize_hamiltonian(); 
        }

        if let Some((ref ri3ao, ref basbas2baspair, ref baspar2basbas))= &mut self.rimatr {
            let mut ri3mo: Vec<(RIFull<f64>,std::ops::Range<usize>, std::ops::Range<usize>)> = vec![];
            for i_spin in 0..self.mol.spin_channel {
                let eigenvector = match self.scftype {
                    SCFType::ROHF => &self.semi_eigenvectors.as_ref().unwrap()[i_spin],
                    _ => &self.eigenvectors[i_spin],
                };
                ri3mo.push(
                    ao2mo_rayon(
                        eigenvector, ri3ao, 
                        row_range.clone(), 
                        col_range.clone(),
                        self.rimatr_pair_map.as_ref(),
                    ).unwrap()
                )
            }

            //if let Some(my_data)=&self.mol.mpi_data {
            //    //if my_data.rank == 0 {self.eigenvectors[0].formated_output(5, "full")};
            //    let (dd, col, row) = &ri3mo[0];
            //    let ff = dd.get_reducing_matrix(0).unwrap();
            //    ff.iter_columns_full().enumerate().for_each(|(i,x)| {
            //        println!("i: {}", i);
            //        println!("x: {:?}", &x);
            //    })
            //} else {
            //    //self.eigenvectors[0].formated_output(5, "full");
            //    let (dd, col, row) = &ri3mo[0];
            //    let ff = dd.get_reducing_matrix(0).unwrap();
            //    ff.iter_columns_full().enumerate().for_each(|(i,x)| {
            //        println!("i: {}", i);
            //        println!("x: {:?}", &x);
            //    })
            //};

            // deallocate the rimatr to save the memory, unless a later stage of this job
            // still contracts it (see `rimatr_needed_after_scf`)
            if !self.rimatr_needed_after_scf() {
                #[cfg(feature = "experimental-cuda-ri-k")]
                self.invalidate_cuda_ri_k_cache();
                self.rimatr = None;
            }
            self.ri3mo = Some(ri3mo);
        } else {
            // use rstsr::prelude::*;
            let mut ri3mo: Vec<(RIFull<f64>, std::ops::Range<usize>, std::ops::Range<usize>)> = vec![];
            let mut timerecords = TimeRecords::new();
            timerecords.new_item("ao2mo", "for the generation of RI3MO");
            match self.mol.spin_channel {
                1 => {
                    let eigenvectors = match self.scftype {
                        SCFType::ROHF => &self.semi_eigenvectors.as_ref().unwrap()[0],
                        _ => &self.eigenvectors[0],
                    };
                    let row_indices: Vec<usize> = row_range.clone().collect();
                    let col_indices: Vec<usize> = col_range.clone().collect();
                    let cderi = ri_jk::obtain_cderi_xvo_restricted(&self, &mut timerecords, Some(eigenvectors), Some(row_indices.as_slice()), Some(col_indices.as_slice()));
                    let shape = cderi.shape().to_vec().try_into().unwrap();
                    let data = cderi.into_shape(-1).into_raw();
                    let ri3ao = RIFull::from_vec(shape, data).unwrap();
                    ri3mo.push((ri3ao, row_range.clone(), col_range.clone()));
                },
                2 => {
                    let eigenvectors = match self.scftype {
                        SCFType::ROHF => [&self.semi_eigenvectors.as_ref().unwrap()[0], &self.semi_eigenvectors.as_ref().unwrap()[1]],
                        _ => [&self.eigenvectors[0], &self.eigenvectors[1]],
                    };
                    let row_indices: Vec<usize> = row_range.clone().collect();
                    let col_indices: Vec<usize> = col_range.clone().collect();
                    let cderi = ri_jk::obtain_cderi_xvo_unrestricted(
                        &self, &mut timerecords, Some(eigenvectors),
                        [Some(row_indices.as_slice()), Some(row_indices.as_slice())],
                        [Some(col_indices.as_slice()), Some(col_indices.as_slice())],
                    );

                    let [cderi_a, cderi_b] = cderi;
                    // handle alpha
                    let shape = cderi_a.shape().to_vec().try_into().unwrap();
                    let data = cderi_a.into_shape(-1).into_raw();
                    let ri3ao = RIFull::from_vec(shape, data).unwrap();
                    ri3mo.push((ri3ao, row_range.clone(), col_range.clone()));
                    // handle beta
                    let shape = cderi_b.shape().to_vec().try_into().unwrap();
                    let data = cderi_b.into_shape(-1).into_raw();
                    let ri3ao = RIFull::from_vec(shape, data).unwrap();
                    ri3mo.push((ri3ao, row_range.clone(), col_range.clone()));
                },
                _ => unreachable!()
            };
            self.ri3mo = Some(ri3mo);
        };
    }
    pub fn generate_ri3mo_rayon_for_multiple_times(&self, row_range: std::ops::Range<usize>, col_range: std::ops::Range<usize>)->Vec<(RIFull<f64>,std::ops::Range<usize>,std::ops::Range<usize>)> {

        let (mut ri3ao, mut basbas2baspair, mut baspar2basbas) =  if let Some((riao,basbas2baspair, baspar2basbas))=&self.rimatr {
            (riao,basbas2baspair, baspar2basbas)
        } else {
            panic!("rimatr should be initialized in the preparation of ri3mo");
        };
        self.ao2mo_from_rimatr(ri3ao, row_range, col_range)
    }

    /// MO transformation of the short-range (RSH) 3-center RI integrals, i.e.
    /// the same construction as `generate_ri3mo_rayon_for_multiple_times` but
    /// built from `rimatr_sr` (erfc(omega*r12)/r12 operator). Used by the RSH
    /// TDDFT response to assemble the short-range exchange contribution.
    pub fn generate_ri3mo_sr_rayon_for_multiple_times(&self, row_range: std::ops::Range<usize>, col_range: std::ops::Range<usize>)->Vec<(RIFull<f64>,std::ops::Range<usize>,std::ops::Range<usize>)> {

        let ri3ao = if let Some((riao, _basbas2baspair, _baspar2basbas))=&self.rimatr_sr {
            riao
        } else {
            panic!("rimatr_sr should be initialized for RSH post-HF calculations; \
                    it is built by prepare_necessary_integrals only for ri-symm in-core RI integrals");
        };
        self.ao2mo_from_rimatr(ri3ao, row_range, col_range)
    }

    fn ao2mo_from_rimatr(&self, ri3ao: &MatrixFull<f64>, row_range: std::ops::Range<usize>, col_range: std::ops::Range<usize>)->Vec<(RIFull<f64>,std::ops::Range<usize>,std::ops::Range<usize>)> {
        let mut ri3mo: Vec<(RIFull<f64>,std::ops::Range<usize>, std::ops::Range<usize>)> = vec![];
        for i_spin in 0..self.mol.spin_channel {
            let eigenvector = match self.scftype {
                SCFType::ROHF => &self.semi_eigenvectors.as_ref().unwrap()[i_spin],
                _ => &self.eigenvectors[i_spin],
            };
            ri3mo.push(
                // `rimatr` and `rimatr_sr` share the row map of the storage-level pruning, so the
                // same map addresses both. Without pruning the map is `None` and the kernel walks
                // the full packed pair space.
                ao2mo_rayon(
                    eigenvector, ri3ao,
                    row_range.clone(),
                    col_range.clone(),
                    self.rimatr_pair_map.as_ref(),
                ).unwrap()
            )
        }
        ri3mo
    }

    pub fn generate_ri3mo_bse(&self, row_range: std::ops::Range<usize>, col_range: std::ops::Range<usize>)
        -> Vec<(RIFull<f64>, std::ops::Range<usize>, std::ops::Range<usize>)> {

        // Use BSE-specific RI integrals for AO→MO transformation
        if let Some((ri3ao, basbas2baspar, baspar2basbas)) = &self.rimatr_bse {
            // Using symmetric format BSE RI integrals
            let mut ri3mo = vec![];
            for i_spin in 0..self.mol.spin_channel {
                let eigenvector = match self.scftype {
                    SCFType::ROHF => &self.semi_eigenvectors.as_ref().unwrap()[i_spin],
                    _ => &self.eigenvectors[i_spin],
                };

                // The BSE tensor is not part of the storage-level pruning (S2 keeps it full), so
                // this path always walks the packed pair space.
                let tmp_ri3mo = ao2mo_rayon(
                    eigenvector, ri3ao,
                    row_range.clone(),
                    col_range.clone(),
                    None,
                ).unwrap();
                ri3mo.push(tmp_ri3mo);
            }
            ri3mo
        } else {
            // If rimatr_bse is not available, fall back to regular integrals
            // This maintains backward compatibility
            panic!("BSE RI integrals (rimatr_bse) not initialized. Only symmetric RI format is supported for BSE.");
        }
    }

    pub fn generate_ri3mo_full_rayon(&mut self, row_range: std::ops::Range<usize>, col_range: std::ops::Range<usize>) {
        let (mut ri3ao, mut basbas2baspair, mut baspar2basbas) =  if let Some((riao,basbas2baspair, baspar2basbas))=&mut self.rimatr {
            (riao,basbas2baspair, baspar2basbas)
        } else {
            panic!("rimatr should be initialized in the preparation of ri3mo");
        };
        let mut ri3mo: Vec<(RIFull<f64>,std::ops::Range<usize>, std::ops::Range<usize>)> = vec![];
        for i_spin in 0..self.mol.spin_channel {
            let eigenvector = &self.eigenvectors[i_spin];
            ri3mo.push(
                ao2mo_rayon(
                    eigenvector, ri3ao, 
                    row_range.clone(), 
                    col_range.clone(),
                    self.rimatr_pair_map.as_ref(),
                ).unwrap()
            )
        }
        self.ri3mo_full = Some(ri3mo);
        #[cfg(feature = "experimental-cuda-ri-k")]
        self.invalidate_cuda_ri_k_cache();
        self.rimatr=None;

    }
    
    /// Generates J-matrix.
    /// 
    /// In function name:
    /// - `ri`: using RI-V method
    /// - `direct`: on-the-fly direct calculation
    /// 
    /// To activate this function, in the meantime when writing this function, in `ctrl.in`
    /// - specify `algorithm_j = ri-direct` or `algorithm_jk = ri-direct` to disable full storage of 3c-2e ERI (required);
    /// - specify `[ctrl]: max_memory` in MB for calculating `block_size` if not specified;
    fn generate_vj_ri_direct(&self, batch_size: Option<usize>) -> Vec<MatrixUpper<f64>> {
        let print_level = self.mol.ctrl.print_level;

        // compute batch_size
        let min_batch_size = 2 * rayon::current_num_threads();

        // estimate batch size based on available memory
        let nao = self.mol.num_basis;
        let naux = self.mol.num_auxbas;
        let nset = self.mol.spin_channel;
        let sys_info = sysinfo::System::new_all();
        let mem_avail = if self.mol.ctrl.use_isdf {
            self.mol.ctrl.max_memory.map(|max_memory| {
                max_memory
            })
        } else {
            self.mol.ctrl.max_memory.map(|max_memory| {
                max_memory - detect_used_memory_mb("proc")
            })
        };
        let mem_est = ri_jk::mem_estimate_vj_ri_direct(nao, naux, nset);
        let mut batch_size_estimate = calc_batch_size_from_mem_estimate::<f64>(&mem_est, mem_avail, None, true);

        // if estimated batch size is smaller than minimum, warn and set to minimum
        if batch_size_estimate < min_batch_size {
            warn!("in generate_vj_ri_direct, the estimated batch size ({batch_size_estimate}) is smaller than the minimum batch size ({min_batch_size}).");
            warn!("Setting batch size to {min_batch_size}. Memory could be insufficient.");
            batch_size_estimate = min_batch_size;
        }

        // if user specified batch size is smaller than minimum, warn and set to minimum
        let batch_size = if let Some(user_batch_size) = batch_size {
            if user_batch_size < min_batch_size {
                warn!("in generate_vj_ri_direct, the specified batch size ({user_batch_size}) is smaller than the minimum batch size ({min_batch_size}).");
                warn!("Setting batch size to {min_batch_size}.");
            }
            user_batch_size.max(min_batch_size)
        } else {
            batch_size_estimate
        };
        handle_memory_exceed(mem_est.estimate_mem::<f64>(batch_size), mem_avail, self.mol.ctrl.abort_on_mem_exceed);

        // batch size info output
        info!("in generate_vj_ri_direct, available memory: {:.2} MB", mem_avail.unwrap_or(f64::INFINITY));
        info!("in generate_vj_ri_direct, batch size      : {batch_size}");
        info!("in generate_vj_ri_direct, memory estimation");
        if print_level > 0 {
            mem_est.print_with_dtype::<f64>();
        }

        // compute vj only for specified spin channels
        let dms = &self.density_matrix[0..self.mol.spin_channel];
        let mol_obj = &self.mol;
        let mut vjs = ri_jk::generate_vj_ri_direct(dms, mol_obj, batch_size);

        // complete `vjs` if the spin channel is 1 (restricted, spin-unpolarized)
        if self.mol.spin_channel == 1 {
            vjs.push(MatrixUpper::new(1, 0.0f64));
        }

        vjs
    }

    /// Generate Coulomb (J) matrices using the Schwartz-screened RI-J algorithm
    /// (`algorithm_j = ri-schwartz`). The per-geometry engine is built in
    /// `prepare_necessary_integrals`. This path is not MPI-parallel (single-node).
    fn generate_vj_ri_schwartz(&self) -> Vec<MatrixUpper<f64>> {
        let engine = self.schwartz_rij_engine.as_ref().expect(
            "Schwartz-screened RI-J engine is not built; the SCF object was not prepared with algorithm_j = ri-schwartz.",
        );

        debug!("Entering Schwartz-screened RI-J algorithm ({} shell pairs).", engine.pairs.pairs.len());

        // compute vj only for specified spin channels
        let dms = &self.density_matrix[0..self.mol.spin_channel];
        let mut vjs = ri_jk::generate_vj_ri_schwartz(engine, dms);

        // complete `vjs` if the spin channel is 1 (restricted, spin-unpolarized)
        if self.mol.spin_channel == 1 {
            vjs.push(MatrixUpper::new(1, 0.0f64));
        }

        vjs
    }

    fn generate_vk_ri_direct(&self, scaling_factor: f64, use_dm_only: bool, batch_size: Option<usize>, omega: Option<f64>) -> Vec<MatrixUpper<f64>> {
        let print_level = self.mol.ctrl.print_level;

        // compute batch_size
        let min_batch_size = 2 * rayon::current_num_threads();
        
        // estimate batch size based on available memory
        let nao = self.mol.num_basis;
        let naux = self.mol.num_auxbas;
        let nset = self.mol.spin_channel;
        let nocc_max = self.occupation.iter().map(|occ_s| occ_s.iter().filter(|&&x| x > f64::EPSILON).count()).max().unwrap_or(0);
        let sys_info = sysinfo::System::new_all();
        let mem_avail = self.mol.ctrl.max_memory.map(|max_memory| {
            max_memory - detect_used_memory_mb("proc")
        });
        let mem_est_direct = ri_jk::mem_estimate_vk_ri_direct_dm(nao, naux, nset);
        let mem_est_semi = ri_jk::mem_estimate_vk_ri_semi_direct_coeff(nao, naux, nocc_max, nset);
        let batch_size_estimate_direct = calc_batch_size_from_mem_estimate::<f64>(&mem_est_direct, mem_avail, None, true);
        let batch_size_estimate_semi = calc_batch_size_from_mem_estimate::<f64>(&mem_est_semi, mem_avail, None, true);

        // prefer semi-direct if possible
        let (alg_semi, mut batch_size_estimate) = if !use_dm_only && batch_size_estimate_semi >= min_batch_size {
            debug!("in generate_vk_ri_direct_dm, using semi-direct algorithm for vk computation.");
            (true, batch_size_estimate_semi)
        } else {
            debug!("in generate_vk_ri_direct_dm, using direct algorithm for vk computation.");
            (false, batch_size_estimate_direct)
        };

        // if estimated batch size is smaller than minimum, warn and set to minimum
        if batch_size_estimate < min_batch_size {
            warn!("in generate_vk_ri_direct_dm, the estimated batch size ({batch_size_estimate}) is smaller than the minimum batch size ({min_batch_size}).");
            warn!("Setting batch size to {min_batch_size}. Memory could be insufficient.");
            batch_size_estimate = min_batch_size
        }

        // if user specified batch size is smaller than minimum, warn and set to minimum
        let batch_size = if let Some(user_batch_size) = batch_size {
            if user_batch_size < min_batch_size {
                warn!("in generate_vk_ri_direct_dm, the specified batch size ({user_batch_size}) is smaller than the minimum batch size ({min_batch_size}).");
                warn!("Setting batch size to {min_batch_size}.");
            }
            user_batch_size.max(min_batch_size)
        } else {
            batch_size_estimate
        };
        let mem_est = if alg_semi { &mem_est_semi } else { &mem_est_direct };
        handle_memory_exceed(mem_est.estimate_mem::<f64>(batch_size), mem_avail, self.mol.ctrl.abort_on_mem_exceed);

        // info output
        debug!("in generate_vk_ri_direct_dm, available memory: {:.2} MB", mem_avail.unwrap_or(f64::INFINITY));
        debug!("in generate_vk_ri_direct_dm, batch size      : {batch_size}");
        debug!("in generate_vk_ri_direct_dm, memory estimation");
        if print_level > 1 {
            mem_est.print_with_dtype::<f64>();
        }

        // compute vk only for specified spin channels
        let mut vks = if alg_semi {
            // we assume copying molecular coefficients is cheap operation, to avoid lifetime issues
            let mut mo_coeff = self.eigenvectors[0..self.mol.spin_channel].iter().cloned().collect::<Vec<_>>();
            let mo_occ = &self.occupation[0..self.mol.spin_channel];
            let mol_obj = &self.mol;
            // special case for ROHF: copy alpha mo_coeff to beta (ROHF only store the alpha channel)
            match self.scftype {
                SCFType::ROHF => mo_coeff[1] = self.eigenvectors[0].clone(),
                _ => {}
            };
            let mo_coeff = &mo_coeff;
            ri_jk::generate_vk_ri_semi_direct_coeff(scaling_factor, mo_coeff, mo_occ, mol_obj, omega, batch_size)
        } else {
            let dms = &self.density_matrix[0..self.mol.spin_channel];
            let mol_obj = &self.mol;
            ri_jk::generate_vk_ri_direct_dm(scaling_factor, dms, mol_obj, omega, batch_size)
        };

        // complete `vks` if the spin channel is 1 (restricted, spin-unpolarized)
        if self.mol.spin_channel == 1 {
            vks.push(MatrixUpper::new(1, 0.0f64));
        }

        vks
    }
}

/// Applies a projection operator to a given matrix. Specifically, it calculates the
/// product \( a^T \cdot b \cdot c \), where \( a \), \( b \), and \( c \) are input matrices.
///
/// # Arguments
/// * `a` - The first matrix (used as a transpose in the calculation).
/// * `b` - The second matrix.
/// * `c` - The third matrix.
/// * `size` - The size of the matrices.
///
/// # Returns
/// A new matrix that represents the result of \( a^T \cdot b \cdot c \).
///
/// # Example
///
/// ```text
/// let a = MatrixFull::new([size, size], ...);
/// let b = MatrixFull::new([size, size], ...);
/// let c = MatrixFull::new([size, size], ...);
/// let result = apply_projection_operator(&a, &b, &c);
/// ```
///
/// (Illustrative; build the matrices with concrete values before running.)
pub fn apply_projection_operator(a: &MatrixFull<f64>, b: &MatrixFull<f64>, c: &MatrixFull<f64>) -> MatrixFull<f64> {
    // Temporary matrix to store intermediate result of a^T * b
    let mut temp: MatrixFull<f64> = MatrixFull::new([a.size[1], b.size[1]], 0.0);
    
    // First multiplication: a^T * b
    _dgemm_full(a, 'T', b,  'N', &mut temp, 1.0, 0.0);
    
    // Second multiplication: (a^T * b) * c
    let mut final_result: MatrixFull<f64> = MatrixFull::new([a.size[1], c.size[1]], 0.0);
    _dgemm_full(&temp, 'N', c, 'N', &mut final_result, 1.0, 0.0);
    
    final_result
}

pub fn apply_guess_mix(scf_data: &mut SCF) {
    for (i_spin, &theta_deg) in scf_data.mol.ctrl.guess_mix_theta_deg.iter().enumerate() {
        if theta_deg < 0.0 || theta_deg > 45.0 {
            println!(
                "WARNING: theta for spin {} = {:.1}° is outside the recommended range (0°–45°); mixing may be ineffective or unstable.",
                i_spin, theta_deg
            );
        }

        let (cos_theta, sin_theta) = {
            let rad = theta_deg.to_radians();
            (rad.cos(), rad.sin())
        };

        let homo = scf_data.homo[i_spin];
        let lumo = scf_data.lumo[i_spin];
        let eigenvector_mut = scf_data.eigenvectors.get_mut(i_spin).unwrap();
        let homo_vec: Vec<f64> = eigenvector_mut.iter_column(homo).cloned().collect();
        let lumo_vec: Vec<f64> = eigenvector_mut.iter_column(lumo).cloned().collect();

        let (mixed_homo_vec, mixed_lumo_vec) = if i_spin == 0 {(
            homo_vec.iter().zip(&lumo_vec).map(|(h, l)| cos_theta * h + sin_theta * l).collect::<Vec<f64>>(),
            homo_vec.iter().zip(&lumo_vec).map(|(h, l)| -sin_theta * h + cos_theta * l).collect::<Vec<f64>>(),
        )} else {(
            homo_vec.iter().zip(&lumo_vec).map(|(h, l)| cos_theta * h - sin_theta * l).collect::<Vec<f64>>(),
            homo_vec.iter().zip(&lumo_vec).map(|(h, l)| sin_theta * h + cos_theta * l).collect::<Vec<f64>>(),
        )};

        for (val, slot) in mixed_homo_vec.iter().zip(eigenvector_mut.iter_column_mut(homo)) {
            *slot = *val;
        }
        for (val, slot) in mixed_lumo_vec.iter().zip(eigenvector_mut.iter_column_mut(lumo)) {
            *slot = *val;
        }
    }
}


/// return the occupation range and virtual range for the preparation of ri3mo;
pub fn determine_ri3mo_size_for_pt2_and_rpa(scf_data: &SCF) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
    let num_state = scf_data.mol.num_state;
    let mut homo = 0_usize;
    let mut lumo = num_state;
    let start_mo = scf_data.mol.start_mo;

    for i_spin in 0..scf_data.mol.spin_channel {

        let i_homo = scf_data.homo.get(i_spin).unwrap().clone();
        let i_lumo = scf_data.lumo.get(i_spin).unwrap().clone();

        homo = homo.max(i_homo);
        lumo = lumo.min(i_lumo);
    }

    (start_mo..homo+1, lumo..num_state)
}


pub fn generate_ri3mo_rayon_for_pt2_and_rpa(scf_data: &mut SCF) {
    use crate::post_scf_analysis::{split_indices_by_spin_occ, format_indices};

    let (occ_range, vir_range) = determine_ri3mo_size_for_pt2_and_rpa(&scf_data);
    if scf_data.mol.ctrl.print_level>1 {
        //println!("generate RI3MO only for occ_range:{:?}, vir_range:{:?}", &occ_range, &vir_range);
        let spin_orb_indices = split_indices_by_spin_occ(&scf_data.occupation, 0.5);
        let (alpha_occ, alpha_vir) = &spin_orb_indices[0];
        debug!("Occupied orbitals (alpha): {}", format_indices(alpha_occ));
        debug!("Virtual orbitals (alpha): {}", format_indices(alpha_vir));
        if matches!(scf_data.scftype, SCFType::UHF | SCFType::ROHF) {
            let (beta_occ,  beta_vir)  = &spin_orb_indices[1];
            debug!("Occupied orbitals (beta): {}", format_indices(beta_occ));
            debug!("Virtual orbitals (beta): {}", format_indices(beta_vir));
        }
    };
    scf_data.generate_ri3mo_rayon(vir_range, occ_range);
    debug!("Finish the RI3MO generation");
}


// vj, vk without dependency on SCF struct
//
pub fn vj_upper_with_ri_v(
                    ri3fn: &Option<RIFull<f64>>,
                    dm: &Vec<MatrixFull<f64>>, 
                    spin_channel: usize, scaling_factor: f64)  -> Vec<MatrixUpper<f64>> {
    
    let mut vj: Vec<MatrixUpper<f64>> = vec![MatrixUpper::new(1,0.0f64),MatrixUpper::new(1,0.0f64)];
    if let Some(ri3fn) = ri3fn {
        let num_basis = ri3fn.size[0];
        let num_auxbas = ri3fn.size[2];
        let npair = num_basis*(num_basis+1)/2;
        for i_spin in (0..spin_channel) {
            //let mut tmp_mu = vec![0.0f64;num_auxbas];
            let mut vj_spin = &mut vj[i_spin];
            *vj_spin = MatrixUpper::new(npair,0.0f64);
            ri3fn.iter_auxbas(0..num_auxbas).unwrap().enumerate().for_each(|(i,m)| {
                //prepare \sum_{kl}D_{kl}*M_{kl}^{\mu}
                let tmp_mu =
                    m.chunks_exact(num_basis).zip(dm[i_spin].data.chunks_exact(num_basis))
                        .fold(0.0_f64,|acc, (m,d)| {
                            acc + m.iter().zip(d.iter()).map(|value| value.0*value.1).sum::<f64>()
                        });
                // filter out the upper part of  M_{ij}^{\mu}
                let m_ij_upper = m.iter().enumerate().filter(|(i,v)| i%num_basis<=i/num_basis)
                    .map(|(i,v)| v );

                // fill vj[i_spin] with the contribution from the given {\mu}:
                //
                // M_{ij}^{\mu}*(\sum_{kl}D_{kl}*M_{kl}^{\mu})
                //
                vj_spin.data.iter_mut().zip(m_ij_upper)
                    .for_each(|value| *value.0 += *value.1*tmp_mu); 
            });
        }
    };

    if scaling_factor!=1.0f64 {
        for i_spin in (0..spin_channel) {
            vj[i_spin].data.iter_mut().for_each(|f| *f = *f*scaling_factor)
        }
    };
    vj
}
pub fn vj_upper_with_ri_v_sync(
                ri3fn: &Option<RIFull<f64>>,
                dm: &Vec<MatrixFull<f64>>, 
                spin_channel: usize, scaling_factor: f64)  -> Vec<MatrixUpper<f64>> {
    let mut vj: Vec<MatrixUpper<f64>> = vec![MatrixUpper::new(1,0.0f64),MatrixUpper::new(1,0.0f64)];
    //// In this subroutine, we call the lapack dgemm in a rayon parallel environment.
    //// In order to ensure the efficiency, we disable the openmp ability and re-open it in the end of subroutien
    //let default_omp_num_threads = unsafe {openblas_get_num_threads()};
    //unsafe{openblas_set_num_threads(1)};
    

    if let Some(ri3fn) = ri3fn {
    let num_basis = ri3fn.size[0];
    let num_auxbas = ri3fn.size[2];
    let npair = num_basis*(num_basis+1)/2;
        for i_spin in (0..spin_channel) {
            //let mut tmp_mu = vec![0.0f64;num_auxbas];
            let mut vj_spin = &mut vj[i_spin];
            *vj_spin = MatrixUpper::new(npair,0.0f64);

            let (sender, receiver) = channel();
            ri3fn.par_iter_auxbas(0..num_auxbas).unwrap().enumerate().for_each_with(sender, |s, (i,m)| {
                //prepare \sum_{kl}D_{kl}*M_{kl}^{\mu} for each \mu -> tmp_mu
                let tmp_mu =
                    m.chunks_exact(num_basis).zip(dm[i_spin].data.chunks_exact(num_basis))
                        .fold(0.0_f64,|acc, (m,d)| {
                            acc + m.iter().zip(d.iter()).map(|value| value.0*value.1).sum::<f64>()
                        });
                // filter out the upper part (ij pair) of M_{ij}^{\mu} for each \mu -> m_ij_upper
                let m_ij_upper = m.iter().enumerate().filter(|(i,v)| i%num_basis<=i/num_basis)
                    .map(|(i,v)| v.clone() ).collect_vec();
                s.send((m_ij_upper,tmp_mu)).unwrap();
            });
            // fill vj[i_spin] with the contribution from the given {\mu}:
            //
            // M_{ij}^{\mu}*(\sum_{kl}D_{kl}*M_{kl}^{\mu})
            //
            receiver.iter().for_each(|(m_ij_upper, tmp_mu)| {
                vj_spin.data.iter_mut().zip(m_ij_upper.iter())
                    .for_each(|value| *value.0 += *value.1*tmp_mu); 
            });


            //vj_spin.data.par_iter_mut().zip(m_ij_upper.par_iter())
            //    .for_each(|value| *value.0 += *value.1*tmp_mu); 
        }
    };

    if scaling_factor!=1.0f64 {
        for i_spin in (0..spin_channel) {
            vj[i_spin].data.par_iter_mut().for_each(|f| *f = *f*scaling_factor)
        }
    };

    //// reuse the default omp_num_threads setting
    //unsafe{openblas_set_num_threads(default_omp_num_threads)};

    vj
}

pub fn vj_upper_with_rimatr_sync_mpi(
                ri3fn: &Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
                dm: &Vec<MatrixFull<f64>>, 
                spin_channel: usize, scaling_factor: f64,
                mpi_operator: &Option<MPIOperator>)  -> Vec<MatrixUpper<f64>> {
    #[cfg(feature = "mpi")]
    if let Some(mpi_op) = &mpi_operator {
        let mut vj_vec = vj_upper_with_rimatr_sync(ri3fn, dm, spin_channel, scaling_factor);
        for i_spin in 0..spin_channel {
            let vj = &mut vj_vec[i_spin];
            let mut tot_vj = mpi_reduce(&mpi_op.world, vj.data_ref().unwrap(), 0, &SystemOperation::sum());
            mpi_broadcast_vector(&mpi_op.world, &mut tot_vj, 0);
            //if mpi_op.rank == 0 {
                vj.data = tot_vj;
            //}
        }
        vj_vec
    } else
    {
        vj_upper_with_rimatr_sync(ri3fn, dm, spin_channel, scaling_factor)
    }
    #[cfg(not(feature = "mpi"))]
    { vj_upper_with_rimatr_sync(ri3fn, dm, spin_channel, scaling_factor) }
}

/// Reduced occupied orbitals of one spin channel: `C_occ sqrt(occ)` on the full AO space, or
/// `None` when the spin channel carries no electron. Shared by the screened K kernel and by its
/// screening scale.
fn reduced_occupied_orbitals(
                eigv: &[MatrixFull<f64>;2],
                num_elec: &[f64;3], occupation: &[Vec<f64>;2],
                i_spin: usize) -> Option<MatrixFull<f64>> {
    let num_basis = eigv[0].size()[0];
    let eigv_s = if !eigv[i_spin].data.is_empty() {
        &eigv[i_spin]
    } else { // use the eigv[0] again for ROHF case.
        &eigv[0]
    };
    let elec_spin = num_elec[i_spin+1].ceil() as usize;
    let nw = if elec_spin == 0 {0} else {occupied_orbital_count(&occupation[i_spin])};
    if nw == 0 {
        return None;
    }
    let mut tmp_mat = MatrixFull::new([num_basis,nw],0.0_f64);
    tmp_mat.data.iter_mut().zip(eigv_s.iter_submatrix(0..num_basis,0..nw))
        .for_each(|value| {*value.0 = *value.1});
    let occ_s = &occupation[i_spin][0..nw];
    tmp_mat.data.par_chunks_exact_mut(tmp_mat.size[0]).zip(occ_s.par_iter()).for_each(|(to_value, from_value)| {
            to_value.iter_mut().for_each(|to_value| {*to_value = *to_value*from_value.sqrt()});
    });
    Some(tmp_mat)
}

/// Screening scales of the J kernels: `[max_p |w_p| q_p, max_p q_p]` over the **stored** rows of
/// the pruning map, maximized over the spin channels so that every spin (and every MPI rank,
/// after the reduction of the caller) keeps the same row set.
pub fn vj_screen_scales(
                map: &ri_jk::PairMap,
                dm: &Vec<MatrixFull<f64>>,
                spin_channel: usize) -> [f64; 2] {
    let mut scales = [0.0_f64, ri_jk::geometric_scale(map)];
    for i_spin in 0..spin_channel {
        scales[0] = scales[0].max(ri_jk::j_density_scale(map, &dm[i_spin]));
    }
    scales
}

/// Screening scale of the K kernels: `max_p q_p max(W_mu, W_nu)` over the stored rows, maximized
/// over the spin channels.
pub fn vk_screen_scale(
                map: &ri_jk::PairMap,
                eigv: &[MatrixFull<f64>;2],
                num_elec: &[f64;3], occupation: &[Vec<f64>;2],
                spin_channel: usize) -> f64 {
    let mut scale = 0.0_f64;
    for i_spin in 0..spin_channel {
        if let Some(tmp_mat) = reduced_occupied_orbitals(eigv, num_elec, occupation, i_spin) {
            let w_ao = ri_jk::orbital_weights(&tmp_mat);
            scale = scale.max(ri_jk::orbital_scale(map, &w_ao));
        }
    }
    scale
}

/// Coulomb matrix J with AO-pair screening of the storage-level pruned in-core RI tensor, at the
/// given screening scales.
///
/// See [`ri_jk::get_vj_pair_screened`] for the screening criteria. `map` is the pruning map that
/// describes the stored rows; the kernel already returns the **full** packed pair space, so the
/// result keeps the shape of the unpruned tensor and the caller assembles the Fock matrix with the
/// unmodified `basbas2baspar`. A `None` map (or tensor) leaves the output empty, which the
/// callers avoid by dispatching on the map first.
pub fn vj_upper_with_rimatr_screened_scales(
                ri3fn: &Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
                map: &Option<ri_jk::PairMap>,
                dm: &Vec<MatrixFull<f64>>,
                spin_channel: usize, scaling_factor: f64, threshold: f64,
                scales: [f64;2])  -> Vec<MatrixUpper<f64>> {
    let mut vj: Vec<MatrixUpper<f64>> = vec![MatrixUpper::new(1,0.0f64),MatrixUpper::new(1,0.0f64)];
    if let (Some((ri3fn,basbas2baspar,_)), Some(map)) = (ri3fn, map) {
        for i_spin in 0..spin_channel {
            let j_data = ri_jk::get_vj_pair_screened(
                ri3fn, map, basbas2baspar, &dm[i_spin], threshold, scales[0], scales[1]);
            vj[i_spin] = MatrixUpper::from_vec(map.num_baspar_full(), j_data).unwrap();
        }
    }

    if scaling_factor!=1.0f64 {
        for i_spin in 0..spin_channel {
            vj[i_spin].data.par_iter_mut().for_each(|f| *f = *f*scaling_factor)
        }
    };
    vj
}

/// Coulomb matrix J with AO-pair screening of the storage-level pruned in-core RI tensor.
///
/// See [`ri_jk::get_vj_pair_screened`] for the screening criteria. `map` is the pruning map of
/// the stored rows; a `None` map or tensor yields zeros, and a non-positive threshold keeps every
/// stored row.
pub fn vj_upper_with_rimatr_screened(
                ri3fn: &Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
                map: &Option<ri_jk::PairMap>,
                dm: &Vec<MatrixFull<f64>>,
                spin_channel: usize, scaling_factor: f64, threshold: f64)  -> Vec<MatrixUpper<f64>> {
    let scales = match map {
        Some(map) => vj_screen_scales(map, dm, spin_channel),
        None => [0.0, 0.0],
    };
    vj_upper_with_rimatr_screened_scales(ri3fn, map, dm, spin_channel, scaling_factor, threshold, scales)
}

pub fn vj_upper_with_rimatr_screened_mpi(
                ri3fn: &Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
                map: &Option<ri_jk::PairMap>,
                dm: &Vec<MatrixFull<f64>>,
                spin_channel: usize, scaling_factor: f64, threshold: f64,
                mpi_operator: &Option<MPIOperator>)  -> Vec<MatrixUpper<f64>> {
    #[cfg(feature = "mpi")]
    if let Some(mpi_op) = &mpi_operator {
        // the auxiliary axis is distributed over the ranks, so the screening scales must be
        // global: otherwise every rank would keep a different row set and the reduced J would
        // miss the contributions the other ranks dropped
        let scales = match map {
            Some(map) => {
                let local = vj_screen_scales(map, dm, spin_channel);
                let mut global = mpi_reduce(&mpi_op.world, &local, 0, &SystemOperation::max());
                mpi_broadcast_vector(&mpi_op.world, &mut global, 0);
                [global[0], global[1]]
            },
            None => [0.0, 0.0],
        };
        let mut vj_vec = vj_upper_with_rimatr_screened_scales(
            ri3fn, map, dm, spin_channel, scaling_factor, threshold, scales);
        for i_spin in 0..spin_channel {
            let vj = &mut vj_vec[i_spin];
            let mut tot_vj = mpi_reduce(&mpi_op.world, vj.data_ref().unwrap(), 0, &SystemOperation::sum());
            mpi_broadcast_vector(&mpi_op.world, &mut tot_vj, 0);
            vj.data = tot_vj;
        }
        vj_vec
    } else
    {
        vj_upper_with_rimatr_screened(ri3fn, map, dm, spin_channel, scaling_factor, threshold)
    }
    #[cfg(not(feature = "mpi"))]
    { vj_upper_with_rimatr_screened(ri3fn, map, dm, spin_channel, scaling_factor, threshold) }
}


pub fn vj_upper_with_rimatr_sync(
                ri3fn: &Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
                dm: &Vec<MatrixFull<f64>>, 
                spin_channel: usize, scaling_factor: f64)  -> Vec<MatrixUpper<f64>> {
    vj_upper_with_rimatr_sync_v02(ri3fn,dm,spin_channel,scaling_factor)
}

pub fn vj_upper_with_rimatr_sync_v01(
                ri3fn: &Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
                dm: &Vec<MatrixFull<f64>>, 
                spin_channel: usize, scaling_factor: f64)  -> Vec<MatrixUpper<f64>> {
    let mut vj: Vec<MatrixUpper<f64>> = vec![MatrixUpper::new(1,0.0f64),MatrixUpper::new(1,0.0f64)];
    //// In this subroutine, we call the lapack dgemm in a rayon parallel environment.
    //// In order to ensure the efficiency, we disable the openmp ability and re-open it in the end of subroutien
    //let default_omp_num_threads = unsafe {openblas_get_num_threads()};
    //unsafe{openblas_set_num_threads(1)};
    
    if let Some((ri3fn,basbas2baspar,baspar2basbas)) = ri3fn {
        let num_basis = basbas2baspar.size[0];
        let num_baspar = ri3fn.size[0];
        let num_auxbas = ri3fn.size[1];
        //let npair = num_basis*(num_basis+1)/2;
        for i_spin in (0..spin_channel) {
            //let mut tmp_mu = vec![0.0f64;num_auxbas];
            let mut vj_spin = &mut vj[i_spin];
            *vj_spin = MatrixUpper::new(num_baspar,0.0f64);
            let dm_s = &dm[i_spin];

            let (sender, receiver) = channel();
            ri3fn.par_iter_columns_full().enumerate().for_each_with(sender, |s, (i,m)| {
                //prepare \sum_{kl}D_{kl}*M_{kl}^{\mu} for each \mu -> tmp_mu
                let riupper = MatrixUpperSlice::from_vec(m);
                let mut tmp_mu =
                    m.iter().zip(dm_s.iter_matrixupper().unwrap()).fold(0.0_f64, |acc,(m,d)| {
                        acc + *m * (*d)
                    });
                //let diagonal_term = riupper.get_diagonal_terms().unwrap()
                //    .iter().zip(dm[i_spin].iter_diagonal().unwrap()).fold(0.0f64, |acc, (v1,v2)| {
                //        acc + *v1*v2
                //});
                let diagonal_term = riupper.iter_diagonal()
                    .zip(dm[i_spin].iter_diagonal().unwrap()).fold(0.0f64, |acc, (v1,v2)| {
                        acc + *v1*v2
                });

                tmp_mu = 2.0_f64*tmp_mu - diagonal_term;

                let m_ij_upper = m.iter().map(|v| *v*tmp_mu).collect_vec();
                s.send(m_ij_upper).unwrap();
            });
            // fill vj[i_spin] with the contribution from the given {\mu}:
            //
            // M_{ij}^{\mu}*(\sum_{kl}D_{kl}*M_{kl}^{\mu})
            //
            receiver.iter().for_each(|(m_ij_upper)| {
                vj_spin.data.iter_mut().zip(m_ij_upper.iter())
                    .for_each(|value| *value.0 += *value.1); 
            });


            //vj_spin.data.par_iter_mut().zip(m_ij_upper.par_iter())
            //    .for_each(|value| *value.0 += *value.1*tmp_mu); 
        }
    };

    if scaling_factor!=1.0f64 {
        for i_spin in (0..spin_channel) {
            vj[i_spin].data.par_iter_mut().for_each(|f| *f = *f*scaling_factor)
        }
    };

    //// reuse the default omp_num_threads setting
    //unsafe{openblas_set_num_threads(default_omp_num_threads)};
    //vj[0].formated_output(5, "full");

    vj
}

pub fn vj_upper_with_rimatr_sync_v02(
                ri3fn: &Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
                dm: &Vec<MatrixFull<f64>>, 
                spin_channel: usize, scaling_factor: f64)  -> Vec<MatrixUpper<f64>> {

    //let default_omp_num_threads = omp_get_num_threads_wrapper();

    let mut vj: Vec<MatrixUpper<f64>> = vec![MatrixUpper::new(1,0.0f64),MatrixUpper::new(1,0.0f64)];
    if let Some((ri3fn,basbas2baspar,baspar2basbas)) = ri3fn {
        let num_basis = basbas2baspar.size[0];
        let num_baspar = ri3fn.size[0];
        let num_auxbas = ri3fn.size[1];
        for i_spin in (0..spin_channel) {
            //let mut tmp_mu = vec![0.0f64;num_auxbas];
            let mut vj_spin = &mut vj[i_spin];
            *vj_spin = MatrixUpper::new(num_baspar,0.0f64);
            //let mut dm_s = dm[i_spin].clone();
            //dm_s.iter_diagonal_mut().unwrap().for_each(|x| *x = *x/2.0);

            let mut dm_s_upper = MatrixUpper::from_vec(num_baspar,dm[i_spin].iter_matrixupper().unwrap().map(|x| *x).collect_vec()).unwrap();
            dm_s_upper.iter_diagonal_mut().for_each(|x| {*x = *x/2.0});

            // ---- rayon parallel contractions (replacing single-threaded BLAS dgemv) ------
            // The tensor is [533133, 11642] = 49.6 GB. Two dgemv calls each stream the
            // entire tensor (99.2 GB total memory traffic). BLAS dgemv on the OpenMP
            // build achieves ~13 GB/s effective bandwidth (~7.7s); rayon over columns
            // with each thread reading contiguous column blocks reaches node bandwidth
            // (~1.7-2.0s, 4x speedup). Same pattern as the PCM cderi contractions.
            let ri_data = &ri3fn.data[..];
            let nrow = num_baspar;
            let ncols = num_auxbas;
            let dm_packed = &dm_s_upper.data[..];

            // pass 1: tmp[P] = 2.0 × Σ_pairs ri3fn[pair,P] × D[pair]
            // (each column P is independent, contiguous in column-major storage)
            let tmp_v: Vec<f64> = (0..ncols)
                .into_par_iter()
                .map(|c| {
                    let col = &ri_data[c * nrow..(c + 1) * nrow];
                    let mut s = 0.0_f64;
                    for (av, xv) in col.iter().zip(dm_packed.iter()) {
                        s += av * xv;
                    }
                    2.0 * s
                })
                .collect();

            // pass 2: J[pair] = Σ_P ri3fn[pair,P] × tmp[P]
            // (parallel over column blocks, per-block row partials, then reduce)
            let nthread = rayon::current_num_threads().max(1);
            let block = ((ncols + nthread * 4 - 1) / (nthread * 4)).max(1);
            let starts: Vec<usize> = (0..ncols).step_by(block).collect();
            let partials: Vec<Vec<f64>> = starts
                .into_par_iter()
                .map(|c0| {
                    let c1 = (c0 + block).min(ncols);
                    let mut acc = vec![0.0_f64; nrow];
                    for c in c0..c1 {
                        let tc = tmp_v[c];
                        if tc == 0.0 { continue; }
                        let col = &ri_data[c * nrow..(c + 1) * nrow];
                        for (av, accv) in col.iter().zip(acc.iter_mut()) {
                            *accv += av * tc;
                        }
                    }
                    acc
                })
                .collect();
            vj_spin.data.iter_mut().for_each(|v| *v = 0.0);
            for part in partials {
                for (jv, pv) in vj_spin.data.iter_mut().zip(part.iter()) {
                    *jv += pv;
                }
            }

        }
    }

    if scaling_factor != 1.0 {
        for matrix in vj.iter_mut().take(spin_channel) {
            matrix.data.par_iter_mut().for_each(|value| *value *= scaling_factor);
        }
    }

    vj
}


// Just for test, no need to use vj_full because it's always symmetric
pub fn vj_full_with_ri_v(
                    ri3fn: &Option<RIFull<f64>>,
                    dm: &Vec<MatrixFull<f64>>, 
                    spin_channel: usize, scaling_factor: f64)  -> Vec<MatrixFull<f64>> {
    
    let mut vj: Vec<MatrixFull<f64>> = vec![MatrixFull::new([1,1],0.0f64),MatrixFull::new([1,1],0.0f64)];
    if let Some(ri3fn) = ri3fn {
        let num_basis = ri3fn.size[0];
        let num_auxbas = ri3fn.size[2];
        //let npair = num_basis*(num_basis+1)/2;
        for i_spin in (0..spin_channel) {
            //let mut tmp_mu = vec![0.0f64;num_auxbas];
            let mut vj_spin = &mut vj[i_spin];
            *vj_spin = MatrixFull::new([num_basis, num_basis],0.0f64);
            ri3fn.iter_auxbas(0..num_auxbas).unwrap().enumerate().for_each(|(i,m)| {
                //prepare \sum_{kl}D_{kl}*M_{kl}^{\mu}
                let tmp_mu =
                    m.chunks_exact(num_basis).zip(dm[i_spin].data.chunks_exact(num_basis))
                        .fold(0.0_f64,|acc, (m,d)| {
                            acc + m.iter().zip(d.iter()).map(|value| value.0*value.1).sum::<f64>()
                        });

                // fill vj[i_spin] with the contribution from the given {\mu}:
                //
                // M_{ij}^{\mu} * (\sum_{kl}D_{kl}*M_{kl}^{\mu})
                //
                vj_spin.data.iter_mut().zip(m)
                    .for_each(|value| *value.0 += *value.1*tmp_mu); 
            });
        }
    };

    if scaling_factor!=1.0f64 {
        for i_spin in (0..spin_channel) {
            vj[i_spin].data.iter_mut().for_each(|f| *f = *f*scaling_factor)
        }
    };
    vj
}
pub fn vk_full_fromdm_with_ri_v(
                    ri3fn: &Option<RIFull<f64>>,
                    dm: &Vec<MatrixFull<f64>>, 
                    spin_channel: usize, scaling_factor: f64)  -> Vec<MatrixFull<f64>> {
    
    let mut vk: Vec<MatrixFull<f64>> = vec![MatrixFull::new([1,1],0.0f64),MatrixFull::new([1,1],0.0f64)];
    if let Some(ri3fn) = ri3fn {
        let num_basis = ri3fn.size[0];
        let num_auxbas = ri3fn.size[2];
        //let npair = num_basis*(num_basis+1)/2;
        for i_spin in (0..spin_channel) {
            //let mut tmp_mu = vec![0.0f64;num_auxbas];
            let mut vk_spin = &mut vk[i_spin];
            *vk_spin = MatrixFull::new([num_basis, num_basis],0.0f64);
            ri3fn.iter_auxbas(0..num_auxbas).unwrap().enumerate().for_each(|(i,m)| {
                //prepare \sum_{l}D_{jl}*M_{kl}^{\mu}
                let mut tmp_mu = MatrixFull::from_vec([num_basis, num_basis], m.to_vec()).unwrap();
                let mut dm_m = MatrixFull::new([num_basis, num_basis], 0.0f64);
                dm_m.lapack_dgemm(&mut dm[i_spin].clone(), &mut tmp_mu, 'N', 'T', 1.0, 0.0);

                // fill vk[i_spin] with the contribution from the given {\mu}:
                //
                // \sum_j M_{ij}^{\mu} * (\sum_{l}D_{jl}*M_{kl}^{\mu})
                //
                vk_spin.lapack_dgemm(&mut tmp_mu.clone(), &mut dm_m, 'N', 'N', 1.0, 1.0);
            });
        }
    };

    if scaling_factor!=1.0f64 {
        for i_spin in (0..spin_channel) {
            vk[i_spin].data.iter_mut().for_each(|f| *f = *f*scaling_factor)
        }
    };
    vk
}

pub fn vk_upper_with_ri_v_use_dm_only_sync(
                ri3fn: &Option<RIFull<f64>>,
                dm: &Vec<MatrixFull<f64>>,
                spin_channel: usize, scaling_factor: f64)  -> Vec<MatrixUpper<f64>> {
    // In this subroutine, we call the lapack dgemm in a rayon parallel environment.
    let default_omp_num_threads = omp_get_num_threads_wrapper();
    //let mut bm = RIFull::new([num_state,num_basis,num_auxbas], 0.0f64);
    let mut vk: Vec<MatrixUpper<f64>> = vec![MatrixUpper::new(1,0.0f64),MatrixUpper::new(1,0.0f64)];


    if let Some(ri3fn) = ri3fn {
        let num_basis = dm[0].size()[0];
        let num_baspair = (num_basis+1)*num_basis/2;
        let num_auxbas = ri3fn.size[2];
        for i_spin in 0..spin_channel {
            let mut vk_s = &mut vk[i_spin];
            *vk_s = MatrixUpper::new(num_baspair,0.0_f64);
            let dm_s = &dm[i_spin];
            //dm_s.formated_output(5, "upper");
            let (sender, receiver) = channel();
            ri3fn.par_iter_auxbas(0..num_auxbas).unwrap().for_each_with(sender,|s, m| {

                // To ensure the efficiency, we disable the openmp ability of openblase within the rayon parallel region
                omp_set_num_threads_wrapper(1);

                let mut tmp_mat = MatrixFull::new([num_basis,num_basis],0.0_f64);
                let mut reduced_ri3fn = MatrixFullSlice {
                    size:  &[num_basis,num_basis],
                    indicing: &[1,num_basis],
                    data: m,
                };
                //_dgemm(&reduced_ri3fn, (0..num_basis,0..num_basis), 'N', 
                //       dm_s, (0..num_basis,0..num_basis), 'N', 
                //       &mut tmp_mat, (0..num_basis,0..num_basis), 1.0, 0.0);
                //let mut vk_sm = MatrixFull::new([num_basis,num_basis],0.0_f64);
                //_dgemm(&tmp_mat, (0..num_basis,0..num_basis), 'N', 
                //       &reduced_ri3fn, (0..num_basis,0..num_basis), 'T', 
                //       &mut vk_sm, (0..num_basis,0..num_basis), 1.0, 0.0);
                //tmp_mat = ri3fn \cdot dm
                _dsymm(&reduced_ri3fn, dm_s, &mut tmp_mat, 'L', 'U', 1.0, 0.0);
                let mut vk_sm = MatrixFull::new([num_basis,num_basis],0.0_f64);
                //vk_sm = ri3fn \cdot dm \cdot ri3fn
                _dsymm(&reduced_ri3fn, &tmp_mat, &mut vk_sm, 'R', 'U', 1.0, 0.0);

                s.send(vk_sm.to_matrixupper()).unwrap();
            });

            receiver.into_iter().for_each(|vk_mu_upper| {
                vk_s.data.par_iter_mut()
                    .zip(vk_mu_upper.data.par_iter()).for_each(|value| {
                    *value.0 += *value.1
                })
            });
        }
    }

    if scaling_factor!=1.0f64 {
        for i_spin in (0..spin_channel) {
            vk[i_spin].data.par_iter_mut().for_each(|f| *f = *f*scaling_factor)
        }
    };

    // reuse the default omp_num_threads setting
    omp_set_num_threads_wrapper(default_omp_num_threads);

    vk
}



pub fn vk_upper_with_rimatr_use_dm_only_sync(
                ri3fn: &Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
                dm: &Vec<MatrixFull<f64>>,
                spin_channel: usize, scaling_factor: f64)  -> Vec<MatrixUpper<f64>> {

    vk_upper_with_rimatr_use_dm_only_sync_v01(ri3fn, dm, spin_channel, scaling_factor)
}

pub fn vk_upper_with_rimatr_use_dm_only_sync_v01(
                ri3fn: &Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
                dm: &Vec<MatrixFull<f64>>,
                spin_channel: usize, scaling_factor: f64)  -> Vec<MatrixUpper<f64>> {
    // In this subroutine, we call the lapack dgemm in a rayon parallel environment.
    // In order to ensure the efficiency, we disable the openmp ability and re-open it in the end of subroutien
    let default_omp_num_threads = omp_get_num_threads_wrapper();
    //let mut bm = RIFull::new([num_state,num_basis,num_auxbas], 0.0f64);
    let mut vk: Vec<MatrixUpper<f64>> = vec![MatrixUpper::new(1,0.0f64),MatrixUpper::new(1,0.0f64)];


    if let Some((ri3fn,basbas2baspar,baspar2basbas)) = ri3fn {
        let num_basis = dm[0].size()[0];
        let num_baspair = (num_basis+1)*num_basis/2;
        //let num_auxbas = ri3fn.size[2];
        for i_spin in 0..spin_channel {
            let mut vk_s = &mut vk[i_spin];
            *vk_s = MatrixUpper::new(num_baspair,0.0_f64);
            let dm_s = &dm[i_spin];
            // ── Preallocated per-thread workspaces + fold/reduce: eliminates the
            //    per-column 1MB MatrixFull allocations (~157 GB of zeroing per
            //    batch), the channel sends, and the to_matrixupper copies that
            //    dominated the old for_each_with(sender) structure. The second
            //    dsymm accumulates in place (beta=1.0) into a per-thread full
            //    [N,N] accumulator; the 24 accumulators are merged once. ──
            let vk_full: MatrixFull<f64> = ri3fn.par_iter_columns_full()
                .fold(
                    || (MatrixFull::new([num_basis, num_basis], 0.0),
                        MatrixFull::new([num_basis, num_basis], 0.0),
                        MatrixFull::new([num_basis, num_basis], 0.0)),
                    |(mut b_p, mut tmp_mat, mut vk_loc), m| {
                        // 展开 ri3fn 列 → b_p 上三角 (dsymm 'U' 只读上三角).
                        // OpenBLAS stays single-threaded inside the rayon
                        // parallel region (no nested OpenMP thread explosion).
                        omp_set_num_threads_wrapper(1);
                        let mut iter = m.iter();
                        for nu in 0..num_basis {
                            for mu in 0..=nu {
                                b_p[[mu, nu]] = *iter.next().unwrap();
                            }
                        }
                        _dsymm(&b_p, dm_s, &mut tmp_mat, 'L', 'U', 1.0, 0.0);
                        _dsymm(&b_p, &tmp_mat, &mut vk_loc, 'R', 'U', 1.0, 1.0);
                        (b_p, tmp_mat, vk_loc)
                    },
                )
                .map(|(_, _, vk_loc)| vk_loc)
                .reduce(
                    || MatrixFull::new([num_basis, num_basis], 0.0),
                    |mut acc, v| {
                        for i in 0..v.data.len() { acc.data[i] += v.data[i]; }
                        acc
                    },
                );
            // 合并: 取上三角 (vk_full.data[mu + nu*num_basis], mu<=nu)
            let mut idx = 0;
            for nu in 0..num_basis {
                for mu in 0..=nu {
                    vk_s.data[idx] = vk_full.data[mu + nu * num_basis];
                    idx += 1;
                }
            }
        }
    }
    if scaling_factor!=1.0f64 {
        for i_spin in (0..spin_channel) {
            vk[i_spin].data.par_iter_mut().for_each(|f| *f = *f*scaling_factor)
        }
    };

    // reuse the default omp_num_threads setting
    omp_set_num_threads_wrapper(default_omp_num_threads);

    vk
}

pub fn vk_upper_with_rimatr_use_dm_only_sync_v02(
                ri3fn: &Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
                dm: &Vec<MatrixFull<f64>>,
                spin_channel: usize, scaling_factor: f64)  -> Vec<MatrixUpper<f64>> {
    // In this subroutine, we call the lapack dgemm in a rayon parallel environment.
    // In order to ensure the efficiency, we disable the openmp ability and re-open it in the end of subroutien
    let default_omp_num_threads = omp_get_num_threads_wrapper();
    //utilities::omp_set_num_threads_wrapper(1);
    //let mut bm = RIFull::new([num_state,num_basis,num_auxbas], 0.0f64);
    let mut vk: Vec<MatrixUpper<f64>> = vec![MatrixUpper::new(1,0.0f64),MatrixUpper::new(1,0.0f64)];

    if let Some((ri3fn,basbas2baspar,baspar2basbas)) = ri3fn {
        let num_basis = dm[0].size()[0];
        let num_baspair = ri3fn.size()[0];
        let num_auxbas = ri3fn.size()[1];
        //let num_auxbas = ri3fn.size[2];
        for i_spin in 0..spin_channel {
            let mut vk_s = &mut vk[i_spin];
            *vk_s = MatrixUpper::new(num_baspair,0.0_f64);
            //let dm_s = &dm[i_spin];
            let dm_s = _power_rayon_for_symmetric_matrix(&dm[i_spin], 0.5, SQRT_THRESHOLD).unwrap();
            let batch_num_auxbas = utilities::balancing(num_auxbas, rayon::current_num_threads());
            let (sender, receiver) = channel();
            batch_num_auxbas.par_iter().for_each_with(sender, |s,loc_auxbas| {

                // To ensure the efficiency, we disable the openmp ability of openblase within the rayon parallel region
                omp_set_num_threads_wrapper(1);

                let mut tmp_mat = MatrixFull::new([num_basis,num_basis],0.0_f64);
                let mut reduced_ri3fn = MatrixFull::new([num_basis,num_basis],0.0_f64);
                let mut vk_sm = MatrixFull::new([num_basis,num_basis],0.0_f64);
                ri3fn.iter_columns(loc_auxbas.clone()).for_each(|m| {
                    reduced_ri3fn.iter_matrixupper_mut().unwrap().zip(m.iter()).for_each(|(to, from)| {*to = *from});
                    //_dsymm(&reduced_ri3fn, dm_s, &mut tmp_mat, 'L', 'U', 1.0, 0.0);
                    //_dsymm(&reduced_ri3fn, &tmp_mat, &mut vk_sm, 'R', 'U', 1.0, 1.0);
                    _dsymm(&reduced_ri3fn, &dm_s, &mut tmp_mat, 'L', 'U', 1.0, 0.0);
                    _dsyrk(&tmp_mat, &mut vk_sm, 'U', 'N', 1.0, 1.0)
                });
                s.send(vk_sm.to_matrixupper()).unwrap();
            });

            receiver.into_iter().for_each(|vk_mu_upper| {
                vk_s.data.par_iter_mut()
                    .zip(vk_mu_upper.data.par_iter()).for_each(|value| {
                    *value.0 += *value.1
                })
            });
        }
    }

    if scaling_factor!=1.0f64 {
        for i_spin in (0..spin_channel) {
            vk[i_spin].data.par_iter_mut().for_each(|f| *f = *f*scaling_factor)
        }
    };

    // reuse the default omp_num_threads setting
    omp_set_num_threads_wrapper(default_omp_num_threads);

    vk
}

pub fn vk_upper_with_rimatr_use_dm_only_sync_mpi(
                ri3fn: &Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
                dm: &Vec<MatrixFull<f64>>,
                spin_channel: usize, scaling_factor: f64, mpi_operator: &Option<MPIOperator>)  -> Vec<MatrixUpper<f64>> {
    #[cfg(feature = "mpi")]
    if let Some(mpi_op) = &mpi_operator {
        let mut vk_vec = vk_upper_with_rimatr_use_dm_only_sync_v02(ri3fn, dm, spin_channel, scaling_factor);
        for i_spin in 0..spin_channel {
            let vk = &mut vk_vec[i_spin];
            let mut tot_vk = mpi_reduce(&mpi_op.world, vk.data_ref().unwrap(), 0, &SystemOperation::sum());
            mpi_broadcast(&mpi_op.world, &mut tot_vk, 0);
            //if mpi_op.rank == 0 {
                vk.data = tot_vk;
            //}
        };
        vk_vec
    } else
    {
        vk_upper_with_rimatr_use_dm_only_sync_v02(ri3fn, dm, spin_channel, scaling_factor)
    }
    #[cfg(not(feature = "mpi"))]
    { vk_upper_with_rimatr_use_dm_only_sync_v02(ri3fn, dm, spin_channel, scaling_factor) }
}

/// Exchange matrix K built from the square root of the density, on the stored rows of a
/// storage-level pruned in-core RI tensor.
///
/// This is the compacted counterpart of [`vk_upper_with_rimatr_use_dm_only_sync_v02`]: the same
/// contraction `K = sum_P (R_P D^{1/2})(R_P D^{1/2})^t`, but the rows of `R_P` are addressed
/// through the pruning map instead of being laid out as a full packed upper triangle. The rows
/// that survive the storage pruning are the significant ones, so no further screening is applied:
/// the kernel runs with a zero threshold, which keeps every stored row.
pub fn vk_upper_with_rimatr_use_dm_only_pruned(
                ri3fn: &Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
                map: &ri_jk::PairMap,
                dm: &Vec<MatrixFull<f64>>,
                spin_channel: usize, scaling_factor: f64)  -> Vec<MatrixUpper<f64>> {
    let mut vk: Vec<MatrixUpper<f64>> = vec![MatrixUpper::empty(),MatrixUpper::empty()];

    if let Some((ri3fn,_,_)) = ri3fn {
        for i_spin in 0..spin_channel {
            let dm_sqrt = _power_rayon_for_symmetric_matrix(&dm[i_spin], 0.5, SQRT_THRESHOLD).unwrap();
            let w_ao = ri_jk::orbital_weights(&dm_sqrt);
            vk[i_spin] = ri_jk::get_vk_pair_screened(ri3fn, map, &dm_sqrt, &w_ao, 0.0, 0.0);
        }
    }

    if scaling_factor!=1.0f64 {
        for i_spin in 0..spin_channel {
            vk[i_spin].data.par_iter_mut().for_each(|f| *f = *f*scaling_factor)
        }
    };

    vk
}

pub fn vk_upper_with_rimatr_use_dm_only_pruned_mpi(
                ri3fn: &Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
                map: &ri_jk::PairMap,
                dm: &Vec<MatrixFull<f64>>,
                spin_channel: usize, scaling_factor: f64,
                mpi_operator: &Option<MPIOperator>)  -> Vec<MatrixUpper<f64>> {
    #[cfg(feature = "mpi")]
    if let Some(mpi_op) = &mpi_operator {
        let mut vk_vec = vk_upper_with_rimatr_use_dm_only_pruned(ri3fn, map, dm, spin_channel, scaling_factor);
        for i_spin in 0..spin_channel {
            let vk = &mut vk_vec[i_spin];
            let mut tot_vk = mpi_reduce(&mpi_op.world, vk.data_ref().unwrap(), 0, &SystemOperation::sum());
            mpi_broadcast(&mpi_op.world, &mut tot_vk, 0);
            vk.data = tot_vk;
        };
        vk_vec
    } else
    {
        vk_upper_with_rimatr_use_dm_only_pruned(ri3fn, map, dm, spin_channel, scaling_factor)
    }
    #[cfg(not(feature = "mpi"))]
    { vk_upper_with_rimatr_use_dm_only_pruned(ri3fn, map, dm, spin_channel, scaling_factor) }
}

pub fn vk_upper_with_rimatr_sync_mpi(
                ri3fn: &Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
                eigv: &[MatrixFull<f64>;2], 
                num_elec: &[f64;3], occupation: &[Vec<f64>;2],
                spin_channel: usize, scaling_factor: f64,
                mpi_operator: &Option<MPIOperator>)  -> Vec<MatrixUpper<f64>> {
    #[cfg(feature = "mpi")]
    if let Some(mpi_op) = &mpi_operator {
        let mut vk_vec = vk_upper_with_rimatr_sync_v03(ri3fn,eigv,num_elec,occupation,spin_channel,scaling_factor);
        for i_spin in 0..spin_channel {
            let vk = &mut vk_vec[i_spin];
            let mut tot_vk = mpi_reduce(&mpi_op.world, vk.data_ref().unwrap(), 0, &SystemOperation::sum());
            mpi_broadcast(&mpi_op.world, &mut tot_vk, 0);
            //if mpi_op.rank == 0 {
                vk.data = tot_vk;
            //}
        };
        vk_vec
    } else
    {
        vk_upper_with_rimatr_sync_v03(ri3fn,eigv,num_elec,occupation,spin_channel,scaling_factor)
    }
    #[cfg(not(feature = "mpi"))]
    { vk_upper_with_rimatr_sync_v03(ri3fn,eigv,num_elec,occupation,spin_channel,scaling_factor) }
}

/// Exchange matrix K with AO-pair screening of the storage-level pruned in-core RI tensor.
///
/// The occupied orbitals are reduced with the square root of their occupation exactly as in
/// [`vk_upper_with_rimatr_sync_v03`], so the two kernels are numerically comparable. See
/// [`ri_jk::get_vk_pair_screened`] for the screening criterion; `map` describes the stored rows
/// and the kernel returns the packed upper triangle over the full AO space. A `None` map or
/// tensor yields zeros, and callers keep using the unscreened kernel in that case.
pub fn vk_upper_with_rimatr_screened_scales(
                ri3fn: &Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
                map: &Option<ri_jk::PairMap>,
                eigv: &[MatrixFull<f64>;2],
                num_elec: &[f64;3], occupation: &[Vec<f64>;2],
                spin_channel: usize, scaling_factor: f64, threshold: f64,
                scale: f64)  -> Vec<MatrixUpper<f64>> {
    let mut vk: Vec<MatrixUpper<f64>> = vec![MatrixUpper::empty(),MatrixUpper::empty()];

    if let (Some((ri3fn,_,_)), Some(map)) = (ri3fn, map) {
        for i_spin in 0..spin_channel {
            if let Some(tmp_mat) = reduced_occupied_orbitals(eigv, num_elec, occupation, i_spin) {
                let w_ao = ri_jk::orbital_weights(&tmp_mat);
                vk[i_spin] =
                    ri_jk::get_vk_pair_screened(ri3fn, map, &tmp_mat, &w_ao, threshold, scale);
            }
        }
    }

    if scaling_factor!=1.0f64 {
        for i_spin in 0..spin_channel {
            vk[i_spin].data.par_iter_mut().for_each(|f| *f = *f*scaling_factor)
        }
    };
    vk
}

pub fn vk_upper_with_rimatr_screened(
                ri3fn: &Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
                map: &Option<ri_jk::PairMap>,
                eigv: &[MatrixFull<f64>;2],
                num_elec: &[f64;3], occupation: &[Vec<f64>;2],
                spin_channel: usize, scaling_factor: f64, threshold: f64)  -> Vec<MatrixUpper<f64>> {
    let scale = match map {
        Some(map) => vk_screen_scale(map, eigv, num_elec, occupation, spin_channel),
        None => 0.0,
    };
    vk_upper_with_rimatr_screened_scales(
        ri3fn, map, eigv, num_elec, occupation, spin_channel, scaling_factor, threshold, scale)
}

pub fn vk_upper_with_rimatr_screened_mpi(
                ri3fn: &Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
                map: &Option<ri_jk::PairMap>,
                eigv: &[MatrixFull<f64>;2],
                num_elec: &[f64;3], occupation: &[Vec<f64>;2],
                spin_channel: usize, scaling_factor: f64, threshold: f64,
                mpi_operator: &Option<MPIOperator>)  -> Vec<MatrixUpper<f64>> {
    #[cfg(feature = "mpi")]
    if let Some(mpi_op) = &mpi_operator {
        // global scale, see vj_upper_with_rimatr_screened_mpi
        let scale = match map {
            Some(map) => {
                let local = vk_screen_scale(map, eigv, num_elec, occupation, spin_channel);
                let mut global = mpi_reduce(&mpi_op.world, &[local], 0, &SystemOperation::max());
                mpi_broadcast_vector(&mpi_op.world, &mut global, 0);
                global[0]
            },
            None => 0.0,
        };
        let mut vk_vec = vk_upper_with_rimatr_screened_scales(
            ri3fn, map, eigv, num_elec, occupation, spin_channel, scaling_factor, threshold, scale);
        for i_spin in 0..spin_channel {
            let vk = &mut vk_vec[i_spin];
            let mut tot_vk = mpi_reduce(&mpi_op.world, vk.data_ref().unwrap(), 0, &SystemOperation::sum());
            mpi_broadcast(&mpi_op.world, &mut tot_vk, 0);
            vk.data = tot_vk;
        };
        vk_vec
    } else
    {
        vk_upper_with_rimatr_screened(
            ri3fn, map, eigv, num_elec, occupation, spin_channel, scaling_factor, threshold)
    }
    #[cfg(not(feature = "mpi"))]
    { vk_upper_with_rimatr_screened(ri3fn, map, eigv, num_elec, occupation, spin_channel, scaling_factor, threshold) }
}

pub fn vk_upper_with_rimatr_sync(
                ri3fn: &Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
                eigv: &[MatrixFull<f64>;2], 
                num_elec: &[f64;3], occupation: &[Vec<f64>;2],
                //dm: &Vec<MatrixFull<f64>>,
                spin_channel: usize, scaling_factor: f64)  -> Vec<MatrixUpper<f64>> {
    vk_upper_with_rimatr_sync_v03(ri3fn,eigv,num_elec,occupation,spin_channel,scaling_factor)
}

pub fn vk_upper_with_rimatr_sync_v01(
                ri3fn: &Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
                eigv: &[MatrixFull<f64>;2], 
                num_elec: &[f64;3], occupation: &[Vec<f64>;2],
                //dm: &Vec<MatrixFull<f64>>,
                spin_channel: usize, scaling_factor: f64)  -> Vec<MatrixUpper<f64>> {
    // In this subroutine, we call the lapack dgemm in a rayon parallel environment.
    // In order to ensure the efficiency, we disable the openmp ability and re-open it in the end of subroutien
    let default_omp_num_threads = omp_get_num_threads_wrapper();
    //let mut bm = RIFull::new([num_state,num_basis,num_auxbas], 0.0f64);
    let mut vk: Vec<MatrixUpper<f64>> = vec![MatrixUpper::new(1,0.0f64),MatrixUpper::new(1,0.0f64)];

    if let Some((ri3fn,basbas2baspar,baspar2basbas)) = ri3fn {
        let num_basis = eigv[0].size()[0];
        let num_baspair = (num_basis+1)*num_basis/2;
        //let num_auxbas = ri3fn.size[2];
        for i_spin in 0..spin_channel {
            let mut vk_s = &mut vk[i_spin];
            *vk_s = MatrixUpper::new(num_baspair,0.0_f64);
            let eigv_s = &eigv[i_spin];
            let nw = occupied_orbital_count(&occupation[i_spin]);
            //let nw = num_elec[i_spin+1].ceil() as usize;
            if nw>0 {
                let mut tmp_mat = MatrixFull::new([num_basis,nw],0.0_f64);
                tmp_mat.data.iter_mut().zip(eigv_s.iter_submatrix(0..num_basis,0..nw))
                    .for_each(|value| {*value.0 = *value.1});
                let occ_s = &occupation[i_spin][0..nw];
                tmp_mat.data.par_chunks_exact_mut(tmp_mat.size[0]).zip(occ_s.par_iter()).for_each(|(to_value, from_value)| {
                        to_value.iter_mut().for_each(|to_value| {*to_value = *to_value*from_value.sqrt()});
                });
                let reduced_eigv_s = tmp_mat;

                //let dm_s = &dm[i_spin];

                let (sender, receiver) = channel();
                ri3fn.par_iter_columns_full().for_each_with(sender,|s, m| {

                    // To ensure the efficiency, we disable the openmp ability of openblase within the rayon parallel region
                    omp_set_num_threads_wrapper(1);

                    //let mut tmp_mat = MatrixFull::new([num_basis,num_basis],0.0_f64);
                    let mut reduced_ri3fn = MatrixFull::new([num_basis,num_basis],0.0_f64);

                    reduced_ri3fn.iter_matrixupper_mut().unwrap().zip(m.iter()).for_each(|(to, from)| {*to = *from});

                    let mut tmp_mc = MatrixFull::new([num_basis,nw],0.0_f64);
                    //tmp_mc = ri3fn \cdot eigv \cdot occ.sqrt()
                    _dsymm(&reduced_ri3fn, &reduced_eigv_s, &mut tmp_mc, 'L', 'U', 1.0, 0.0);

                    let mut vk_sm = MatrixFull::new([num_basis,num_basis],0.0_f64);
                    _dsyrk(&tmp_mc, &mut vk_sm, 'U', 'N', 1.0, 0.0);

                    s.send(vk_sm.to_matrixupper()).unwrap();
                });

                receiver.into_iter().for_each(|vk_mu_upper| {
                    vk_s.data.par_iter_mut()
                        .zip(vk_mu_upper.data.par_iter()).for_each(|value| {
                        *value.0 += *value.1
                    })
                });
            }
        }
    }

    if scaling_factor!=1.0f64 {
        for i_spin in (0..spin_channel) {
            vk[i_spin].data.par_iter_mut().for_each(|f| *f = *f*scaling_factor)
        }
    };

    // reuse the default omp_num_threads setting
    omp_set_num_threads_wrapper(default_omp_num_threads);

    vk
}

/// a new vk version with the parallelization giving to openmk.
pub fn vk_upper_with_rimatr_sync_v02(
                ri3fn: &Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
                eigv: &[MatrixFull<f64>;2], 
                num_elec: &[f64;3], occupation: &[Vec<f64>;2],
                //dm: &Vec<MatrixFull<f64>>,
                spin_channel: usize, scaling_factor: f64)  -> Vec<MatrixUpper<f64>> {

    let mut vk: Vec<MatrixUpper<f64>> = vec![MatrixUpper::new(1,0.0f64),MatrixUpper::new(1,0.0f64)];

    if let Some((ri3fn,basbas2baspar,baspar2basbas)) = ri3fn {
        let num_basis = eigv[0].size()[0];
        let num_baspair = (num_basis+1)*num_basis/2;
        //let num_auxbas = ri3fn.size[2];
        for i_spin in 0..spin_channel {
            let mut vk_s = &mut vk[i_spin];
            let mut vk_sm = MatrixFull::new([num_basis,num_basis],0.0_f64);
            //*vk_s = MatrixUpper::new(num_baspair,0.0_f64);
            let eigv_s = &eigv[i_spin];
            // now locate the highest obital that has electron with occupation largger than 1.0e-4
            let nw = occupied_orbital_count(&occupation[i_spin]);
            if nw>0 {
                let mut tmp_mat = MatrixFull::new([num_basis,nw],0.0_f64);
                tmp_mat.data.iter_mut().zip(eigv_s.iter_submatrix(0..num_basis,0..nw))
                    .for_each(|value| {*value.0 = *value.1});
                let occ_s = &occupation[i_spin][0..nw];
                tmp_mat.data.chunks_exact_mut(tmp_mat.size[0]).zip(occ_s.iter()).for_each(|(to_value, from_value)| {
                        to_value.iter_mut().for_each(|to_value| {*to_value = *to_value*from_value.sqrt()});
                });
                let reduced_eigv_s = tmp_mat;

                //let dm_s = &dm[i_spin];

                //let (sender, receiver) = channel();

                let mut tmp_mc = MatrixFull::new([num_basis,nw],0.0_f64);
                let mut reduced_ri3fn = MatrixFull::new([num_basis,num_basis],0.0_f64);

                ri3fn.iter_columns_full().for_each(|m| {
                    //let mut tmp_mat = MatrixFull::new([num_basis,num_basis],0.0_f64);
                    reduced_ri3fn.iter_matrixupper_mut().unwrap().zip(m.iter()).for_each(|(to, from)| {*to = *from});

                    //tmp_mc = ri3fn \cdot eigv
                    _dsymm(&reduced_ri3fn, &reduced_eigv_s, &mut tmp_mc, 'L', 'U', 1.0, 0.0);

                    _dsyrk(&tmp_mc, &mut vk_sm, 'U', 'N', 1.0, 1.0);

                    //s.send(vk_sm.to_matrixupper()).unwrap();
                });
                *vk_s = vk_sm.to_matrixupper();
            } else {
              *vk_s = MatrixUpper::new(num_baspair,0.0_f64);
            }
        }
    }

    if scaling_factor!=1.0f64 {
        for i_spin in (0..spin_channel) {
            vk[i_spin].data.par_iter_mut().for_each(|f| *f = *f*scaling_factor)
        }
    };

    //// reuse the default omp_num_threads setting
    //utilities::omp_set_num_threads_wrapper(default_omp_num_threads);

    vk
}

pub fn vk_upper_with_rimatr_sync_v03(
                ri3fn: &Option<(MatrixFull<f64>,MatrixFull<usize>,Vec<[usize;2]>)>,
                eigv: &[MatrixFull<f64>;2], 
                num_elec: &[f64;3], occupation: &[Vec<f64>;2],
                //dm: &Vec<MatrixFull<f64>>,
                spin_channel: usize, scaling_factor: f64)  -> Vec<MatrixUpper<f64>> {
    // In this subroutine, we call the lapack dgemm in a rayon parallel environment.
    // In order to ensure the efficiency, we disable the openmp ability and re-open it in the end of subroutien
    let default_omp_num_threads = omp_get_num_threads_wrapper();
    //utilities::omp_set_num_threads_wrapper(1);
    //let mut bm = RIFull::new([num_state,num_basis,num_auxbas], 0.0f64);
    //let mut vk: Vec<MatrixUpper<f64>> = vec![MatrixUpper::new(1,0.0f64),MatrixUpper::new(1,0.0f64)];
    let mut vk: Vec<MatrixUpper<f64>> = vec![MatrixUpper::empty(),MatrixUpper::empty()];

    if let Some((ri3fn,basbas2baspar,baspar2basbas)) = ri3fn {
        let num_basis = eigv[0].size()[0];
        let num_baspair = ri3fn.size()[0];
        let num_auxbas = ri3fn.size()[1];
        //let num_auxbas = ri3fn.size[2];
        for i_spin in 0..spin_channel {
            let mut vk_s = &mut vk[i_spin];
            *vk_s = MatrixUpper::new(num_baspair,0.0_f64);
            let eigv_s = if !eigv[i_spin].data.is_empty() {
                &eigv[i_spin]
            } else { // use the eigv[0] again for ROHF case.
                &eigv[0]
            };
            // now locate the highest obital that has electron with occupation largger than 1.0e-4
            let elec_spin = num_elec[i_spin+1].ceil() as usize;
            let nw = if elec_spin == 0 {0} else {occupied_orbital_count(&occupation[i_spin])};
            if nw>0 {
                let mut tmp_mat = MatrixFull::new([num_basis,nw],0.0_f64);
                tmp_mat.data.iter_mut().zip(eigv_s.iter_submatrix(0..num_basis,0..nw))
                    .for_each(|value| {*value.0 = *value.1});
                let occ_s = &occupation[i_spin][0..nw];
                tmp_mat.data.par_chunks_exact_mut(tmp_mat.size[0]).zip(occ_s.par_iter()).for_each(|(to_value, from_value)| {
                        to_value.iter_mut().for_each(|to_value| {*to_value = *to_value*from_value.sqrt()});
                });
                let reduced_eigv_s = tmp_mat;

                //let dm_s = &dm[i_spin];

                let batch_num_auxbas = utilities::balancing(num_auxbas, rayon::current_num_threads());
                let (sender, receiver) = channel();
                batch_num_auxbas.par_iter().for_each_with(sender, |s, loc_auxbas| {

                    // To ensure the efficiency, we disable the openmp ability of openblase within the rayon parallel region
                    omp_set_num_threads_wrapper(1);

                    let mut reduced_ri3fn = MatrixFull::new([num_basis,num_basis],0.0_f64);
                    let mut vk_sm = MatrixFull::new([num_basis,num_basis],0.0_f64);
                    let mut tmp_mc = MatrixFull::new([num_basis,nw],0.0_f64);
                    ri3fn.iter_columns(loc_auxbas.clone()).for_each(|m| {
                        reduced_ri3fn.iter_matrixupper_mut().unwrap().zip(m.iter()).for_each(|(to, from)| {*to = *from});
                        _dsymm(&reduced_ri3fn, &reduced_eigv_s, &mut tmp_mc, 'L', 'U', 1.0, 0.0);
                        _dsyrk(&tmp_mc, &mut vk_sm, 'U', 'N', 1.0, 1.0);
                    });
                    s.send(vk_sm.to_matrixupper()).unwrap();
                });

                receiver.into_iter().for_each(|vk_mu_upper| {
                    vk_s.data.par_iter_mut()
                        .zip(vk_mu_upper.data.par_iter()).for_each(|value| {
                        *value.0 += *value.1
                    })
                });
            }
        }
    }

    if scaling_factor!=1.0f64 {
        for i_spin in (0..spin_channel) {
            vk[i_spin].data.par_iter_mut().for_each(|f| *f = *f*scaling_factor)
        }
    };

    // reuse the default omp_num_threads setting
    omp_set_num_threads_wrapper(default_omp_num_threads);

    vk
}

//==========================need to be checked=============================
pub fn vk_upper_with_ri_v_sync(
                ri3fn: &Option<RIFull<f64>>,
                eigv: &[MatrixFull<f64>;2], 
                num_elec: &[f64;3], occupation: &[Vec<f64>;2],
                spin_channel: usize, scaling_factor: f64)  -> Vec<MatrixUpper<f64>> {
    // In this subroutine, we call the lapack dgemm in a rayon parallel environment.
    // In order to ensure the efficiency, we disable the openmp ability and re-open it in the end of subroutien
    let default_omp_num_threads = omp_get_num_threads_wrapper();
    //utilities::omp_set_num_threads_wrapper(1);

    //let mut bm = RIFull::new([num_state,num_basis,num_auxbas], 0.0f64);
    let mut vk: Vec<MatrixUpper<f64>> = vec![MatrixUpper::new(1,0.0f64),MatrixUpper::new(1,0.0f64)];
    
    if let Some(ri3fn) = ri3fn {
        let num_basis = eigv[0].size[0];
        let num_state = eigv[0].size[1];
        let num_auxbas = ri3fn.size[2];
        let npair = num_basis*(num_basis+1)/2;
        for i_spin in 0..spin_channel {
            let mut vk_s = &mut vk[i_spin];
            *vk_s = MatrixUpper::new(npair,0.0_f64);
            let eigv_s = &eigv[i_spin];
            let nw = occupied_orbital_count(&occupation[i_spin]);
            if nw>0 {
                if std::env::var("REST_K_STAT").is_ok() {
                    println!("[k-stat] unscreened K: spin={} nw={} num_basis={} num_auxbas={}", i_spin, nw, num_basis, num_auxbas);
                }
                let mut tmp_mat = MatrixFull::new([num_basis,nw],0.0_f64);
                tmp_mat.data.iter_mut().zip(eigv_s.iter_submatrix(0..num_basis,0..nw))
                    .for_each(|value| {*value.0 = *value.1});
                let reduced_eigv_s = tmp_mat;
                let occ_s = &occupation[i_spin][0..nw];
                //let mut tmp_b = MatrixFull::new([num_basis,num_basis],0.0_f64);
                let (sender, receiver) = channel();
                ri3fn.par_iter_auxbas(0..num_auxbas).unwrap().for_each_with(sender, |s, m| {

                    // To ensure the efficiency, we disable the openmp ability of openblase within the rayon parallel region
                    omp_set_num_threads_wrapper(1);

                    let mut reduced_ri3fn = MatrixFullSlice {
                        size:  &[num_basis,num_basis], 
                        indicing: &[1,num_basis],
                        data: m,
                    };
                    //tmp_mat: copy of related eigenvalue; reduced_ri3fn: certain part of ri3fn
                    let mut tmp_mc = MatrixFull::new([num_basis,nw],0.0_f64);
                    //tmp_mc = ri3fn \cdot eigv
                    tmp_mc.to_matrixfullslicemut().lapack_dgemm(&reduced_ri3fn, &reduced_eigv_s.to_matrixfullslice(), 'N', 'N', 1.0, 0.0);
                    //tmp_mat = tmp_mc (ri3fn \cdot eigv)
                    let mut tmp_mat = tmp_mc.clone();
                    //tmp_mat = tmp_mc * occ
                    tmp_mat.data.chunks_exact_mut(tmp_mat.size[0]).zip(occ_s.iter()).for_each(|(to_value, from_value)| {
                        to_value.iter_mut().for_each(|to_value| {*to_value = *to_value*from_value});
                    });

                    let mut vk_mu = MatrixFull::new([num_basis,num_basis],0.0_f64);
                    // vk_mu = tmp_mat \cdot tmp_mc.T  ((ri3fn \cdot eigv * occ) \cdot (ri3fn \cdot eigv)^T)
                    vk_mu.lapack_dgemm(&mut tmp_mat, &mut tmp_mc, 'N', 'T', 1.0, 0.0);

                    // filter out the upper part of vk_mu
                    let mut tmp_mat = MatrixUpper::from_vec(npair, vk_mu.data.iter().enumerate().filter(|(i,v)| i%num_basis<=i/num_basis)
                        .map(|(i,v)| v.clone() ).collect_vec()).unwrap();

                    s.send(tmp_mat).unwrap()
                });
                receiver.into_iter().for_each(|vk_mu_upper| {
                    vk_s.data.par_iter_mut()
                        .zip(vk_mu_upper.data.par_iter()).for_each(|value| {
                        *value.0 += *value.1
                    })
                });
            }
        }
        //// for each spin channel
        //vk.iter_mut().zip(eigv.iter()).for_each(|(vk_s,eigv_s)| {
        //});

    };

    if scaling_factor!=1.0f64 {
        for i_spin in (0..spin_channel) {
            vk[i_spin].data.par_iter_mut().for_each(|f| *f = *f*scaling_factor)
        }
    };

    // reuse the default omp_num_threads setting
    omp_set_num_threads_wrapper(default_omp_num_threads);


    vk
}

pub fn scf(mol:Molecule, mpi_operator: &Option<MPIOperator>) -> anyhow::Result<SCF> {
    let dt0 = time::Local::now();

    if mol.ctrl.ri_jk.cuda_device.is_some() {
        anyhow::bail!("CUDA RI-K is currently supported only by the CLI driver");
    }
    let mut scf_data = SCF::build(mol, mpi_operator);
    try_scf_without_build(&mut scf_data, mpi_operator)?;

    let dt2 = time::Local::now();
    if scf_data.mol.ctrl.print_level>0 {
        println!("the job costs {:16.2} seconds",(dt2.timestamp_millis()-dt0.timestamp_millis()) as f64 /1000.0)
    };

    //if scf_data.empirical_dispersion_energy != 0.0 {
    //    scf_data.scf_energy += scf_data.empirical_dispersion_energy
    //}

    Ok(scf_data)
}

/// AO -> MO transformation of the symmetric-format RI 3-center tensor.
///
/// Dispatch rule, in order:
///   1. if the eigenvector is not backed by a contiguous buffer, use `v02`, which
///      works through the generic `BasicMatrix` interface;
///   2. otherwise contract the *narrower* of the two requested blocks first.
///      `m1` preslices the column (ket) block, `m2` preslices the row (bra) block.
///      The two kernels are algebraically identical and differ only in which
///      side carries the `dsymm`, so the cheap order costs
///      `n^2 * min(|row|, |col|) + n * |row| * |col|` per auxiliary function
///      instead of `n^2 * nmo + n * |row| * |col|`.
///
/// The per-orbital and per-block callers of RI-GW request (1, nmo) and
/// (block, nmo) shapes, where the column block is the whole MO space. Those go
/// through `m2` and no longer pay `n^2 * nmo` per auxiliary function.
fn ao2mo_rayon<'a, T, P>(eigenvector: &T, rimat_chunk: &P, row_dim: std::ops::Range<usize>, column_dim: std::ops::Range<usize>, map: Option<&ri_jk::PairMap>)
-> anyhow::Result<(RIFull<f64>, std::ops::Range<usize>, std::ops::Range<usize>)>
    where T: BasicMatrix<'a, f64>+std::marker::Sync,
          P: BasicMatrix<'a, f64>
{
    // `m1` and `m2` walk the eigenvector through raw offsets, which assumes a
    // contiguous, column-major `[nao, nmo]` buffer. Anything else goes to `v02`,
    // which only uses the generic `BasicMatrix` interface.
    let nao = eigenvector.size()[0];
    let slicable = eigenvector.data_ref().is_some()
        && eigenvector.is_contiguous()
        && eigenvector.indicing() == [1, nao];
    if !slicable {
        return ao2mo_rayon_v02(eigenvector, rimat_chunk, row_dim, column_dim, map);
    }
    if row_dim.len() < column_dim.len() {
        ao2mo_rayon_m2(eigenvector, rimat_chunk, row_dim, column_dim, map)
    } else {
        ao2mo_rayon_m1(eigenvector, rimat_chunk, row_dim, column_dim, map)
    }
}

fn ao2mo_rayon_v01<'a, T, P>(eigenvector: &T, rimat_chunk: &P, row_dim: std::ops::Range<usize>, column_dim: std::ops::Range<usize>, map: Option<&ri_jk::PairMap>)
-> anyhow::Result<(RIFull<f64>, std::ops::Range<usize>, std::ops::Range<usize>)>
    where T: BasicMatrix<'a, f64>+std::marker::Sync,
          P: BasicMatrix<'a, f64>
{
    // In this subroutine, we call the lapack dgemm in a rayon parallel environment.
    // In order to ensure the efficiency, we disable the openmp ability and re-open it in the end of subroutien
    let default_omp_num_threads = omp_get_num_threads_wrapper();
    //utilities::omp_set_num_threads_wrapper(1);

    let num_basis = eigenvector.size()[0];
    let num_state = eigenvector.size()[1];
    let num_bpair = rimat_chunk.size()[0];
    let num_auxbs = rimat_chunk.size()[1];
    let num_loc_row = row_dim.len();
    let num_loc_col = column_dim.len();
    let mut rimo = RIFull::new([num_auxbs, num_loc_row, num_loc_col],0.0);
    let (sender, receiver) = channel();

    rimat_chunk.data_ref().unwrap().par_chunks_exact(num_bpair).enumerate().for_each_with(sender, |s, (i_auxbs, m)| {

        // To ensure the efficiency, we disable the openmp ability of openblase within the rayon parallel region
        omp_set_num_threads_wrapper(1);

        let mut loc_ri3mo = MatrixFull::new([row_dim.len(), column_dim.len()],0.0_f64);
        let mut reduced_ri = MatrixFull::new([num_basis, num_basis], 0.0_f64);
        // Unpruned tensors have one row per packed pair, a storage-level pruned tensor only the
        // retained rows (their (mu, nu) come from the map).
        ri_jk::fill_ao_matrix_from_column(m, map, &mut reduced_ri);

        let mut tmp_mat = MatrixFull::new([num_basis,num_state], 0.0_f64);
        _dsymm(&reduced_ri, eigenvector, &mut tmp_mat, 'L', 'U', 1.0, 0.0);

        _dgemm(
            &tmp_mat, ((0..num_basis),row_dim.clone()), 'T',
            eigenvector, ((0..num_basis),column_dim.clone()), 'N',
            &mut loc_ri3mo, (0..row_dim.len(), 0..column_dim.len()),
            1.0, 0.0
        );
        s.send((loc_ri3mo, i_auxbs)).unwrap()
    });
    receiver.into_iter().for_each(|(loc_ri3mo, i_auxbs)| {
        rimo.copy_from_matr(0..num_loc_row, 0..num_loc_col, i_auxbs, 2, &loc_ri3mo, 0..num_loc_row, 0..num_loc_col)
    });

    omp_set_num_threads_wrapper(default_omp_num_threads);

    Ok((rimo, row_dim, column_dim))
}

fn ao2mo_rayon_v02<'a, T, P>(eigenvector: &T, rimat_chunk: &P, row_dim: std::ops::Range<usize>, column_dim: std::ops::Range<usize>, map: Option<&ri_jk::PairMap>)
-> anyhow::Result<(RIFull<f64>, std::ops::Range<usize>, std::ops::Range<usize>)>
    where T: BasicMatrix<'a, f64>+std::marker::Sync,
          P: BasicMatrix<'a, f64>
{
    // In this subroutine, we call the lapack dgemm in a rayon parallel environment.
    // In order to ensure the efficiency, we disable the openmp ability and re-open it in the end of subroutien
    let default_omp_num_threads = omp_get_num_threads_wrapper();
    //utilities::omp_set_num_threads_wrapper(1);

    let num_basis = eigenvector.size()[0];
    let num_state = eigenvector.size()[1];
    let num_bpair = rimat_chunk.size()[0];
    let num_auxbs = rimat_chunk.size()[1];
    let num_loc_row = row_dim.len();
    let num_loc_col = column_dim.len();
    let mut rimo = RIFull::new([num_auxbs, num_loc_row, num_loc_col],0.0);
    let (sender, receiver) = channel();

    rimat_chunk.data_ref().unwrap().par_chunks_exact(num_bpair).enumerate().for_each_with(sender, |s, (i_auxbs, m)| {

        // To ensure the efficiency, we disable the openmp ability of openblase within the rayon parallel region
        omp_set_num_threads_wrapper(1);

        let mut loc_ri3mo = MatrixFull::new([row_dim.len(), column_dim.len()],0.0_f64);
        let mut reduced_ri = MatrixFull::new([num_basis, num_basis], 0.0_f64);
        // Unpruned tensors have one row per packed pair, a storage-level pruned tensor only the
        // retained rows (their (mu, nu) come from the map).
        ri_jk::fill_ao_matrix_from_column(m, map, &mut reduced_ri);

        let mut tmp_mat = MatrixFull::new([num_basis,num_state], 0.0_f64);
        _dsymm(&reduced_ri, eigenvector, &mut tmp_mat, 'L', 'U', 1.0, 0.0);

        _dgemm(
            &tmp_mat, ((0..num_basis),row_dim.clone()), 'T',
            eigenvector, ((0..num_basis),column_dim.clone()), 'N',
            &mut loc_ri3mo, (0..row_dim.len(), 0..column_dim.len()),
            1.0, 0.0
        );
        s.send((loc_ri3mo, i_auxbs)).unwrap()
    });
    receiver.into_iter().for_each(|(loc_ri3mo, i_auxbs)| {
        rimo.copy_from_matr(0..num_loc_row, 0..num_loc_col, i_auxbs, 2, &loc_ri3mo, 0..num_loc_row, 0..num_loc_col)
    });

    omp_set_num_threads_wrapper(default_omp_num_threads);

    Ok((rimo, row_dim, column_dim))
}

/// M1-optimized AO→MO transformation for a block of occupied (or virtual) orbitals.
///
/// Compared to `ao2mo_rayon_v02`, this routine contracts the *smaller* side
/// first in the dsymm step: instead of computing `tmp_mat = reduced_ri × eigenvector`
/// over the full eigenvector `[nao, nmo]` and then slicing, we pre-slice
/// `eigenvector[:, column_dim]` once (one-time copy of `[nao, |column_dim|]`)
/// and run dsymm on the smaller RHS. This saves a factor `nmo / |column_dim|`
/// in dsymm FLOPs.
///
/// Used by streaming PT2 (`*_pt2_rayon_streaming` in `ri_pt2/mod.rs`), where
/// `column_dim` is a small block of occupied orbitals (typical |column_dim| ≤ 64)
/// rather than the full `nocc`. The full `ri3mo` tensor is never materialized.
pub(crate) fn ao2mo_rayon_m1<'a, T, P>(
    eigenvector: &T,
    rimatr_chunk: &P,
    row_dim: std::ops::Range<usize>,
    column_dim: std::ops::Range<usize>,
    map: Option<&ri_jk::PairMap>,
) -> anyhow::Result<(RIFull<f64>, std::ops::Range<usize>, std::ops::Range<usize>)>
where T: BasicMatrix<'a, f64> + std::marker::Sync,
      P: BasicMatrix<'a, f64>
{
    let default_omp_num_threads = omp_get_num_threads_wrapper();

    let num_basis = eigenvector.size()[0];
    //let num_state = eigenvector.size()[1];
    let num_bpair = rimatr_chunk.size()[0];
    let num_auxbs = rimatr_chunk.size()[1];
    let num_loc_row = row_dim.len();
    let num_loc_col = column_dim.len();

    // M1 optimization: pre-slice eigenvector to the occ block.
    // Cost: one-time copy of [nao, |column_dim|] = num_basis * num_loc_col * 8 bytes.
    // For num_loc_col=64, num_basis=3035: ~1.5 MB. Negligible.
    let mut eigvec_occ_data = vec![0.0_f64; num_basis * num_loc_col];
    let eigvec_src = eigenvector.data_ref().expect("eigenvector must be contiguous");
    for j in 0..num_loc_col {
        let src_off = (column_dim.start + j) * num_basis;
        let dst_off = j * num_basis;
        eigvec_occ_data[dst_off..dst_off + num_basis]
            .copy_from_slice(&eigvec_src[src_off..src_off + num_basis]);
    }
    let eigvec_occ = MatrixFull::from_vec([num_basis, num_loc_col], eigvec_occ_data).unwrap();

    let mut rimo = RIFull::new([num_auxbs, num_loc_row, num_loc_col], 0.0);
    let (sender, receiver) = channel();

    rimatr_chunk.data_ref().unwrap().par_chunks_exact(num_bpair).enumerate().for_each_with(sender, |s, (i_auxbs, m)| {

        omp_set_num_threads_wrapper(1);

        let mut reduced_ri = MatrixFull::new([num_basis, num_basis], 0.0_f64);
        // Unpruned tensors have one row per packed pair, a storage-level pruned tensor only the
        // retained rows (their (mu, nu) come from the map).
        ri_jk::fill_ao_matrix_from_column(m, map, &mut reduced_ri);

        // M1: dsymm with sliced eigenvector [nao, |column_dim|] (NOT full [nao, nmo])
        let mut tmp_mat = MatrixFull::new([num_basis, num_loc_col], 0.0_f64);
        _dsymm(&reduced_ri, &eigvec_occ, &mut tmp_mat, 'L', 'U', 1.0, 0.0);

        // dgemm: eigenvector[:, row_dim].T × tmp_mat -> [num_loc_row, num_loc_col]
        // loc_ri3mo[a, i] = sum_u eigenvector[u, a] * tmp_mat[u, i]
        let mut loc_ri3mo = MatrixFull::new([num_loc_row, num_loc_col], 0.0_f64);
        _dgemm(
            eigenvector, ((0..num_basis), row_dim.clone()), 'T',
            &tmp_mat, ((0..num_basis), (0..num_loc_col)), 'N',
            &mut loc_ri3mo, ((0..num_loc_row), (0..num_loc_col)),
            1.0, 0.0
        );
        s.send((loc_ri3mo, i_auxbs)).unwrap()
    });
    receiver.into_iter().for_each(|(loc_ri3mo, i_auxbs)| {
        rimo.copy_from_matr(0..num_loc_row, 0..num_loc_col, i_auxbs, 2, &loc_ri3mo, 0..num_loc_row, 0..num_loc_col)
    });

    omp_set_num_threads_wrapper(default_omp_num_threads);

    Ok((rimo, row_dim, column_dim))
}

/// M2-optimized AO->MO transformation: contracts the *row* (bra) block first.
///
/// Mirror image of `ao2mo_rayon_m1`. Where `m1` preslices the eigenvector to the
/// requested *column* block and computes `tmp = A x C[:, col]`, this routine
/// preslices the *row* block and computes `w = A x C[:, row]` followed by
/// `out[a, i] = sum_u w[u, a] C[u, i]`. Both give the same `[naux, |row|, |col|]`
/// tensor, and both cost `n^2 * (sliced block) + n * |row| * |col|` per auxiliary
/// function, so together they cover the cheap contraction order for any block
/// shape.
///
/// Use this whenever `|row_dim| < |column_dim|`. The case that motivates it is
/// RI-GW, which asks for one MO row at a time against the full MO space
/// (`|row| = 1`, `|col| = nmo`): contracting the column side first costs
/// `n^2 * nmo` per auxiliary function for a single row, while contracting the
/// row side costs `n^2 + n * nmo`.
pub(crate) fn ao2mo_rayon_m2<'a, T, P>(
    eigenvector: &T,
    rimatr_chunk: &P,
    row_dim: std::ops::Range<usize>,
    column_dim: std::ops::Range<usize>,
    map: Option<&ri_jk::PairMap>,
) -> anyhow::Result<(RIFull<f64>, std::ops::Range<usize>, std::ops::Range<usize>)>
where T: BasicMatrix<'a, f64> + std::marker::Sync,
      P: BasicMatrix<'a, f64>
{
    let default_omp_num_threads = omp_get_num_threads_wrapper();

    let num_basis = eigenvector.size()[0];
    let num_bpair = rimatr_chunk.size()[0];
    let num_auxbs = rimatr_chunk.size()[1];
    let num_loc_row = row_dim.len();
    let num_loc_col = column_dim.len();

    // M2: pre-slice eigenvector to the bra (row) block.
    // Cost: one-time copy of [nao, |row|] doubles.
    let mut eigvec_row_data = vec![0.0_f64; num_basis * num_loc_row];
    let eigvec_src = eigenvector.data_ref().expect("ao2mo_rayon_m2 requires a contiguous eigenvector");
    for a in 0..num_loc_row {
        let src_off = (row_dim.start + a) * num_basis;
        let dst_off = a * num_basis;
        eigvec_row_data[dst_off..dst_off + num_basis]
            .copy_from_slice(&eigvec_src[src_off..src_off + num_basis]);
    }
    let eigvec_row = MatrixFull::from_vec([num_basis, num_loc_row], eigvec_row_data).unwrap();

    let mut rimo = RIFull::new([num_auxbs, num_loc_row, num_loc_col], 0.0);
    let (sender, receiver) = channel();

    rimatr_chunk.data_ref().unwrap().par_chunks_exact(num_bpair).enumerate().for_each_with(sender, |s, (i_auxbs, m)| {

        omp_set_num_threads_wrapper(1);

        let mut reduced_ri = MatrixFull::new([num_basis, num_basis], 0.0_f64);
        // Unpruned tensors have one row per packed pair, a storage-level pruned tensor only the
        // retained rows (their (mu, nu) come from the map).
        ri_jk::fill_ao_matrix_from_column(m, map, &mut reduced_ri);

        // M2: dsymm with the sliced bra block, [nao, |row|]
        let mut tmp_mat = MatrixFull::new([num_basis, num_loc_row], 0.0_f64);
        _dsymm(&reduced_ri, &eigvec_row, &mut tmp_mat, 'L', 'U', 1.0, 0.0);

        // out[a, i] = sum_u tmp_mat[u, a] * eigenvector[u, i]
        let mut loc_ri3mo = MatrixFull::new([num_loc_row, num_loc_col], 0.0_f64);
        _dgemm(
            &tmp_mat, ((0..num_basis), (0..num_loc_row)), 'T',
            eigenvector, ((0..num_basis), column_dim.clone()), 'N',
            &mut loc_ri3mo, ((0..num_loc_row), (0..num_loc_col)),
            1.0, 0.0
        );
        s.send((loc_ri3mo, i_auxbs)).unwrap()
    });
    receiver.into_iter().for_each(|(loc_ri3mo, i_auxbs)| {
        rimo.copy_from_matr(0..num_loc_row, 0..num_loc_col, i_auxbs, 2, &loc_ri3mo, 0..num_loc_row, 0..num_loc_col)
    });

    omp_set_num_threads_wrapper(default_omp_num_threads);

    Ok((rimo, row_dim, column_dim))
}

pub fn diagonalize_hamiltonian_outside(scf_data: &SCF, mpi_operator: &Option<MPIOperator>) -> ([MatrixFull<f64>;2], [Vec<f64>;2], usize) {
    let mut eigenvectors = [MatrixFull::empty(),MatrixFull::empty()];
    let mut eigenvalues = [Vec::new(),Vec::new()];
    let mut num_state = 0;

    #[cfg(feature = "mpi")]
    if let Some(mpi_io) = mpi_operator {
        if mpi_io.rank == 0 {
            (eigenvectors, eigenvalues, num_state) = diagonalize_hamiltonian_outside_fast(scf_data);
        }
        for i_spin in 0..scf_data.mol.spin_channel {
            mpi_broadcast_vector(&mpi_io.world, &mut eigenvalues[i_spin], 0);
            mpi_broadcast_matrixfull(&mpi_io.world, &mut eigenvectors[i_spin], 0);
        }
        mpi_broadcast(&mpi_io.world, &mut num_state, 0);


    } else
    {
        (eigenvectors, eigenvalues, num_state) = diagonalize_hamiltonian_outside_fast(scf_data);
    }
    #[cfg(not(feature = "mpi"))]
    { (eigenvectors, eigenvalues, num_state) = diagonalize_hamiltonian_outside_fast(scf_data); }

    // `num_state` (not `scf_data.mol.num_state`) is returned on purpose: a near-singular
    // overlap makes `_hamiltonian_fast_solver` drop the linearly dependent directions, so
    // the eigenvector matrix has fewer columns than there are basis functions. Publishing
    // the reduced count keeps `mol.num_state`, the eigenvalue list and the MO tensors in
    // agreement; the `lapack_dspevx` singular-overlap branch of `prepare_necessary_integrals`
    // reduces `mol.num_state` the same way.
    (eigenvectors, eigenvalues, num_state)
}

#[cfg(feature = "scalapack")]
pub fn diagonalize_hamiltonian_distributed_check(scf_data: &SCF, mpi_operator: &Option<MPIOperator>) -> bool {
    // The `[ctrl] hamiltonian_distributed` keyword forces the decision:
    //   "on"  -> always use the distributed (ScaLAPACK) solver,
    //   "off" -> never use it,
    //   "auto" (default) -> decide by problem size below.
    match scf_data.mol.ctrl.hamiltonian_distributed {
        crate::ctrl_io::HamiltonianDistributedMode::Off => return false,
        crate::ctrl_io::HamiltonianDistributedMode::On => {
            if let Some(mpi_io) = mpi_operator {
                assert!(mpi_io.size >= 2);
                // ScaLAPACK needs a block size strictly smaller than the global
                // dimension; a 1x1 problem has no distributed representation.
                return scf_data.hamiltonian[0].size()[0] >= 2;
            }
            return false;
        }
        crate::ctrl_io::HamiltonianDistributedMode::Auto => {}
    }
    if let Some(mpi_io) = mpi_operator {
        let size = mpi_io.size;
        assert!(size >= 2);
        let (num_grid_row, num_grid_col) = (mpi_io.cblacsgrid.nprow, mpi_io.cblacsgrid.npcol);
        let problem_size = scf_data.hamiltonian[0].size()[0];
        if (256 * num_grid_row as usize > problem_size) && (256 * num_grid_col as usize > problem_size) {
            //println!("matrix too small, return to serial solver.");
            return false;
        }
    }
    else {
        //println!("use solver for smaller problems, return to serial solver.");
        return false;
    }
    //println!("use distributed solver.");
    return true;
}

#[cfg(feature = "scalapack")]

/// 广义本征问题 A·X = B·X·Λ 的相对残差 ‖A·X − B·X·Λ‖_F / (‖A‖_F·‖X‖_F 尺度)。
/// 仅用上三角输入（按对称填充下三角后运算）；X 为列本征矢、w 为对角本征值。
/// 用于分布式求解器的静默质量门：pdsygvx 对小/病态体系（ECP）可能 info=0 却给出
/// 漂移的解（同输入多次运行能量/轨道不同），此检查在 rank 间数据一致时给出全局一致的
/// 回退判据。
#[cfg(feature = "scalapack")]
fn generalized_residual_upper(
    matr_a: &rest_tensors::MatrixUpper<f64>,
    matr_b: &rest_tensors::MatrixUpper<f64>,
    z: &rest_tensors::MatrixFull<f64>,
    w: &Vec<f64>,
) -> f64 {
    use tensors::{MathMatrix, ParMathMatrix};
    let n = z.size()[0];
    let ncol = z.size()[1].min(w.len());
    let mut a = rest_tensors::MatrixFull::new([n, n], 0.0);
    a.iter_matrixupper_mut().unwrap().zip(matr_a.data_ref().unwrap()).for_each(|(to, from)| { *to = *from; });
    a.fill_lower_part_from_upper_unsafe();
    let mut b = rest_tensors::MatrixFull::new([n, n], 0.0);
    b.iter_matrixupper_mut().unwrap().zip(matr_b.data_ref().unwrap()).for_each(|(to, from)| { *to = *from; });
    b.fill_lower_part_from_upper_unsafe();
    // az = A·Z ; bz = B·Z ; then subtract column k scaled by w[k]
    let mut az = rest_tensors::MatrixFull::new([n, ncol], 0.0);
    let mut bz = rest_tensors::MatrixFull::new([n, ncol], 0.0);
    tensors::matrix_blas_lapack::_dgemm(&a, (0..n, 0..n), 'N', z, (0..n, 0..ncol), 'N', &mut az, (0..n, 0..ncol), 1.0, 0.0);
    tensors::matrix_blas_lapack::_dgemm(&b, (0..n, 0..n), 'N', z, (0..n, 0..ncol), 'N', &mut bz, (0..n, 0..ncol), 1.0, 0.0);
    let mut denom = 0.0_f64;
    let mut num = 0.0_f64;
    for k in 0..ncol {
        let wk = w[k];
        for i in 0..n {
            let res = az.data[k * n + i] - wk * bz.data[k * n + i];
            num += res * res;
            denom += az.data[k * n + i] * az.data[k * n + i];
        }
    }
    (num / denom.max(1e-300)).sqrt()
}

#[cfg(feature = "scalapack")]
pub fn diagonalize_hamiltonian_distributed(scf_data: &SCF, mpi_operator: &Option<MPIOperator>) -> ([MatrixFull<f64>;2], [Vec<f64>;2], usize) {

    #[cfg(not(feature = "mpi"))]
    { panic!("try to call distributed solver without mpi. this should not happen."); }

    #[cfg(feature = "mpi")]
    if let Some(mpi_io) = mpi_operator {
        use mpi::traits::*;
        let spin_channel = scf_data.mol.spin_channel;
        let mut num_state = scf_data.mol.num_state;
        let mut eigenvectors = [MatrixFull::empty(),MatrixFull::empty()];
        let mut eigenvalues = [Vec::new(),Vec::new()];

        let grid = &mpi_io.cblacsgrid;
        let world = &mpi_io.world;

        match scf_data.scftype {
            SCFType::RHF | SCFType::UHF => {
                for i_spin in (0..spin_channel) {
                    // ---- 首选：pdsyevd 反变换求解器 ----
                    // 通过 S^{-1/2} A S^{-1/2} 变换后用 pdsyevd（分治法）求标准本征
                    // 问题，数值质量（残差 ~1e-14~1e-15）远优于 pdsygvx（~5e-10）。
                    // ScaLAPACK 的 info 失败时只在属主进程非零，故"求解器失败"判定
                    // 必须做**全局逻辑 AND**——否则部分 rank 回退、其余继续 → 下一次
                    // 集体操作死锁（opt 任务多次 force 求值下间歇挂起的根因）。
                    let mut num_state_inv = scf_data.mol.num_state;
                    let solver_result = _hamiltonian_distributed_solver_inv(
                        &scf_data.hamiltonian[i_spin], &scf_data.ovlp, &mut num_state_inv, grid, world);
                    let ok_local = solver_result.is_some();
                    let mut ok_global = false;
                    world.any_process().all_reduce_into(&ok_local, &mut ok_global, &SystemOperation::logical_and());
                    if !ok_global {
                        println!("WARNING: pdsyevd inverse solver failed on some rank (spin {}); all ranks fall back to serial.", i_spin);
                        (eigenvectors, eigenvalues, num_state) = diagonalize_hamiltonian_outside(scf_data, mpi_operator);
                        return (eigenvectors, eigenvalues, num_state);
                    }
                    let (eigenvector_spin, eigenvalue_spin) = solver_result.unwrap();
                    let n_dim = eigenvector_spin.size()[0];
                    let res_inv = if n_dim <= 4096 { generalized_residual_upper(
                            &scf_data.hamiltonian[i_spin], &scf_data.ovlp,
                            &eigenvector_spin, &eigenvalue_spin) } else { 0.0 };
                    if n_dim <= 4096 && res_inv > 1.0e-10 {
                        println!("WARNING: pdsyevd inverse solver quality gate failed (spin {}, residual {:.3e}); falling back to serial.", i_spin, res_inv);
                        (eigenvectors, eigenvalues, num_state) = diagonalize_hamiltonian_outside(scf_data, mpi_operator);
                        return (eigenvectors, eigenvalues, num_state);
                    }
                    eigenvectors[i_spin] = eigenvector_spin;
                    eigenvalues[i_spin] = eigenvalue_spin;
                    // A near-singular overlap drops the linearly dependent directions, so the
                    // distributed solver may return fewer states than there are basis
                    // functions; publish that count like the serial path does.
                    if num_state_inv < num_state { num_state = num_state_inv; }
                }
            },
            SCFType::ROHF => {
                // ---- 首选：pdsyevd 反变换（同 RHF/UHF；失败判定全局 AND 防分歧死锁）----
                let mut num_state_inv = scf_data.mol.num_state;
                let solver_result = _hamiltonian_distributed_solver_inv(
                    scf_data.roothaan_hamiltonian.as_ref().unwrap(), &scf_data.ovlp, &mut num_state_inv, grid, world);
                let ok_local = solver_result.is_some();
                let mut ok_global = false;
                world.any_process().all_reduce_into(&ok_local, &mut ok_global, &SystemOperation::logical_and());
                if !ok_global {
                    println!("WARNING: pdsyevd inverse solver failed on some rank (ROHF); all ranks fall back to serial.");
                    (eigenvectors, eigenvalues, num_state) = diagonalize_hamiltonian_outside(scf_data, mpi_operator);
                    return (eigenvectors, eigenvalues, num_state);
                }
                let (eigenvector, eigenvalue) = solver_result.unwrap();
                let n_dim = eigenvector.size()[0];
                let res_inv = if n_dim <= 4096 { generalized_residual_upper(
                        scf_data.roothaan_hamiltonian.as_ref().unwrap(), &scf_data.ovlp,
                        &eigenvector, &eigenvalue) } else { 0.0 };
                if n_dim <= 4096 && res_inv > 1.0e-10 {
                    println!("WARNING: pdsyevd inverse solver quality gate failed (ROHF, residual {:.3e}); falling back to serial.", res_inv);
                    (eigenvectors, eigenvalues, num_state) = diagonalize_hamiltonian_outside(scf_data, mpi_operator);
                    return (eigenvectors, eigenvalues, num_state);
                }
                eigenvectors[0] = eigenvector;
                eigenvalues[0] = eigenvalue;
                if num_state_inv < num_state { num_state = num_state_inv; }
            }
        };
        (eigenvectors, eigenvalues, num_state)

    } else
    {
        panic!("try to call distributed solver with null mpi operator. this should not happen.");
    }

}

pub fn diagonalize_hamiltonian_outside_fast(scf_data: &SCF)  -> ([MatrixFull<f64>;2], [Vec<f64>;2], usize) {
    let spin_channel = scf_data.mol.spin_channel;
    let mut num_state = scf_data.mol.num_state;
    let dt1 = time::Local::now();

    let mut eigenvectors = [MatrixFull::empty(),MatrixFull::empty()];
    let mut eigenvalues = [Vec::new(),Vec::new()];

    match scf_data.scftype {
        SCFType::RHF | SCFType::UHF => {
            for i_spin in (0..spin_channel) {
                let (eigenvector_spin, eigenvalue_spin)=
                    _hamiltonian_fast_solver(&scf_data.hamiltonian[i_spin], &scf_data.ovlp, &mut num_state).unwrap();
                    //self.hamiltonian[i_spin].to_matrixupperslicemut()
                    //.lapack_dspgvx(self.ovlp.to_matrixupperslicemut(),num_state).unwrap();
                eigenvectors[i_spin] = eigenvector_spin;
                eigenvalues[i_spin] = eigenvalue_spin;
            }
        },
        SCFType::ROHF => {
            // diagonalize Roothaan Fock matrix
            let (eigenvector, eigenvalue)=
                _hamiltonian_fast_solver(scf_data.roothaan_hamiltonian.as_ref().unwrap(), &scf_data.ovlp, &mut num_state).unwrap();
            eigenvectors[0] = eigenvector;
            eigenvalues[0] = eigenvalue;
        }
    };
    (eigenvectors, eigenvalues, num_state)
}

pub fn diagonalize_hamiltonian_outside_rayon(scf_data: &SCF) -> ([MatrixFull<f64>;2], [Vec<f64>;2], usize) {
    let spin_channel = scf_data.mol.spin_channel;
    let num_state = scf_data.mol.num_state;
    //println!("diagonalize_hamiltonian_outside_rayon: num_state {}", num_state);
    let dt1 = time::Local::now();
    let mut num_state_out = num_state;

    let mut eigenvectors = [MatrixFull::empty(),MatrixFull::empty()];
    let mut eigenvalues = [Vec::new(),Vec::new()];

    match scf_data.scftype {
        SCFType::ROHF => {
            // diagonalize Roothaan Fock matrix
            let (eigenvector, eigenvalue, tmp_num_state_out)=
                _dspgvx(scf_data.roothaan_hamiltonian.as_ref().unwrap(), &scf_data.ovlp, num_state).unwrap();
            eigenvectors[0] = eigenvector;
            eigenvalues[0] = eigenvalue;
            if tmp_num_state_out < num_state_out {
                num_state_out = tmp_num_state_out;
            }
        },
        SCFType::RHF | SCFType::UHF => {
            for i_spin in (0..spin_channel) {
                let (eigenvector_spin, eigenvalue_spin, tmp_num_state_out)=
                    _dspgvx(&scf_data.hamiltonian[i_spin], &scf_data.ovlp, num_state).unwrap();
                    //self.hamiltonian[i_spin].to_matrixupperslicemut()
                    //.lapack_dspgvx(self.ovlp.to_matrixupperslicemut(),num_state).unwrap();
                eigenvectors[i_spin] = eigenvector_spin;
                eigenvalues[i_spin] = eigenvalue_spin;
                if tmp_num_state_out < num_state_out {
                    num_state_out = tmp_num_state_out;
                }
            }
        }
    }

    (eigenvectors,eigenvalues, num_state_out)
}

pub fn semi_diagonalize_hamiltonian_outside(scf_data: &SCF) -> (Option<[MatrixFull<f64>; 2]>, Option<[Vec<f64>; 2]>, Option<[MatrixFull<f64>; 2]>, usize) {
    // the restricted open-shell singlet has a hole in the beta channel
    // at index nc (orbital a), so the Knowles spaces below (built from
    // lumo[1] = nc) are invalid for it; use the dedicated OSS scheme
    if scf_data.mol.ctrl.oss_roks {
        return oss_roks::semi_diagonalize_hamiltonian_outside_oss(scf_data);
    }

    // The Knowles d/s/v blocks below are `lumo`-based ranges, i.e. they assume
    // that the occupied orbitals of each spin channel are exactly
    // `0..lumo[spin]`. That holds for an Aufbau occupation but not for a
    // non-Aufbau one (e.g. a MOM hole below the HOMO, where an occupied
    // orbital sits *above* `lumo`): one of the diagonalization blocks would
    // then contain both occupied and virtual orbitals, and rotating inside it
    // would change the reference determinant rather than just the basis.
    // Fall back to the occupation-based scheme in that case.
    if !occupation_is_index_contiguous(scf_data) {
        if scf_data.mol.ctrl.print_level > 0 {
            println!("ROHF semi-canonicalization: non-Aufbau occupation detected; using the occupation-based per-spin scheme (the Knowles d/s/v ranges are not valid here)");
        }
        return semi_diagonalize_from_occupation(scf_data);
    }

    // get the semi-canonical orbitals for RO-xDH calculations
    // See Knowles et al., Chem. Phys. Lett. 186(2), 130–136 (1991)
    let num_state = scf_data.mol.num_state;
    //let num_basis = scf_data.mol.num_basis; 
    let d_idx = 0..scf_data.lumo[1];
    let s_idx = scf_data.lumo[1]..scf_data.lumo[0];
    let v_idx = scf_data.lumo[0]..num_state;
    let ds_idx = 0..scf_data.lumo[0];
    let sv_idx = scf_data.lumo[1]..num_state;

    let fock = [scf_data.hamiltonian[0].to_matrixfull().unwrap(), scf_data.hamiltonian[1].to_matrixfull().unwrap()];

    let idx_list = [ds_idx, v_idx, d_idx, sv_idx];
    let fock_list = [&fock[0], &fock[0], &fock[1], &fock[1]];

    let mut semi_eigenvectors_list = [
        MatrixFull::new([num_state, scf_data.lumo[0]], 0.0),
        MatrixFull::new([num_state, num_state - scf_data.lumo[0]], 0.0),
        MatrixFull::new([num_state, scf_data.lumo[1]], 0.0),
        MatrixFull::new([num_state, num_state - scf_data.lumo[1]], 0.0),
    ];

    for (i, idx) in idx_list.iter().enumerate() {
        // an empty Knowles subspace (e.g. the doubly-occupied set d of a
        // spin channel without closed orbitals, like the beta channel of
        // the H2 triplet with n_beta = 0) must be skipped: LAPACK rejects
        // the 0x0 eigensolver (illegal leading dimension) and the
        // corresponding eigenvectors matrix would be None. The final
        // eigenvector matrix keeps the zero-column block for this subspace
        // (the append below is a no-op for it).
        if idx.is_empty() { continue; }
        let c_slice = scf_data.eigenvectors[0].to_matrixfullslice_columns(idx.clone());
        let c = MatrixFull::from_vec(c_slice.size, c_slice.data.to_vec()).unwrap();

        let fock = apply_projection_operator(&c, fock_list[i], &c);
        let (eigenvectors, _eigenvalues, _) = _dsyevd(&fock, 'V');

        _dgemm_full(&c, 'N', &eigenvectors.unwrap(), 'N', &mut semi_eigenvectors_list[i], 1.0, 0.0);
    }

    let mut semi_eigenvectors: [MatrixFull<f64>; 2] = [
        semi_eigenvectors_list[0].clone(),
        semi_eigenvectors_list[2].clone(),
        ];

    semi_eigenvectors[0].append_column(&semi_eigenvectors_list[1]); // [ c_ds | c_v ]
    semi_eigenvectors[1].append_column(&semi_eigenvectors_list[3]); // [ c_d  | c_sv ]

    let mut semi_fock = [MatrixFull::new([num_state, num_state], 0.0), MatrixFull::new([num_state, num_state], 0.0)];
    let mut semi_eigenvalues = [Vec::new(), Vec::new()];

    for i_spin in 0..2 {
        let fock_tmp = apply_projection_operator(&semi_eigenvectors[i_spin], &fock[i_spin], &semi_eigenvectors[i_spin]);
    
        let diag_terms: Vec<f64> = fock_tmp.get_diagonal_terms().unwrap().into_iter().map(|&x| x).collect();
        
        semi_fock[i_spin] = fock_tmp;
        semi_eigenvalues[i_spin] = diag_terms;
    }
    
    (Some(semi_eigenvectors), Some(semi_eigenvalues), Some(semi_fock), num_state)
}

/// Occupation-based semi-canonicalization (generalization of the Knowles
/// d/s/v scheme to an arbitrary occupation pattern).
///
/// Each spin channel is semi-canonicalized independently with its own
/// determinantal Fock:
///
/// ```text
/// F^alpha: alpha-occ = {p : occ[alpha][p] > 0}, alpha-vir = the rest
/// F^beta : beta-occ  = {p : occ[beta ][p] > 0}, beta-vir  = the rest
/// ```
///
/// The occupied/virtual masks are taken from the per-spin occupation
/// vectors (NOT from homo/lumo ranges). That is required whenever the
/// occupation is non-Aufbau, e.g.
///   * the OSS beta channel (hole at `a` below the beta HOMO `b`), and
///   * a high-spin ROHF run with `force_state_occupation` (hole below the HOMO).
/// A range-based block would mix occupied and virtual orbitals inside one
/// diagonalization, which changes the reference determinant instead of just
/// the one-electron basis.
///
/// The two spin channels therefore generally do NOT share the same
/// semi-canonical orbital set: `semi_eigenvectors[0] !=
/// semi_eigenvectors[1]`. The returned semi-eigenvalues are taken as the
/// diagonal of the full `C_semi^T F^sigma C_semi` in global MO index
/// order; they are not assembled by concatenating occ/vir block energies.
/// The columns are scattered back into the original global MO order, so the
/// per-spin occupation vectors stay valid index by index.
fn semi_diagonalize_from_occupation(scf_data: &SCF) -> (Option<[MatrixFull<f64>; 2]>, Option<[Vec<f64>; 2]>, Option<[MatrixFull<f64>; 2]>, usize) {
    let nrow = scf_data.eigenvectors[0].size[0];
    let ncol = scf_data.eigenvectors[0].size[1];

    let fock = [
        scf_data.hamiltonian[0].to_matrixfull().unwrap(),
        scf_data.hamiltonian[1].to_matrixfull().unwrap(),
    ];

    const OCC_THRESHOLD: f64 = 1.0e-6;

    // Per-spin occupied / virtual indices.  Never use `0..homo` or
    // `lumo..num_state` here: for the OSS mixed determinant the beta
    // channel has a hole below its HOMO, so those ranges do not match the
    // actual beta occupied / virtual subspaces.
    let mut occ_idx: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    let mut vir_idx: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    for i in 0..ncol {
        for i_spin in 0..2 {
            if scf_data.occupation[i_spin][i] > OCC_THRESHOLD {
                occ_idx[i_spin].push(i);
            } else {
                vir_idx[i_spin].push(i);
            }
        }
    }

    // Start from the shared restricted MOs and rotate each spin subspace
    // independently.  The output matrices remain in the original global
    // MO column order.
    let mut semi_eigenvectors = [
        scf_data.eigenvectors[0].clone(),
        scf_data.eigenvectors[0].clone(),
    ];

    for i_spin in 0..2 {
        for idx_set in [&occ_idx[i_spin], &vir_idx[i_spin]] {
            let n_sub = idx_set.len();
            if n_sub == 0 {
                continue;
            }

            // Gather the subspace columns of the current restricted MOs.
            let mut c = MatrixFull::new([nrow, n_sub], 0.0);
            for (k, &col) in idx_set.iter().enumerate() {
                for i in 0..nrow {
                    c.data[i + k * nrow] = scf_data.eigenvectors[0].data[i + col * nrow];
                }
            }

            // F_sub = C_sub^T F^sigma C_sub
            let fock_block = apply_projection_operator(&c, &fock[i_spin], &c);
            let (eigvecs, _eigvals, _) = _dsyevd(&fock_block, 'V');
            let eigvecs = eigvecs.unwrap();

            // Scatter C_sub * U back into the same global MO columns.
            for (j, &col) in idx_set.iter().enumerate() {
                for i in 0..nrow {
                    let mut v = 0.0;
                    for k in 0..n_sub {
                        v += c.data[i + k * nrow] * eigvecs.data[k + j * n_sub];
                    }
                    semi_eigenvectors[i_spin].data[i + col * nrow] = v;
                }
            }
        }
    }

    // Full semi-canonical Fock and eigenvalues in global index order.
    let mut semi_fock = [
        MatrixFull::new([ncol, ncol], 0.0),
        MatrixFull::new([ncol, ncol], 0.0),
    ];
    let mut semi_eigenvalues = [Vec::new(), Vec::new()];

    for i_spin in 0..2 {
        let fock_tmp = apply_projection_operator(&semi_eigenvectors[i_spin], &fock[i_spin], &semi_eigenvectors[i_spin]);
        let diag_terms: Vec<f64> = fock_tmp.get_diagonal_terms().unwrap().into_iter().map(|&x| x).collect();
        semi_fock[i_spin] = fock_tmp;
        semi_eigenvalues[i_spin] = diag_terms;
    }

    (Some(semi_eigenvectors), Some(semi_eigenvalues), Some(semi_fock), ncol)
}

/// True when, in every spin channel, the occupied orbitals are exactly
/// `0..nocc` (an "index-contiguous" / Aufbau occupation).
///
/// The Knowles d/s/v blocks in [`semi_diagonalize_hamiltonian_outside`] are
/// built from `lumo[spin]` ranges and are only valid under this assumption.
fn occupation_is_index_contiguous(scf_data: &SCF) -> bool {
    (0..scf_data.mol.spin_channel.min(2)).all(|i_spin| {
        let occ = &scf_data.occupation[i_spin];
        let nocc = occ.iter().filter(|&&o| o > 0.5).count();
        occ[..nocc].iter().all(|&o| o > 0.5) && occ[nocc..].iter().all(|&o| o <= 0.5)
    })
}

pub fn generate_occupation_outside(scf_data: &mut SCF) -> ([Vec<f64>;2], [usize;2], [usize;2]) {
    let mut occ = [vec![],vec![]];
    let mut homo = [0,0];
    let mut lumo = [0,0];
    match scf_data.mol.ctrl.occupation_type {
        OCCType::INTEGER => {
            (occ,homo,lumo) = generate_occupation_integer(&scf_data.mol,&scf_data.scftype);
        },
        OCCType::ATMSAD => {
            (occ,homo,lumo) = generate_occupation_sad(scf_data.mol.geom.elem.get(0).unwrap(),scf_data.mol.num_state, scf_data.mol.ecp_electrons);
        },
        OCCType::FRAC => {
            (occ,homo,lumo) = generate_occupation_frac_occ(&scf_data.mol,&scf_data.scftype, &scf_data.eigenvalues, scf_data.mol.ctrl.frac_tolerant);
        }
    }

    let mut force_occ = scf_data.mol.ctrl.force_state_occupation.clone();

    if force_occ.len()>0 {
        adapt_occupation_with_force_projection(
        &mut occ, &mut homo, &mut lumo,
        &mut force_occ, 
        &scf_data.scftype, 
        &scf_data.eigenvectors, 
        &scf_data.ovlp, 
        &scf_data.ref_eigenvectors,
        scf_data.mom_running_ref.as_ref());
        // The projection above runs on a scratch copy of the constraints (it
        // needs `&mut`, while this function reads the molecule). Its result --
        // which orbital currently carries the constraint, in which channel, with
        // what overlap -- is the state of the calculation, and the MOM reference
        // lifecycle (`SCF::mom_commit_reference`, which rolls `prev_state` with
        // the reference) has to see it. Without this write-back the control block
        // keeps its initial `curr_state = 0` and a commit would roll the tracked
        // orbital to index 0 -- i.e. the state silently collapses to whatever
        // orbital 0 is.
        for (dst, src) in scf_data.mol.ctrl.force_state_occupation.iter_mut().zip(force_occ.iter()) {
            dst.set_selection(src.get_curr_state(), src.get_curr_spin(), src.get_overlap());
        }
        if scf_data.mol.ctrl.print_level>=2 {
            let mut window = [occ[0].len()-1,0];
            force_occ.iter().map(|x| x.get_check_window())
                .for_each(|[x,y]| {
                    if x< window[0] {window[0] = x};
                    if y>window[1] {window[1]=y}
                });
            println!("Occupation in Alpha Channel ({}-{}):", window[0], window[1]);
            let mut output = String::new();
            &occ[0][window[0]..window[1]].iter().enumerate().for_each(|(li,x)| {
                output = format!("{} ({:4}, {:6.3})", output, li+window[0], x);
                if (li+1)%5 == 0 {
                    output = format!("{}\n", output);
                }
            });
            println!("{}",output);
            if scf_data.mol.spin_channel == 2{
                println!("Occupation in Beta Channel: ({}-{}):", window[0], window[1]);
                let mut output = String::new();
                &occ[1][window[0]..window[1]].iter().enumerate().for_each(|(li,x)| {
                    output = format!("{} ({:4}, {:6.3})", output, li+window[0], x);
                    if (li+1)%5 == 0 {
                        output = format!("{}\n", output);
                    }
                });
                println!("{}",output);
            }
        }
    }



    (occ, homo, lumo)
}

pub fn generate_density_matrix_outside(scf_data: &SCF) -> Vec<MatrixFull<f64>>{
    let t_dm = std::time::Instant::now();

    // let num_basis = scf_data.mol.num_basis;
    // let num_state = scf_data.mol.num_state;
    let [num_basis, num_state] = scf_data.eigenvectors[0].size();
    let spin_channel = scf_data.mol.spin_channel;
    // let homo = &scf_data.homo;
    // println!("homo: {:?}", &homo);
    let mut dm = vec![
        MatrixFull::empty(),
        MatrixFull::empty()
        ];
    (0..spin_channel).into_iter().for_each(|i_spin| {
        let mut dm_s = &mut dm[i_spin];
        *dm_s = MatrixFull::new([num_basis,num_basis],0.0);
        let eigv_s = if let SCFType::ROHF = scf_data.scftype {
            &scf_data.eigenvectors[0]
        } else {
            &scf_data.eigenvectors[i_spin]
        };
        let occ_s =  &scf_data.occupation[i_spin];

        let nw = occupied_orbital_count(&scf_data.occupation[i_spin]);
        //println!("number of occupied orbitals from dm generation: {}", nw);

        let mut weight_eigv = MatrixFull::new([num_basis, num_state],0.0_f64);
        //let mut weight_eigv = eigv_s.clone();
        weight_eigv.par_iter_columns_mut(0..nw).unwrap().zip(eigv_s.par_iter_columns(0..nw).unwrap())
            .for_each(|value| {
                value.0.into_iter().zip(value.1.into_iter()).for_each(|value| {
                    *value.0 = *value.1
                })
            });

        // prepare weighted eigenvalue matrix wC
        weight_eigv.par_iter_columns_mut(0..nw).unwrap().zip(occ_s[0..nw].par_iter()).for_each(|(we,occ)| {
        //weight_eigv.data.chunks_exact_mut(weight_eigv.size[0]).zip(occ_s.iter()).for_each(|(we,occ)| {
            we.iter_mut().for_each(|c| *c = *c*occ);
        });

        // dm = wC*C^{T}
        let _t_dm = std::time::Instant::now();
        _dgemm_full(&weight_eigv,'N',eigv_s, 'T',dm_s, 1.0, 0.0);
        //dm_s.lapack_dgemm(&mut weight_eigv, eigv_s, 'N', 'T', 1.0, 0.0);
        //dm_s.formated_output(5, "full");
    });
    //if let SCFType::ROHF = scf_data.scftype {dm[1]=dm[0].clone()};
    //scf_data.density_matrix = dm;
    if std::env::var("REST_XC_TIME").is_ok() {
        eprintln!("[diag-split] dm {:.3}s", t_dm.elapsed().as_secs_f64());
    }

    dm

}


pub fn initialize_scf(scf_data: &mut SCF, mpi_operator: &Option<MPIOperator>) {

    // Everything below is rebuilt from scratch, and the rebuild assigns the new tensors with
    // `self.rimatr = ...` / `self.grids = ...`, which keeps the previous copy alive until the new
    // one is in place. Dropping them up front removes that overlap, so a re-initialization (every
    // displaced job of a numerical derivative, every optimization step) does not hold two
    // generations of the integral tensors and grids at once.
    // Nothing between here and the rebuild reads them: the initial guess only needs the density
    // and the orbitals, and the post-SCF tensors (`ri3mo`) are rebuilt lazily on demand.
    scf_data.free_large_tensors();

    // update the corresponding geometry information, which is crucial 
    // for preparing the following integrals accurately
    let position = &scf_data.mol.geom.position;
    scf_data.mol.cint_env = scf_data.mol.update_geom_poisition_in_cint_env(position);

    update_basis_from_hdf5chk(scf_data);

    // update the RI-JK algorithms if not clearly specified
    scf_data.update_jk_algorithms_with_mpi(mpi_operator);

    let mut time_mark = utilities::TimeRecords::new();
    time_mark.new_item("Overall", "SCF Preparation");
    time_mark.count_start("Overall");

    time_mark.new_item("CInt", "Two, Three, and Four-center integrals");
    time_mark.count_start("CInt");
    scf_data.prepare_necessary_integrals(mpi_operator);
    time_mark.count("CInt");


    time_mark.new_item("DFT Grids", "Initialization of the tabulated Grids and AOs");
    time_mark.count_start("DFT Grids");
    scf_data.prepare_density_grids();
    time_mark.count("DFT Grids");

    time_mark.new_item("Solvent Calculation", "Initialization of the solvent calculation");
    time_mark.count_start("Solvent Calculation");
    scf_data.prepare_solvent_calculation();
    time_mark.count("Solvent Calculation");

    time_mark.new_item("ISDF", "ISDF initialization");
    time_mark.count_start("ISDF");
    scf_data.prepare_isdf(mpi_operator);
    time_mark.count("ISDF");

    time_mark.new_item("InitGuess", "Prepare initial guess");
    time_mark.count_start("InitGuess");
    // Atomic and molecular initial guesses use the existing CPU path, including
    // when this SCF object is reinitialized for another geometry.
    #[cfg(feature = "experimental-cuda-ri-k")]
    let suspended_cuda = scf_data.suspend_cuda_ri_k();
    initial_guess(scf_data, mpi_operator);
    #[cfg(feature = "experimental-cuda-ri-k")]
    scf_data.restore_cuda_ri_k(suspended_cuda);

    // Density-weighted row pruning (`ctrl.xc_dm_mask`): drop stored AO rows whose
    // density-weighted magnitude is negligible.  Runs once per initialization,
    // right after D exists.
    let dm_mask_tau = scf_data.mol.ctrl.xc_dm_mask;
    if dm_mask_tau > 0.0 {
        let tau = dm_mask_tau;
        if let Some(grids) = &mut scf_data.grids {
            let dropped = grids.apply_density_row_mask(&scf_data.density_matrix, tau);
            if scf_data.mol.ctrl.print_level > 0 {
                println!(" [dm-mask] tau={:.0e}: dropped {} stored AO rows", tau, dropped);
            }
        }
    }

    if ! scf_data.mol.ctrl.atom_sad && scf_data.mol.ctrl.print_level>2 {
        println!("Initial density matrix by Atom SAD:");
        scf_data.density_matrix[0].formated_output(5, "full");
    }
    //println!("======== IGOR debug  for xc components after Initial Guess =======");
    //let dfa = crate::dft::DFA4REST::new_xc(scf_data.mol.spin_channel, scf_data.mol.ctrl.print_level);
    //let post_xc_energy = if let Some(grids) = &scf_data.grids {
    //    dfa.post_xc_exc(&scf_data.mol.ctrl.post_xc, grids, &scf_data.density_matrix, &scf_data.eigenvectors, &scf_data.occupation)
    //} else {
    //    vec![[0.0,0.0]]
    //};
    //post_xc_energy.iter().zip(scf_data.mol.ctrl.post_xc.iter()).for_each(|(energy, name)| {
    //    println!("{:<16}: {:16.8} Ha", name, energy[0]+energy[1]);
    //});
    //println!("======= IGOR debug ========");
    // Optional one-shot pruning of the molecular grid on the initial-guess density
    // (opt-in, `grid_prune_threshold > 0`). The ISDF tables are built from the
    // unpruned grid, so the combination is refused instead of silently mixing two
    // grid sets.
    if scf_data.mol.ctrl.grid_prune_threshold > 0.0 {
        if scf_data.mol.ctrl.use_isdf {
            println!("WARNING: grid_prune_threshold is ignored when use_isdf is enabled (the ISDF tables are built from the unpruned grid)");
        } else if let Some(grids) = scf_data.grids.as_mut() {
            grids.prune_by_density(
                &scf_data.mol,
                &scf_data.density_matrix,
                scf_data.mol.spin_channel,
                scf_data.mol.ctrl.grid_prune_threshold,
            );
        }
    }
    time_mark.count("InitGuess");

    time_mark.count("Overall");
    if scf_data.mol.ctrl.print_level>=2 {
        time_mark.report_all();
    }

}

pub fn scf_without_build(scf_data: &mut SCF, mpi_operator: &Option<MPIOperator>) { try_scf_without_build(scf_data, mpi_operator).expect("SCF failed"); }
pub fn try_scf_without_build(scf_data: &mut SCF, mpi_operator: &Option<MPIOperator>) -> anyhow::Result<()> {
    #[cfg(feature = "experimental-cuda-ri-k")]
    if scf_data.mol.ctrl.ri_jk.cuda_device.is_some() && !scf_data.cuda_ri_k_enabled() {
        anyhow::bail!("CUDA RI-K was requested but has not been initialized");
    }
    #[cfg(not(feature = "experimental-cuda-ri-k"))]
    if scf_data.mol.ctrl.ri_jk.cuda_device.is_some() {
        anyhow::bail!("CUDA RI-K requested but experimental-cuda-ri-k feature is disabled");
    }
    // refresh solvent with the initial-guess density, so that the first Fock
    // build below is already solvent-consistent (chkfile restart converges in
    // few iterations; also fixes the noiter path where solvent_scf stayed None)
    if scf_data.mol.ctrl.solvent_enabled {
        scf_data.refresh_solvent_with_mpi(mpi_operator);
    }
    // ---- PCM-in-DIIS consistency (Gaussian l502 DISPCM=2 default) ------------------
    // The DIIS seed record and the FIRST loop iteration's Fock must carry the solvent
    // potential of the guess density. Without this, `solvent_scf` only appears after
    // the first diagonalization, so the first two DIIS error vectors mix a PCM-less
    // and a PCM-full Fock — an inconsistent history that pollutes the extrapolation
    // for exactly the iterations where the guess is farthest from convergence.
    if scf_data.mol.ctrl.solvent_enabled && scf_data.solvent_scf.is_none() {
        scf_data.refresh_solvent_with_mpi(mpi_operator);
    }
    scf_data.try_generate_hf_hamiltonian(mpi_operator)?;
    scf_data.grad_dm = scf_data.get_grad_dm();

    let mut scf_records=ScfTraceRecord::initialize(&scf_data);

    if scf_data.mol.ctrl.print_level>0 {
        info!("The total energy: {:20.10} Ha by the initial guess",scf_data.scf_energy);
        match scf_data.scftype {
            SCFType::RHF | SCFType::ROHF => {
                info!("Initial grad_dm l2: {:10.5e} Ha", norm(&scf_data.grad_dm[0], "l2"))
            }
            SCFType::UHF => {
                info!("Initial grad_dm l2: ({:10.5e},{:10.5e}) Ha",
                    norm(&scf_data.grad_dm[0], "l2"), norm(&scf_data.grad_dm[1], "l2"))
            }
        }
    }
    //let mut scf_continue = true;
    if scf_data.mol.ctrl.noiter {
        println!("Warning: the SCF iteration is skipped!");
        return Ok(());
    }

    // now prepare the input density matrix for the first iteration and initialize the records
    scf_data.diagonalize_hamiltonian(mpi_operator);
    scf_data.generate_occupation();
    if let Some(st) = &scf_data.mol.ctrl.smear {
        apply_smearing(scf_data, *st, scf_data.mol.ctrl.smear_sigma.unwrap());
        scf_data.current_smear_sigma = scf_data.mol.ctrl.smear_sigma.unwrap();
    }

    // --- Apply guess_mix during the initial-guess stage ---
    // start_mix_cycle == 0 means: perform HOMO–LUMO mixing immediately
    // after the initial diagonalization (i.e. before the first SCF iteration).
    if scf_data.mol.ctrl.guess_mix && scf_data.mol.ctrl.start_mix_cycle == 0_usize {
        println!(">>> guess_mix activated: applying HOMO–LUMO mixing immediately after initial guess (start_mix_cycle = 0).");
        apply_guess_mix(scf_data);
    }    

    scf_data.generate_density_matrix();
    scf_records.update(&scf_data);

    // ------------------------------------------------------------------
    // Solver selection. Once per run: there is no second pass, so nothing has
    // to be saved or restored.
    //
    // A failure here is safe to fall back from: `PexsiSolver::new` only reads
    // the SCF and builds its own pattern and plan.
    // ------------------------------------------------------------------
    #[cfg(feature = "pexsi")]
    let mut pexsi_driver: Option<pexsi_solver::PexsiSolver> = {
        if !pexsi_solver::PexsiSolver::is_enabled(scf_data) {
            // PEXSI not requested — nothing to say.
            None
        } else if mpi_operator.is_none() {
            warn!(
                "PEXSI requires more than one MPI rank; \
                 falling back to diagonalization."
            );
            None
        } else {
            match pexsi_solver::PexsiSolver::new(scf_data, mpi_operator) {
                Ok(driver) => Some(driver),
                Err(e) => {
                    warn!(
                        "PEXSI initialization failed ({e}); \
                         falling back to diagonalization."
                    );
                    None
                }
            }
        }
    };
    // The pole expansion IS the SCF, so the energy has to take the
    // density-matrix route: under PEXSI there are no current eigenvectors to
    // contract against, and the orbital route would silently use stale ones.
    // The user's value is put back before anything downstream sees it.
    let user_dm_only = scf_data.mol.ctrl.use_dm_only;
    let user_acc_etot = scf_data.mol.ctrl.scf_acc_etot;
    #[cfg(feature = "pexsi")]
    if pexsi_driver.is_some() {
        scf_data.mol.ctrl.use_dm_only = true;
        // An energy window tighter than the pole-expansion noise floor cannot
        // close; the density criterion stays the real gate.
        scf_data.mol.ctrl.scf_acc_etot =
            user_acc_etot.max(pexsi_solver::ENERGY_TOLERANCE_FLOOR);
        warn!(
            "PEXSI: energy tolerance relaxed to {:.0e} Ha for this run (user value {:.0e}); \
                the density criterion is the real gate.",
            scf_data.mol.ctrl.scf_acc_etot, user_acc_etot
        );
    }
    // Bookkeeping for the per-iteration line and for the final report. Plain
    // scalars so the loop body compiles with or without the feature.
    #[allow(unused_mut, unused_assignments)]
    let mut step_mu = 0.0_f64;
    #[allow(unused_mut, unused_assignments)]
    let mut step_n_raw = 0.0_f64;
    let mut used_pexsi = false;

    //println!("======== IGOR debug for xc components =======");
    //let dfa = crate::dft::DFA4REST::new_xc(scf_data.mol.spin_channel, scf_data.mol.ctrl.print_level);
    //let post_xc_energy = if let Some(grids) = &scf_data.grids {
    //    dfa.post_xc_exc(&scf_data.mol.ctrl.post_xc, grids, &scf_data.density_matrix, &scf_data.eigenvectors, &scf_data.occupation)
    //} else {
    //    vec![[0.0,0.0]]
    //};
    //post_xc_energy.iter().zip(scf_data.mol.ctrl.post_xc.iter()).for_each(|(energy, name)| {
    //    println!("{:<16}: {:16.8} Ha", name, energy[0]+energy[1]);
    //});
    //println!("======= IGOR debug for xc components ========");

    let mut scf_converge = [false;2];
    let mut guess_mix_applied = (scf_data.mol.ctrl.start_mix_cycle == 0_usize); 
    // ------------------------------------------------------------------
    // The one SCF loop. `solved_by_pexsi` is decided inside, once per
    // iteration, so both solver steps live in the same iteration body:
    // mixing, convergence, records and printing are shared.
    // ------------------------------------------------------------------
    while ! (scf_converge[0] || scf_converge[1]) {
        let dt1 = time::Local::now();

        scf_records.try_prepare_next_input(scf_data, mpi_operator)?;
        // scf_data.grad_dm = scf_data.get_grad_dm();

        let dt1_1 = time::Local::now();
        // ---- solve step: PEXSI or diagonalisation --------------------
        #[cfg(feature = "pexsi")]
        let solved_by_pexsi = match pexsi_driver.as_mut() {
            Some(driver) => {
                let report = driver
                    .solve_step(scf_data, mpi_operator)
                    .unwrap_or_else(|e| panic!("PEXSI solve failed mid-SCF: {e}"));
                step_mu = report.mu;
                step_n_raw = report.num_electrons_raw;
                true
            }
            None => false,
        };
        #[cfg(not(feature = "pexsi"))]
        let solved_by_pexsi = false;

        if !solved_by_pexsi {
            scf_data.diagonalize_hamiltonian(mpi_operator);
            scf_data.generate_occupation();
            if let Some(st) = &scf_data.mol.ctrl.smear {
                let mut sigma = scf_data.mol.ctrl.smear_sigma.unwrap();
                if scf_data.mol.ctrl.smear_anneal {
                    let anneal_start = scf_data.mol.ctrl.start_diis_cycle;
                    let anneal_length = (scf_data.mol.ctrl.max_scf_cycle as f64 * 0.5) as usize;
                    let sigma_min = scf_data
                        .mol
                        .ctrl
                        .smear_sigma_min
                        .unwrap_or_else(|| f64::max(sigma * 0.01, 0.001));
                    sigma = annealed_sigma(
                        sigma,
                        sigma_min,
                        scf_records.num_iter,
                        anneal_start,
                        anneal_length,
                    );
                }
                apply_smearing(scf_data, *st, sigma);
                scf_data.current_smear_sigma = sigma;
            }

            // HOMO–LUMO mixing needs the current orbitals, so it can only run
            // on this branch.
            if scf_data.mol.ctrl.guess_mix
                && !guess_mix_applied
                && (scf_records.num_iter as usize) == scf_data.mol.ctrl.start_mix_cycle
            {
                println!(
                    ">>> guess_mix activated at SCF iteration {}.",
                    scf_records.num_iter
                );
                apply_guess_mix(scf_data);
                scf_records.refresh();
                guess_mix_applied = true;
            }

            scf_data.generate_density_matrix();
        }
        
        let dt1_2 = time::Local::now();

        let dt_solv0 = time::Local::now();
        if scf_data.mol.ctrl.solvent_enabled {
            scf_data.refresh_solvent_with_mpi(mpi_operator);
        }
        let dt_solv1 = time::Local::now();

        if scf_data.mol.ctrl.print_level>1 {
            scf_data.print_homo_lumo_gap()
        };
        let dt1_3 = time::Local::now();
                scf_converge = scf_data.check_scf_convergence(&scf_records);
        // ---- fresh-Fock validation gate ------------------------------------------------
        // With the incremental Fock active, the criteria can pass while the cached J/K
        // still lags the density by the last increment; the energy printed at that
        // point would be systematically off (measured on a tight-criterion w30 run:
        // 3.3e-3 Ha above the fully converged value, independent of the screening
        // tightness). When the criteria pass on a stale cache, force one more
        // iteration with a full rebuild — the accepted energy then comes from a Fock
        // built at exactly the converged density.
        if scf_data.mol.ctrl.incremental_fock
            && (scf_converge[0] || scf_converge[1])
            && incremental::fock_is_stale()
        {
            incremental::request_full_rebuild();
            scf_converge = [false, false];
            println!("[incremental] convergence criteria met on a lagged Fock: one fresh validation iteration follows");
        }
        let dt1_4 = time::Local::now();
        
        // -------------------------
        // If SCF converged earlier than requested mix point,
        // but user requested guess_mix and it hasn't been applied yet,
        // apply mixing now and continue SCF (do NOT exit loop).
        // -------------------------
        if (scf_converge[0] || scf_converge[1]) && scf_data.mol.ctrl.guess_mix && !guess_mix_applied {
            if solved_by_pexsi {
                warn!(
                    "guess_mix was requested at start_mix_cycle = {} but the SCF converged at \
                    {}. Skipping it: HOMO–LUMO mixing needs the current orbitals, which the \
                    PEXSI path does not produce. Use start_mix_cycle = 0 (the mixing then \
                    happens on the initial guess) or the diagonalisation solver.",
                scf_data.mol.ctrl.start_mix_cycle,
                scf_records.num_iter - 1
                );
                guess_mix_applied = true;
            }
            else {
                println!(">>> guess_mix requested at start_mix_cycle = {}, but SCF converged after {} iterations. \
                Applying HOMO-LUMO mixing now and continuing SCF.", scf_data.mol.ctrl.start_mix_cycle, scf_records.num_iter - 1);
    
                // apply mixing and mark as applied
                apply_guess_mix(scf_data);
                scf_records.refresh();
                guess_mix_applied = true;
    
                // rebuild dependent quantities so subsequent SCF iterations are consistent
                scf_data.generate_density_matrix();
                scf_data.try_generate_hf_hamiltonian(mpi_operator)?;
                scf_data.grad_dm = scf_data.get_grad_dm();
                scf_data.diagonalize_hamiltonian(mpi_operator);
                scf_data.generate_occupation();
    
                // IMPORTANT: clear convergence so the while-loop continues
                scf_converge = [false, false];
            }
        }

        scf_records.update(&scf_data);
        let dt1_5 = time::Local::now();


        let dt2 = time::Local::now();
        let timecost = (dt2.timestamp_millis()-dt1.timestamp_millis()) as f64 /1000.0;
        if scf_data.mol.ctrl.print_level > 0 {
            let e_tot = scf_records.scf_energy;
            if solved_by_pexsi {
                // No free-energy decomposition here: the entropy term comes
                // from the orbital occupations, which this solver does not form.
                println!(
                    "PEXSI E {:18.10}  mu {:+.6}  N_raw {:9.6}  iter {:4}  {:8.2}s",
                    e_tot,
                    step_mu,
                    step_n_raw,
                    scf_records.num_iter - 1,
                    timecost
                );
            } else if scf_data.mol.spin_channel == 2 {
                let [square_spin, spin_z] = evaluate_spin_angular_momentum(
                    &scf_data.density_matrix,
                    &scf_data.ovlp,
                    scf_data.mol.spin_channel,
                    &scf_data.mol.num_elec,
                );
                if scf_data.mol.ctrl.smear.is_some() {
                    let sigma = scf_data.current_smear_sigma;
                    let s = scf_data.smearing_entropy;
                    println!(
                        "E(T) {:18.10}  E_free {:18.10}  E0 {:18.10}  S^2 {:5.3}  2S+1 {:5.3}  \
                            iter {:4}  {:8.2}s",
                        e_tot,
                        e_tot - sigma * s,
                        e_tot - 0.5 * sigma * s,
                        square_spin,
                        spin_z,
                        scf_records.num_iter - 1,
                        timecost
                    )
                } else {
                    println!(
                        "Energy: {:18.10} Ha with <S^2> = {:6.3} and <2S+1> = {:6.3} after {:4} \
                            iterations (in {:10.2} seconds).",
                        e_tot,
                        square_spin,
                        spin_z,
                        scf_records.num_iter - 1,
                        timecost
                    )
                }
            } else if scf_data.mol.ctrl.smear.is_some() {
                let sigma = scf_data.current_smear_sigma;
                let s = scf_data.smearing_entropy;
                println!(
                    "E(T) {:18.10}  E_free {:18.10}  E0 {:18.10}  iter {:4}  {:8.2}s",
                    e_tot,
                    e_tot - sigma * s,
                    e_tot - 0.5 * sigma * s,
                    scf_records.num_iter - 1,
                    timecost
                )
            } else {
                println!(
                    "Energy: {:18.10} Ha after {:4} iterations (in {:10.2} seconds).",
                    e_tot,
                    scf_records.num_iter - 1,
                    timecost
                )
            }
        };
        if scf_data.mol.ctrl.print_level>1 {
            println!("Detailed timing info in this SCF step:");
            let timecost = (dt1_1.timestamp_millis()-dt1.timestamp_millis()) as f64 /1000.0;
            println!("prepare_next_input:      {:10.2}s", timecost);
            let timecost = (dt1_2.timestamp_millis()-dt1_1.timestamp_millis()) as f64 /1000.0;
            println!("diagonalize_hamiltonian: {:10.2}s", timecost);
            let timecost = (dt1_3.timestamp_millis()-dt1_2.timestamp_millis()) as f64 /1000.0;
            println!("occupation+dm+pcm+homo: {:10.2}s", timecost);
            let timecost = (dt1_4.timestamp_millis()-dt1_3.timestamp_millis()) as f64 /1000.0;
            println!("check_scf_convergence:   {:10.2}s", timecost);
            let timecost = (dt1_5.timestamp_millis()-dt1_4.timestamp_millis()) as f64 /1000.0;
            println!("scf_records.update:      {:10.2}s", timecost);
            let timecost = (dt_solv1.timestamp_millis()-dt_solv0.timestamp_millis()) as f64 /1000.0;
            println!("solvent_model.refresh:   {:10.2}s", timecost);
        }
    }
    scf_data.scf_converged = scf_converge[0];
    if scf_converge[0] {
        info!("SCF is converged after {:4} iterations.", scf_records.num_iter-1);
        // Level shift is disabled before the final diagonalization to ensure accurate eigenvalues.
        // Formatted printing of eigenvalues and eigenvectors is now performed after re-diagonalizing the HF Hamiltonian.
    } else {
        //if scf_data.mol.ctrl.restart {save_chkfile(&scf_data)};
        println!("SCF does not converge within {:03} iterations",scf_records.num_iter);
    }
    
    match scf_data.mol.ctrl.occupation_type {
        OCCType::FRAC if !used_pexsi => {
            // Fractional occupations are an orbital-level construct: rebuild the
            // density from integer occupations, then let the final
            // diagonalisation below repopulate the spectrum.
            let (occupation, homo, lumo) =
                occupation::generate_occupation_integer(&scf_data.mol, &scf_data.scftype);
            scf_data.occupation = occupation;
            scf_data.homo = homo;
            scf_data.lumo = lumo;
            scf_data.generate_density_matrix();
            scf_data.try_generate_hf_hamiltonian(mpi_operator)?;
            scf_data.grad_dm = scf_data.get_grad_dm();
            scf_data.diagonalize_hamiltonian(mpi_operator);
            scf_data.generate_occupation();
        }
        _ => {
            if matches!(scf_data.mol.ctrl.occupation_type, OCCType::FRAC) && used_pexsi {
                warn!(
                    "PEXSI: occupation_type = FRAC is an orbital-level construct and is not                      applied. The occupation is the pole-expanded Fermi-Dirac function at                      kT = the solver temperature; use `smear_sigma` to control it."
                );
            }
            // Energy at the converged density, taken with the route the solver
            // used, then hand the user's flags back before anything else reads
            // them.
            scf_data.try_generate_hf_hamiltonian(mpi_operator)?;
            let final_energy = scf_data.scf_energy;
            let final_grad = scf_data.get_grad_dm();
            let grad_norm = norm(&final_grad[0], "l2");

            scf_data.mol.ctrl.use_dm_only = user_dm_only;
            scf_data.mol.ctrl.scf_acc_etot = user_acc_etot;

            scf_data.grad_dm = final_grad;
            info!("Energy: {:20.10} Ha", final_energy);
            info!("grad_dm l2: {:10.5e} Ha", grad_norm);
        }
    }
    // ------------------------------------------------------------------
    // Final diagonalisation. Under PEXSI this is the first time the solver has
    // produced eigenvectors at the converged density; under diagonalisation it
    // is a repeat of the last iteration. Either way, everything downstream
    // (HOMO/LUMO, charges, gradients, post-SCF analysis) now reads a spectrum
    // that belongs to the converged density rather than to the initial guess.
    // ------------------------------------------------------------------
    scf_data.diagonalize_hamiltonian(mpi_operator);
    scf_data.generate_occupation();

    //solvent debug
    if scf_data.mol.ctrl.solvent_enabled{

        //println!("solvent_static_obj: {:?}", scf_data.solvent_static_obj.is_some());
        //println!("solvent_scf: {:?}", scf_data.solvent_scf.is_some());

        if scf_data.solvent_static_obj.is_none() {
            println!("ERROR: solvent_static_obj is None");
        }
        if scf_data.solvent_scf.is_none() {
            println!("ERROR: solvent_scf is None");
        }

        if scf_data.mol.ctrl.print_level > 2{
            debug_print_pcm(&scf_data.solvent_static_obj.as_ref().unwrap().pstatic, &scf_data.solvent_scf.as_ref().unwrap());
        }
    }
    
    if scf_data.mol.ctrl.print_level>1 {
        scf_data.print_homo_lumo_gap();
        scf_data.formated_eigenvalues((scf_data.homo.iter().max().unwrap()+4).min(scf_data.mol.num_state));
    }
    if scf_data.mol.ctrl.print_level>3 {
        scf_data.formated_eigenvectors();
    }

    Ok(())
}


pub fn vj_on_the_fly_par(mol: &Molecule, dm: &Vec<MatrixFull<f64>>) -> Vec<MatrixUpper<f64>>{

    let num_shell = mol.cint_bas.len();
    let num_basis = mol.num_basis;
    let spin_channel = mol.spin_channel;

    // establish the map between matrixupper and matrixfull
    let matupp_length = (mol.num_basis+1)*mol.num_basis/2;
    let matrixupper_index = map_upper_to_full(matupp_length).unwrap();

    let mut dm_upper = Vec::new();
    let mut dm_diagonal = Vec::new();
    for i_spin in 0..spin_channel {
        dm_upper.push(dm[i_spin].to_matrixupper());
        dm_diagonal.push(dm[i_spin].iter_diagonal().unwrap().map(|x| *x).collect::<Vec<f64>>())
    }
    //let dm_upper = dm.iter().map(|dm_s| dm_s.to_matrixupper()).collect::<Vec<MatrixUpper<f64>>>();
    //let dm_diagonal  = dm.iter().map(|dm_s| 
    //    dm_s.iter_diagonal().unwrap().map(|x| *x).collect::<Vec<f64>>()
    //).collect::<Vec<Vec<f64>>>();

    //let mut vj: Vec<MatrixUpper<f64>> = vec![MatrixUpper::new(1, 0.0), MatrixUpper::new(1, 0.0)];
    let mut vj: Vec<MatrixUpper<f64>> = vec![MatrixUpper::empty(), MatrixUpper::empty()];

    let mut vj_full: Vec<MatrixFull<f64>> = vec![
        MatrixFull::new([num_basis, num_basis], 0.0),
        if spin_channel==2 {
            MatrixFull::new([num_basis, num_basis], 0.0)
        } else {
            MatrixFull::empty()
        }
    ];


    // initialize the parallel tasks
    let mut index = Vec::new();
    for l in 0..num_shell {
        for k in 0..l+1 {
            index.push([mol.cint_fdqc[k][1]*mol.cint_fdqc[l][1],k,l])
        }
    };
    index = index.iter().sorted_by(|a,b| Ord::cmp(&a[0], &b[0]))
        .map(|x| *x).collect::<Vec<[usize;3]>>();

    let half_length = index.len()/2;
    let is_odd = index.len()%2;

    // re-arrange the tasks that mixed universally according the work loading.
    let mut index_new = Vec::new();
    if is_odd==1 {index_new.push(index[half_length])};
    index[0..half_length].iter().zip(index[half_length+is_odd..index.len()].iter().rev()).for_each(|(task1, task2)| {
        index_new.push(*task1);
        index_new.push(*task2);
    });

    let par_tasks = utilities::balancing(index_new.len(), rayon::current_num_threads());
    let (sender, receiver) = channel();

    par_tasks.par_iter().for_each_with(sender, |s,task_range| {
        //rayon::current_thread_index();
        let mut cint_data = mol.initialize_cint(false);
        cint_data.cint2e_optimizer_rust();

        let mut out_submatrix = Vec::new();

        index_new[task_range.clone()].iter().for_each(|[weight,k,l]| {
            let bas_start_k = mol.cint_fdqc[*k][0];
            let bas_len_k = mol.cint_fdqc[*k][1];
            let bas_start_l = mol.cint_fdqc[*l][0];
            let bas_len_l = mol.cint_fdqc[*l][1];


            let klij = mol.int_ijkl_given_kl_v03(*k, *l, &matrixupper_index, &mut cint_data);
            let mut out = vec![
                MatrixFull::new([bas_len_k, bas_len_l],0.0),
                if spin_channel==2 {
                    MatrixFull::new([bas_len_k, bas_len_l],0.0)
                } else {
                    MatrixFull::empty()
                }
            ];
            for i_spin in 0..spin_channel {
                let dm_s_upper = &dm_upper[i_spin];
                let dm_s_diagonal = &dm_diagonal[i_spin];
                let mut out_s = &mut out[i_spin];

                out_s.iter_columns_full_mut().enumerate().for_each(|(loc_l,x)|{
                    x.iter_mut().enumerate().for_each(|(loc_k,elem)|{
                        let ao_k = loc_k + bas_start_k;
                        let ao_l = loc_l + bas_start_l;
                        let eri_cd = klij.get(&[loc_k, loc_l]).unwrap();
                        let mut sum = dm_s_upper.data.iter().zip(eri_cd.iter())
                            .fold(0.0,|sum, (p,eri)| {
                            sum + *p * *eri
                        });
                        let mut diagonal = dm_s_diagonal.iter().zip(eri_cd.iter_diagonal()).fold(0.0,|diagonal, (p,eri)| {
                            diagonal + *p * *eri
                        });
                        sum = sum*2.0 - diagonal;

                        *elem = sum;
                    });
                });
            }

            out_submatrix.push((out,*k,*l));

        });

        cint_data.final_c2r();
        s.send(out_submatrix).unwrap();
    });

    receiver.into_iter().for_each(|out_submatrix| {
        out_submatrix.into_iter().for_each(|(out,k,l)| {
        let bas_start_k = mol.cint_fdqc[k][0];
        let bas_len_k = mol.cint_fdqc[k][1];
        let bas_start_l = mol.cint_fdqc[l][0];
        let bas_len_l = mol.cint_fdqc[l][1];
        for i_spin in 0..spin_channel {
            let mut vj_s = &mut vj_full[i_spin];
            let out_s = &out[i_spin];
            vj_s.copy_from_matr(bas_start_k..bas_start_k+bas_len_k, bas_start_l..bas_start_l+bas_len_l, 
                out_s, 0..bas_len_k,0..bas_len_l);
            //vj_i.iter_submatrix_mut(bas_start_k..bas_start_k+bas_len_k, bas_start_l..bas_start_l+bas_len_l).zip(out.iter())
            //    .for_each(|(to, from)| {*to = *from});
        }
        });
    });

    for i_spin in 0..spin_channel {
        vj[i_spin] = vj_full[i_spin].to_matrixupper();
    }

    vj
}

pub fn vj_on_the_fly_par_batch_by_batch(mol: &Molecule, dm: &Vec<MatrixFull<f64>>) -> Vec<MatrixUpper<f64>>{

    let matrixupper_index = map_upper_to_full((mol.num_basis+1)*mol.num_basis/2).unwrap();
    let batch_length = mol.ctrl.batch_size;
    let mut batches = Vec::new();
    let mut total_length = matrixupper_index.size as i32;
    let mut start = 0;
    while total_length >=0 {
        batches.push([start, batch_length]);
        start += batch_length;
        total_length -= (batch_length as i32);
    }
    let ind = batches.len()-1;
    if total_length < 0 {
        let [start, mut batch_length] = batches.pop().unwrap();
        batch_length -= (total_length.abs() as usize);
        if batch_length > 0 {
            batches.push([start,batch_length])
        }
    }

    //println!("{:?}", &batches);

    let num_shell = mol.cint_bas.len();
    let num_basis = mol.num_basis;
    let spin_channel = mol.spin_channel;
    //let dm = &self.density_matrix;
    let mut vj: Vec<MatrixUpper<f64>> = vec![];
    //let mol = &self.mol;
    //utilities::omp_set_num_threads_wrapper(1);
    for i_spin in 0..spin_channel{
        let mut vj_i = MatrixFull::new([num_basis, num_basis], 0.0);
        let dm_s_upper = dm[i_spin].to_matrixupper();
        let dm_s_diagnoal = dm[i_spin].iter_diagonal().unwrap().map(|x| *x).collect::<Vec<f64>>();
        let par_tasks = utilities::balancing(num_shell*num_shell, rayon::current_num_threads());
        let (sender, receiver) = channel();
        let mut index = Vec::new();
        for l in 0..num_shell {
            for k in 0..l+1 {
                index.push((k,l))
            }
        };

        //utilities::balancing_type_02(num_tasks, num_threads, per_communication);
        index.par_iter().for_each_with(sender,|s,(k,l)|{
            let bas_start_k = mol.cint_fdqc[*k][0];
            let bas_len_k = mol.cint_fdqc[*k][1];
            let bas_start_l = mol.cint_fdqc[*l][0];
            let bas_len_l = mol.cint_fdqc[*l][1];

            let mut out = MatrixFull::new([bas_len_k, bas_len_l],0.0);
            let mut output = String::new();
            for [start, batch_length] in &batches {
                //if *k==0 && *l == 0 {
                //    println!("batch: ({},{})",start, batch_length);
                //}
                let batch = (*start..*start+batch_length);
                let [str_row,str_col] = matrixupper_index[batch.start];
                let [end_row,end_col] = matrixupper_index[batch.end-1];
                let diag_list = if end_row < end_col {str_col..end_col} else {str_col..(end_col+1)};
                let klij = mol.int_ijkl_given_kl_batch(*k, *l, batch.clone(), &matrixupper_index);
                //if *k==0 && *l == 0 && (batch.start == 60|| batch.start==75) {
                //    println!("{:?}", &klij[(0,0)].data);
                //}
                let mut sum = 0.0;
                out.iter_columns_full_mut().enumerate().for_each(|(loc_l,x)|{
                    x.iter_mut().enumerate().for_each(|(loc_k,elem)|{
                        let ao_k = loc_k + bas_start_k;
                        let ao_l = loc_l + bas_start_l;
                        let eri_cd = &klij[(loc_k, loc_l)];
                        let mut sum = dm_s_upper.data[batch.clone()].iter().zip(eri_cd.iter())
                            .fold(0.0,|sum, (p,eri)| {
                        //let mut sum = dm_s_upper.data[batch.clone()].iter().enumerate().zip(eri_cd.iter())
                        //    .fold(0.0,|sum, ((i,p),eri)| {
                            //if ao_k == 0 && ao_l ==0 {
                            //    output = format!("{}, ({},{:8.4},{:8.4})", output, i+batch.start, p, eri);
                            //}
                            sum + *p * *eri
                        });

                        let mut diagonal = 0.0;
                        diag_list.clone().for_each(|i| {

                            let p = dm_s_diagnoal[i];

                            let i_in_mu = (i+1)*i/2 + i;
                            let i_in_smu = i_in_mu - eri_cd.global_range.start;

                            let eri = eri_cd.data[i_in_smu];

                            diagonal += p*eri;

                            //if ao_k == 0 && ao_l ==0 {
                            //    output = format!("{}, ({},{:8.4},{:8.4})", output, i, p, eri);
                            //}


                        });

                        *elem += sum*2.0 - diagonal;

                    });
                });

            }
            //if *k==0 && *l == 0 {
            //    println!("{}",output);
            //}
            //if *k==0 && *l==0 {
            //    out.formated_output(5, "full");
            //}

            s.send((out,*k,*l)).unwrap();
        });
        receiver.into_iter().for_each(|(out,k,l)| {
            let bas_start_k = mol.cint_fdqc[k][0];
            let bas_len_k = mol.cint_fdqc[k][1];
            let bas_start_l = mol.cint_fdqc[l][0];
            let bas_len_l = mol.cint_fdqc[l][1];
            vj_i.copy_from_matr(bas_start_k..bas_start_k+bas_len_k, bas_start_l..bas_start_l+bas_len_l, 
                &out, 0..bas_len_k,0..bas_len_l);
            //vj_i.iter_submatrix_mut(bas_start_k..bas_start_k+bas_len_k, bas_start_l..bas_start_l+bas_len_l).zip(out.iter())
            //    .for_each(|(to, from)| {*to = *from});
        });
        

        vj.push(vj_i.to_matrixupper());
    }
    if spin_channel == 1{
        vj.push(MatrixUpper::new(1, 0.0));       
    }
    vj
}

// evaluate the expectation value of squre spin angular momentum operator (S^2) as well as the expectation value of spin angular momentum operator along z axis
// the expectation value of S^2 is given by 3/4*Tr[(scf_data.density_matrix[0]] + scf_data.density_matrix[1])\dot scf_data.ovlp.to_matrixfull().unwrap()]
// the expectation value of S_z^2  is given by 1/2*Tr[(scf_data.density_matrix[0] -scf_data.[1])\dot scf_data.ovlp.to_matrixfull().unwrap()]
// use MatrixFull::iter_diagonal() to get the diagonal elements of a matrix for the `Tr` evaluation
pub fn evaluate_spin_angular_momentum_wrong(dm: &Vec<MatrixFull<f64>>, ovlp: &MatrixUpper<f64>,spin_channel: usize) -> [f64;2] {
    let mut tr_spin_angular_momentum = [0.0;2];
    let ovlp_full = ovlp.to_matrixfull().unwrap();

    if spin_channel==1 {
        let dm_s = dm.get(0).unwrap();
        let mut tmp_matrix = dm_s.clone();
        _dgemm_full(dm_s, 'N', &ovlp_full, 'N', &mut tmp_matrix, 1.0, 0.0);

        [0.75*tmp_matrix.iter_diagonal().unwrap().fold(0.0, |acc, val| acc + val),0.0]
    } else {
        let mut tr_spin_angular_momentum = [0.0;2];
        for i_spin in 0..spin_channel {
            let dm_s = dm.get(i_spin).unwrap();
            let mut tmp_matrix = dm_s.clone();
            _dgemm_full(dm_s, 'N', &ovlp_full, 'N', &mut tmp_matrix, 1.0, 0.0);
            tr_spin_angular_momentum[i_spin] = tmp_matrix.iter_diagonal().unwrap().fold(0.0, |acc, val| acc + val);
        }

        [0.75*(tr_spin_angular_momentum[0]+tr_spin_angular_momentum[1]),
         0.50*(tr_spin_angular_momentum[0]-tr_spin_angular_momentum[1])]
    }
}




pub fn evaluate_spin_angular_momentum(dm: &Vec<MatrixFull<f64>>, ovlp: &MatrixUpper<f64>, spin_channel: usize, num_elec: &[f64;3]) -> [f64;2] {

    let n_a = num_elec[1];
    let n_b = num_elec[2];
    let ms = (n_a-n_b)*0.5;
    let mut s2 = ms*(ms+1.0);
    let mut mlpy = 2.0*ms + 1.0;

    if spin_channel == 2 {
        let ovlp_full = ovlp.to_matrixfull().unwrap();

        s2 += n_b;

        let mut tmp_matr_a = dm[0].clone();
        let mut tmp_matr_b = dm[0].clone();

        _dgemm_full(&ovlp_full, 'N', &dm[0], 'N', &mut tmp_matr_a, 1.0, 0.0);
        _dgemm_full(&dm[1], 'N', &tmp_matr_a, 'N', &mut tmp_matr_b, 1.0, 0.0);
        _dgemm_full(&ovlp_full, 'N', &tmp_matr_b, 'N', &mut tmp_matr_a, 1.0, 0.0);

        s2 -= tmp_matr_a.iter_diagonal().unwrap().fold(0.0, |acc, x| acc+x);

        mlpy = (1.0 + 4.0* s2).powf(0.5);

    }

    [s2, mlpy]

}

/// Compute the DIIS error matrix for one spin channel:  e = F·D·S − S·D·F
pub fn get_grad_dm(
    fock: &MatrixFull<f64>,
    ovlp: &MatrixFull<f64>,
    density: &MatrixFull<f64>,
) -> MatrixFull<f64> {
    // FDS = F * D * S — the previous version cloned every operand before each
    // dgemm (four full-matrix copies per call, ~120 MB on ts2); `ddot` takes
    // its operand by shared reference already, so the clones were pure
    // allocation-and-copy overhead in the DIIS tail.
    let fd = fock.ddot(density).unwrap();
    let mut error = fd.ddot(ovlp).unwrap();

    // SDF = S * D * F
    let sd = ovlp.ddot(density).unwrap();
    let sdf = sd.ddot(fock).unwrap();

    error.self_sub(&sdf);
    error
}

impl SCF {
    pub fn get_grad_dm(&self) -> [MatrixFull<f64>; 2] {
        let ovlp_full = self.ovlp.to_matrixfull().unwrap();
        let mut e = [MatrixFull::empty(), MatrixFull::empty()];
        if let SCFType::ROHF = self.scftype {
            let dm_tot = self.density_matrix[0].clone() + self.density_matrix[1].clone();
            let fock = self.roothaan_hamiltonian.as_ref().unwrap().to_matrixfull().unwrap();
            let grad = get_grad_dm(&fock, &ovlp_full, &dm_tot);
            return [grad, MatrixFull::empty()];
        }
        for i_spin in 0..self.mol.spin_channel {
            let f = self.hamiltonian[i_spin].to_matrixfull().unwrap();
            e[i_spin] = get_grad_dm(&f, &ovlp_full, &self.density_matrix[i_spin]);
        }
        e
    }

}

impl SCF {
    /// Commit the converged orbitals of this geometry step as the
    /// maximum-overlap reference of the next one (`[ctrl] mom_strategy = "step"`,
    /// the default; `"initial"` never commits, which is the *initial* maximum
    /// overlap method and reproduces the behaviour before this feature).
    ///
    /// The reference of `force_state_occupation` is otherwise the wavefunction
    /// read from the chkfile/guessfile, read exactly once per job. A geometry
    /// optimization re-enters the SCF at every step with `initial_guess =
    /// "inherit"` (no file is read again), so without this commit every step
    /// would keep comparing its orbitals against the *first* geometry and the
    /// state would silently be lost once the geometry moves far enough.
    ///
    /// Two things happen together here, and the second is easy to forget:
    ///
    /// 1. the current orbitals (both channels) become the running reference;
    /// 2. `prev_state <- curr_state` for every entry that addresses this
    ///    reference, because the index that the projection found is an index of
    ///    the *current* orbital list, which now becomes the reference list. If
    ///    the indices are not rolled with the reference, the next comparison
    ///    looks for the wrong orbital.
    ///
    /// Nothing is committed when the SCF did not converge (the state of this
    /// step is then unreliable, and a committed reference would poison the rest
    /// of the path).
    pub fn mom_commit_reference(&mut self) {
        if self.mol.ctrl.force_state_occupation.is_empty() {
            return;
        }
        if self.mol.ctrl.mom_strategy == crate::ctrl_io::MomStrategy::Initial {
            return;
        }
        // A single-point job never consumes the rolled reference again (the
        // next job re-reads the file), so skipping the commit keeps its log and
        // its results identical to the pre-A2 behaviour.
        if matches!(self.mol.ctrl.job_type, crate::ctrl_io::JobType::SinglePoint) {
            return;
        }
        if !self.scf_converged {
            if self.mol.ctrl.print_level >= 1 {
                println!("[MOM] the SCF did not converge: the rolling reference is NOT updated (this geometry step is unreliable)");
            }
            return;
        }
        if self.eigenvectors[0].data.is_empty() {
            return;
        }
        let Some(key) = self.mol.ctrl.force_state_occupation.first().map(|f| f.ref_index().to_string()) else {
            return;
        };
        // The reference and the tracked indices have to move together. A zero
        // overlap means the projection produced no selection for that entry (it
        // did not run, or the search window found nothing), so rolling now could
        // only point the next comparison at an arbitrary orbital.
        if self.mol.ctrl.force_state_occupation.iter()
            .filter(|f| f.ref_index() == key.as_str())
            .any(|f| f.get_overlap() <= 0.0)
        {
            if self.mol.ctrl.print_level >= 1 {
                println!("[MOM] the overlap projection produced no selection for this step: the rolling reference is NOT updated (the tracked index would become arbitrary)");
            }
            return;
        }
        self.mom_commit_count += 1;
        self.mom_running_ref = Some(force_state_occupation::MomRunningRef::new(
            key.clone(),
            [self.eigenvectors[0].clone(), self.eigenvectors[1].clone()],
            self.mol.num_basis,
            self.mol.num_state,
            self.mol.spin_channel,
            self.mom_commit_count,
        ));

        let mut lines: Vec<String> = Vec::new();
        for fso in self.mol.ctrl.force_state_occupation.iter_mut() {
            if fso.ref_index() != key.as_str() {
                continue;
            }
            let (prev_idx, curr_idx) = (fso.get_prev_state(), fso.get_curr_state());
            let (curr_spin, ovlp) = (fso.get_curr_spin(), fso.get_overlap());
            fso.commit_state();
            if prev_idx == curr_idx {
                lines.push(format!(
                    "  tracked orbital {} (channel {}): overlap {:8.5} -> committed as the new reference",
                    curr_idx, curr_spin, ovlp
                ));
            } else {
                lines.push(format!(
                    "  WARNING: tracked orbital moved {} -> {} (channel {}, overlap {:8.5}); the reference now follows the new index -- check that this is the intended state",
                    prev_idx, curr_idx, curr_spin, ovlp
                ));
            }
        }
        if self.mol.ctrl.print_level >= 1 {
            println!("[MOM] step {}: rolling reference committed from the converged orbitals", self.mom_commit_count);
            for line in lines {
                println!("{}", line);
            }
        }
    }
}

impl SCF {
    /// Free the large tensors in SCF struct to save memory after SCF calculation is done.
    /// 
    /// This function is initially written for geometric optimization, in order to give
    /// approximately correct memory estimation for next step.
    pub fn free_large_tensors(&mut self) {
        self.ijkl = None;
        self.ri3fn = None;
        self.ri3fn_sr = None;
        self.ri3fn_isdf = None;
        self.tab_ao = None;
        self.m = None;
        #[cfg(feature = "experimental-cuda-ri-k")]
        self.invalidate_cuda_ri_k_cache();
        self.rimatr = None;
        self.rimatr_sr = None;
        self.rimatr_pair_screen = None;
        self.rimatr_pair_map = None;
        self.ri3mo = None;
        self.ri3mo_full = None;
        self.ri3fn_bse = None;
        self.rimatr_bse = None;
        self.grids = None;
        self.solvent_static_obj = None;
        self.solvent_scf = None;
    }
}
