//! Per-SCF CUDA RI-K state. Cloning preserves the request but never device buffers.
use super::*;
use crate::ri_jk::cuda_k::CudaRiK;
use anyhow::{ensure, Context, Result};
use std::sync::Mutex;

#[derive(Clone, Copy)]
struct Settings {
    device: usize,
    batch: usize,
    budget: Option<usize>,
}
struct Entry {
    nocc: usize,
    kernel: CudaRiK,
}
pub(super) struct State {
    settings: Settings,
    ri_ptr: usize,
    shape: [usize; 2],
    entry: Option<Entry>,
    uploads: usize,
}
#[derive(Default)]
pub(super) struct CudaRiKState(Mutex<Option<State>>);
impl Clone for CudaRiKState {
    fn clone(&self) -> Self {
        let state = self.0.lock().unwrap();
        Self(Mutex::new(state.as_ref().map(|s| State {
            settings: s.settings,
            ri_ptr: 0,
            shape: [0, 0],
            entry: None,
            uploads: 0,
        })))
    }
}
impl SCF {
    pub(crate) fn try_enable_cuda_ri_k(
        &mut self,
        device: usize,
        batch: usize,
        budget_bytes: Option<usize>,
        mpi_operator: &Option<MPIOperator>,
    ) -> Result<()> {
        ensure!(batch > 0, "CUDA RI-K batch size must be positive");
        self.validate_cuda_ri_k(mpi_operator)?;
        let (ri, _, _) = self
            .rimatr
            .as_ref()
            .context("CUDA RI-K requires prepared packed RI data")?;
        ensure!(
            ri.size()[0] == self.mol.num_basis * (self.mol.num_basis + 1) / 2,
            "packed RI dimensions do not match AO count"
        );
        let nocc = occupied_orbital_count(&self.occupation[0]).max(1);
        // Release an earlier instance before allocating its replacement.
        *self
            .cuda_ri_k
            .0
            .lock()
            .map_err(|_| anyhow::anyhow!("CUDA RI-K cache lock poisoned"))? = Some(State {
            settings: Settings {
                device,
                batch,
                budget: budget_bytes,
            },
            ri_ptr: 0,
            shape: [0, 0],
            entry: None,
            uploads: 0,
        });
        let now = std::time::Instant::now();
        let kernel = CudaRiK::new_with_budget(
            device,
            self.mol.num_basis,
            ri.size()[1],
            nocc,
            batch,
            &ri.data,
            budget_bytes,
        )?;
        println!("[ri-k-cuda] upload device={device} nao={} naux={} nocc={nocc} batch={batch} upload_count=1 wall_s={:.9}", self.mol.num_basis, ri.size()[1], now.elapsed().as_secs_f64());
        *self
            .cuda_ri_k
            .0
            .lock()
            .map_err(|_| anyhow::anyhow!("CUDA RI-K cache lock poisoned"))? = Some(State {
            settings: Settings {
                device,
                batch,
                budget: budget_bytes,
            },
            ri_ptr: ri.data.as_ptr() as usize,
            shape: ri.size(),
            entry: Some(Entry { nocc, kernel }),
            uploads: 1,
        });
        Ok(())
    }
    pub(super) fn validate_cuda_ri_k(&self, mpi_operator: &Option<MPIOperator>) -> Result<()> {
        ensure!(
            mpi_operator.as_ref().map_or(1, |op| op.size) == 1,
            "CUDA RI-K requires one MPI rank"
        );
        ensure!(
            self.mol.ctrl.eri_type == "ri_v"
                && self.mol.ctrl.use_ri_symm
                && !self.mol.ctrl.use_isdf
                && !self.mol.ctrl.isdf_new,
            "CUDA RI-K requires packed in-core RI-V"
        );
        ensure!(
            matches!(
                self.algorithm_jk,
                AlgorithmJK::RIIncore | AlgorithmJK::Separated(_, AlgorithmK::RIIncore)
            ),
            "CUDA RI-K requires an in-core RI-K algorithm"
        );
        ensure!(
            self.rimatr_pair_map.is_none() && self.mol.ctrl.ri_jk.pair_screen_threshold == 0.0,
            "CUDA RI-K does not support pair screening"
        );
        ensure!(
            !self.mol.ctrl.use_dm_only && !self.mol.ctrl.incremental_fock,
            "CUDA RI-K does not support density-only or incremental Fock"
        );
        ensure!(
            self.mol.dfadef.rsh_params_scf().is_none(),
            "CUDA RI-K does not support range-separated exchange"
        );
        ensure!(
            self.mol.ctrl.check_stab == "off"
                && !matches!(self.mol.ctrl.xc_type, DFTType::DeepLearning),
            "CUDA RI-K does not support stability analysis or deep-learning functionals"
        );
        ensure!(
            !matches!(
                self.mol.dfadef.family_pos(),
                Some(
                    crate::dft::DFAFamily::RPA
                        | crate::dft::DFAFamily::SBGE2
                        | crate::dft::DFAFamily::SCSRPA
                )
            ),
            "CUDA RI-K does not support this post-SCF functional family"
        );
        ensure!(
            matches!(self.mol.ctrl.occupation_type, OCCType::INTEGER)
                && self.mol.ctrl.smear.is_none()
                && self.mol.ctrl.force_state_occupation.is_empty(),
            "CUDA RI-K supports integer occupations without smearing or forced states"
        );
        ensure!(
            !self.mol.dfadef.is_dfa_scf()
                || self.mol.dfadef.dfa_hybrid_scf != 0.0
                || matches!(
                    self.mol.dfadef.family_pos(),
                    Some(crate::dft::DFAFamily::PT2)
                ),
            "CUDA RI-K requested but neither SCF nor post-SCF requires exact exchange"
        );
        ensure!(self.occupation[0].iter().all(|&occ| occ.is_finite() && (occ == 0.0 || occ == 2.0)) &&
            (self.occupation[0].iter().sum::<f64>() - self.mol.num_elec[0]).abs() < 1e-8,
            "CUDA RI-K requires finite integer closed-shell occupations matching the electron count");
        ensure!(
            matches!(self.scftype, SCFType::RHF)
                && self.mol.spin_channel == 1
                && !self.mol.ctrl.oss_roks,
            "CUDA RI-K currently supports closed-shell RHF/RKS only"
        );
        Ok(())
    }
    /// Call before any in-place mutation of the public packed RI data.
    pub(crate) fn invalidate_cuda_ri_k_cache(&self) {
        if let Ok(mut guard) = self.cuda_ri_k.0.lock() {
            if let Some(state) = guard.as_mut() {
                state.entry = None;
                state.ri_ptr = 0;
                state.shape = [0, 0];
            }
        }
    }
    pub(super) fn suspend_cuda_ri_k(&self) -> Option<State> {
        self.cuda_ri_k
            .0
            .lock()
            .expect("CUDA RI-K cache lock poisoned")
            .take()
    }
    pub(super) fn restore_cuda_ri_k(&self, state: Option<State>) {
        *self
            .cuda_ri_k
            .0
            .lock()
            .expect("CUDA RI-K cache lock poisoned") = state;
    }
    pub(super) fn cuda_ri_k_enabled(&self) -> bool {
        self.cuda_ri_k.0.lock().map(|x| x.is_some()).unwrap_or(true)
    }
    pub(super) fn try_cuda_ri_k(
        &self,
        scaling: f64,
        use_dm_only: bool,
        mpi: &Option<MPIOperator>,
    ) -> Result<Vec<MatrixUpper<f64>>> {
        self.validate_cuda_ri_k(mpi)?;
        ensure!(!use_dm_only, "CUDA RI-K does not support density-only K");
        ensure!(
            mpi.as_ref().map_or(1, |op| op.size) == 1,
            "CUDA RI-K requires one MPI rank"
        );
        ensure!(
            self.rimatr_pair_map.is_none() && self.mol.ctrl.ri_jk.pair_screen_threshold == 0.0,
            "CUDA RI-K does not support pair screening"
        );
        let (ri, _, _) = self
            .rimatr
            .as_ref()
            .context("CUDA RI-K packed RI data was invalidated")?;
        let nao = self.mol.num_basis;
        ensure!(
            ri.size()[0] == nao * (nao + 1) / 2,
            "CUDA RI-K packed RI shape changed"
        );
        let mut guard = self
            .cuda_ri_k
            .0
            .lock()
            .map_err(|_| anyhow::anyhow!("CUDA RI-K cache lock poisoned"))?;
        let state = guard.as_mut().context("CUDA RI-K is not enabled")?;
        if state.shape != ri.size() || state.ri_ptr != ri.data.as_ptr() as usize {
            state.entry = None;
            state.ri_ptr = ri.data.as_ptr() as usize;
            state.shape = ri.size();
        }
        let mut out = vec![MatrixUpper::empty(), MatrixUpper::empty()];
        for spin in 0..self.mol.spin_channel {
            let nocc = if self.mol.num_elec[spin + 1].ceil() as usize == 0 {
                0
            } else {
                occupied_orbital_count(&self.occupation[spin])
            };
            let mut result = MatrixUpper::new(ri.size()[0], 0.0);
            if nocc > 0 {
                let eig = if self.eigenvectors[spin].data.is_empty() {
                    &self.eigenvectors[0]
                } else {
                    &self.eigenvectors[spin]
                };
                ensure!(
                    eig.size()[0] == nao
                        && eig.size()[1] >= nocc
                        && self.occupation[spin].len() >= nocc,
                    "CUDA RI-K orbital dimensions are inconsistent"
                );
                if state.entry.as_ref().map(|entry| entry.nocc) != Some(nocc) {
                    // Drop the previous allocation before constructing its replacement so the
                    // configured budget applies to the complete resident CUDA RI-K allocation.
                    state.entry = None;
                    let now = std::time::Instant::now();
                    let s = state.settings;
                    let kernel = CudaRiK::new_with_budget(
                        s.device,
                        nao,
                        ri.size()[1],
                        nocc,
                        s.batch,
                        &ri.data,
                        s.budget,
                    )?;
                    state.uploads += 1;
                    println!("[ri-k-cuda] upload device={} nao={nao} naux={} nocc={nocc} batch={} upload_count={} wall_s={:.9}", s.device, ri.size()[1], s.batch, state.uploads, now.elapsed().as_secs_f64());
                    state.entry = Some(Entry { nocc, kernel });
                }
                let now = std::time::Instant::now();
                let kernel = &mut state.entry.as_mut().unwrap().kernel;
                if std::env::var_os("REST_RI_K_PROFILE").is_some() {
                    let (data, timing) = kernel.evaluate_profiled(
                        &eig.data[..nao * nocc],
                        &self.occupation[spin][..nocc],
                        scaling,
                    )?;
                    result.data = data;
                    println!("[ri-k-cuda] evaluate spin={spin} nocc={nocc} upload_count={} wall_s={:.9} coeff_htod_wall_s={:.9} k_dtoh_wall_s={:.9} h2d_ms={:.6} compute_ms={:.6} d2h_ms={:.6} h2d_bytes={} d2h_bytes={}", state.uploads, now.elapsed().as_secs_f64(), timing.coeff_htod_wall_s, timing.k_dtoh_wall_s, timing.h2d_ms, timing.compute_ms, timing.d2h_ms, timing.h2d_bytes, timing.d2h_bytes);
                } else {
                    result.data = kernel.evaluate(
                        &eig.data[..nao * nocc],
                        &self.occupation[spin][..nocc],
                        scaling,
                    )?;
                    println!(
                        "[ri-k-cuda] evaluate spin={spin} nocc={nocc} upload_count={} wall_s={:.9}",
                        state.uploads,
                        now.elapsed().as_secs_f64()
                    );
                }
            }
            out[spin] = result;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ctrl_io;
    use crate::molecule_io::Molecule;
    use std::path::PathBuf;

    #[test]
    fn gpu_dispatch_reuses_and_invalidates_per_scf_cache() -> Result<()> {
        if std::env::var_os("REST_TEST_CUDA").is_none() {
            return Ok(());
        }
        let basis = std::env::var_os("REST_BASIS_DIR").map_or_else(
            || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("basis-set-pool"),
            PathBuf::from,
        );
        let input = format!(
            r#"
[ctrl]
print_level=0
num_threads=2
spin=1.0
charge=0.0
spin_polarization=false
eri_type="ri-v"
algorithm_jk="ri-incore"
use_ri_symm=true
xc="hf"
basis_path="{}"
auxbas_path="{}"
initial_guess="pao"
[ctrl.ri_jk]
pair_screen_threshold=0.0
[geom]
name="H2O"
unit="Angstrom"
position="""
O 0.0 0.0 0.0
H 0.75 0.55 0.10
H -0.70 0.60 -0.05
"""
"#,
            basis.join("def2-svp").display(),
            basis.join("def2-universal-jkfit").display()
        );
        let json: serde_json::Value = toml::from_str(&input)?;
        let (ctrl, geometry) = ctrl_io::parse_ctl_from_json(&json)?;
        let mol = Molecule::build_native(ctrl, geometry, None)?;
        let mut scf = SCF::build(mol, &None);
        let cpu = scf.generate_vk_with_ri_v(-0.5, false, &None);
        scf.try_enable_cuda_ri_k(0, 7, None, &None)?;
        for _ in 0..2 {
            let gpu = scf.try_generate_vk_with_ri_v(-0.5, false, &None)?;
            assert_eq!(gpu[0].data.len(), cpu[0].data.len());
            for (a, b) in gpu[0].data.iter().zip(&cpu[0].data) {
                assert!((a - b).abs() < 1e-10);
            }
        }
        assert_eq!(scf.cuda_ri_k.0.lock().unwrap().as_ref().unwrap().uploads, 1);
        let clone = scf.clone();
        assert!(clone
            .cuda_ri_k
            .0
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .entry
            .is_none());
        clone.try_generate_vk_with_ri_v(-0.5, false, &None)?;
        assert_eq!(
            clone.cuda_ri_k.0.lock().unwrap().as_ref().unwrap().uploads,
            1
        );
        scf.invalidate_cuda_ri_k_cache();
        scf.rimatr.as_mut().unwrap().0.data[0] += 0.1;
        let changed_cpu = scf.generate_vk_with_ri_v_cpu(-0.5, false, &None);
        let changed_gpu = scf.try_generate_vk_with_ri_v(-0.5, false, &None)?;
        for (a, b) in changed_gpu[0].data.iter().zip(&changed_cpu[0].data) {
            assert!((a - b).abs() < 1e-10);
        }
        assert_eq!(scf.cuda_ri_k.0.lock().unwrap().as_ref().unwrap().uploads, 2);
        // Same basis sizes, different geometry: initialization uses CPU and
        // discards the old resident RI before the next GPU Fock build.
        scf.mol.geom.position.data[3] += 0.05;
        super::super::initialize_scf(&mut scf, &None);
        assert_eq!(scf.cuda_ri_k.0.lock().unwrap().as_ref().unwrap().uploads, 2);
        let geometry_cpu = scf.generate_vk_with_ri_v_cpu(-0.5, false, &None);
        let geometry_gpu = scf.try_generate_vk_with_ri_v(-0.5, false, &None)?;
        assert_eq!(geometry_gpu[0].data.len(), geometry_cpu[0].data.len());
        for (a, b) in geometry_gpu[0].data.iter().zip(&geometry_cpu[0].data) {
            assert!((a - b).abs() < 1e-10);
        }
        assert_eq!(scf.cuda_ri_k.0.lock().unwrap().as_ref().unwrap().uploads, 3);
        assert!(scf.try_generate_vk_with_ri_v(1.0, true, &None).is_err());
        scf.occupation[0][0] = 1.0;
        assert!(scf.try_generate_vk_with_ri_v(1.0, false, &None).is_err());
        scf.occupation[0][0] = 2.0;
        scf.mol.ctrl.occupation_type = OCCType::FRAC;
        assert!(scf.try_generate_hf_hamiltonian(&None).is_err());
        scf.mol.ctrl.occupation_type = OCCType::INTEGER;
        scf.mol.ctrl.use_dm_only = true;
        assert!(scf.try_generate_hf_hamiltonian(&None).is_err());
        Ok(())
    }
}
