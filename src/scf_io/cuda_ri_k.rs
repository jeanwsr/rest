//! Per-SCF CUDA RI-K state. Cloning preserves the request but never device buffers.
use super::*;
use crate::ri_jk::cuda_k::CudaRiK;
use anyhow::{ensure, Context, Result};
use std::sync::Mutex;

fn agree<T>(local: Result<T>, mpi: &Option<MPIOperator>, stage: &str) -> Result<T> {
    #[cfg(feature = "mpi")]
    if let Some(op) = mpi {
        use mpi::collective::{CommunicatorCollectives, SystemOperation};
        let failed_rank = if local.is_err() { op.rank as i32 } else { i32::MAX };
        let mut first_failure = i32::MAX;
        op.world.all_reduce_into(&failed_rank, &mut first_failure, SystemOperation::min());
        if first_failure != i32::MAX && local.is_ok() {
            anyhow::bail!("{stage} stopped on rank {} after rank {first_failure} failed", op.rank);
        }
    }
    local.with_context(|| format!("{stage} on rank {}", mpi.as_ref().map_or(0, |op| op.rank)))
}

fn rank_local<T>(operation: impl FnOnce() -> Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(operation))
        .unwrap_or_else(|_| Err(anyhow::anyhow!("rank-local CUDA computation panicked")))
}

#[cfg(feature = "mpi")]
fn check_devices(device: usize, mpi: &Option<MPIOperator>) -> Result<()> {
    use cudarc::driver::CudaContext;
    use mpi::collective::CommunicatorCollectives;
    let Some(op) = mpi else { return Ok(()) };
    let identity = std::panic::catch_unwind(|| -> Result<[i8; 16]> {
        ensure!(CudaContext::device_count()? == 1 && device == 0,
                "mask each MPI rank to one CUDA device at logical index 0");
        Ok(CudaContext::new(device)?.uuid()?.bytes.map(|byte| byte as i8))
    }).unwrap_or_else(|_| Err(anyhow::anyhow!("CUDA device discovery failed")));
    let uuid = agree(identity, mpi, "CUDA device discovery")?;
    let mut all_uuids = vec![0i8; op.size * uuid.len()];
    op.world.all_gather_into(&uuid[..], &mut all_uuids[..]);
    ensure!(all_uuids.chunks_exact(uuid.len()).filter(|other| *other == uuid).count() == 1,
            "MPI ranks must select distinct physical GPUs");
    let hex = uuid.iter().map(|byte| format!("{:02x}", *byte as u8)).collect::<String>();
    eprintln!(
        "[ri-jk-mpi] rank={} device={} uuid=GPU-{}-{}-{}-{}-{}",
        op.rank, device, &hex[..8], &hex[8..12], &hex[12..16], &hex[16..20], &hex[20..]
    );
    Ok(())
}

fn combine_upper(
    partial: Result<Vec<MatrixUpper<f64>>>,
    mpi: &Option<MPIOperator>,
    stage: &str,
) -> Result<Vec<MatrixUpper<f64>>> {
    #[allow(unused_mut)]
    let mut matrices = agree(partial, mpi, stage)?;
    #[cfg(feature = "mpi")]
    if let Some(op) = mpi {
        use mpi::collective::SystemOperation;
        // The supported restricted path carries its result in index zero.
        let upper = &mut matrices[0];
        let mut sum = vec![0.0; upper.data.len()];
        let started = std::time::Instant::now();
        crate::mpi_io::mpi_allreduce(&op.world, &upper.data[..], &mut sum[..], &SystemOperation::sum());
        upper.data = sum;
        if std::env::var_os("REST_XC_TIME").is_some() {
            eprintln!("[ri-jk-mpi] collective rank={} stage={stage} packed_bytes={} wall_s={:.9}",
                      op.rank, upper.data.len() * std::mem::size_of::<f64>(), started.elapsed().as_secs_f64());
        }
    }
    Ok(matrices)
}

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

impl State {
    fn shared_kernel(
        &mut self,
        ri: &MatrixFull<f64>,
        nao: usize,
        nocc: usize,
        mpi: &Option<MPIOperator>,
    ) -> Result<&mut CudaRiK> {
        if self.shape != ri.size()
            || self.ri_ptr != ri.data.as_ptr() as usize
            || (mpi.is_none() && self.entry.as_ref().is_some_and(|entry| entry.nocc != nocc))
        {
            self.entry = None;
        }
        if self.entry.is_none() {
            let settings = self.settings;
            let start = std::time::Instant::now();
            let kernel = if mpi.is_some() {
                CudaRiK::new_shared_with_budget(
                    settings.device, nao, nocc, settings.batch, ri, (self.uploads + 1) as u64,
                    settings.budget,
                )?
            } else {
                CudaRiK::new_with_budget(
                    settings.device, nao, ri.size()[1], nocc, settings.batch, &ri.data,
                    settings.budget,
                )?
            };
            self.uploads += kernel.ri_upload_count();
            self.ri_ptr = ri.data.as_ptr() as usize;
            self.shape = ri.size();
            let rank = mpi.as_ref().map_or(0, |op| op.rank);
            eprintln!(
                "[ri-jk-device] upload rank={rank} device={} nao={nao} naux={} nocc={nocc} batch={} ri_bytes={} device_bytes={} upload_count={} wall_s={:.9}",
                settings.device, ri.size()[1], settings.batch, kernel.ri_upload_bytes(),
                kernel.device_allocation_bytes(), self.uploads, start.elapsed().as_secs_f64()
            );
            if mpi.is_none() {
                println!(
                    "[ri-k-cuda] upload device={} nao={nao} naux={} nocc={nocc} batch={} upload_count={} wall_s={:.9}",
                    settings.device, ri.size()[1], settings.batch, self.uploads, start.elapsed().as_secs_f64()
                );
            }
            self.entry = Some(Entry { nocc, kernel });
        }
        let entry = self.entry.as_mut().context("CUDA RI-J/K cache setup failed")?;
        ensure!(entry.nocc == nocc, "CUDA RI-J/K requires a fixed occupied-orbital layout");
        Ok(&mut entry.kernel)
    }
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
    /// Acceptance instrumentation. Both dispatches read the same converged
    /// restricted density, occupied orbitals, and rank-local molecular RI data.
    #[cfg(feature = "dual-ri-acceptance")]
    pub(crate) fn verify_dual_molecular_jk(&mut self, mpi: &Option<MPIOperator>) -> Result<()> {
        let op = mpi.as_ref().context("molecular RI matrix verification needs MPI")?;
        ensure!(op.size == 2 && self.cuda_ri_k_enabled(), "molecular RI matrix verification needs two CUDA MPI ranks");
        let nao = self.mol.num_basis;
        let expected = nao * (nao + 1) / 2;
        let j_cpu = self.generate_vj_with_ri_v_sync(1.0, mpi);
        let k_cpu = self.generate_vk_with_ri_v_cpu(-0.5, false, mpi);
        let j_gpu = self.try_generate_vj_with_ri_v_sync(1.0, mpi)?;
        let k_gpu = self.try_generate_vk_with_ri_v(-0.5, false, mpi)?;
        let local_result = (|| {
            for (name, cpu, gpu) in [
                ("J", &j_cpu[0].data, &j_gpu[0].data),
                ("K", &k_cpu[0].data, &k_gpu[0].data),
            ] {
                ensure!(cpu.len() == expected && gpu.len() == expected,
                        "{name} did not return the complete AO triangle");
                for (index, (&reference, &device)) in cpu.iter().zip(gpu).enumerate() {
                    ensure!(reference.is_finite() && device.is_finite() && (reference - device).abs() < 1e-10,
                            "{name} packed index {index}: CPU {reference:.16e}, GPU {device:.16e}");
                }
            }
            use std::io::Write;
            let output = std::fs::File::create(format!("fixed-jk-rank-{}.json", op.rank))?;
            let mut output = std::io::BufWriter::new(output);
            serde_json::to_writer(&mut output, &serde_json::json!({
                "rank": op.rank,
                "nao": nao,
                "j_scale": 1.0,
                "k_scale": -0.5,
                "j_cpu": j_cpu[0].data,
                "j_gpu": j_gpu[0].data,
                "k_cpu": k_cpu[0].data,
                "k_gpu": k_gpu[0].data,
            }))?;
            output.flush()?;
            Ok(())
        })();
        agree(local_result, mpi, "molecular RI-J/K matrix verification")
    }

    pub(super) fn validate_cuda_for_collective(&self, mpi: &Option<MPIOperator>) -> Result<()> {
        agree(self.validate_cuda_ri_k(mpi), mpi, "CUDA RI-J/K validation")
    }

    pub(crate) fn try_enable_cuda_ri_k(
        &mut self,
        device: usize,
        batch: usize,
        budget_bytes: Option<usize>,
        mpi_operator: &Option<MPIOperator>,
    ) -> Result<()> {
        #[cfg(feature = "mpi")]
        check_devices(device, mpi_operator)?;
        let initialized = rank_local(|| {
            self.enable_local_cuda_ri_k(device, batch, budget_bytes, mpi_operator)
        });
        agree(initialized, mpi_operator, "CUDA RI-J/K initialization")
    }

    fn enable_local_cuda_ri_k(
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
        if let Some(op) = mpi_operator {
            let columns = &self.mol.mpi_data.as_ref()
                .and_then(|data| data.auxbas.as_ref())
                .context("MPI RI-J/K requires an auxiliary-column distribution")?[op.rank];
            ensure!(!columns.is_empty() && columns.len() == ri.size()[1],
                    "MPI RI shard dimensions do not match this rank's auxiliary columns");
            eprintln!("[ri-jk-mpi] shard rank={} nao={} aux_start={} aux_end={} aux_total={} ri_bytes={}",
                      op.rank, self.mol.num_basis, columns.start, columns.end, self.mol.num_auxbas,
                      ri.data.len() * std::mem::size_of::<f64>());
        }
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
        let mut state = State {
            settings: Settings {
                device,
                batch,
                budget: budget_bytes,
            },
            ri_ptr: 0,
            shape: [0, 0],
            entry: None,
            uploads: 0,
        };
        state.shared_kernel(ri, self.mol.num_basis, nocc, mpi_operator)?;
        *self.cuda_ri_k.0.lock()
            .map_err(|_| anyhow::anyhow!("CUDA RI-K cache lock poisoned"))? = Some(state);
        Ok(())
    }
    pub(super) fn validate_cuda_ri_k(&self, mpi_operator: &Option<MPIOperator>) -> Result<()> {
        ensure!(
            match mpi_operator {
                None => !self.mol.ctrl.ri_jk.cuda_mpi,
                Some(op) => op.size == 2 && self.mol.ctrl.ri_jk.cuda_mpi,
            },
            "CUDA RI-K requires one rank unless the two-rank RI-J/K mode is enabled"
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
        if self.mol.ctrl.ri_jk.cuda_mpi {
            ensure!(
                matches!(
                    self.algorithm_jk,
                    AlgorithmJK::RIIncore
                        | AlgorithmJK::Separated(AlgorithmJ::RIIncore, AlgorithmK::RIIncore)
                ),
                "shared CUDA RI-J/K requires both in-core RI-J and RI-K"
            );
        }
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
        let local = rank_local(|| self.evaluate_rank_local_k(scaling, use_dm_only, mpi));
        combine_upper(local, mpi, "K")
    }

    pub(super) fn try_cuda_ri_j(
        &self,
        scaling: f64,
        mpi: &Option<MPIOperator>,
    ) -> Result<Vec<MatrixUpper<f64>>> {
        let local = rank_local(|| {
            self.validate_cuda_ri_k(mpi)?;
            let (ri, _, _) = self.rimatr.as_ref().context("CUDA RI-J data was invalidated")?;
            let nocc = occupied_orbital_count(&self.occupation[0]).max(1);
            let mut guard = self.cuda_ri_k.0.lock()
                .map_err(|_| anyhow::anyhow!("CUDA RI-J/K cache lock poisoned"))?;
            let state = guard.as_mut().context("CUDA RI-J/K cache is unavailable")?;
            let kernel = state.shared_kernel(ri, self.mol.num_basis, nocc, mpi)?;
            let mut output = MatrixUpper::new(ri.size()[0], 0.0);
            let started = std::time::Instant::now();
            let rank = mpi.as_ref().map_or(0, |op| op.rank);
            if std::env::var_os("REST_RI_K_PROFILE").is_some() {
                let (data, timing) = kernel.evaluate_j_profiled(&self.density_matrix[0], scaling)?;
                output.data = data;
                eprintln!("[ri-jk-device] transfer rank={rank} kind=J h2d_bytes={} d2h_bytes={} h2d_ms={:.6} compute_ms={:.6} d2h_ms={:.6}",
                          timing.h2d_bytes, timing.d2h_bytes, timing.h2d_ms, timing.compute_ms, timing.d2h_ms);
            } else {
                output.data = kernel.evaluate_j(&self.density_matrix[0], scaling)?;
            }
            if std::env::var_os("REST_XC_TIME").is_some() {
                eprintln!("[ri-jk-device] evaluate rank={rank} kind=J upload_count={} wall_s={:.9}",
                          state.uploads, started.elapsed().as_secs_f64());
            }
            Ok(vec![output, MatrixUpper::new(1, 0.0)])
        });
        combine_upper(local, mpi, "J")
    }

    fn evaluate_rank_local_k(
        &self,
        scaling: f64,
        use_dm_only: bool,
        mpi: &Option<MPIOperator>,
    ) -> Result<Vec<MatrixUpper<f64>>> {
        self.validate_cuda_ri_k(mpi)?;
        ensure!(!use_dm_only, "CUDA RI-K does not support density-only K");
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
                let now = std::time::Instant::now();
                let coeff_size = nao.checked_mul(nocc).context("CUDA RI-K coefficients overflow")?;
                let coeff = eig.data.get(..coeff_size).context("CUDA RI-K coefficients are truncated")?;
                let kernel = state.shared_kernel(ri, nao, nocc, mpi)?;
                let rank = mpi.as_ref().map_or(0, |op| op.rank);
                if std::env::var_os("REST_RI_K_PROFILE").is_some() {
                    let (data, timing) = kernel.evaluate_profiled(
                        coeff,
                        &self.occupation[spin][..nocc],
                        scaling,
                    )?;
                    result.data = data;
                    if mpi.is_none() {
                        println!("[ri-k-cuda] evaluate spin={spin} nocc={nocc} upload_count={} wall_s={:.9} coeff_htod_wall_s={:.9} k_dtoh_wall_s={:.9} h2d_ms={:.6} compute_ms={:.6} d2h_ms={:.6} h2d_bytes={} d2h_bytes={}", state.uploads, now.elapsed().as_secs_f64(), timing.coeff_htod_wall_s, timing.k_dtoh_wall_s, timing.h2d_ms, timing.compute_ms, timing.d2h_ms, timing.h2d_bytes, timing.d2h_bytes);
                    }
                    eprintln!("[ri-jk-device] transfer rank={rank} kind=K h2d_bytes={} d2h_bytes={} h2d_ms={:.6} compute_ms={:.6} d2h_ms={:.6}",
                              timing.h2d_bytes, timing.d2h_bytes, timing.h2d_ms, timing.compute_ms, timing.d2h_ms);
                } else {
                    result.data = kernel.evaluate(
                        coeff,
                        &self.occupation[spin][..nocc],
                        scaling,
                    )?;
                    if mpi.is_none() {
                        println!("[ri-k-cuda] evaluate spin={spin} nocc={nocc} upload_count={} wall_s={:.9}",
                                 state.uploads, now.elapsed().as_secs_f64());
                    }
                }
                if std::env::var_os("REST_XC_TIME").is_some() {
                    eprintln!("[ri-jk-device] evaluate rank={rank} kind=K upload_count={} wall_s={:.9}",
                              state.uploads, now.elapsed().as_secs_f64());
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

#[cfg(all(test, feature = "mpi"))]
#[path = "dual_matrix_probe.rs"]
mod dual_matrix_probe;

#[cfg(test)]
#[path = "cache_geometry_test.rs"]
mod cache_geometry_test;
