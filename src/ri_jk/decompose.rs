use super::prelude_dev::*;
use super::pure_decompose::*;
use serde::{Deserialize, Serialize};
use serde_inline_default::serde_inline_default;

pub const J2C_THRESH: f64 = 1e-13;

/// Per-call, rank-local RI preparation wall times. Report after the build so
/// logging does not precede a timed collective.
pub(crate) struct RiBuildTiming {
    stages: Option<Vec<(&'static str, std::time::Duration)>>,
}

impl RiBuildTiming {
    pub(crate) fn new() -> Self {
        Self { stages: std::env::var("REST_XC_TIME").is_ok().then(Vec::new) }
    }

    pub(crate) fn measure<T>(&mut self, stage: &'static str, f: impl FnOnce() -> T) -> T {
        let Some(stages) = &mut self.stages else { return f(); };
        let start = std::time::Instant::now();
        let value = f();
        stages.push((stage, start.elapsed()));
        value
    }

    pub(crate) fn report(
        self,
        path: &str,
        omega: Option<f64>,
        rank: Option<usize>,
        nao: usize,
        naux: usize,
    ) {
        if let Some(stages) = self.stages {
            let omega = omega.map_or_else(|| "full".to_string(), |value| value.to_string());
            let rank = rank.map_or_else(|| "local".to_string(), |value| value.to_string());
            for (stage, elapsed) in stages {
                eprintln!(
                    "[ri-build-time] path={path} omega={omega} rank={rank} nao={nao} naux={naux} stage={stage} wall_s={:.6}",
                    elapsed.as_secs_f64(),
                );
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum J2CDecompPolicy {
    /// Cholesky decomposition (give upper/lower triangular decomposition of matrix).
    #[serde(alias = "cholesky", alias = "cd")]
    Cd,
    /// Eigen decomposition (give symmetric decomposition of matrix).
    #[serde(alias = "eigen", alias = "eig", alias = "eigenvalue")]
    Eig,
}

/// Mode controlling whether the (ScaLAPACK-based) distributed Cholesky factorization
/// and triangular solve are used for the 2c-2e metric in MPI-parallel rimatr builds.
///
/// This is a sandbox option: it only takes effect when
/// - the `scalapack` (and `mpi`) feature is compiled in,
/// - the run is MPI-parallel (≥ 2 processes),
/// - `policy = Cd` (the distributed path is Cholesky-only).
///
/// All other combinations fall back to the serial/rank-0 path unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum J2CDistributedMode {
    /// Use the distributed solver only when it pays off: auxiliary basis size
    /// `naux >= J2C_DISTRIBUTED_NAUX_MIN` and process count `nproc >= J2C_DISTRIBUTED_NPROC_MIN`.
    #[default]
    Auto,
    /// Always use the distributed solver (mainly for testing small systems, where the
    /// automatic threshold would not trigger).
    #[serde(alias = "true", alias = "yes")]
    On,
    /// Never use the distributed solver.
    #[serde(alias = "false", alias = "no")]
    Off,
}

/// Thresholds for [`J2CDistributedMode::Auto`].
pub const J2C_DISTRIBUTED_NAUX_MIN: usize = 8192;
pub const J2C_DISTRIBUTED_NPROC_MIN: usize = 32;

/// Policy for 2c-2e ERI (j2c) decomposition.
///
/// - `Cd`: Cholesky decomposition
///   - None: no threshold, fails if j2c is not positive-definite
///   - threshold: if the diagonal elements of the Cholesky factor are smaller than the threshold,
///     will make matrix to be sufficiently positive-definite with the given threshold, then perform
///     Cholesky decomposition again.
/// - `Eig`: Eigen decomposition, make matrix power -1/2 by strict way with eigenvalues that larger
///   than given threshold, a more orthogonal but costly way than Cholesky decomposition.
#[serde_inline_default]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub struct J2CDecompOption {
    /// The policy for 2c-2e ERI decomposition. Default to `Eig`.
    #[serde_inline_default(J2CDecompPolicy::Eig)]
    pub policy: J2CDecompPolicy,
    /// The threshold for 2c-2e ERI decomposition. Default to `1e-13`.
    #[serde_inline_default(Some(J2C_THRESH))]
    pub threshold: Option<f64>,
    /// The flag indicating whether the Cholesky factor is upper or lower triangular. Default to `Upper`.
    ///
    /// This is developer option. In most cases, col-major uses upper triangular.
    /// Lower triangular is only for debug and testing purposes.
    ///
    /// This field is only used for Cholesky decomposition, and will be ignored for eigen decomposition.
    #[serde_inline_default(Upper)]
    pub uplo: FlagUpLo,
    /// Whether to use the distributed (ScaLAPACK) Cholesky solve for the 2c-2e metric
    /// in MPI-parallel rimatr builds. Default to `Auto` (never triggers for typical
    /// systems; use `On` to force for testing). Only meaningful for `policy = Cd`.
    #[serde_inline_default(J2CDistributedMode::Auto)]
    pub distributed: J2CDistributedMode,
    /// Maximum OpenBLAS threads for the Cholesky factorization of the 2c-2e metric.
    /// `0` (the default) selects the automatic cap: `min(num_threads, 8, naux/512,
    /// cores of one NUMA node)`. The automatic cap follows the measured LAPACK
    /// parallel sweet spot (dpotrf/dsyevd peak at ~8 threads, regress at
    /// full-core counts, and threads spanning NUMA nodes contend on the memory
    /// domain; xc09 measurements). A positive value overrides the automatic
    /// choice but is still clamped by the global thread count set from
    /// `num_threads`, so a single-threaded run never spawns extra BLAS threads.
    #[serde_inline_default(0)]
    pub cd_threads: usize,
}

impl Default for J2CDecompOption {
    fn default() -> Self {
        J2CDecompOption {
            policy: J2CDecompPolicy::Eig,
            threshold: Some(J2C_THRESH),
            uplo: Upper,
            distributed: J2CDistributedMode::Auto,
            cd_threads: 0,
        }
    }
}

/// Output of decomposed intermediates for 2c-2e ERI matrix (j2c).
pub enum J2CDecompose {
    /// Cholesky decomposition
    ///
    /// Required fields:
    /// - `j2c_l`: the Cholesky factor of 2c-2e ERI
    /// - `uplo`: the flag indicating whether the Cholesky factor is upper or lower triangular
    ///
    /// Optional field:
    /// - `j2c_l_inv`: the inverse of the Cholesky factor, only for debugging and testing purposes;
    ///   use TRSM with `j2c_l` is recommended
    Cd { j2c_l: Tsr<f64>, uplo: FlagUpLo, j2c_l_inv: Option<Tsr<f64>> },

    /// Eigen decomposition
    ///
    /// Required fields:
    /// - `j2c_l_inv`: the -1/2 power of the 2c-2e ERI matrix
    /// - `threshold`: the threshold for eigenvalue decomposition
    ///
    /// Optional field:
    /// - `j2c_e`: the eigenvalues of the 2c-2e ERI matrix
    /// - `j2c_v`: the eigenvectors of the 2c-2e ERI matrix
    Eig { j2c_l_inv: Tsr<f64>, j2c_e: Option<Tsr<f64>>, j2c_v: Option<Tsr<f64>> },
}

/// Generate decomposed 3c-2e ERI (cderi/rimatr).
///
/// The output matrix will be of shape (nao_tp, naux).
/// - `nao_tp` is the number of unique basis pairs, which is `nao * (nao + 1) / 2` where `nao` is
///   the number of atomic orbitals (basis functions).
///
/// Note the output will depends on different j2c_decomp policy.
///
/// # Notes on memory usage
///
/// This function returns a very large matrix `cderi`/`rimatr` (nao_tp, naux), or of approx size
///
/// > 0.5 * nao^2 * naux * 8 bytes
///
/// Except for this large matrix, the extra memory should not be large:
///
/// - j2c decomp requires about `10 * naux^2` f64 elements, depending on whether divide-and-conquer
///   eigh is called.
/// - by Cholesky way, solve j3c to cderi does not require extra memory
/// - by eigen way, the matmul will cost at most `2 * naux^2` or 4% of the final cderi matrix.
pub fn generate_rimatr_bare(mol_obj: &Molecule, omega: Option<f64>) -> MatrixFull<f64> {
    generate_rimatr_bare_on_cint(
        &util::get_cint_mol(mol_obj),
        &util::get_cint_aux(mol_obj),
        mol_obj.ctrl.j2c_decomp,
        omega,
        mol_obj.ctrl.ri_jk.c3_screen_threshold,
        mol_obj.ctrl.ri_jk.schwartz_overlap_tol2,
    )
}

/// Generate decomposed 3c-2e ERI (cderi/rimatr) on explicitly given `CInt` integrators.
///
/// The molecular-orbital side (`mol`) and the auxiliary side (`aux`) are supplied directly,
/// together with the j2c decomposition setting `j2c_decomp_option` and the range-separation
/// parameter `omega`, so the rimatr can be evaluated on basis combinations other than the
/// molecule's own (e.g. the response-specific auxiliary basis of `resp_auxbas_path`).
pub fn generate_rimatr_bare_on_cint(
    mol: &CInt,
    aux: &CInt,
    j2c_decomp_option: J2CDecompOption,
    omega: Option<f64>,
    schwartz_threshold: f64,
    overlap_tol2: f64,
) -> MatrixFull<f64> {
    generate_rimatr_bare_on_cint_prescreened(
        mol,
        aux,
        j2c_decomp_option,
        omega,
        None,
        schwartz_threshold,
        overlap_tol2,
    )
}

/// Same as [`generate_rimatr_bare_on_cint`], with the AO-pair rows restricted to `keep` **before**
/// the three-centre integration.
///
/// `keep` lists full packed AO-pair indices, ascending, and has to be a conservative superset of
/// the rows the storage-level pruning of the same tensor will retain
/// ([`prescreen_pair_keep`](crate::ri_jk::prescreen_pair_keep) produces one). Dropping a row that
/// the pruning would have kept changes the energy, so the caller must not use a tighter cut here
/// than the mask it runs afterwards.
///
/// The elimination sits **inside** the three-centre evaluation: shell pairs without a single kept
/// AO pair are not integrated at all, and the kept ones scatter directly into a
/// `[keep.len(), naux]` buffer ([`super::schwartz_c3::CompactRowMap`]), so neither the full
/// `nao(nao+1)/2 × naux` tensor nor the post-hoc compaction copy of it is ever materialized.
/// The metric transformation, the row-max sweep of the storage-level pruning and the stored tensor
/// then all live on the `keep.len()` rows. The values of the kept rows are identical to the
/// evaluate-then-compact path — same integrator, same blocks, same per-row metric solve.
///
/// `schwartz_threshold > 0` additionally screens the three-centre **evaluation** at
/// the (shell pair, aux shell) level ([`super::schwartz_c3`]); `<= 0` evaluates every kept
/// shell triple (the previous behaviour). With `keep` given the evaluation always runs on the
/// [`super::schwartz_c3::ScreenedC3Engine`] — without a (shell, aux) screen when
/// `schwartz_threshold <= 0` — because that is the producer that can write the compact row
/// space directly.
pub fn generate_rimatr_bare_on_cint_prescreened(
    mol: &CInt,
    aux: &CInt,
    j2c_decomp_option: J2CDecompOption,
    omega: Option<f64>,
    keep: Option<&[usize]>,
    schwartz_threshold: f64,
    overlap_tol2: f64,
) -> MatrixFull<f64> {
    let mut mol = mol.clone();
    let mut aux = aux.clone();

    if let Some(omega) = omega {
        mol.set_omega(omega);
        aux.set_omega(omega);
    }

    let device = DeviceBLAS::default();

    let mut timing = RiBuildTiming::new();
    let j2c_decomp = {
        let j2c = timing.measure("j2c_integrals", || integrate_j2c(&aux, &device));
        timing.measure("j2c_decompose", || decompose_j2c(&j2c, j2c_decomp_option))
    };

    let j3c = timing.measure("j3c_integrals", || {
        let (out, shape): (Vec<f64>, Vec<usize>) =
            if schwartz_threshold > 0.0 || keep.is_some() {
                let engine =
                    super::schwartz_c3::ScreenedC3Engine::build(&mol, &aux, overlap_tol2);
                let log_thresh = if schwartz_threshold > 0.0 {
                    (schwartz_threshold / super::schwartz_c3::RIMATR_AMP).ln()
                } else {
                    // no (shell pair, aux shell) screening: every triple of the
                    // kept shell pairs is evaluated (the previous
                    // `CInt::integrate_cross` behaviour, element for element)
                    f64::NEG_INFINITY
                };
                let nao = mol.ao_loc().last().copied().unwrap_or(0);
                let npair = nao * (nao + 1) / 2;
                let rows = keep
                    .map(|keep| super::schwartz_c3::CompactRowMap::from_keep(keep, npair));
                engine.evaluate_s2ij("int3c2e", [0, aux.nbas()], log_thresh, rows.as_ref())
            } else {
                CInt::integrate_cross("int3c2e", [&mol, &mol, &aux], "s2ij", None).into()
            };
        rt::asarray((out, shape.f(), &device))
    });

    // With `keep` the rows already live on the compact space, and without it
    // they live on the full packed pair space; either way the metric solve can
    // run on the buffer as it is (both the Cholesky solve and the eigen path
    // act on one row at a time), so no compaction copy is needed here.
    let cderi = timing.measure("j2c_solve", || get_solved_j3c(j3c, &j2c_decomp, false));
    if timing.stages.is_some() {
        let nao = mol.ao_loc().last().copied().unwrap_or(0);
        let naux = cderi.shape()[1];
        timing.report("serial", omega, None, nao, naux);
    }

    let shape: [usize; 2] = cderi.shape().to_vec().try_into().unwrap();
    MatrixFull::from_vec(shape, cderi.into_shape(-1).into_vec()).unwrap()
}

/// Generate `basbas2baspar``, `baspar2basbas` of REST for upper triangular indexing of basis pairs.
///
/// These code are directly extracted from previous code of IYZ.
pub fn generate_baspar(nao: usize) -> (MatrixFull<usize>, Vec<[usize; 2]>) {
    let nao_tp = nao * (nao + 1) / 2;
    let mut basbas2baspar = MatrixFull::new([nao, nao], 0_usize);
    let mut baspar2basbas = vec![[0_usize; 2]; nao_tp];
    basbas2baspar.iter_columns_full_mut().enumerate().for_each(|(j, slice_x)| {
        slice_x.iter_mut().enumerate().for_each(|(i, map_v)| {
            let baspar_ind = if i < j { (j + 1) * j / 2 + i } else { (i + 1) * i / 2 + j };
            *map_v = baspar_ind;
            baspar2basbas[baspar_ind] = [i, j];
        });
    });
    (basbas2baspar, baspar2basbas)
}
