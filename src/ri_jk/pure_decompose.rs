use super::decompose::*;
use super::prelude_dev::*;

use FlagSide::L as Left;
use FlagSide::R as Right;

/// Run `f` with the OpenBLAS (pthread-build) global thread count temporarily
/// capped, restoring the previous value afterwards. The effective count is
/// `min(current, cap)` — the cap never *raises* the thread count above what
/// the caller configured (the global count is set at startup from
/// `num_threads`, and a `num_threads = 1` run must not spawn extra BLAS
/// threads inside a "cap").
///
/// The automatic cap (`cd_threads == 0`) is `min(8, naux / 512, NUMA-node
/// cores)`: the measured LAPACK parallel sweet spot is ~8 threads (dpotrf
/// 5181^3 reaches ~400 GFLOPS at 8 threads with no gain beyond, dsyevd
/// measured 3.7x at 8 and a 1.9x regression at 56 — rest_tensors 55ae8238),
/// small matrices degenerate below one panel per thread (rule of thumb: one
/// 512-wide panel per thread), and threads spanning NUMA nodes contend on
/// the memory domain (the xc09 14-thread/28-thread valley). A positive
/// `cd_threads` overrides the automatic choice, still clamped by `current`.
/// Only used for one-shot setup factorizations (j2c CD), never from rayon
/// workers, so the global save/restore is race-free.
fn with_openblas_threads_cap<T, F: FnOnce() -> T>(naux: usize, cd_threads: usize, f: F) -> T {
    let numa_local_cores = || -> usize {
        // cores of one NUMA node, from /sys/devices/system/node/node0/cpulist
        // ("0-13,28-41" style); any read/parse failure disables the term
        std::fs::read_to_string("/sys/devices/system/node/node0/cpulist")
            .ok()
            .map(|s| {
                s.trim()
                    .split(',')
                    .map(|range| {
                        range.split_once('-').map_or(1, |(a, b)| {
                            b.trim().parse::<usize>().unwrap_or(0).saturating_sub(
                                a.trim().parse::<usize>().unwrap_or(0),
                            ) + 1
                        })
                    })
                    .sum()
            })
            .filter(|&n| n > 0)
            .unwrap_or(usize::MAX)
    };
    let cap = if cd_threads > 0 {
        cd_threads
    } else {
        8.min((naux / 512).max(1)).min(numa_local_cores())
    };
    extern "C" {
        fn openblas_get_num_threads() -> std::os::raw::c_int;
        fn openblas_set_num_threads(n: std::os::raw::c_int);
    }
    let saved = unsafe { openblas_get_num_threads() } as usize;
    let n = saved.min(cap);
    unsafe { openblas_set_num_threads(n as std::os::raw::c_int) };
    let result = f();
    unsafe { openblas_set_num_threads(saved as std::os::raw::c_int) };
    result
}

/// Decompose 2c-2e ERI matrix using eigen decomposition.
///
/// Eigenvalues smaller than the threshold will be discarded, and the corresponding eigenvectors
/// will be ignored. The -1/2 power of the 2c-2e ERI matrix is returned.
pub fn decomp_j2c_eig(j2c: TsrView<f64>, threshold: f64) -> J2CDecompose {
    assert_eq!(j2c.device().default_order(), ColMajor);
    let (j2c_e, j2c_v) = rt::linalg::eigh(j2c.view()).into();
    // eigen values should be always in ascending order
    let n = j2c_e.less(threshold).sum();
    let e_pow = j2c_e.i(n..).pow(-0.5);
    let v = j2c_v.i((.., n..));
    let j2c_l_inv = (&v * e_pow.i((None, ..))) % v.t();
    J2CDecompose::Eig { j2c_l_inv, j2c_e: Some(j2c_e), j2c_v: Some(j2c_v) }
}

/// Decompose 2c-2e ERI matrix using Cholesky decomposition.
///
/// - If `threshold` is None, will directly perform Cholesky decomposition, and return error if it
///   fails.
/// - If `threshold` is Some, will first try Cholesky decomposition, if it fails or some diagonal
///   element is smaller than the threshold, will make matrix sufficiently positive-definite with
///   the given threshold and then perform Cholesky decomposition again.
pub fn decomp_j2c_cd(j2c: TsrView<f64>, threshold: Option<f64>, uplo: FlagUpLo, cd_threads: usize) -> J2CDecompose {
    // The thread cap for the factorization: automatic (`cd_threads == 0`) or
    // the explicit override, in both cases clamped by the current global
    // count. See `with_openblas_threads_cap` for the automatic formula.
    let naux = j2c.shape()[0];
    let j2c_l_result =
        with_openblas_threads_cap(naux, cd_threads, || rt::linalg::cholesky_f((j2c.view(), uplo)));
    if let Some(threshold) = threshold {
        if let Ok(j2c_l) = j2c_l_result {
            // check diagonal elements if smaller than threshold
            if j2c_l.diagonal(None).min() > threshold {
                return J2CDecompose::Cd { j2c_l, uplo, j2c_l_inv: None };
            }
        }

        // usual cholesky fails, use eigen decomposition to force positive-definite and then cholesky
        // if even eigen fails, there's not much we can do
        let (j2c_e, j2c_v) = rt::linalg::eigh(j2c.view()).into();
        let j2c_e = j2c_e.maximum(threshold);
        let j2c = (&j2c_v * j2c_e.i((None, ..))) % j2c_v.t();
        // we will not check again the diagonal elements, they may be smaller than threshold but should be
        // sufficiently positive-definite for triangular solve (TRSM) work
        let j2c_l = rt::linalg::cholesky((j2c.view(), uplo));
        J2CDecompose::Cd { j2c_l, uplo, j2c_l_inv: None }
    } else {
        if let Ok(j2c_l) = j2c_l_result {
            return J2CDecompose::Cd { j2c_l, uplo, j2c_l_inv: None };
        } else {
            panic!("Cholesky decomposition failed for j2c matrix, and no threshold is provided for fallback.");
        }
    }
}

/// Decompose the 2c-2e ERI matrix using Cholesky or eigen decomposition based on the specified
/// threshold.
pub fn get_j2c_decomp(mol: &CInt, device: &DeviceBLAS, j2c_decomp_option: J2CDecompOption) -> J2CDecompose {
    decompose_j2c(&integrate_j2c(mol, device), j2c_decomp_option)
}

pub(super) fn integrate_j2c(mol: &CInt, device: &DeviceBLAS) -> Tsr<f64> {
    let (out, shape) = mol.integrate("int2c2e", "s1", None).into();
    rt::asarray((out, shape.f(), device))
}

pub(super) fn decompose_j2c(j2c: &Tsr<f64>, j2c_decomp_option: J2CDecompOption) -> J2CDecompose {
    // first try cholesky decomposition, fall back by policy
    match j2c_decomp_option.policy {
        J2CDecompPolicy::Cd => decomp_j2c_cd(
            j2c.view(),
            j2c_decomp_option.threshold,
            j2c_decomp_option.uplo,
            j2c_decomp_option.cd_threads,
        ),
        J2CDecompPolicy::Eig => decomp_j2c_eig(j2c.view(), j2c_decomp_option.threshold.unwrap_or(J2C_THRESH)),
    }
}

/// Transform 3c-2e ERI (j3c), use solve/inv-matmul to decomposed 3c-2e ERI (cderi).
///
/// - `j3c`: The 3c-2e ERI, of shape (..., naux) in column major order.
///   - The remaining dimensions should be contiguous if memory and efficiency is of concern.
/// - `j2c_decomp`: The decomposed 2c-2e ERI, either from Cholesky or eigen decomposition.
/// - `flip_uplo`: Whether to flip the uplo in computation. Only affects Cholesky decomposition.
///   - Usual j3c solve `J^-1/2 * j3c` should be `flip_uplo = false`.
///   - In some cases where gradient response evaluation is involved, we may need to solve
///     the `(J^-1/2)^T * cderi`, which requires `flip_uplo = true` (the `cderi` is already solved).
///     This option should not affect eigen decomposition since it's already symmetric.
/// 
/// # TODO
/// 
/// This function may probably be deprecated, and is better to use [`solve_by_j2c`] and
/// [`solve_by_j2c_mut`] instead. [`solve_by_j2c`] introduces a `side` parameter, which can
/// handle both left and right solve. This function only implements the right solve.
pub fn get_solved_j3c<T>(j3c: Tsr<T>, j2c_decomp: &J2CDecompose, flip_uplo: bool) -> Tsr<T>
where
    T: BlasFloat + FromPrimitive + 'static,
    DeviceBLAS: LapackDriverAPI<T>,
{
    match j2c_decomp {
        J2CDecompose::Cd { j2c_l, uplo, .. } => {
            // cast type anyway, this is not bottleneck
            let j2c_l = j2c_l.mapv(|x| T::from_f64(x).unwrap());
            // get j3c shape, and reshape to 2d for triangular solve;
            // note we assume j3c to be something similar to (x, x, naux).
            let j3c_shape = j3c.shape().clone();
            assert_eq!(
                *j3c_shape.last().unwrap(),
                j2c_l.shape()[0],
                "Last dimension of j3c should match the shape of j2c_l (both to be naux)."
            );
            let naux = j2c_l.shape()[0];
            let j3c_2d = j3c.into_shape((-1, naux)).into_reverse_axes(); // transposed to (naux, -1)]
            let j3c_2d = match (uplo, flip_uplo) {
                (Upper, false) => rt::linalg::solve_triangular((j2c_l.t(), j3c_2d, Lower)),
                (Lower, false) => rt::linalg::solve_triangular((j2c_l, j3c_2d, Lower)),
                (Upper, true) => rt::linalg::solve_triangular((j2c_l, j3c_2d, Upper)),
                (Lower, true) => rt::linalg::solve_triangular((j2c_l.t(), j3c_2d, Upper)),
            };
            j3c_2d.into_reverse_axes().into_shape(j3c_shape) // reverse back and reshape back
        },
        J2CDecompose::Eig { j2c_l_inv, .. } => {
            // we need to perform inplace matmul at this case
            // however, inplace matmul is not integrated at BLAS level, we need to batch it manually

            // batch size is currently fixed, not related to available menory at this time:
            // > max(1/25 remaining size, naux)
            // - we assume the API caller leaves at least 4% of memory for storing j3c;
            // - we assume size requirement of j2c copy is acceptable.

            // cast type anyway, this is not bottleneck
            let j2c_l_inv = j2c_l_inv.mapv(|x| T::from_f64(x).unwrap());
            // get j3c shape, and reshape to 2d for matmul;
            // note we assume j3c to be something similar to (x, x, naux).
            let j3c_shape = j3c.shape().clone();
            assert_eq!(
                *j3c_shape.last().unwrap(),
                j2c_l_inv.shape()[0],
                "Last dimension of j3c should match the shape of j2c_l_inv (both to be naux)."
            );
            let naux = j2c_l_inv.shape()[0];
            let device = j3c.device().clone();
            let mut j3c_2d = j3c.into_shape((-1, naux)); // not transposed
            let n = j3c_2d.shape()[0];
            // determine batch size
            let nbatch = ((n as f64 * 0.04).ceil() as usize).max(naux);
            let mut scratch_vec: Vec<T> = unsafe { uninitialized_vec(nbatch * naux).unwrap() };
            // perform batched inplace-matmul
            for start in (0..n).step_by(nbatch) {
                let end = (start + nbatch).min(n);
                let mut j3c_batch = j3c_2d.i_mut((start..end, ..));
                let mut scratch = rt::asarray((&mut scratch_vec, [end - start, naux].f(), &device));
                scratch.matmul_from(j3c_batch.view(), j2c_l_inv.view(), T::one(), T::zero());
                j3c_batch.assign(&scratch);
            }
            j3c_2d.into_shape(j3c_shape) // reshape back
        },
    }
}

/// Transform 3c-2e ERI (j3c), use solve/inv-matmul to decomposed 3c-2e ERI (cderi).
///
/// The function name was previously `get_solved_j3c`. However, this function actually works as
/// transformation to auxiliary basis, independent to what physical nature (3c-ERI or 2c-ERI). So
/// finally the name was changed to `solve_by_j2c` to reflect the actual mathematical operation.
///
/// - `j3c`: The 3c-2e ERI, of shape (..., naux) in column major order if `side = Right`, or (naux,
///   ...) if `side = Left`.
///   - The remaining dimensions should be contiguous if memory and efficiency is of concern.
/// - `j2c_decomp`: The decomposed 2c-2e ERI, either from Cholesky or eigen decomposition.
/// - `side`: The side of the matrix to solve for.
/// - `flip_uplo`: Whether to flip the uplo in computation. Only affects Cholesky decomposition.
///   - Usual j3c solve `J^-1/2 * j3c` should be `flip_uplo = false`.
///   - In some cases where gradient response evaluation is involved, we may need to solve the
///     `(J^-1/2)^T * cderi`, which requires `flip_uplo = true` (the `cderi` is already solved).
///     This option should not affect eigen decomposition since it's already symmetric.
///
/// # Note on column-major
///
/// This function does not behave similarly in row-major program (in python with PySCF), compared to
/// the column-major program (in Rust with RSTSR). This is because we handle 3c-2e ERI differently.
///
/// Following discussion assumes that auxiliary basis is the most dis-contiguous dimension.
///
/// - Note non-flip behavior is defined by: 3c-2e ERI -> cholesky decomposed ERI. This progress is
///   considered as not flipped. And a further step, cderi -> j2c-inversed ERI, is considered as
///   flipped.
/// - Col-major (REST) should use `(uv|P)` in most cases, so side=Right and uplo=Upper is default.
/// - Row-major (PySCF) should use `(P|uv)` in most cases, so side=Left and uplo=Lower is default.
pub fn solve_by_j2c<T>(mut j3c: Tsr<T>, j2c_decomp: &J2CDecompose, side: FlagSide, flip_uplo: bool) -> Tsr<T>
where
    T: BlasFloat + FromPrimitive + 'static,
    DeviceBLAS: LapackDriverAPI<T>,
{
    // if fortran-contiguous, we can directly perform every operation in-place
    if j3c.f_contig() {
        let j3c_mut = j3c.view_mut();
        solve_by_j2c_mut(j3c_mut, j2c_decomp, side, flip_uplo);
        return j3c;
    } else {
        eprintln!("Input j3c is not column-major (Fortran-contiguous). It may cost more memory and time due to explicit transposition.")
    }
    let naux = match j2c_decomp {
        J2CDecompose::Cd { j2c_l, .. } => j2c_l.shape()[0],
        J2CDecompose::Eig { j2c_l_inv, .. } => j2c_l_inv.shape()[0],
    };
    let j3c_shape = j3c.shape().clone();
    match side {
        Left => assert_eq!(
            *j3c_shape.first().unwrap(),
            naux,
            "First dimension of j3c should match the shape of j2c_l (both to be naux)."
        ),
        Right => assert_eq!(
            *j3c_shape.last().unwrap(),
            naux,
            "Last dimension of j3c should match the shape of j2c_l (both to be naux)."
        ),
    };

    match j2c_decomp {
        J2CDecompose::Cd { j2c_l, uplo, .. } => {
            // cast type anyway, this is not bottleneck
            let j2c_l = j2c_l.mapv(|x| T::from_f64(x).unwrap());
            // get j3c shape, and reshape to 2d for triangular solve;
            // note we assume j3c to be something similar to (x, x, naux).
            let j3c_2d = match side {
                Right => j3c.into_shape((-1, naux)),
                Left => j3c.into_shape((naux, -1)),
            };
            let mut j3c_2d = match (side, uplo, flip_uplo) {
                (Right, Upper, false) => rt::linalg::solve_triangular((j2c_l.t(), j3c_2d.into_reverse_axes(), Lower)),
                (Right, Lower, false) => rt::linalg::solve_triangular((j2c_l, j3c_2d.into_reverse_axes(), Lower)),
                (Right, Upper, true) => rt::linalg::solve_triangular((j2c_l, j3c_2d.into_reverse_axes(), Upper)),
                (Right, Lower, true) => rt::linalg::solve_triangular((j2c_l.t(), j3c_2d.into_reverse_axes(), Upper)),
                (Left, Upper, false) => rt::linalg::solve_triangular((j2c_l, j3c_2d, Upper)),
                (Left, Lower, false) => rt::linalg::solve_triangular((j2c_l.t(), j3c_2d, Upper)),
                (Left, Upper, true) => rt::linalg::solve_triangular((j2c_l.t(), j3c_2d, Lower)),
                (Left, Lower, true) => rt::linalg::solve_triangular((j2c_l, j3c_2d, Lower)),
            };
            if side == Right {
                j3c_2d = j3c_2d.into_reverse_axes();
            }
            j3c_2d.into_shape(j3c_shape) // reverse back and reshape back
        },
        J2CDecompose::Eig { j2c_l_inv, .. } => {
            // we need to perform inplace matmul at this case
            // however, inplace matmul is not integrated at BLAS level, we need to batch it manually

            // batch size is currently fixed, not related to available menory at this time:
            // > max(1/25 remaining size, naux)
            // - we assume the API caller leaves at least 4% of memory for storing j3c;
            // - we assume size requirement of j2c copy is acceptable.

            // cast type anyway, this is not bottleneck
            let j2c_l_inv = j2c_l_inv.mapv(|x| T::from_f64(x).unwrap());
            let device = j3c.device().clone();
            match side {
                Right => {
                    let mut j3c_2d = j3c.into_shape((-1, naux)); // not transposed
                    let n = j3c_2d.shape()[0];
                    // determine batch size
                    let nbatch = ((n as f64 * 0.04).ceil() as usize).max(naux);
                    let mut scratch_vec: Vec<T> = vec![T::zero(); nbatch * naux];
                    // perform batched inplace-matmul
                    for start in (0..n).step_by(nbatch) {
                        let end = (start + nbatch).min(n);
                        let mut j3c_batch = j3c_2d.i_mut((start..end, ..));
                        let mut scratch = rt::asarray((&mut scratch_vec, [end - start, naux].f(), &device));
                        scratch.matmul_from(j3c_batch.view(), j2c_l_inv.view(), T::one(), T::zero());
                        j3c_batch.assign(&scratch);
                    }
                    j3c_2d.into_shape(j3c_shape) // reshape back
                },
                Left => {
                    let mut j3c_2d = j3c.into_shape((naux, -1)); // not transposed
                    let n = j3c_2d.shape()[1];
                    // determine batch size
                    let nbatch = ((n as f64 * 0.04).ceil() as usize).max(naux);
                    let mut scratch_vec: Vec<T> = vec![T::zero(); nbatch * naux];
                    // perform batched inplace-matmul
                    for start in (0..n).step_by(nbatch) {
                        let end = (start + nbatch).min(n);
                        let mut j3c_batch = j3c_2d.i_mut((.., start..end));
                        let mut scratch = rt::asarray((&mut scratch_vec, [naux, end - start].f(), &device));
                        scratch.matmul_from(j2c_l_inv.view(), j3c_batch.view(), T::one(), T::zero());
                        j3c_batch.assign(&scratch);
                    }
                    j3c_2d.into_shape(j3c_shape) // reshape back
                },
            }
        },
    }
}

pub fn solve_by_j2c_mut<T>(mut j3c: TsrMut<T>, j2c_decomp: &J2CDecompose, side: FlagSide, flip_uplo: bool)
where
    T: BlasFloat + FromPrimitive + 'static,
    DeviceBLAS: LapackDriverAPI<T>,
{
    if !j3c.f_contig() {
        panic!("Input j3c must be column-major (Fortran-contiguous) for in-place solve_by_j2c_mut.")
    }
    let device = j3c.device().clone();
    let j3c_shape = j3c.shape().clone();
    let naux = match j2c_decomp {
        J2CDecompose::Cd { j2c_l, .. } => j2c_l.shape()[0],
        J2CDecompose::Eig { j2c_l_inv, .. } => j2c_l_inv.shape()[0],
    };
    match side {
        Left => assert_eq!(
            *j3c_shape.first().unwrap(),
            naux,
            "First dimension of j3c should match the shape of j2c_l (both to be naux)."
        ),
        Right => assert_eq!(
            *j3c_shape.last().unwrap(),
            naux,
            "Last dimension of j3c should match the shape of j2c_l (both to be naux)."
        ),
    };

    match j2c_decomp {
        J2CDecompose::Cd { j2c_l, uplo, .. } => {
            // cast type anyway, this is not bottleneck
            let j2c_l = j2c_l.mapv(|x| T::from_f64(x).unwrap());
            // get j3c shape, and reshape to 2d for triangular solve;
            // note we assume j3c to be something similar to (x, x, naux).
            let n = j3c.size() / naux;
            let j3c_offset = j3c.offset();
            let j3c_raw = &mut j3c.raw_mut()[j3c_offset..];
            let j3c_2d = match side {
                Left => rt::asarray((j3c_raw, [naux, n].f(), &device)),
                Right => rt::asarray((j3c_raw, [n, naux].f(), &device)),
            };
            match (side, uplo, flip_uplo) {
                (Right, Upper, false) => rt::linalg::solve_triangular((j2c_l.t(), j3c_2d.into_reverse_axes(), Lower)),
                (Right, Lower, false) => rt::linalg::solve_triangular((j2c_l, j3c_2d.into_reverse_axes(), Lower)),
                (Right, Upper, true) => rt::linalg::solve_triangular((j2c_l, j3c_2d.into_reverse_axes(), Upper)),
                (Right, Lower, true) => rt::linalg::solve_triangular((j2c_l.t(), j3c_2d.into_reverse_axes(), Upper)),
                (Left, Upper, false) => rt::linalg::solve_triangular((j2c_l, j3c_2d, Upper)),
                (Left, Lower, false) => rt::linalg::solve_triangular((j2c_l.t(), j3c_2d, Upper)),
                (Left, Upper, true) => rt::linalg::solve_triangular((j2c_l.t(), j3c_2d, Lower)),
                (Left, Lower, true) => rt::linalg::solve_triangular((j2c_l, j3c_2d, Lower)),
            };
        },
        J2CDecompose::Eig { j2c_l_inv, .. } => {
            // we need to perform inplace matmul at this case
            // however, inplace matmul is not integrated at BLAS level, we need to batch it manually

            // batch size is currently fixed, not related to available menory at this time:
            // > max(1/25 remaining size, naux)
            // - we assume the API caller leaves at least 4% of memory for storing j3c;
            // - we assume size requirement of j2c copy is acceptable.

            // cast type anyway, this is not bottleneck
            let j2c_l_inv = j2c_l_inv.mapv(|x| T::from_f64(x).unwrap());
            // get j3c shape, and reshape to 2d for matmul;
            // note we assume j3c to be something similar to (x, x, naux).
            let n = j3c.size() / naux;
            let j3c_offset = j3c.offset();
            let j3c_raw = &mut j3c.raw_mut()[j3c_offset..];
            match side {
                Right => {
                    let mut j3c_2d = rt::asarray((j3c_raw, [n, naux].f(), &device));
                    // determine batch size
                    let nbatch = ((n as f64 * 0.04).ceil() as usize).max(naux);
                    let mut scratch_vec: Vec<T> = vec![T::zero(); nbatch * naux];
                    // perform batched inplace-matmul
                    for start in (0..n).step_by(nbatch) {
                        let end = (start + nbatch).min(n);
                        let mut j3c_batch = j3c_2d.i_mut((start..end, ..));
                        let mut scratch = rt::asarray((&mut scratch_vec, [end - start, naux].f(), &device));
                        scratch.matmul_from(j3c_batch.view(), j2c_l_inv.view(), T::one(), T::zero());
                        j3c_batch.assign(&scratch);
                    }
                },
                Left => {
                    let mut j3c_2d = rt::asarray((j3c_raw, [naux, n].f(), &device));
                    // determine batch size
                    let nbatch = ((n as f64 * 0.04).ceil() as usize).max(naux);
                    let mut scratch_vec: Vec<T> = vec![T::zero(); nbatch * naux];
                    // perform batched inplace-matmul
                    for start in (0..n).step_by(nbatch) {
                        let end = (start + nbatch).min(n);
                        let mut j3c_batch = j3c_2d.i_mut((.., start..end));
                        let mut scratch = rt::asarray((&mut scratch_vec, [naux, end - start].f(), &device));
                        scratch.matmul_from(j2c_l_inv.view(), j3c_batch.view(), T::one(), T::zero());
                        j3c_batch.assign(&scratch);
                    }
                },
            }
        },
    }
}

#[test]
fn test_check_recoverable() {
    // this will just test if we can recover the original matrix by the decomposed factors.
    let mut device = DeviceBLAS::default();
    device.set_default_order(ColMajor);

    let vec = vec![10.0, 1.0, 2.0, 1.0, 20.0, 3.0, 2.0, 3.0, 30.0];
    let j2c = rt::asarray((vec, [3, 3].f(), &device));
    let decomp_cd = decomp_j2c_cd(j2c.view(), None, Upper, 0);
    let decomp_eig = decomp_j2c_eig(j2c.view(), 1e-5);

    let j2c_recon_cd = match decomp_cd {
        J2CDecompose::Cd { j2c_l, uplo: Upper, .. } => j2c_l.t() % j2c_l.view(),
        _ => panic!("Expected Cholesky decomposition"),
    };
    assert!(rt::allclose(j2c_recon_cd.view(), j2c.view(), None));

    let j2c_recon_eig = match decomp_eig {
        J2CDecompose::Eig { j2c_l_inv, .. } => {
            let j2c_l = rt::linalg::inv(j2c_l_inv.view());
            j2c_l.t() % j2c_l.view()
        },
        _ => panic!("Expected Eigen decomposition"),
    };
    assert!(rt::allclose(j2c_recon_eig.view(), j2c.view(), None));
}
