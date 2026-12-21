//! Coulomb-metric fit of sampled AO-pair densities for the response export.
//!
//! The metric eigensolver and all matrix products use the existing
//! `rest_tensors` LAPACK/BLAS wrappers. Only scaling, rank selection and the
//! four moment constraints are specific to this export. The fit stays in
//! whitened coordinates: no dense metric inverse is formed. Row-major blocks
//! are viewed as transposed column-major matrices, without data transposes.

use rest_tensors::matrix_blas_lapack::{_dgemm_full, _dsyev, _dsyevd, _dsyrk};

// Retain the prior algorithm for numerical regression and diagnosis.
#[cfg(test)]
#[path = "rrs_pbc_pair_fit_legacy.rs"]
mod legacy;
use rest_tensors::MatrixFull;
use serde_json::{json, Value};
use std::cell::RefCell;
#[path = "rrs_pbc_quality.rs"]
mod quality;
pub use quality::QualityAudit;

pub const DEFAULT_RCOND: f64 = 1e-11;
pub const MOMENT_TOLERANCE: f64 = 2e-8;

fn checked_len(rows: usize, cols: usize, name: &str) -> Result<usize, String> {
    if rows > i32::MAX as usize || cols > i32::MAX as usize {
        return Err(format!("{name}: dimensions exceed the BLAS integer ABI"));
    }
    rows.checked_mul(cols)
        .filter(|n| *n <= isize::MAX as usize / std::mem::size_of::<f64>())
        .ok_or_else(|| format!("{name}: matrix allocation size overflows"))
}

fn zeros(rows: usize, cols: usize, name: &str) -> Result<MatrixFull<f64>, String> {
    let len = checked_len(rows, cols, name)?;
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|e| format!("{name}: cannot allocate {len} doubles: {e}"))?;
    data.resize(len, 0.0);
    Ok(MatrixFull::from_vec([rows, cols], data).unwrap())
}

fn finite(data: &[f64], name: &str) -> Result<(), String> {
    if data.iter().any(|x| !x.is_finite()) {
        Err(format!("{name}: nonfinite value"))
    } else {
        Ok(())
    }
}

/// Compact inverse factor F, with F F^T the specified truncated inverse.
/// Keep the existing PSD tests and relative eigenvalue cutoff. Hermitization
/// defects are reported separately from whether the factorization exists.
fn inverse_factor_psd(mut matrix: MatrixFull<f64>, rcond: f64, name: &str)
    -> Result<(MatrixFull<f64>, Value), String>
{
    let n = matrix.size[0];
    if n == 0 || matrix.size[1] != n || matrix.data.len() != checked_len(n, n, name)? {
        return Err(format!("{name}: expected a nonempty square matrix"));
    }
    finite(&matrix.data, name)?;
    let scale = matrix.data.iter().fold(1e-300_f64, |s, x| s.max(x.abs()));
    let mut asymmetry = 0.0_f64;
    for j in 0..n {
        for i in 0..j {
            let a = matrix.data[i + n*j];
            let b = matrix.data[j + n*i];
            asymmetry = asymmetry.max((a-b).abs()/scale);
            let mean = 0.5*a + 0.5*b;
            matrix.data[i + n*j] = mean;
            matrix.data[j + n*i] = mean;
        }
    }
    let mut quality = QualityAudit::default();
    quality.observe("ri_metric_hermitization", name,
        "finite metric was explicitly symmetrized before factorization", asymmetry, 1e-10, Value::Null)?;

    // _dsyevd returns dimension, not LAPACK info; its wrapper already
    // checks info. Avoid its i32 workspace arithmetic overflowing, using
    // the existing linear-workspace _dsyev wrapper in that ABI case.
    let dsyevd_work = n.checked_mul(n).and_then(|v| v.checked_mul(2))
        .and_then(|v| n.checked_mul(7).and_then(|w| v.checked_add(w)));
    let use_divide_conquer = dsyevd_work.is_some_and(|v| v <= i32::MAX as usize)
        && n.checked_mul(5).and_then(|v| v.checked_add(4))
            .is_some_and(|v| v <= i32::MAX as usize);
    if !use_divide_conquer && n.checked_mul(4).is_none_or(|v| v > i32::MAX as usize) {
        return Err(format!("{name}: LAPACK workspace exceeds the integer ABI"));
    }
    let (vectors, values, dimension) = if use_divide_conquer {
        _dsyevd(&matrix, 'V')
    } else {
        _dsyev(&matrix, 'V')
    };
    drop(matrix);
    if dimension != n as i32 || values.len() != n {
        return Err(format!("{name}: LAPACK returned inconsistent dimensions"));
    }
    finite(&values, name)?;
    let minimum = values[0];
    let maximum = values[n-1];
    if maximum <= 0.0 || minimum < -1e-9*maximum {
        return Err(format!("{name}: matrix is not positive semidefinite ({minimum:e}, {maximum:e})"));
    }
    let mut vectors = vectors.ok_or_else(|| format!("{name}: missing eigenvectors"))?;
    let mut rank = 0;
    let mut minimum_retained = maximum;
    // Eigenvalues are ascending. Compact retained columns in place so row
    // fitting costs naux*rank, with no zero columns or extra square inverse.
    for (j, &value) in values.iter().enumerate() {
        if value > rcond*maximum {
            minimum_retained = minimum_retained.min(value);
            for i in 0..n {
                vectors.data[i+n*rank] = vectors.data[i+n*j]/value.sqrt();
            }
            rank += 1;
        }
    }
    vectors.data.truncate(n*rank);
    let factor = MatrixFull::from_vec([n, rank], vectors.data).unwrap();
    finite(&factor.data, name)?;
    let mut audit = json!({"rank":rank, "dimension":n, "minimum":minimum, "maximum":maximum,
        "minimum_retained":minimum_retained, "relative_symmetry_defect":asymmetry});
    quality.write_to(&mut audit);
    Ok((factor, audit))
}

/// An internally constructed Gram matrix is symmetric by definition. BLAS
/// computes one triangle; mirror it exactly instead of testing cancellation
/// between two independently evaluated matrix products.
fn symmetric_product(factor: &MatrixFull<f64>, transpose: bool, name: &str)
    -> Result<MatrixFull<f64>, String>
{
    let n = factor.size[if transpose { 1 } else { 0 }];
    let mut product = zeros(n, n, name)?;
    _dsyrk(factor, &mut product, 'L', if transpose { 'T' } else { 'N' }, 1.0, 0.0);
    for j in 0..n {
        for i in 0..j { product.data[i+n*j] = product.data[j+n*i]; }
    }
    finite(&product.data, name)?;
    Ok(product)
}

fn inverse_psd(matrix: MatrixFull<f64>, rcond: f64, name: &str)
    -> Result<(MatrixFull<f64>, Value), String>
{
    let (factor, audit) = inverse_factor_psd(matrix, rcond, name)?;
    Ok((symmetric_product(&factor, false, name)?, audit))
}

/// A reusable fit projector; one metric factorization serves all AO-pair
/// blocks. The raw metric and raw three-center blocks need not be saved.
pub struct FitProjector {
    naux: usize,
    factor: MatrixFull<f64>,
    moments: MatrixFull<f64>,
    whitened_moments: MatrixFull<f64>,
    correction: MatrixFull<f64>,
    moment_scale: [f64; 4],
    audit: Value,
    quality: RefCell<QualityAudit>,
}

impl FitProjector {
    pub fn new(metric_row_major: Vec<f64>, naux: usize,
               auxiliary_moments_row_major: Vec<f64>, rcond: f64) -> Result<Self, String> {
        if !(rcond > 0.0 && rcond < 1e-3) || !rcond.is_finite() {
            return Err("Invalid response RI relative rank tolerance".into());
        }
        if naux == 0 || metric_row_major.len() != checked_len(naux, naux, "RI metric")?
            || auxiliary_moments_row_major.len() != checked_len(naux, 4, "auxiliary moments")? {
            return Err("RI metric or auxiliary moment shape mismatch".into());
        }
        finite(&metric_row_major, "RI metric")?;
        finite(&auxiliary_moments_row_major, "auxiliary moments")?;
        // Symmetric row-major bytes are the transpose in column-major.
        // The spectral helper still checks both input triangles.
        let mut metric = MatrixFull::from_vec([naux, naux], metric_row_major).unwrap();
        let mut scale = Vec::with_capacity(naux);
        for i in 0..naux {
            let diagonal = metric.data[i+naux*i];
            if diagonal <= 0.0 {
                return Err("Native auxiliary metric has a nonpositive diagonal".into());
            }
            scale.push(diagonal.sqrt());
        }
        for j in 0..naux {
            for i in 0..naux {
                metric.data[i+naux*j] /= scale[i];
                metric.data[i+naux*j] /= scale[j];
            }
        }
        let (mut factor, metric_audit) = inverse_factor_psd(metric, rcond, "scaled RI metric")?;
        let rank = factor.size[1];
        // B = D^-1 U_r Lambda_r^-1/2, preserving the original normalization
        // and rank policy. B B^T need not be the raw metric's Moore-Penrose
        // inverse when the normalized metric is rank truncated.
        for j in 0..rank {
            for i in 0..naux { factor.data[i+naux*j] /= scale[i]; }
        }
        finite(&factor.data, "RI inverse factor")?;
        let mut moments = zeros(naux, 4, "auxiliary moments")?;
        for i in 0..naux {
            for a in 0..4 {
                moments.data[i+naux*a] = auxiliary_moments_row_major[4*i+a];
            }
        }
        let mut moment_scale = [1.0; 4];
        let mut scaled_moments = zeros(naux, 4, "scaled auxiliary moments")?;
        for a in 0..4 {
            moment_scale[a] = moments.data[a*naux..(a+1)*naux].iter()
                .fold(0.0_f64, |norm, &x| norm.hypot(x)).max(1.0);
            for i in 0..naux {
                scaled_moments.data[i+naux*a] = moments.data[i+naux*a]/moment_scale[a];
            }
        }
        // Z = B^T C; G = Z^T Z is PSD and explicitly symmetric. Forming
        // C^T (B B^T C) instead loses digits by cancellation in the inverse.
        let mut whitened_moments = zeros(rank, 4, "whitened RI moments")?;
        _dgemm_full(&factor, 'T', &scaled_moments, 'N', &mut whitened_moments, 1.0, 0.0);
        finite(&whitened_moments.data, "whitened RI moments")?;
        let small = symmetric_product(&whitened_moments, true, "RI moment constraint metric")?;
        let (constraint_inverse, constraint_audit) = inverse_psd(small, rcond, "RI moment constraint metric")?;
        let mut correction = zeros(rank, 4, "whitened RI moment correction")?;
        _dgemm_full(&whitened_moments, 'N', &constraint_inverse, 'N', &mut correction, 1.0, 0.0);
        finite(&correction.data, "RI moment correction")?;
        let mut quality = QualityAudit::default();
        quality.include(&metric_audit);
        quality.include(&constraint_audit);
        Ok(Self { naux, factor, moments, whitened_moments, correction, moment_scale,
            quality: RefCell::new(quality),
            audit: json!({"metric":metric_audit, "constraints":constraint_audit, "rcond":rcond,
                "charge_dipole_tolerance":MOMENT_TOLERANCE,
                "approximation":"local Coulomb-metric density fit with charge/dipole constraints; not a periodic optimal RI fit",
                "linear_algebra":"rest_tensors LAPACK symmetric eigensolver and BLAS DGEMM/DSYRK",
                "fit_coordinates":"unit_diagonal_spectral_whitening",
                "constraint_construction":"symmetric Gram Z^T Z; lower triangle mirrored",
                "finite_q_witness_validation":"required in response reader",
                "witness_is_global_error_bound":false}) })
    }

    pub fn audit(&self) -> Value {
        let mut audit = self.audit.clone();
        self.quality.borrow().write_to(&mut audit);
        audit
    }

    /// Consume a raw row-major `(nrows, naux)` integral block and return the
    /// fitted coefficients in the same layout, plus its moment residual.
    /// No full AO-pair tensor is required; callers choose their row blocks.
    pub fn fit_rows(&self, three_center_row_major: Vec<f64>, nrows: usize,
                    pair_moments_row_major: &[f64]) -> Result<(Vec<f64>, f64), String> {
        if three_center_row_major.len() != checked_len(nrows, self.naux, "RI row block")?
            || pair_moments_row_major.len() != checked_len(nrows, 4, "pair moments")? {
            return Err("Three-center row block or pair moment shape mismatch".into());
        }
        finite(&three_center_row_major, "three-center row block")?;
        finite(pair_moments_row_major, "pair moments")?;
        if nrows == 0 { return Ok((Vec::new(), 0.0)); }
        let raw = MatrixFull::from_vec([self.naux, nrows], three_center_row_major).unwrap();
        let mut whitened = zeros(self.factor.size[1], nrows, "whitened RI row block")?;
        _dgemm_full(&self.factor, 'T', &raw, 'N', &mut whitened, 1.0, 0.0);
        drop(raw);
        let mut residual = zeros(4, nrows, "RI block moment residual")?;
        for row in 0..nrows {
            for a in 0..4 { residual.data[4*row+a] = pair_moments_row_major[4*row+a]/self.moment_scale[a]; }
        }
        _dgemm_full(&self.whitened_moments, 'T', &whitened, 'N', &mut residual, -1.0, 1.0);
        _dgemm_full(&self.correction, 'N', &residual, 'N', &mut whitened, 1.0, 1.0);
        let mut coefficients = zeros(self.naux, nrows, "RI fitted row block")?;
        _dgemm_full(&self.factor, 'N', &whitened, 'N', &mut coefficients, 1.0, 0.0);
        drop(whitened);
        _dgemm_full(&self.moments, 'T', &coefficients, 'N', &mut residual, 1.0, 0.0);
        finite(&coefficients.data, "RI fitted coefficients")?;
        finite(&residual.data, "RI fitted moments")?;
        let error = residual.data.iter().zip(pair_moments_row_major)
            .fold(0.0_f64, |maxerr, (got, exact)| maxerr.max((got-exact).abs()/exact.abs().max(1.0)));
        self.quality.borrow_mut().observe("ri_fit_moment_residual", "density_fit",
            "finite fitted density does not meet the charge/dipole target tolerance; retaining the computed coefficients",
            error, MOMENT_TOLERANCE, json!({"rows":nrows, "metric_rank":self.factor.size[1],
                "naux":self.naux, "constraint_rank":self.audit["constraints"]["rank"]}))?;
        Ok((coefficients.data, error))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity(n: usize) -> Vec<f64> {
        let mut out = vec![0.0; n*n];
        for i in 0..n { out[i*n+i] = 1.0; }
        out
    }

    #[test]
    fn full_rank_moment_correction_and_row_layout() {
        let fit = FitProjector::new(identity(4), 4, identity(4), DEFAULT_RCOND).unwrap();
        let exact = [1.0, 2.0, -3.0, 0.5, 4.0, -2.0, 0.0, 7.0];
        let (out, err) = fit.fit_rows(vec![0.7; 8], 2, &exact).unwrap();
        assert!(err < 1e-14);
        for (got, expected) in out.iter().zip(exact) { assert!((got-expected).abs() < 1e-14); }
    }

    #[test]
    fn rank_deficient_metric_and_redundant_moments() {
        let metric = vec![1.0; 4];
        let moments = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let fit = FitProjector::new(metric, 2, moments, DEFAULT_RCOND).unwrap();
        assert_eq!(fit.audit()["metric"]["rank"], 1);
        assert_eq!(fit.audit()["constraints"]["rank"], 1);
        let (out, error) = fit.fit_rows(vec![0.2, 0.2], 1, &[1.0, 0.0, 0.0, 0.0]).unwrap();
        assert!(error < 1e-14);
        assert!((out[0]-0.5).abs() < 1e-14 && (out[1]-0.5).abs() < 1e-14);
        let (out, error) = fit.fit_rows(vec![0.2, 0.2], 1, &[1.0, 1.0, 0.0, 0.0]).unwrap();
        assert!(out.iter().all(|x| x.is_finite()));
        assert_eq!(error, 1.0);
        assert_eq!(fit.audit()["quality_passed"], false);
    }

    #[test]
    fn reject_undefined_metrics_but_warn_and_hermitize_finite_asymmetry() {
        let moments = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        for metric in [vec![0.0, 0.0, 0.0, 1.0], vec![1.0, 2.0, 2.0, 1.0], vec![1.0, f64::NAN, 0.0, 1.0]] {
            assert!(FitProjector::new(metric, 2, moments.clone(), DEFAULT_RCOND).is_err());
        }
        let fit = FitProjector::new(vec![1.0, 0.1, 0.0, 1.0], 2, moments, DEFAULT_RCOND).unwrap();
        assert_eq!(fit.audit()["quality_passed"], false);
        let (out, error) = fit.fit_rows(vec![0.2, 0.2], 1, &[1.0, 0.0, 0.0, 0.0]).unwrap();
        assert!(error < MOMENT_TOLERANCE && out.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn normalized_metric_relative_cutoff_is_used() {
        let eps = 1e-12;
        let metric = vec![1e8, 1.0-eps, 1.0-eps, 1e-8];
        let moments = vec![1e-4, 0.0, 0.0, 0.0, 1e4, 0.0, 0.0, 0.0];
        let fit = FitProjector::new(metric, 2, moments, DEFAULT_RCOND).unwrap();
        assert_eq!(fit.audit()["metric"]["rank"], 1);
        let (_, error) = fit.fit_rows(vec![0.0, 0.0], 1, &[1.0, 0.0, 0.0, 0.0]).unwrap();
        assert!(error <= MOMENT_TOLERANCE);
    }
    #[test]
    fn symmetric_gram_mirrors_the_computed_triangle() {
        let z = MatrixFull::from_vec([2, 3], vec![1., 2., -3., 4., 5., -6.]).unwrap();
        let g = symmetric_product(&z, true, "test Gram").unwrap();
        assert_eq!(g.data, vec![5., 5., -7., 5., 25., -39., -7., -39., 61.]);
        let left = symmetric_product(&z, false, "test factor product").unwrap();
        assert_eq!(left.data, vec![35., -40., -40., 56.]);
    }

    #[test]
    fn ill_conditioned_metric_with_smooth_moments() {
        // Independent orthonormal cosine basis: the four moments lie in
        // the best-conditioned subspace, yet the explicit dense inverse
        // amplifies roundoff from the remaining small-eigenvalue directions.
        let n = 48;
        let mut q = vec![0.; n*n];
        for k in 0..n {
            for i in 0..n {
                q[i+n*k] = if k == 0 { 1./(n as f64).sqrt() } else {
                    (2./n as f64).sqrt()*(std::f64::consts::PI*(i as f64+0.5)*k as f64/n as f64).cos()
                };
            }
        }
        let eigenvalues: Vec<_> = (0..n).map(|k|10.0_f64.powf(-9.*k as f64/(n-1) as f64)).collect();
        let mut metric = vec![0.; n*n];
        for j in 0..n {
            for i in 0..=j {
                let value = (0..n).map(|k|q[i+n*k]*eigenvalues[k]*q[j+n*k]).sum();
                metric[i+n*j] = value;
                metric[j+n*i] = value;
            }
        }
        let scales = [1., 10., 0.2, 1000.];
        let moments: Vec<_> = (0..n).flat_map(|i| (0..4).map({
            let q = &q; move |a| q[i+n*a]*scales[a]
        })).collect();
        let fit = FitProjector::new(metric, n, moments, DEFAULT_RCOND).unwrap();
        assert_eq!(fit.audit()["metric"]["rank"], n);
        assert_eq!(fit.audit()["constraints"]["rank"], 4);
        assert_eq!(fit.audit()["constraints"]["relative_symmetry_defect"], 0.);
        let target = [0.7, -2., 0.4, 15.];
        let (coefficients, error) = fit.fit_rows(vec![0.; n], 1, &target).unwrap();
        assert!(error < 1e-10, "moment error {error:e}");
        for (i, &got) in coefficients.iter().enumerate() {
            let exact: f64 = (0..4).map(|a| q[i+n*a]*target[a]/scales[a]).sum();
            assert!((got-exact).abs() < 2e-6, "coefficient {i}: {got:e} vs {exact:e}");
        }
    }

    #[test]
    fn well_conditioned_fit_agrees_with_retained_legacy_algorithm() {
        let metric = vec![2., 0.2, 0., 0., 0.,
                          0.2, 1.5, 0.1, 0., 0.,
                          0., 0.1, 3., 0.2, 0.,
                          0., 0., 0.2, 1., 0.1,
                          0., 0., 0., 0.1, 2.];
        let moments = vec![1., 0., 0., 0., 1., 1., 0., 0., 1., 0., 1., 0.,
                           1., 0., 0., 1., 1., -1., -1., -1.];
        let fit = FitProjector::new(metric.clone(), 5, moments.clone(), DEFAULT_RCOND).unwrap();
        let old = legacy::FitProjector::new(metric, 5, moments, DEFAULT_RCOND).unwrap();
        let exact = [1., 2., -3., 0.5, 4., -2., 0., 7.];
        let raw = vec![0.7; 10];
        let (out, _) = fit.fit_rows(raw.clone(), 2, &exact).unwrap();
        let (reference, _) = old.fit_rows(raw, 2, &exact).unwrap();
        for (got, expected) in out.iter().zip(reference) { assert!((got-expected).abs() < 1e-12); }
    }

}
