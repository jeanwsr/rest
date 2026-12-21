//! Coulomb-metric fit of sampled AO-pair densities for the response export.
//!
//! The metric eigensolver and all matrix products use the existing
//! `rest_tensors` LAPACK/BLAS wrappers. Only scaling, rank selection and the
//! four moment constraints are specific to this export. Row-major blocks
//! are viewed as transposed column-major matrices, without data transposes.

use rest_tensors::matrix_blas_lapack::{_dgemm_full, _dsyev, _dsyevd};
use rest_tensors::MatrixFull;
use serde_json::{json, Value};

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

/// Relative spectral inverse with the same PSD and rank tests as the
/// Python native-response `_inverse_psd`. The input is consumed.
fn inverse_psd(mut matrix: MatrixFull<f64>, rcond: f64, name: &str)
    -> Result<(MatrixFull<f64>, Value), String>
{
    let n = matrix.size[0];
    if n == 0 || matrix.size[1] != n || matrix.data.len() != checked_len(n, n, name)? {
        return Err(format!("{name}: expected a nonempty square matrix"));
    }
    finite(&matrix.data, name)?;
    let scale = matrix.data.iter().fold(1e-300_f64, |s, x| s.max(x.abs()));
    for j in 0..n {
        for i in 0..j {
            let a = matrix.data[i + n*j];
            let b = matrix.data[j + n*i];
            if (a - b).abs() > 1e-10*scale {
                return Err(format!("{name}: matrix is not symmetric"));
            }
            let mean = 0.5*a + 0.5*b;
            matrix.data[i + n*j] = mean;
            matrix.data[j + n*i] = mean;
        }
    }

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
    let mut weighted = vectors.ok_or_else(|| format!("{name}: missing eigenvectors"))?;
    let mut rank = 0;
    for (column, &value) in weighted.data.chunks_exact_mut(n).zip(&values) {
        if value > rcond*maximum {
            rank += 1;
            let divisor = value.sqrt();
            for x in column { *x /= divisor; }
        } else {
            column.fill(0.0);
        }
    }
    let mut inverse = zeros(n, n, name)?;
    _dgemm_full(&weighted, 'N', &weighted, 'T', &mut inverse, 1.0, 0.0);
    finite(&inverse.data, name)?;
    Ok((inverse, json!({"rank":rank, "dimension":n, "minimum":minimum, "maximum":maximum})))
}

/// A reusable fit projector; one metric factorization serves all AO-pair
/// blocks. The raw metric and raw three-center blocks need not be saved.
pub struct FitProjector {
    naux: usize,
    inverse: MatrixFull<f64>,
    moments: MatrixFull<f64>,
    scaled_moments: MatrixFull<f64>,
    correction: MatrixFull<f64>,
    moment_scale: [f64; 4],
    audit: Value,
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
        // The inverse helper checks and symmetrizes both triangles.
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
        let (mut inverse, metric_audit) = inverse_psd(metric, rcond, "scaled RI metric")?;
        for j in 0..naux {
            for i in 0..naux {
                inverse.data[i+naux*j] /= scale[i];
                inverse.data[i+naux*j] /= scale[j];
            }
        }
        finite(&inverse.data, "RI inverse")?;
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
        let mut directions = zeros(naux, 4, "RI constraint directions")?;
        _dgemm_full(&inverse, 'N', &scaled_moments, 'N', &mut directions, 1.0, 0.0);
        let mut small = zeros(4, 4, "RI moment constraint metric")?;
        _dgemm_full(&scaled_moments, 'T', &directions, 'N', &mut small, 1.0, 0.0);
        let (constraint_inverse, constraint_audit) = inverse_psd(small, rcond, "RI moment constraint metric")?;
        let mut correction = zeros(naux, 4, "RI moment correction")?;
        _dgemm_full(&directions, 'N', &constraint_inverse, 'N', &mut correction, 1.0, 0.0);
        finite(&correction.data, "RI moment correction")?;
        Ok(Self { naux, inverse, moments, scaled_moments, correction, moment_scale,
            audit: json!({"metric":metric_audit, "constraints":constraint_audit, "rcond":rcond,
                "charge_dipole_tolerance":MOMENT_TOLERANCE,
                "approximation":"local Coulomb-metric density fit with charge/dipole constraints; not a periodic optimal RI fit",
                "linear_algebra":"rest_tensors LAPACK symmetric eigensolver and BLAS DGEMM",
                "finite_q_witness_validation":"required in response reader",
                "witness_is_global_error_bound":false}) })
    }

    pub fn audit(&self) -> Value { self.audit.clone() }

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
        let mut coefficients = zeros(self.naux, nrows, "RI fitted row block")?;
        _dgemm_full(&self.inverse, 'N', &raw, 'N', &mut coefficients, 1.0, 0.0);
        drop(raw);
        let mut residual = zeros(4, nrows, "RI block moment residual")?;
        for row in 0..nrows {
            for a in 0..4 { residual.data[4*row+a] = pair_moments_row_major[4*row+a]/self.moment_scale[a]; }
        }
        _dgemm_full(&self.scaled_moments, 'T', &coefficients, 'N', &mut residual, -1.0, 1.0);
        _dgemm_full(&self.correction, 'N', &residual, 'N', &mut coefficients, 1.0, 1.0);
        _dgemm_full(&self.moments, 'T', &coefficients, 'N', &mut residual, 1.0, 0.0);
        finite(&coefficients.data, "RI fitted coefficients")?;
        finite(&residual.data, "RI fitted moments")?;
        let error = residual.data.iter().zip(pair_moments_row_major)
            .fold(0.0_f64, |maxerr, (got, exact)| maxerr.max((got-exact).abs()/exact.abs().max(1.0)));
        if error > MOMENT_TOLERANCE {
            return Err(format!("RI auxiliary space cannot preserve density charge/dipole: residual={error:e}"));
        }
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
        assert!(fit.fit_rows(vec![0.2, 0.2], 1, &[1.0, 1.0, 0.0, 0.0]).is_err());
    }

    #[test]
    fn reject_nonpositive_and_nonsymmetric_metrics() {
        let moments = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        for metric in [vec![0.0, 0.0, 0.0, 1.0], vec![1.0, 2.0, 2.0, 1.0], vec![1.0, 0.1, 0.0, 1.0]] {
            assert!(FitProjector::new(metric, 2, moments.clone(), DEFAULT_RCOND).is_err());
        }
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
}
