//! Finite-grid comparison with an independently evaluated ideal-lattice overlap.
//!
//! The reference is built beyond the selected support. Two small outer-shell
//! bounds and a Gaussian distance horizon establish empirical stability, not a
//! rigorous infinite-lattice remainder bound. No eigenvector is discarded.

use std::collections::BTreeSet;
use num_complex::Complex;
use serde::Serialize;

const MIN_OVERLAP: f64 = 1.0e-8; // conditioning diagnostic, not an eigenvector cutoff
const HERMITIAN_TOLERANCE: f64 = 1.0e-10;
type C = Complex<f64>;

#[derive(Debug, Serialize)]
pub struct ReferenceStability {
    pub converged: bool,
    pub metric_tolerance: f64,
    pub last_two_shell_frobenius_bounds: [f64; 2],
    pub last_two_relative_bounds: [f64; 2],
    pub outside_distance_lower_bound_bohr: f64,
    pub required_distance_bohr: f64,
    pub minimum_exponent_bohr_inverse_squared: f64,
    pub primitive_center_diameter_bohr: f64,
    pub empirical_not_tail_bound: bool,
}

#[derive(Debug, Serialize)]
pub struct QualityWarning {
    pub code: &'static str,
    pub stage: &'static str,
    pub message: String,
    pub value: f64,
    pub tolerance: f64,
    pub comparison: &'static str,
}

impl QualityWarning {
    fn new(code: &'static str, message: &str, value: f64, tolerance: f64) -> Self {
        Self { code, stage: "overlap_preflight", message: message.into(), value, tolerance,
            comparison: if code.ends_with("conditioning") {"below"} else {"above"} }
    }
}

#[derive(Debug, Serialize)]
pub struct Report {
    /// Quality assessment only: false never vetoes the subsequent SCF.
    pub quality_policy: &'static str,
    pub quality_passed: bool,
    pub quality_warnings: Vec<QualityWarning>,
    pub max_selected_hermitian_scaled_defect: f64,
    pub max_reference_hermitian_scaled_defect: f64,
    pub passed: bool,
    pub decision: &'static str,
    /// Empirical reference/roundoff allowance, not an infinite-tail error bound.
    pub diagnostic_margin: f64,
    pub metric_error_with_margin: f64,
    pub tolerance: f64,
    pub max_metric_error: f64,
    pub max_element_error: f64,
    pub max_frobenius_relative_error: f64,
    pub min_selected_eigenvalue: f64,
    pub min_reference_eigenvalue: f64,
    pub max_selected_condition: Option<f64>,
    pub max_reference_condition: f64,
    /// Conservative diagnostic scale, not a rigorous floating-point error bound.
    pub max_roundoff_floor_estimate: f64,
    pub roundoff_floor_limit: f64,
    pub selected_positive_definite: bool,
    pub positive_failure: bool,
    pub positive_eigenvalue_threshold: f64,
    pub conditioning_eigenvalue_threshold: f64,
    pub worst_k: [f64; 3],
    pub worst_k_index: usize,
    pub k_points: usize,
    pub primitive_aos: usize,
    /// Radius of the final integer box, not a physical cutoff or layer count.
    pub reference_shells: usize,
    pub reference_blocks: usize,
    pub selected_blocks: usize,
    pub reference_stability: ReferenceStability,
    pub scope: &'static str,
}

fn square(n: usize) -> Result<usize, String> {
    n.checked_mul(n).ok_or_else(|| "overlap matrix dimension overflow".into())
}

fn box_count(m: usize, dim: usize) -> Result<usize, String> {
    m.checked_mul(2).and_then(|x| x.checked_add(1))
        .and_then(|width| width.checked_pow(dim as u32))
        .ok_or_else(|| "reference box size overflow".into())
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter().zip(b).map(|(x,y)|x*y).sum()
}

/// Invert the periodic Gram matrix. Auxiliary nonperiodic vectors are ignored.
fn largest_dual_norm(lattice: &[[f64; 3]; 3], dim: usize) -> Result<f64, String> {
    let mut a = [[0.0; 6]; 3];
    let mut scale = 0.0_f64;
    for i in 0..dim {
        for j in 0..dim { a[i][j] = dot(lattice[i],lattice[j]); }
        scale = scale.max(a[i][i]);
        a[i][dim+i] = 1.0;
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err("reference needs finite, nonzero periodic lattice vectors".into());
    }
    for column in 0..dim {
        let pivot = (column..dim).max_by(|&i,&j|
            a[i][column].abs().total_cmp(&a[j][column].abs())).unwrap();
        if !a[pivot][column].is_finite() || a[pivot][column].abs() <= 1.0e-14*scale {
            return Err("reference inconclusive: singular or excessively skewed periodic Gram matrix".into());
        }
        a.swap(column,pivot);
        let value = a[column][column];
        for j in 0..2*dim { a[column][j] /= value; }
        for i in 0..dim {
            if i == column { continue; }
            let factor = a[i][column];
            for j in 0..2*dim { a[i][j] -= factor*a[column][j]; }
        }
    }
    let maximum = (0..dim).map(|i|a[i][dim+i]).fold(0.0_f64,f64::max);
    if !maximum.is_finite() || maximum <= 0.0 {
        return Err("reference inconclusive: invalid periodic dual-vector norm".into());
    }
    Ok(maximum.sqrt())
}

fn check_matrix(matrix: &[f64], size: usize, description: &str) -> Result<(), String> {
    if matrix.len() != size || matrix.iter().any(|x|!x.is_finite()) {
        return Err(format!("{description} must be a finite column-major n by n matrix"));
    }
    Ok(())
}

fn hermitian(matrix: &[C], n: usize, description: &str) -> Result<(Vec<C>, f64), String> {
    if matrix.len()!=n*n || matrix.iter().any(|x|!x.re.is_finite() || !x.im.is_finite()) {
        return Err(format!("{description} has invalid dimensions or nonfinite folded entries"));
    }
    let scale = matrix.iter().map(|x|x.norm()).fold(1.0_f64,f64::max);
    let mut result = matrix.to_vec();
    let mut maximum_scaled_defect = 0.0_f64;
    for j in 0..n { for i in 0..=j {
        let left = matrix[i+j*n];
        let right = matrix[j+i*n].conj();
        maximum_scaled_defect = maximum_scaled_defect.max((left-right).norm()/scale);
        let mean = left*0.5+right*0.5;
        result[i+j*n] = mean;
        result[j+i*n] = mean.conj();
    }}
    Ok((result, maximum_scaled_defect))
}

fn eigh(matrix: Vec<C>, n: usize) -> Result<(Vec<f64>,Vec<C>),String> {
    let (values,vectors) = super::super::hermitian_eigh(matrix,n)?;
    if values.len()!=n || vectors.len()!=n*n || values.iter().any(|x|!x.is_finite())
        || vectors.iter().any(|x|!x.re.is_finite() || !x.im.is_finite()) {
        return Err("Hermitian eigensolver returned invalid overlap eigenpairs".into());
    }
    Ok((values,vectors))
}

fn eigen_limits(values: &[f64]) -> (f64,f64) {
    (values.iter().copied().fold(f64::INFINITY,f64::min),
     values.iter().copied().fold(f64::NEG_INFINITY,f64::max))
}

fn phase(k: [f64;3], r: [i32;3]) -> C {
    // Fractional k can be outside the first BZ. Reduce the phase before trig.
    let fraction = (0..3).map(|i|k[i].rem_euclid(1.0)*f64::from(r[i])).sum::<f64>();
    C::from_polar(1.0,2.0*std::f64::consts::PI*fraction.rem_euclid(1.0))
}

fn folded(selected: &[([i32;3],Vec<f64>)], k: [f64;3], size: usize) -> Result<Vec<C>,String> {
    let mut result = zero_matrix(size)?;
    for (r,matrix) in selected {
        let p = phase(k,*r);
        for (target,&value) in result.iter_mut().zip(matrix) { *target += p*value; }
    }
    Ok(result)
}

fn reference_block_count(m: usize, dim: usize) -> Result<usize,String> {
    i32::try_from(m).map_err(|_| "reference translation exceeds the i32 representation")?;
    box_count(m,dim)
}

fn zero_matrix(size: usize) -> Result<Vec<C>, String> {
    let mut values = Vec::new();
    values.try_reserve_exact(size).map_err(|error|
        format!("cannot allocate overlap matrix with {size} entries: {error}"))?;
    values.resize(size,C::new(0.0,0.0));
    Ok(values)
}

/// Compare a selected overlap with an independent ideal-lattice reference.
///
/// `evaluate(R)` supplies the complete primitive-cell overlap for R, regardless
/// of the real molecular cluster or selected support. All matrices are column-major.
/// `points` are fractional k, lengths are Bohr, exponents are Bohr^-2. Invalid or
/// unresolved references return Err for the caller to mark inconclusive; a finite
/// tolerance exceedance returns a Report with quality_passed=false. The preflight
/// is advisory and does not veto a later mathematically defined solve.
pub fn inspect<F>(n: usize, dim: usize, lattice: [[f64;3];3], positions: &[[f64;3]],
    selected: &[([i32;3],Vec<f64>)], points: &[[f64;3]], tolerance: f64,
    minimum_exponent: f64, mut evaluate: F) -> Result<Report,String>
where F: FnMut([i32;3]) -> Result<Vec<f64>,String> {
    if n==0 || !(1..=3).contains(&dim) || positions.is_empty() || points.is_empty() || selected.is_empty() {
        return Err("overlap metric needs nonzero AO/atom/k/support counts and dimension 1..3".into());
    }
    if !tolerance.is_finite() || tolerance<=0.0 || tolerance>=1.0 || !minimum_exponent.is_finite() || minimum_exponent<=0.0
        || lattice[..dim].iter().flatten().chain(positions.iter().flatten()).chain(points.iter().flatten()).any(|x|!x.is_finite()) {
        return Err("overlap metric needs finite lattice/positions/k, 0<tolerance<1 and a positive Gaussian exponent".into());
    }
    let reference_tolerance = (tolerance*0.01).min(1.0e-6);
    let required_distance = (60.0/minimum_exponent).sqrt();
    if reference_tolerance==0.0 || !required_distance.is_finite() {
        return Err("reference inconclusive: tolerance or Gaussian exponent exceeds floating-point range".into());
    }
    let size = square(n)?;
    let nk = points.len();
    // Actual allocation and representation limits apply; there is no fixed
    // byte, Fourier-operation or eigensolver-work admission budget.
    let mut seen = BTreeSet::new();
    let mut selected_extent = 0usize;
    for (r,matrix) in selected {
        check_matrix(matrix,size,"selected overlap")?;
        if r[dim..].iter().any(|&x|x!=0) || !seen.insert(*r) {
            return Err("selected overlap has duplicate R or a nonperiodic translation".into());
        }
        for &value in &r[..dim] { selected_extent = selected_extent.max(i64::from(value).unsigned_abs() as usize); }
    }
    let dual_norm = largest_dual_norm(&lattice,dim)?;
    let mut diameter = 0.0_f64;
    for a in positions {for b in positions {
        let delta = std::array::from_fn(|i|a[i]-b[i]);
        diameter = diameter.max(dot(delta,delta).sqrt());
    }}
    let horizon_shell_f = ((required_distance+diameter)*dual_norm).floor();
    if !horizon_shell_f.is_finite() || horizon_shell_f>i32::MAX as f64 {
        return Err(format!("reference inconclusive: Gaussian/gauge horizon {horizon_shell_f:.0} exceeds the i32 translation representation"));
    }
    let minimum_final_shell = selected_extent.checked_add(2)
        .ok_or("reference selected support extent overflow")?
        .max(horizon_shell_f as usize);
    reference_block_count(minimum_final_shell,dim)?;
    let mut reference = Vec::new();
    reference.try_reserve_exact(nk).map_err(|error|
        format!("cannot allocate reference overlap for {nk} k points: {error}"))?;
    for _ in 0..nk { reference.push(zero_matrix(size)?); }
    let mut tail = [f64::INFINITY;2];
    let mut reference_min = f64::NEG_INFINITY;
    let mut final_shell = None;
    let mut final_blocks = 0;
    let mut reference_hermitian_defect = 0.0_f64;
    for m in 0..=i32::MAX as usize {
        let blocks = reference_block_count(m,dim).map_err(|error|format!(
            "{error}; last reference min eigenvalue={reference_min:.6e}, last shell bounds={tail:?}"))?;
        let bound = m as i32;
        let yr = if dim>=2 {-bound..=bound} else {0..=0};
        let zr = if dim>=3 {-bound..=bound} else {0..=0};
        let mut shell_norm = 0.0;
        for z in zr {for y in yr.clone() {for x in -bound..=bound {
            let r = [x,y,z];
            if r[..dim].iter().map(|x|x.abs()).max().unwrap_or(0)!=bound {continue;}
            let block = evaluate(r).map_err(|e|format!("ideal overlap evaluation failed at R={r:?}: {e}"))?;
            check_matrix(&block,size,"ideal reference overlap")?;
            shell_norm += block.iter().map(|x|x*x).sum::<f64>().sqrt();
            if !shell_norm.is_finite() {return Err("reference shell norm overflow".into());}
            for (k,accumulated) in points.iter().zip(&mut reference) {
                let p = phase(*k,r);
                for (target,value) in accumulated.iter_mut().zip(&block) { *target += p*value; }
            }
        }}}
        tail = [tail[1],shell_norm];
        if m<minimum_final_shell {continue;}
        let outside = (m+1) as f64/dual_norm-diameter;
        if outside<=required_distance {continue;}
        // The sum of real-space block Frobenius norms bounds the norm of a
        // finite shell at every k. Divide by the actual reference metric scale.
        reference_min = f64::INFINITY;
        for (ik,matrix) in reference.iter().enumerate() {
            let (matrix, defect) = hermitian(matrix,n,&format!("reference at k index {ik}"))?;
            reference_hermitian_defect = reference_hermitian_defect.max(defect);
            let (values,_) = eigh(matrix,n)?;
            reference_min = reference_min.min(eigen_limits(&values).0);
        }
        if reference_min>0.0 && tail.iter().all(|x|*x/reference_min<reference_tolerance) {
            final_shell = Some(m); final_blocks = blocks; break;
        }
        // A stable, nonpositive reference cannot become a valid metric merely
        // by allowing more shell work. Positive unresolved references continue:
        // discrete shells and contraction cancellation can give equal or
        // increasing neighboring shell norms before the Gaussian tail decays.
        if reference_min<=0.0 && tail.iter().all(|x|*x<=MIN_OVERLAP*reference_tolerance) {
            return Err(format!("reference inconclusive: stable reference is not positive definite; min eigenvalue={reference_min:.6e}, shell={m}"));
        }
    }
    let m = final_shell.ok_or_else(||format!("reference inconclusive: no positive empirically stable reference within the i32 translation representation; min eigenvalue={reference_min:.6e}, last shell bounds={tail:?}"))?;
    let mut report = Report {
        quality_policy:"warn_and_continue", quality_passed:false, quality_warnings:Vec::new(),
        max_selected_hermitian_scaled_defect:0.0,
        max_reference_hermitian_scaled_defect:reference_hermitian_defect,
        passed:false,decision:"unresolved",diagnostic_margin:0.0,metric_error_with_margin:0.0,
        tolerance,max_metric_error:0.0,max_element_error:0.0,
        max_frobenius_relative_error:0.0,min_selected_eigenvalue:f64::INFINITY,
        min_reference_eigenvalue:f64::INFINITY,max_selected_condition:Some(0.0),max_reference_condition:0.0,
        max_roundoff_floor_estimate:0.0,roundoff_floor_limit:tolerance*0.1,
        selected_positive_definite:false,positive_failure:false,positive_eigenvalue_threshold:0.0,
        conditioning_eigenvalue_threshold:MIN_OVERLAP,
        worst_k:points[0],worst_k_index:0,k_points:nk,primitive_aos:n,
        reference_shells:m,reference_blocks:final_blocks,selected_blocks:selected.len(),
        reference_stability:ReferenceStability {
            converged:true,metric_tolerance:reference_tolerance,
            last_two_shell_frobenius_bounds:tail,
            last_two_relative_bounds:tail.map(|x|x/reference_min),
            outside_distance_lower_bound_bohr:(m+1) as f64/dual_norm-diameter,
            required_distance_bohr:required_distance,minimum_exponent_bohr_inverse_squared:minimum_exponent,
            primitive_center_diameter_bohr:diameter,empirical_not_tail_bound:true,
        },
        scope:"finite diagnostic k grids; independent ideal overlap with empirical Gaussian-shell stability, not a certified infinite-tail bound or continuous-BZ proof",
    };
    for (ik,&k) in points.iter().enumerate() {
        let (reference_k, reference_defect) = hermitian(&reference[ik],n,"final ideal reference")?;
        let (selected_k, selected_defect) = hermitian(&folded(selected,k,size)?,n,"selected overlap")?;
        report.max_reference_hermitian_scaled_defect = report.max_reference_hermitian_scaled_defect.max(reference_defect);
        report.max_selected_hermitian_scaled_defect = report.max_selected_hermitian_scaled_defect.max(selected_defect);
        let (lambda,u) = eigh(reference_k.clone(),n)?;
        let (min_ref,max_ref) = eigen_limits(&lambda);
        if min_ref<=0.0 {return Err("reference inconclusive: reference lost positive definiteness during final metric inspection".into());}
        report.min_reference_eigenvalue = report.min_reference_eigenvalue.min(min_ref);
        report.max_reference_condition = report.max_reference_condition.max(max_ref/min_ref);
        let roundoff = 64.0*n as f64*f64::EPSILON*(max_ref/min_ref);
        report.max_roundoff_floor_estimate = report.max_roundoff_floor_estimate.max(roundoff);
        if !roundoff.is_finite() {
            return Err(format!("reference inconclusive: condition estimate at k index {ik} exceeds floating-point range; no overlap directions were removed"));
        }
        let (selected_values,_) = eigh(selected_k.clone(),n)?;
        let (min_sel,max_sel) = eigen_limits(&selected_values);
        report.min_selected_eigenvalue = report.min_selected_eigenvalue.min(min_sel);
        report.max_selected_condition = match report.max_selected_condition {
            Some(previous) if min_sel>0.0 => Some(previous.max(max_sel/min_sel)),
            _ => None,
        };
        let delta:Vec<C> = selected_k.iter().zip(&reference_k).map(|(a,b)|a-b).collect();
        let fro_reference = reference_k.iter().map(|x|x.norm_sqr()).sum::<f64>().sqrt();
        report.max_frobenius_relative_error = report.max_frobenius_relative_error.max(
            delta.iter().map(|x|x.norm_sqr()).sum::<f64>().sqrt()/fro_reference);
        report.max_element_error = report.max_element_error.max(delta.iter().map(|x|x.norm()).fold(0.0,f64::max));
        // U^H delta U / sqrt(lambda_i lambda_j) is unitarily equivalent to
        // Sref^-1/2 delta Sref^-1/2. All positive eigen-directions are retained.
        let mut temp = zero_matrix(size)?;
        for j in 0..n {for column in 0..n {for i in 0..n {
            temp[i+j*n] += delta[i+column*n]*u[column+j*n];
        }}}
        let mut relative = zero_matrix(size)?;
        for j in 0..n {for i in 0..=j {
            let value = (0..n).map(|row|u[row+i*n].conj()*temp[row+j*n]).sum::<C>()
                /(lambda[i].sqrt()*lambda[j].sqrt());
            relative[i+j*n] = if i==j {C::new(value.re,0.0)} else {value};
            relative[j+i*n] = relative[i+j*n].conj();
        }}
        let (relative_values,_) = eigh(relative,n)?;
        let error = relative_values.iter().map(|x|x.abs()).fold(0.0_f64,f64::max);
        if error>report.max_metric_error {
            report.max_metric_error = error; report.worst_k=k; report.worst_k_index=ik;
        }
    }
    report.selected_positive_definite = report.min_selected_eigenvalue>0.0;
    report.positive_failure = !report.selected_positive_definite;
    // Reserve the two empirical reference-shell tolerances and the estimated
    // floating-point floor. A value on the threshold cannot reliably pass.
    // This is a conservative decision margin, not a rigorous tail/error bound.
    report.diagnostic_margin = 2.0*reference_tolerance+report.max_roundoff_floor_estimate;
    report.metric_error_with_margin = report.max_metric_error+report.diagnostic_margin;
    report.decision = if !report.selected_positive_definite
        || report.max_metric_error-report.diagnostic_margin>tolerance {
        "warning_not_converged"
    } else if report.max_roundoff_floor_estimate>report.roundoff_floor_limit {
        "inconclusive_numerical_precision"
    } else if report.metric_error_with_margin>tolerance {
        "inconclusive_near_tolerance"
    } else { "pass" };
    if report.max_metric_error-report.diagnostic_margin>tolerance {
        report.quality_warnings.push(QualityWarning::new("overlap_truncation_error",
            "The finite-grid overlap truncation diagnostic exceeds the requested tolerance; continuing SCF and retaining the measured error for interpretation.",
            report.max_metric_error, tolerance));
    } else if report.metric_error_with_margin>tolerance {
        report.quality_warnings.push(QualityWarning::new("overlap_truncation_inconclusive",
            "Overlap error plus the empirical numerical allowance exceeds the tolerance; the diagnostic cannot establish convergence at this precision.",
            report.metric_error_with_margin, tolerance));
    }
    for (code, value, message) in [
        ("overlap_selected_conditioning", report.min_selected_eigenvalue,
            "The selected overlap has an eigenvalue below the conditioning diagnostic; all positive directions are retained and the final solver decides solvability."),
        ("overlap_reference_conditioning", report.min_reference_eigenvalue,
            "The ideal reference overlap has an eigenvalue below the conditioning diagnostic; all positive directions are retained.")
    ] {
        if value<MIN_OVERLAP {
            report.quality_warnings.push(QualityWarning::new(code,message,value,MIN_OVERLAP));
        }
    }
    if report.max_roundoff_floor_estimate>report.roundoff_floor_limit {
        report.quality_warnings.push(QualityWarning::new("overlap_roundoff_floor",
            "Estimated floating-point floor exceeds one tenth of the requested tolerance; the precision claim is inconclusive but calculation continues.",
            report.max_roundoff_floor_estimate,report.roundoff_floor_limit));
    }
    for (code, value) in [
        ("overlap_selected_hermitian_projection",report.max_selected_hermitian_scaled_defect),
        ("overlap_reference_hermitian_projection",report.max_reference_hermitian_scaled_defect)
    ] {
        if value>HERMITIAN_TOLERANCE {
            report.quality_warnings.push(QualityWarning::new(code,
                "A finite anti-Hermitian component exceeds the diagnostic tolerance; the eigensolver uses the explicit Hermitian projection (S + S^H)/2.",
                value,HERMITIAN_TOLERANCE));
        }
    }
    report.quality_passed = report.quality_warnings.is_empty();
    if report.decision=="pass" && !report.quality_passed { report.decision="warning_numerical_quality"; }
    report.passed = report.quality_passed;
    Ok(report)
}
