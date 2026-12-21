//! Opt-in finite, symmetry-complete atom-pair extraction.
//!
//! The legacy implementation remains in rrs_pbc.rs. This path samples the
//! complete finite-cluster SCF matrices and never invents unobserved partners.
#[path = "rrs_pbc_pair_core.rs"]
mod core;
#[path = "rrs_pbc_pair_response.rs"]
mod response;
#[path = "rrs_pbc_overlap.rs"]
mod overlap;
#[cfg(test)]
#[path = "rrs_pbc_overlap_fixture.rs"]
mod overlap_fixture;

use std::collections::HashMap;
use std::ffi::c_char;
use std::fs::File;
use std::io::Write;
use std::process::{Command, Stdio};

use num_complex::Complex;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::constants::BOHR2ANG;
use crate::geom_io::{get_charge, GeomUnit};
use crate::molecule_io::Molecule;
use crate::scf_io::SCF;
use core::{GeometryAtom, PairInput, PairModel, SymmetryOperation};
use core::selection::{BoundarySelection, PairRange, SelectionPlan};

type R = (i32, i32, i32);
type Error = Box<dyn std::error::Error>;
const TOLERANCE: f64 = 1.0e-6; // Cartesian bohr
const OVERLAP_THRESHOLD: f64 = 1.0e-8; // conditioning warning, not a retained-subspace cutoff
const BLOCH_HERMITIAN_TOLERANCE: f64 = 1.0e-8;

pub(super) struct PairRun {
    pub k_points: Vec<Vec<f64>>,
    pub eigenvalues: [Vec<Vec<f64>>; 2],
    pub vectors: [Vec<Vec<Complex<f64>>>; 2],
    pub fock: HashMap<R, [Vec<f64>; 2]>,
    pub overlap: HashMap<R, Vec<f64>>,
    pub lattice: Vec<Vec<f64>>,
    pub positions: Vec<Vec<f64>>,
    pub nbands: Vec<i32>,
    pub elements: Vec<String>,
    pub electron_count: f64,
    pub orbital_layout: Vec<Vec<u8>>,
    pub pair_model: PairModel,
    pub audit: Value,
}

struct Prepared {
    lattice: [[f64; 3]; 3],
    cell_atoms: Vec<GeometryAtom>,
    cluster_atoms: Vec<GeometryAtom>,
    cell_shells: Vec<Vec<u8>>,
    ao_ranges: Vec<(usize, usize)>,
    cutoff: f64,
    buffer: f64,
    cell_layers: Option<usize>,
    edge_layers: Option<usize>,
    spatial_average: bool,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
}

fn shells(mol: &Molecule, atom: usize) -> Result<Vec<u8>, String> {
    let basis = &mol.basis4elem[atom];
    let mut result = Vec::new();
    for shell in &basis.electron_shells {
        if shell.angular_momentum.len() != 1 || !(0..=2).contains(&shell.angular_momentum[0]) {
            return Err(format!("pair extraction supports verified s/p and real spherical d AO rotations; atom {atom} has unsupported shell {:?}", shell.angular_momentum));
        }
        if shell.angular_momentum[0] == 2 && !matches!(mol.cint_type, rest_libcint::CintType::Spheric) {
            return Err("Pair d-shell rotations require basis_type=spheric; Cartesian d is not supported.".into());
        }
        result.extend(std::iter::repeat(shell.angular_momentum[0] as u8).take(shell.coefficients.len()));
    }
    let count: usize = result.iter().map(|&l| 2 * l as usize + 1).sum();
    if result.is_empty() || count != basis.global_index.1 {
        return Err(format!("AO shell metadata and global AO range disagree at atom {atom}"));
    }
    Ok(result)
}

fn prepare(mol: &Molecule) -> Result<Prepared, String> {
    let geom = &mol.geom;
    if geom.rrs_pbc_pair_cutoff.is_some() == geom.rrs_pbc_cell_layers.is_some() {
        return Err("Specify exactly one of rrs_pbc_pair_cutoff or rrs_pbc_cell_layers.".into());
    }
    let cutoff = geom.rrs_pbc_pair_cutoff.unwrap_or(1.0);
    if !geom.rrs_pbc || !cutoff.is_finite() || cutoff <= 0.0
        || !geom.rrs_pbc_boundary_buffer.is_finite() || geom.rrs_pbc_boundary_buffer < 0.0 {
        return Err("rrs_pbc=true, a finite positive pair cutoff and a finite nonnegative boundary buffer are required".into());
    }
    if !(1..=3).contains(&geom.pbc_dim) {
        return Err("pair extraction requires pbc_dim between 1 and 3".into());
    }
    if geom.rrs_pbc_vec.data.len() != 3 * geom.pbc_dim {
        return Err("rrs_pbc_vec must contain exactly three components per periodic lattice vector".into());
    }
    if geom.k_points.len() != geom.pbc_dim || geom.k_points.iter().any(|&n| n == 0) {
        return Err("k_points must contain one positive mesh size per periodic dimension".into());
    }
    if geom.unit_cell_index.is_empty() || geom.unit_cell_index.iter().any(|&i| i >= geom.elem.len()) {
        return Err("unit_cell_index must identify existing real atoms".into());
    }
    let mut unique = geom.unit_cell_index.clone();
    unique.sort_unstable();
    unique.dedup();
    if unique.len() != geom.unit_cell_index.len() {
        return Err("unit_cell_index contains duplicate atoms".into());
    }
    if !mol.ctrl.charge.is_finite() || mol.ctrl.charge.abs() > 1.0e-10 {
        return Err("pair extraction currently requires a neutral cluster: cluster charge cannot be divided by the number of retained R blocks".into());
    }
    if geom.position.data.len() != 3 * geom.elem.len() || mol.basis4elem.len() < geom.elem.len() {
        return Err("real atom geometry and AO metadata are inconsistent".into());
    }
    // The sidecar contains the full molecular basis, not only mapped atoms.
    // Reject unsupported capping/ghost shells before spending time on SCF.
    if mol.ctrl.save_pbc_matrix {
        response::check_native_basis(mol).map_err(|error| error.to_string())?;
    }
    let factor = match geom.unit { GeomUnit::Angstrom => BOHR2ANG, GeomUnit::Bohr => 1.0 };
    let mut lattice = [[0.0; 3]; 3];
    for d in 0..geom.pbc_dim {
        for axis in 0..3 { lattice[d][axis] = geom.rrs_pbc_vec.data[3*d+axis] / factor; }
        if lattice[d].iter().any(|x| !x.is_finite()) || dot(lattice[d], lattice[d]) < 1.0e-16 {
            return Err("periodic lattice vectors must be finite and nonzero".into());
        }
    }
    if geom.pbc_dim == 1 {
        let axis = (0..3).min_by(|&a, &b| lattice[0][a].abs().total_cmp(&lattice[0][b].abs())).unwrap();
        let mut e = [0.0; 3]; e[axis] = 1.0;
        lattice[1] = cross(lattice[0], e);
        lattice[2] = cross(lattice[0], lattice[1]);
    } else if geom.pbc_dim == 2 {
        lattice[2] = cross(lattice[0], lattice[1]);
    }
    if dot(lattice[0], cross(lattice[1], lattice[2])).abs() < 1.0e-10 {
        return Err("periodic lattice vectors are linearly dependent".into());
    }
    let numbers = get_charge(&geom.elem);
    let cluster_atoms: Vec<_> = geom.elem.iter().enumerate().map(|(i, _)| GeometryAtom {
        number: numbers[i].round() as i32,
        position: [geom.position.data[3*i], geom.position.data[3*i+1], geom.position.data[3*i+2]],
    }).collect();
    if cluster_atoms.iter().any(|a| a.position.iter().any(|x| !x.is_finite())) {
        return Err("cluster coordinates must be finite".into());
    }
    let cell_atoms = geom.unit_cell_index.iter().map(|&i| cluster_atoms[i].clone()).collect();
    let cell_shells = geom.unit_cell_index.iter().map(|&i| shells(mol, i)).collect::<Result<Vec<_>, _>>()?;
    // A periodic atom type must use the same radial functions at each location.
    for (i, atom) in cluster_atoms.iter().enumerate() {
        for &reference in &geom.unit_cell_index {
            if atom.number != cluster_atoms[reference].number { continue; }
            let a = &mol.basis4elem[i];
            let b = &mol.basis4elem[reference];
            if a.electron_shells.len() != b.electron_shells.len()
                || a.electron_shells.iter().zip(&b.electron_shells).any(|(x,y)|
                    x.angular_momentum != y.angular_momentum || x.exponents != y.exponents
                    || x.coefficients != y.coefficients) {
                return Err(format!("atom {i} and primitive reference {reference} have different radial AO bases"));
            }
            shells(mol, i)?;
        }
    }
    let ao_ranges = mol.basis4elem.iter().take(geom.elem.len()).map(|b| b.global_index).collect();
    Ok(Prepared { lattice, cell_atoms, cluster_atoms, cell_shells, ao_ranges,
        cutoff: cutoff / factor, buffer: geom.rrs_pbc_boundary_buffer / factor,
        cell_layers: geom.rrs_pbc_cell_layers, edge_layers: geom.rrs_pbc_edge_layers,
        spatial_average: geom.rrs_pbc_spatial_average })
}

fn check_geometry(mol: &Molecule) -> Result<(Prepared, Vec<SymmetryOperation>, SelectionPlan), String> {
    let p = prepare(mol)?;
    // Fail before an expensive SCF if the Python symmetry dependency is absent.
    let (operations,_,region)=query_symmetry(&p,mol.geom.pbc_dim).map_err(|error|error.to_string())?;
    let plan=selection_plan(&p,mol.geom.pbc_dim,&operations,region.as_ref()).map_err(|error|error.to_string())?;
    println!("RRS pair source sampling: {}; designated central atoms: {:?}",
        plan.source_sampling(), mol.geom.unit_cell_index);
    println!("RRS pair preflight: {} ideal types, {} observed, {} entirely missing, {} eligible atoms (space group: {} operations)",
        plan.ideal_keys.len(),plan.sample_counts.len(),plan.missing_keys.len(),plan.eligible_indices.len(),operations.len());
    if !plan.missing_keys.is_empty() {
        println!("RRS warning: radial cutoff contains unobserved pairs; legacy complete-orbit selection is retained. This is not complete radial coverage.");
    }
    Ok((p, operations, plan))
}

pub(super) fn check(mol: &Molecule) -> Result<(), String> {
    let (p, operations, plan) = check_geometry(mol)?;
    overlap::check(mol, &p, &operations, &plan)
}

pub(super) fn matching(mol: &Molecule) -> Result<(HashMap<R, Vec<usize>>, Vec<String>), String> {
    // main_driver runs the full preflight immediately before matching. Keep
    // independent geometry validation here, without computing overlap twice.
    check_geometry(mol)?;
    // Only a compatibility handle for the old driver. The new extractor reads
    // every mapped atom directly and does not use this whole-cell index map.
    let mut map = HashMap::new();
    map.insert((0, 0, 0), mol.geom.unit_cell_index.clone());
    let elements = mol.geom.unit_cell_index.iter().map(|&i| mol.geom.elem[i].clone()).collect();
    Ok((map, elements))
}

#[derive(Deserialize)]
struct OperationRecord { rotation: [[i32; 3]; 3], translation: [f64; 3] }
#[derive(Deserialize)]
struct SymmetryResponse { operations: Vec<OperationRecord>, spglib_version: String,
    #[serde(default)] cell_region: Option<Value> }

fn query_symmetry(p: &Prepared, dimension: usize) -> Result<(Vec<SymmetryOperation>, String, Option<Value>), Error> {
    let interpreter = std::env::var("REST_PYTHON").ok().filter(|s| !s.is_empty())
        .or_else(super::find_current_python).ok_or("Python was not found; activate rest-env")?;
    let input = json!({"lattice": p.lattice,
        "positions": p.cell_atoms.iter().map(|a| a.position).collect::<Vec<_>>(),
        "numbers": p.cell_atoms.iter().map(|a| a.number).collect::<Vec<_>>(),
        "periodic_dim": dimension, "tolerance": TOLERANCE, "cell_layers":p.cell_layers});
    let script=format!("{}\n{}",include_str!("rrs_pbc_pair_layers.py.inc"),include_str!("rrs_pbc_pair_symmetry.py.inc"));
    let mut child = Command::new(&interpreter)
        .arg("-c").arg(script)
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    child.stdin.take().ok_or("missing Python input pipe")?
        .write_all(serde_json::to_string(&input)?.as_bytes())?;
    let output = child.wait_with_output()?;
    if !output.status.success() {
        return Err(format!("symmetry query failed with {interpreter}: {}", String::from_utf8_lossy(&output.stderr)).into());
    }
    let response: SymmetryResponse = serde_json::from_slice(&output.stdout)?;
    Ok((response.operations.into_iter().map(|op| SymmetryOperation {
        rotation: op.rotation, translation: op.translation }).collect(), response.spglib_version,response.cell_region))
}

fn selection_plan(p:&Prepared,dimension:usize,operations:&[SymmetryOperation],region:Option<&Value>)->Result<SelectionPlan,Error> {
    let range=if let Some(n)=p.cell_layers {
        let v=region.ok_or("Python did not return requested WS cell geometry")?;
        let neighbors:Vec<[i32;3]>=serde_json::from_value(v["neighbors"].clone())?;
        let centers:Vec<[i32;3]>=serde_json::from_value(v["centers"].clone())?;
        let vertices:Vec<[f64;3]>=serde_json::from_value(v["vertices"].clone())?;
        PairRange::CellLayers(core::layers::CellLayerRegion::from_geometry(p.lattice,dimension,n,TOLERANCE,neighbors,centers,vertices)?)
    } else {PairRange::Distance(p.cutoff)};
    let boundary=p.edge_layers.map(BoundarySelection::EdgeLayers).unwrap_or(BoundarySelection::Distance(p.buffer));
    let plan=core::selection::prepare_selection_with_sampling(p.lattice,dimension,&p.cell_atoms,&p.cluster_atoms,
        &range,boundary,TOLERANCE,p.spatial_average)?;
    let probe=PairInput{lattice:p.lattice,periodic_dim:dimension,cell_atoms:&p.cell_atoms,cluster_atoms:&p.cluster_atoms,
        cell_shells:&p.cell_shells,cluster_ao_ranges:&p.ao_ranges,nao:0,hamiltonians:&[],overlap:&[],operations,
        cutoff:p.cutoff,boundary_buffer:p.buffer,tolerance:TOLERANCE};
    core::selection::validate_selection_symmetry(&probe,&plan)?;
    Ok(plan)
}

fn full_mesh(shape: &[usize], gamma_center: bool) -> Result<Vec<Vec<f64>>, String> {
    let mut mesh = [1; 3];
    mesh[..shape.len()].copy_from_slice(shape);
    let size = mesh.iter().try_fold(1usize, |a, &b| a.checked_mul(b)).ok_or("k mesh size overflow")?;
    if size > i32::MAX as usize { return Err("k mesh exceeds the saved mapping index range".into()); }
    let mut result = Vec::with_capacity(size);
    for z in 0..mesh[2] { for y in 0..mesh[1] { for x in 0..mesh[0] {
        let mut point = vec![0.0; 3];
        for (d, index) in [x,y,z].into_iter().enumerate() {
            let shift = if gamma_center || mesh[d] == 1 { 0.0 } else { 0.5 };
            point[d] = (index as f64 + shift) / mesh[d] as f64;
            if point[d] >= 0.5 { point[d] -= 1.0; }
        }
        result.push(point);
    }}}
    Ok(result)
}

fn hermitian_eigh(mut a: Vec<Complex<f64>>, n: usize) -> Result<(Vec<f64>, Vec<Complex<f64>>), String> {
    if n == 0 || a.len() != n*n || n > i32::MAX as usize
        || a.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err("invalid Hermitian matrix dimensions or nonfinite entries".into());
    }
    let mut values = vec![0.0; n];
    let mut rwork = vec![0.0; 1+5*n+2*n*n];
    let mut iwork = vec![0; 3+5*n];
    let mut query = [Complex::new(0.0, 0.0)];
    let jobz = b'V' as c_char; let uplo = b'U' as c_char; let ni = n as i32;
    let lrwork = rwork.len() as i32; let liwork = iwork.len() as i32;
    let mut info = 0;
    unsafe {
        super::zheevd_(&jobz, &uplo, &ni, a.as_mut_ptr(), &ni, values.as_mut_ptr(),
            query.as_mut_ptr(), &-1, rwork.as_mut_ptr(), &lrwork, iwork.as_mut_ptr(), &liwork, &mut info);
    }
    if info != 0 || !query[0].re.is_finite() || query[0].re < 1.0 || query[0].re > i32::MAX as f64 {
        return Err(format!("LAPACK ZHEEVD workspace query failed (INFO={info})"));
    }
    let lwork = query[0].re.ceil() as i32;
    let mut work = vec![Complex::new(0.0, 0.0); lwork as usize];
    unsafe {
        super::zheevd_(&jobz, &uplo, &ni, a.as_mut_ptr(), &ni, values.as_mut_ptr(),
            work.as_mut_ptr(), &lwork, rwork.as_mut_ptr(), &lrwork, iwork.as_mut_ptr(), &liwork, &mut info);
    }
    if info != 0 || values.iter().any(|x| !x.is_finite())
        || a.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err(format!("LAPACK ZHEEVD failed (INFO={info})"));
    }
    Ok((values, a))
}

struct KState {
    energies: Vec<Vec<f64>>, vectors: Vec<Vec<Complex<f64>>>, min_overlap: f64,
    max_hermitian_defect: f64,
}

fn solve_at(model: &PairModel, k: &[f64], n: usize, spins: usize) -> Result<KState, String> {
    if n==0 || !(1..=2).contains(&spins) || k.len()!=3 || k.iter().any(|x|!x.is_finite()) {
        return Err("invalid Bloch solver dimensions, spin channels or k point".into());
    }
    let size=n.checked_mul(n).ok_or("Bloch matrix dimension overflow")?;
    if model.real_space_blocks.is_empty() || model.real_space_blocks.iter().any(|block|
        block.overlap.len()!=size || block.hamiltonians.len()!=spins
        || block.hamiltonians.iter().any(|h|h.len()!=size)) {
        return Err("invalid or missing real-space H/S blocks".into());
    }
    let mut s = vec![Complex::new(0.0,0.0); size];
    let mut h = vec![s.clone(); spins];
    for block in &model.real_space_blocks {
        let angle = 2.0*std::f64::consts::PI*(0..3).map(|d| k[d]*block.r[d] as f64).sum::<f64>();
        let phase = Complex::from_polar(1.0, angle);
        for i in 0..n*n {
            s[i] += phase * block.overlap[i];
            for spin in 0..spins { h[spin][i] += phase * block.hamiltonians[spin][i]; }
        }
    }
    let mut max_hermitian_defect=0.0_f64;
    for matrix in std::iter::once(&mut s).chain(h.iter_mut()) {
        if matrix.iter().any(|z|!z.re.is_finite() || !z.im.is_finite()) {
            return Err(format!("nonfinite pair Bloch matrix at k={k:?}"));
        }
        for j in 0..n { for i in 0..=j {
            let forward = matrix[i+j*n]; let reverse = matrix[j+i*n].conj();
            max_hermitian_defect=max_hermitian_defect.max((forward-reverse).norm());
            let mean = forward*0.5+reverse*0.5;
            matrix[i+j*n] = mean; matrix[j+i*n] = mean.conj();
        }}
    }
    let (e_s, mut w) = hermitian_eigh(s, n)?;
    if e_s[0] <= 0.0 {
        return Err(format!("generalized Bloch eigensolve is undefined at k={k:?}: minimum S eigenvalue {:.8e} is nonpositive; no overlap directions were discarded", e_s[0]));
    }
    for j in 0..n { for i in 0..n { w[i+j*n] /= e_s[j].sqrt(); } }
    let mut energies = Vec::new(); let mut vectors = Vec::new();
    for hs in h {
        let mut hw = vec![Complex::new(0.0,0.0); n*n];
        for j in 0..n { for i in 0..n { for l in 0..n { hw[i+j*n] += hs[i+l*n]*w[l+j*n]; } } }
        let mut reduced = vec![Complex::new(0.0,0.0); n*n];
        for j in 0..n { for i in 0..n { for l in 0..n { reduced[i+j*n] += w[l+i*n].conj()*hw[l+j*n]; } } }
        let (e, c) = hermitian_eigh(reduced, n)?;
        let mut physical = vec![Complex::new(0.0,0.0); n*n];
        for j in 0..n { for i in 0..n { for l in 0..n { physical[i+j*n] += w[i+l*n]*c[l+j*n]; } } }
        energies.push(e); vectors.push(physical);
    }
    if vectors.iter().flatten().any(|z|!z.re.is_finite() || !z.im.is_finite()) {
        return Err(format!("nonfinite generalized Bloch eigenvectors at k={k:?}"));
    }
    Ok(KState { energies, vectors, min_overlap: e_s[0], max_hermitian_defect })
}

pub(super) fn calculate(scf: &SCF) -> Result<PairRun, Error> {
    let mol = &scf.mol;
    let p = prepare(mol)?;
    let spins = mol.spin_channel;
    if !(1..=2).contains(&spins) { return Err("pair extraction requires one or two collinear spin channels".into()); }
    let (operations, spglib_version,region) = query_symmetry(&p, mol.geom.pbc_dim)?;
    let plan=selection_plan(&p,mol.geom.pbc_dim,&operations,region.as_ref())?;
    let full_h: Vec<_> = (0..spins).map(|spin| scf.hamiltonian[spin].to_matrixfull().unwrap()).collect();
    let full_s = scf.ovlp.to_matrixfull().unwrap();
    let h_refs: Vec<&[f64]> = full_h.iter().map(|h| h.data.as_slice()).collect();
    let model = core::build_pair_model_with_selection(PairInput {
        lattice: p.lattice, periodic_dim: mol.geom.pbc_dim,
        cell_atoms: &p.cell_atoms, cluster_atoms: &p.cluster_atoms, cell_shells: &p.cell_shells,
        cluster_ao_ranges: &p.ao_ranges, nao: mol.num_basis, hamiltonians: &h_refs,
        overlap: &full_s.data, operations: &operations, cutoff: p.cutoff,
        boundary_buffer: p.buffer, tolerance: TOLERANCE,
    },&plan)?;
    let n = *model.cell_ao_offsets.last().ok_or("empty AO layout")?;
    let points = full_mesh(&mol.geom.k_points, mol.geom.gamma_center)?;
    let states = points.par_iter().map(|k| solve_at(&model, k, n, spins)).collect::<Vec<_>>()
        .into_iter().collect::<Result<Vec<_>, _>>()?;
    let minimum_s = states.iter().map(|s| s.min_overlap).fold(f64::INFINITY, f64::min);
    let minimum_s_index = states.iter().enumerate().min_by(|(_,a),(_,b)|
        a.min_overlap.total_cmp(&b.min_overlap)).map(|(i,_)|i).unwrap_or(0);
    let maximum_hermitian_defect = states.iter().map(|s|s.max_hermitian_defect).fold(0.0_f64,f64::max);
    let maximum_defect_index = states.iter().enumerate().max_by(|(_,a),(_,b)|
        a.max_hermitian_defect.total_cmp(&b.max_hermitian_defect)).map(|(i,_)|i).unwrap_or(0);
    let preflight = overlap::recorded(mol).unwrap_or_else(|| json!({
        "enabled":mol.geom.rrs_pbc_overlap_check,"decision":"not_recorded",
        "quality_policy":"warn_and_continue","quality_passed":null,
        "quality_warnings":if mol.geom.rrs_pbc_overlap_check {vec![json!({
            "code":"overlap_preflight_not_recorded","stage":"overlap_preflight",
            "message":"No pre-SCF diagnostic matching this exact native input was recorded; overlap convergence is unassessed.",
            "value":null,"tolerance":mol.geom.rrs_pbc_overlap_tol})]} else {vec![]}
    }));
    let mut quality_warnings=preflight["quality_warnings"].as_array().cloned().unwrap_or_default();
    if minimum_s<OVERLAP_THRESHOLD {
        quality_warnings.push(json!({"code":"bloch_overlap_conditioning","stage":"bloch_solver",
            "message":"A positive overlap eigenvalue is below the conditioning diagnostic; all directions were retained and the generalized eigensolve completed.",
            "value":minimum_s,"tolerance":OVERLAP_THRESHOLD,"comparison":"below",
            "k":points[minimum_s_index]}));
    }
    if maximum_hermitian_defect>BLOCH_HERMITIAN_TOLERANCE {
        quality_warnings.push(json!({"code":"bloch_hermitian_projection","stage":"bloch_solver",
            "message":"The finite H/S anti-Hermitian defect exceeds the diagnostic tolerance; eigenvalues and vectors use the explicit projection (A + A^H)/2.",
            "value":maximum_hermitian_defect,"tolerance":BLOCH_HERMITIAN_TOLERANCE,
            "comparison":"above","k":points[maximum_defect_index]}));
    }
    if !plan.missing_keys.is_empty() {
        quality_warnings.push(json!({"code":"pair_support_incomplete","stage":"pair_selection",
            "message":"Some requested pairs are unobserved; the available complete symmetry orbits were retained, so the requested radial support is incomplete.",
            "value":plan.missing_keys.len(),"tolerance":0,"comparison":"above"}));
    }
    for warning in &quality_warnings {
        println!("RRS WARNING [{}]: {} (value={}, tolerance={})",
            warning["code"].as_str().unwrap_or("pair_quality"),
            warning["message"].as_str().unwrap_or("See pair audit"),
            warning["value"],warning["tolerance"]);
    }
    let mut eigenvalues: [Vec<Vec<f64>>; 2] = [Vec::new(), Vec::new()];
    let mut vectors: [Vec<Vec<Complex<f64>>>; 2] = [Vec::new(), Vec::new()];
    for state in states {
        for spin in 0..spins {
            eigenvalues[spin].push(state.energies[spin].clone());
            vectors[spin].push(state.vectors[spin].clone());
        }
    }
    let mut fock = HashMap::new(); let mut overlap = HashMap::new();
    for block in &model.real_space_blocks {
        let key = (block.r[0], block.r[1], block.r[2]);
        let mut h = [Vec::new(), Vec::new()];
        for spin in 0..spins { h[spin] = block.hamiltonians[spin].clone(); }
        fock.insert(key, h); overlap.insert(key, block.overlap.clone());
    }
    let elements: Vec<_> = mol.geom.unit_cell_index.iter().map(|&i| mol.geom.elem[i].clone()).collect();
    let electron_count = get_charge(&elements).iter().sum::<f64>() - mol.geom.unit_cell_index.iter()
        .map(|&i| mol.basis4elem[i].ecp_electrons.unwrap_or(0) as f64).sum::<f64>();
    if electron_count < 0.0 || electron_count > (2*n) as f64 {
        return Err("primitive-cell electron count is incompatible with the retained AO basis".into());
    }
    let stats = &model.stats;
    let pair_rows: Vec<_> = model.pairs.iter().map(|pair| json!({
        "R": pair.key.r, "atoms": [pair.key.a, pair.key.b],
        "distance_bohr": pair.distance, "sample_count": pair.sample_count,
        "source_atom_pairs": pair.source_atom_pairs, "orbit_id": pair.orbit_id,
        "orbit_size": pair.orbit_size, "orbit_total_samples": pair.orbit_total_samples,
    })).collect();
    let dropped: Vec<_> = model.dropped_orbits.iter().map(|orbit| json!({
        "representative": [orbit.representative.r[0], orbit.representative.r[1], orbit.representative.r[2],
            orbit.representative.a as i32, orbit.representative.b as i32],
        "observed_members": orbit.observed_members, "total_members": orbit.total_members,
        "missing_members": orbit.missing_members.iter().map(|key|
            [key.r[0],key.r[1],key.r[2],key.a as i32,key.b as i32]).collect::<Vec<_>>(),
    })).collect();
    let mapped: Vec<_> = model.mapping.mapped.iter().map(|atom| json!({
        "cluster_index": atom.cluster_index, "cell_atom": atom.cell_atom, "cell": atom.cell,
        "boundary_distance_bohr": atom.boundary_distance,
    })).collect();
    let selection=json!({"mode":if p.cell_layers.is_some(){"cell_layers"}else{"distance"},
        "source_sampling":plan.source_sampling(),"spatial_average":plan.spatial_average,
        "central_cell_indices":mol.geom.unit_cell_index,
        "cell_layers":p.cell_layers,"edge_layers":p.edge_layers,
        "cutoff_bohr":if p.cell_layers.is_some(){None}else{Some(p.cutoff)},
        "boundary_buffer_bohr":if p.edge_layers.is_some(){None}else{Some(p.buffer)},
        "boundary_mode":if p.edge_layers.is_some(){"edge_layers"}else{"distance"},
        "eligible_atom_indices":plan.eligible_indices.iter().copied().collect::<Vec<_>>(),
        "edge_depths":plan.edge_depths.iter().map(|(&i,&n)|json!({"cluster_index":i,"edge_depth":n})).collect::<Vec<_>>(),
        "ideal_pair_keys":plan.ideal_keys.len(),"full_coverage":plan.missing_keys.is_empty(),
        "minimum_sample_count":plan.sample_counts.values().min().copied().unwrap_or(0),
        "missing_pair_keys":plan.missing_keys.iter().map(|k|[k.r[0],k.r[1],k.r[2],k.a as i32,k.b as i32]).collect::<Vec<_>>(),
        "maximum_ideal_pair_distance_bohr":plan.maximum_pair_distance,"ws_geometry":region,
        "symmetry_source":"spglib actual primitive lattice, atomic positions and species",
        "shape_change_warning":"WS face adjacency and edge-neighbor topology can change under strain; force/stress workflows require a fixed verified support."});
    let method = if plan.spatial_average {"internal multicenter observations, complete pair orbits, full spatial group average"}
                 else {"designated central-cell observations, complete pair orbits, full spatial group average"};
    let mut audit = json!({
        "schema": "rest.rrs_pbc.pair.v1", "electronic_only": true,
        "method": method,
        "cutoff_bohr": selection["cutoff_bohr"], "boundary_buffer_bohr": selection["boundary_buffer_bohr"],
        "selection":selection,
        "boundary_definition": "mapped atoms missing a member of their shortest ideal geometric neighbor shell; buffer is distance to this set",
        "sample_weighting": plan.sample_weighting(),
        "unknown_partners_inferred": false, "max_step_used": false,
        "orbital_layout": p.cell_shells, "orbital_convention": "s; p=(px,py,pz); real spherical d=(xy,yz,z2,xz,x2-y2), one entry per radial contraction",
        "spglib_version": spglib_version, "symmetry_tolerance_bohr": TOLERANCE,
        "group_size": stats.group_size,
        "operations": operations.iter().map(|op| json!({"rotation":op.rotation,"translation":op.translation})).collect::<Vec<_>>(),
        "mapped_atoms": stats.mapped_atoms, "unmapped_atoms": model.mapping.unmapped,
        "edge_atom_indices": model.mapping.edge_atom_indices, "eligible_atoms": stats.eligible_atoms,
        "excluded_by_buffer": stats.excluded_by_buffer, "raw_pair_samples": stats.raw_pair_samples,
        "observed_pair_keys": stats.observed_pair_keys, "retained_pair_keys": stats.retained_pair_keys,
        "discarded_pair_keys": stats.discarded_pair_keys, "retained_orbits": stats.retained_orbits,
        "hamiltonian_group_average_max_change_Ha": stats.hamiltonian_change_max,
        "overlap_group_average_max_change": stats.overlap_change_max,
        "hamiltonian_covariance_max_Ha": stats.hamiltonian_covariance_max,
        "overlap_covariance_max": stats.overlap_covariance_max,
        "R_block_count": model.real_space_blocks.len(), "mapping": mapped, "pairs": pair_rows,
        "dropped_orbits": dropped, "k_mesh": mol.geom.k_points,
        "k_points_solved": points.len(), "irreducible_reduction_used": false,
        "minimum_overlap_eigenvalue_on_mesh": minimum_s, "overlap_threshold": OVERLAP_THRESHOLD,
        "overlap_caveat": "positivity checked at every saved k point, not a proof for the continuous BZ",
        "optical_operators": if mol.ctrl.save_pbc_matrix {"matching native Gaussian response bundle; do not mix legacy fixed-core operators"} else {"not exported; legacy fixed-core operators must not be mixed with this model"}
    });
    audit["source_sampling"] = json!(plan.source_sampling());
    audit["spatial_average"] = json!(plan.spatial_average);
    audit["quality_policy"]=json!("warn_and_continue");
    audit["quality_passed"]=json!(quality_warnings.is_empty());
    audit["quality_warnings"]=json!(quality_warnings);
    audit["bloch_solve_completed"]=json!(true);
    audit["overlap_preflight"]=preflight;
    audit["bloch_hermitian_projection_max_defect"]=json!(maximum_hermitian_defect);
    audit["bloch_hermitian_diagnostic_tolerance"]=json!(BLOCH_HERMITIAN_TOLERANCE);
    audit["overlap_threshold_role"]=json!("conditioning_warning");
    audit["overlap_positive_definite_threshold"]=json!(0.0);
    audit["overlap_preflight_configuration"] = json!({
        "enabled": mol.geom.rrs_pbc_overlap_check,
        "relative_metric_tolerance": mol.geom.rrs_pbc_overlap_tol,
        "result_location": "overlap_preflight in this audit and standard output: RRS overlap preflight report",
        "quality_policy":"warn_and_continue",
        "scope": "pre-SCF overlap screening on independent diagnostic grids; not electronic convergence"
    });
    Ok(PairRun { nbands: vec![n as i32; points.len()], k_points: points, eigenvalues, vectors,
        fock, overlap, lattice: p.lattice.iter().map(|r| r.to_vec()).collect(),
        positions: p.cell_atoms.iter().map(|a| a.position.to_vec()).collect(),
        elements, electron_count, orbital_layout: p.cell_shells, pair_model: model, audit })
}

fn write_vector<T: hdf5::H5Type>(file: &hdf5::File, name: &str, values: &[T]) -> Result<(), Error> {
    file.new_dataset::<T>().shape([values.len()]).create(name)?.write(values)?;
    Ok(())
}

fn write_matrix(path: &str, run: &PairRun, spins: usize) -> Result<(), Error> {
    let file = hdf5::File::create(path)?;
    file.new_attr::<u32>().create("rrs_pbc_pair_schema")?.write_scalar(&1u32)?;
    file.new_attr::<u8>().create("electronic_only")?.write_scalar(&1u8)?;
    for block in &run.pair_model.real_space_blocks {
        let name = format!("{}_{}_{}", block.r[0], block.r[1], block.r[2]);
        for spin in 0..spins {
            let key = if spins == 1 { name.clone() } else { format!("{name}_{spin}") };
            write_vector(&file, &key, &block.hamiltonians[spin])?;
        }
        write_vector(&file, &format!("ovlp_{name}"), &block.overlap)?;
    }
    let flat_k: Vec<_> = run.k_points.iter().flatten().copied().collect();
    write_vector(&file, "k_points", &flat_k)?;
    write_vector(&file, "ir_k_points", &flat_k)?;
    let mapping: Vec<i32> = (0..run.k_points.len() as i32).collect();
    write_vector(&file, "mapping", &mapping)?;
    write_vector(&file, "nbands", &run.nbands)?;
    for spin in 0..spins {
        let suffix = if spins == 1 { String::new() } else { format!("_{spin}") };
        let e: Vec<_> = run.eigenvalues[spin].iter().flatten().copied().collect();
        let real: Vec<_> = run.vectors[spin].iter().flatten().map(|z| z.re).collect();
        let imaginary: Vec<_> = run.vectors[spin].iter().flatten().map(|z| z.im).collect();
        write_vector(&file, &format!("energy{suffix}"), &e)?;
        write_vector(&file, &format!("vr_real{suffix}"), &real)?;
        write_vector(&file, &format!("vr_imaginary{suffix}"), &imaginary)?;
    }
    let support: Vec<i32> = run.pair_model.pairs.iter().flat_map(|p|
        [p.key.r[0],p.key.r[1],p.key.r[2],p.key.a as i32,p.key.b as i32]).collect();
    file.new_dataset::<i32>().shape([run.pair_model.pairs.len(),5])
        .create("pair_support")?.write_raw(&support)?;
    let counts: Vec<u64> = run.pair_model.pairs.iter().map(|p| p.sample_count as u64).collect();
    write_vector(&file, "pair_sample_counts", &counts)?;
    write_vector(&file, "orbital_layout", &serde_json::to_vec(&run.orbital_layout)?)?;
    write_vector(&file, "pair_audit_json", &serde_json::to_vec(&run.audit)?)?;
    Ok(())
}

fn write_spectrum(out: &mut dyn Write, run: &PairRun, dimension: usize, spins: usize) -> Result<(), Error> {
    writeln!(out, "RRS-PBC model: finite pair-orbit electronic model v1")?;
    writeln!(out, "RRS-PBC dimension: {dimension}")?;
    writeln!(out, "Unit Cell: {:?}", run.elements)?;
    writeln!(out, "Cell nelec: {:?}", run.electron_count)?;
    writeln!(out, "Cell spin-channel: {spins}")?;
    writeln!(out, "Lattice: {:?}", run.lattice)?;
    writeln!(out, "Unit cell positions: {:?}", run.positions)?;
    writeln!(out, "Physical bands: {:?}", run.nbands)?;
    for (i, k) in run.k_points.iter().enumerate() {
        writeln!(out, "k = {k:?}")?;
        if spins == 1 {
            writeln!(out, "Orbital energy = {:?}", run.eigenvalues[0][i])?;
        } else {
            writeln!(out, "Orbital energy alpha = {:?}", run.eigenvalues[0][i])?;
            writeln!(out, "Orbital energy beta = {:?}", run.eigenvalues[1][i])?;
        }
    }
    writeln!(out, "Mapping of k points: {:?}", (0..run.k_points.len() as i32).collect::<Vec<_>>())?;
    Ok(())
}

pub(super) fn output(scf: &SCF) -> Result<(), Error> {
    println!("RRS-PBC finite pair-orbit method invoked (legacy max_step is not used)");
    let run = calculate(scf)?;
    let prefix = format!("{}_pair", scf.mol.geom.name);
    let stats = &run.pair_model.stats;
    println!("Pair samples: {} mapped atoms, {} eligible, {} retained pairs in {} orbits, {} R indices",
        stats.mapped_atoms, stats.eligible_atoms, stats.retained_pair_keys,
        stats.retained_orbits, run.pair_model.real_space_blocks.len());
    println!("Pair covariance residuals: H={:.3e} Ha, S={:.3e}",
        stats.hamiltonian_covariance_max, stats.overlap_covariance_max);
    println!("Minimum S eigenvalue on {} directly solved k points: {}",
        run.k_points.len(), run.audit["minimum_overlap_eigenvalue_on_mesh"]);
    if scf.mol.ctrl.save_pbc_eigenval {
        let spectrum_path = scf.mol.ctrl.pbc_eigenval.clone()
            .unwrap_or_else(|| format!("{prefix}.eigenval"));
        write_spectrum(&mut File::create(spectrum_path)?, &run,
            scf.mol.geom.pbc_dim, scf.mol.spin_channel)?;
    } else {
        write_spectrum(&mut std::io::stdout().lock(), &run, scf.mol.geom.pbc_dim, scf.mol.spin_channel)?;
    }
    if scf.mol.ctrl.save_pbc_matrix {
        write_matrix(&format!("{prefix}_matrix.h5"), &run, scf.mol.spin_channel)?;
        response::write_response_bundle(&format!("{prefix}_response.h5"), scf, &run)?;
    }
    let mut audit_file = File::create(format!("{prefix}_audit.json"))?;
    serde_json::to_writer_pretty(&mut audit_file, &run.audit)?;
    writeln!(audit_file)?;
    if scf.mol.ctrl.save_pbc_matrix {
        println!("Pair H/S and matching finite-basis response metadata written with prefix {prefix}; response operators are evaluated by tools4pbc.");
    } else {
    println!("Electronic pair model written with prefix {prefix}; optical/Fourier operators are not exported.");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_mesh_respects_each_axis_and_shift() {
        let gamma = full_mesh(&[3, 4], true).unwrap();
        assert_eq!(gamma.len(), 12);
        assert!(gamma.contains(&vec![0.0,0.0,0.0]));
        assert!(gamma.contains(&vec![1.0/3.0,0.25,0.0]));
        let shifted = full_mesh(&[2,1], false).unwrap();
        assert_eq!(shifted, vec![vec![0.25,0.0,0.0],vec![-0.25,0.0,0.0]]);
    }

    #[test]
    fn complex_hermitian_eigenvectors_satisfy_equation() {
        let a = vec![Complex::new(2.0,0.0),Complex::new(0.0,-1.0),
            Complex::new(0.0,1.0),Complex::new(4.0,0.0)];
        let (e,c) = hermitian_eigh(a.clone(), 2).unwrap();
        assert!((e[0]-(3.0-2.0_f64.sqrt())).abs() < 1.0e-12);
        for j in 0..2 { for i in 0..2 {
            let residual = (0..2).map(|l| a[i+l*2]*c[l+j*2]).sum::<Complex<f64>>() - e[j]*c[i+j*2];
            assert!(residual.norm() < 1.0e-12);
        }}
    }

    fn one_atom_model(s: f64) -> PairModel {
        PairModel { cell_ao_offsets: vec![0,1],
            real_space_blocks: vec![core::RealSpaceBlock { r:[0,0,0],
                hamiltonians:vec![vec![3.0]],overlap:vec![s] }],
            pairs:Vec::new(), dropped_orbits:Vec::new(),
            mapping:core::MappingResult { mapped:Vec::new(),unmapped:Vec::new(),
                edge_atom_indices:Vec::new(),nearest_shells:Vec::new() },
            stats:core::PairStats::default() }
    }

    #[test]
    fn generalized_solver_uses_overlap_normalization() {
        let state = solve_at(&one_atom_model(2.0), &[0.2,0.1,0.0], 1, 1).unwrap();
        assert!((state.energies[0][0]-1.5).abs() < 1.0e-12);
        assert!((state.vectors[0][0].norm_sqr()*2.0-1.0).abs() < 1.0e-12);
    }

    #[test]
    fn small_positive_overlap_is_solved_without_dropping_directions() {
        let state=solve_at(&one_atom_model(2e-10), &[0.0;3], 1, 1).unwrap();
        assert_eq!(state.min_overlap,2e-10);
        assert!((state.energies[0][0]*2e-10-3.0).abs()<1e-12);
        assert!((state.vectors[0][0].norm_sqr()*2e-10-1.0).abs()<1e-12);
    }

    #[test]
    fn finite_bloch_antihermitian_component_is_projected() {
        let mut model=one_atom_model(1.0);
        model.real_space_blocks.push(core::RealSpaceBlock {r:[1,0,0],
            hamiltonians:vec![vec![1e-4]],overlap:vec![0.0]});
        let state=solve_at(&model,&[0.25,0.0,0.0],1,1).unwrap();
        assert!((state.energies[0][0]-3.0).abs()<1e-12);
        assert!((state.max_hermitian_defect-2e-4).abs()<1e-12);
    }

    #[test]
    fn nonfinite_or_singular_bloch_data_still_fail() {
        for s in [0.0,f64::NAN,f64::INFINITY] {
            assert!(solve_at(&one_atom_model(s),&[0.0;3],1,1).is_err());
        }
    }

    #[test]
    fn indefinite_overlap_is_rejected_without_dropping_directions() {
        let result = solve_at(&one_atom_model(-0.1), &[0.0;3], 1, 1);
        assert!(result.err().unwrap().contains("no overlap directions were discarded"));
    }
}
