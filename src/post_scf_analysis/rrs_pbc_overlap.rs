//! Pre-SCF overlap screening for the pair-based RRS-PBC model.
//!
//! Selected coefficients use the production observation/projection path. The
//! reference uses the same native radial functions on virtual translated AO
//! centers. Virtual centers are integral probes, never extra SCF atoms or H
//! samples. Passing is a finite-grid overlap test, not electronic convergence.

#[path = "rrs_pbc_overlap_metric.rs"]
mod metric;

use rest_libcint::{CINTR2CDATA, CintType};
use std::hash::{Hash, Hasher};
use std::sync::Mutex;
use serde_json::{json, Value};
use crate::molecule_io::Molecule;
use super::{core, full_mesh, Prepared, SymmetryOperation, SelectionPlan, PairInput, TOLERANCE};

// Retain the diagnostic for the exact native input until its post-SCF export.
// No file is re-read, so stale sidecars cannot be mistaken for the current run.
static LAST_REPORT: Mutex<Option<(u64, Value)>> = Mutex::new(None);

fn input_fingerprint(mol: &Molecule) -> u64 {
    let mut state = std::collections::hash_map::DefaultHasher::new();
    mol.geom.name.hash(&mut state);
    mol.num_basis.hash(&mut state);
    matches!(mol.cint_type, CintType::Spheric).hash(&mut state);
    matches!(mol.geom.unit, crate::geom_io::GeomUnit::Angstrom).hash(&mut state);
    mol.geom.pbc_dim.hash(&mut state);
    mol.geom.unit_cell_index.hash(&mut state);
    mol.geom.rrs_pbc_overlap_check.hash(&mut state);
    mol.geom.rrs_pbc_overlap_tol.to_bits().hash(&mut state);
    mol.geom.rrs_pbc_pair_cutoff.map(f64::to_bits).hash(&mut state);
    mol.geom.rrs_pbc_boundary_buffer.to_bits().hash(&mut state);
    mol.geom.rrs_pbc_cell_layers.hash(&mut state);
    mol.geom.rrs_pbc_edge_layers.hash(&mut state);
    mol.geom.rrs_pbc_spatial_average.hash(&mut state);
    mol.cint_atm.hash(&mut state);
    mol.cint_bas.hash(&mut state);
    for value in mol.cint_env.iter().chain(&mol.geom.position.data)
        .chain(&mol.geom.rrs_pbc_vec.data) { value.to_bits().hash(&mut state); }
    state.finish()
}

fn record(mol: &Molecule, report: Value) -> Result<(), String> {
    println!("RRS overlap preflight report: {}", serde_json::to_string(&report).map_err(|e|e.to_string())?);
    if let Some(warnings) = report["quality_warnings"].as_array() {
        for warning in warnings {
            println!("RRS WARNING [{}]: {} (value={}, tolerance={})",
                warning["code"].as_str().unwrap_or("overlap_preflight"),
                warning["message"].as_str().unwrap_or("See overlap diagnostic report"),
                warning["value"],warning["tolerance"]);
        }
    }
    *LAST_REPORT.lock().unwrap_or_else(|e|e.into_inner()) = Some((input_fingerprint(mol), report));
    Ok(())
}

pub(super) fn recorded(mol: &Molecule) -> Option<Value> {
    LAST_REPORT.lock().unwrap_or_else(|e|e.into_inner()).as_ref()
        .filter(|(key,_)|*key==input_fingerprint(mol)).map(|(_,report)|report.clone())
}

/// Native libcint copies of bra and ket primitive cells, with independent
/// coordinate pointers. Exponents/contraction coefficients are copied verbatim
/// from the molecular environment: no second normalization or AO reordering.
struct NativeOverlap {
    data: CINTR2CDATA,
    shell_ranges: Vec<(usize, usize)>,
    ket_coordinates: Vec<usize>,
    positions: Vec<[f64; 3]>,
    lattice: [[f64; 3]; 3],
    nao: usize,
    minimum_exponent: f64,
}

fn pointer(pointer: i32, count: usize, len: usize) -> Result<usize, String> {
    let start = usize::try_from(pointer).map_err(|_| "negative overlap CINT pointer")?;
    if start.checked_add(count).filter(|&end| end <= len).is_none() {
        return Err("overlap CINT pointer exceeds the native environment".into());
    }
    Ok(start)
}

impl NativeOverlap {
    fn new(mol: &Molecule, p: &Prepared) -> Result<Self, String> {
        if matches!(mol.cint_type, CintType::Spinor)
            || mol.cint_bas.len() != mol.cint_fdqc.len()
            || mol.cint_env.iter().any(|x| !x.is_finite())
            || mol.cint_atm.iter().any(|row| row.len() != 6)
            || mol.cint_bas.iter().any(|row| row.len() != 8)
            || p.cell_atoms.len() != mol.geom.unit_cell_index.len() {
            return Err("inconsistent native overlap basis metadata".into());
        }
        let mut env = mol.cint_env.clone();
        let mut atm = Vec::new();
        let mut bas = Vec::new();
        let mut shell_ranges = Vec::new();
        let mut minimum_exponent = f64::INFINITY;
        let mut nao = 0usize;
        // Iterating primitive indices (not sorting them) preserves primitive AO
        // order even when the selected atoms have arbitrary molecular indices.
        for (cell_atom, &source_atom) in mol.geom.unit_cell_index.iter().enumerate() {
            let source = mol.cint_atm.get(source_atom).ok_or("missing native primitive atom")?;
            let old_coord = pointer(source[1], 3, env.len())?;
            let position = p.cell_atoms[cell_atom].position;
            if (0..3).any(|d| (env[old_coord+d]-position[d]).abs() > TOLERANCE) {
                return Err("primitive geometry disagrees with native overlap coordinates".into());
            }
            let mut atom = source.clone();
            atom[1] = i32::try_from(env.len()).map_err(|_| "CINT environment index overflow")?;
            env.extend(position);
            atm.push(atom);
            let (global_start, atom_count) = *p.ao_ranges.get(source_atom)
                .ok_or("missing primitive AO range")?;
            let mut local_count = 0usize;
            for (i, source_shell) in mol.cint_bas.iter().enumerate() {
                if usize::try_from(source_shell[0]).ok() != Some(source_atom) { continue; }
                let l = usize::try_from(source_shell[1]).map_err(|_| "negative angular momentum")?;
                let np = usize::try_from(source_shell[2]).map_err(|_| "negative primitive count")?;
                let nc = usize::try_from(source_shell[3]).map_err(|_| "negative contraction count")?;
                if l > 2 || np == 0 || nc == 0 || source_shell[4] != 0
                    || (l == 2 && !matches!(mol.cint_type, CintType::Spheric)) {
                    return Err("overlap screening requires verified real s/p/spherical-d primitive shells".into());
                }
                let exponents = pointer(source_shell[5], np, env.len())?;
                let coefficients = np.checked_mul(nc).ok_or("native contraction size overflow")?;
                pointer(source_shell[6], coefficients, env.len())?;
                for &exponent in &env[exponents..exponents+np] {
                    if exponent <= 0.0 { return Err("overlap Gaussian exponents must be positive".into()); }
                    minimum_exponent = minimum_exponent.min(exponent);
                }
                let count = (2*l+1).checked_mul(nc).ok_or("overlap AO count overflow")?;
                if mol.cint_fdqc[i] != vec![global_start+local_count, count] {
                    return Err("native shell order disagrees with the selected atom AO range".into());
                }
                let mut shell = source_shell.clone();
                shell[0] = i32::try_from(cell_atom).map_err(|_| "native atom index overflow")?;
                bas.push(shell);
                shell_ranges.push((nao, count));
                nao = nao.checked_add(count).ok_or("overlap AO count overflow")?;
                local_count += count;
            }
            if local_count == 0 || local_count != atom_count {
                return Err("native overlap shell count disagrees with the primitive AO layout".into());
            }
        }
        let n_atoms = atm.len();
        let n_shells = bas.len();
        let mut ket_coordinates = Vec::new();
        for a in 0..n_atoms {
            let mut atom = atm[a].clone();
            ket_coordinates.push(env.len());
            atom[1] = i32::try_from(env.len()).map_err(|_| "CINT environment index overflow")?;
            env.extend(p.cell_atoms[a].position);
            atm.push(atom);
        }
        for s in 0..n_shells {
            let mut shell = bas[s].clone();
            shell[0] += i32::try_from(n_atoms).map_err(|_| "native atom index overflow")?;
            bas.push(shell);
        }
        let mut data = CINTR2CDATA::new();
        data.set_cint_type(mol.cint_type);
        data.initial_r2c(&atm, i32::try_from(atm.len()).map_err(|_| "native atom count overflow")?,
            &bas, i32::try_from(bas.len()).map_err(|_| "native shell count overflow")?, &env);
        Ok(Self { data, shell_ranges, ket_coordinates,
            positions: p.cell_atoms.iter().map(|a| a.position).collect(),
            lattice: p.lattice, nao, minimum_exponent })
    }

    fn at(&mut self, r: [i32; 3]) -> Result<Vec<f64>, String> {
        let displacement: [f64; 3] = std::array::from_fn(|d|
            (0..3).map(|a| r[a] as f64 * self.lattice[a][d]).sum());
        for (a, &coord) in self.ket_coordinates.iter().enumerate() {
            for d in 0..3 { self.data.env[coord+d] = self.positions[a][d]+displacement[d]; }
        }
        let mut out = vec![0.0; self.nao.checked_mul(self.nao).ok_or("overlap matrix size overflow")?];
        let shells = self.shell_ranges.len();
        for (j, &(j0, nj)) in self.shell_ranges.iter().enumerate() {
            for (i, &(i0, ni)) in self.shell_ranges.iter().enumerate() {
                let block = self.data.cint_ij(i as i32, (shells+j) as i32, "ovlp");
                if block.len() != ni*nj || block.iter().any(|x| !x.is_finite()) {
                    return Err(format!("invalid native overlap integral at R={r:?}, shells=({i},{j})"));
                }
                for b in 0..nj { for a in 0..ni {
                    out[i0+a+(j0+b)*self.nao] = block[a+b*ni];
                }}
            }
        }
        Ok(out)
    }
}

impl Drop for NativeOverlap {
    fn drop(&mut self) { self.data.final_c2r(); }
}

#[cfg(test)]
pub(super) fn reference_blocks_for_test(mol: &Molecule, p: &Prepared, translations: &[[i32;3]])
    -> Result<Vec<Vec<f64>>, String> {
    let mut reference = NativeOverlap::new(mol, p)?;
    translations.iter().map(|&r| reference.at(r)).collect()
}

fn diagnostic_mesh(dimension: usize) -> Result<(Vec<usize>, Vec<[f64; 3]>), String> {
    let per_axis = match dimension { 1 => 48, 2 => 24, 3 => 12,
        _ => return Err("overlap diagnostic mesh requires 1, 2 or 3 periodic dimensions".into()) };
    let shape = vec![per_axis; dimension];
    let points = full_mesh(&shape, true)?.into_iter().chain(full_mesh(&shape, false)?)
        .map(|k| [k[0], k[1], k[2]]).collect();
    Ok((shape, points))
}

pub(super) fn check(mol: &Molecule, p: &Prepared, operations: &[SymmetryOperation],
                    plan: &SelectionPlan) -> Result<(), String> {
    if !mol.geom.rrs_pbc_overlap_check {
        println!("RRS overlap preflight: disabled by geom.rrs_pbc_overlap_check=false; geometry and final solver checks remain active.");
        return record(mol,json!({"enabled":false,"decision":"disabled",
            "quality_policy":"warn_and_continue","quality_passed":null,"quality_warnings":[],
            "scope":"overlap preflight disabled; final solver checks remain active"}));
    }
    let tolerance = mol.geom.rrs_pbc_overlap_tol;
    if !tolerance.is_finite() || !(0.0 < tolerance && tolerance < 1.0) {
        return Err("rrs_pbc_overlap_tol must be finite and strictly between 0 and 1".into());
    }
    println!("RRS overlap preflight: starting before SCF (overlap truncation only).");
    // Check Rust allocation addressability, without imposing a fixed memory budget.
    let matrix_bytes = mol.num_basis.checked_mul(mol.num_basis)
        .and_then(|n| n.checked_mul(std::mem::size_of::<f64>()))
        .ok_or("overlap preflight cluster matrix size overflow")?;
    if matrix_bytes > isize::MAX as usize {
        return Err("overlap preflight cluster matrix exceeds Rust allocation addressability".into());
    }
    let mut reference = NativeOverlap::new(mol, p)?;
    let full_s = mol.int_ij_matrixupper("ovlp".to_string()).to_matrixfull()
        .ok_or("could not expand native molecular overlap before SCF")?;
    let model = core::build_overlap_model_with_selection(PairInput {
        lattice: p.lattice, periodic_dim: mol.geom.pbc_dim,
        cell_atoms: &p.cell_atoms, cluster_atoms: &p.cluster_atoms, cell_shells: &p.cell_shells,
        cluster_ao_ranges: &p.ao_ranges, nao: mol.num_basis, hamiltonians: &[],
        overlap: &full_s.data, operations, cutoff: p.cutoff,
        boundary_buffer: p.buffer, tolerance: TOLERANCE,
    }, plan)?;
    drop(full_s);
    if model.cell_ao_offsets.last().copied() != Some(reference.nao) {
        return Err("native reference and reconstructed primitive AO dimensions disagree".into());
    }
    let selected: Vec<_> = model.real_space_blocks.iter().map(|b| (b.r, b.overlap.clone())).collect();
    let (shape, points) = diagnostic_mesh(mol.geom.pbc_dim)?;
    let positions: Vec<_> = p.cell_atoms.iter().map(|a| a.position).collect();
    let report = match metric::inspect(reference.nao, mol.geom.pbc_dim, p.lattice, &positions,
        &selected, &points, tolerance, reference.minimum_exponent, |r| reference.at(r)) {
        Ok(report) => report,
        // This optional ideal-reference diagnostic is not the electronic solve.
        // Its inability to establish convergence must not veto a valid SCF.
        Err(message) if message.starts_with("reference inconclusive:") => {
            return record(mol,json!({"enabled":true,"decision":"inconclusive_reference",
                "quality_policy":"warn_and_continue","quality_passed":false,
                "quality_warnings":[{"code":"overlap_reference_inconclusive",
                    "stage":"overlap_preflight","message":message,"value":null,
                    "tolerance":tolerance}],
                "scope":"reference diagnostic unavailable; continue to SCF and the actual Bloch solver"}));
        }
        Err(error) => return Err(error),
    };
    println!("RRS overlap preflight: {} ({:?} Gamma + shifted meshes, {} k points, {} reference R blocks)",
        report.decision.to_uppercase(), shape, points.len(), report.reference_blocks);
    println!("RRS overlap preflight: metric error={:.6e}, tolerance={:.6e}, min S(selected)={:.6e}, min S(reference)={:.6e}, worst k={:?}",
        report.max_metric_error, report.tolerance, report.min_selected_eigenvalue,
        report.min_reference_eigenvalue, report.worst_k);
    record(mol,serde_json::to_value(&report).map_err(|e|e.to_string())?)?;
    println!("RRS overlap scope: finite diagnostic k grids; empirical reference stability; no Hamiltonian, boundary-environment, band or response convergence certification; no overlap directions discarded.");
    if !report.quality_passed {
        println!("RRS overlap preflight: continuing with quality warnings; enlarge the support or review the AO conditioning when interpreting results. No overlap directions were discarded.");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnostic_mesh_covers_gamma_and_shifted_points_in_all_dimensions() {
        for (d, size) in [(1,96), (2,1152), (3,3456)] {
            let (shape, points) = diagnostic_mesh(d).unwrap();
            assert_eq!(points.len(), size);
            assert!(points.contains(&[0.0; 3]));
            assert!(points.iter().all(|p| (d..3).all(|j| p[j] == 0.0)));
            assert!(points.iter().any(|p| (0..d).all(|j| (p[j]-0.5/shape[j] as f64).abs()<1e-14)));
        }
        assert!(diagnostic_mesh(0).is_err());
    }

    #[test]
    fn disabled_screen_needs_neither_integrals_nor_reference() {
        let mut mol = Molecule::init_mol();
        mol.geom.rrs_pbc_overlap_check = false;
        let p = Prepared { lattice: [[0.0;3];3], cell_atoms:vec![], cluster_atoms:vec![],
            cell_shells:vec![], ao_ranges:vec![], cutoff:1.0, buffer:0.0,
            cell_layers:None, edge_layers:None, spatial_average:false };
        let plan = SelectionPlan { ideal_keys:Default::default(), sample_counts:Default::default(),
            eligible_indices:Default::default(), edge_depths:Default::default(), missing_keys:vec![],
            maximum_pair_distance:0.0, require_complete:false, spatial_average:false };
        check(&mol, &p, &[], &plan).unwrap();
    }

    fn native_fixture(spherical: bool) -> (Molecule, Prepared) {
        let mut mol = Molecule::init_mol();
        mol.cint_type = if spherical { CintType::Spheric } else { CintType::Cartesian };
        mol.geom.unit_cell_index = vec![1, 0];
        mol.cint_env = vec![0.0; 20];
        let positions = [[0.0, 0.0, 0.0], [1.1, 0.3, -0.2]];
        let mut ranges = Vec::new();
        for (atom, position) in positions.into_iter().enumerate() {
            let start = mol.num_basis;
            let coord = mol.cint_env.len() as i32;
            mol.cint_env.extend(position);
            mol.cint_atm.push(vec![6, coord, 1, 0, 0, 0]);
            // Repeated s radial shells and multiple contractions exercise both
            // native packing dimensions. Coefficients intentionally unnormalized.
            for l in if spherical { vec![0,0,1,2] } else { vec![0,0,1] } {
                let exponent = mol.cint_env.len() as i32;
                mol.cint_env.extend([1.3, 0.4]);
                let coefficient = mol.cint_env.len() as i32;
                mol.cint_env.extend([0.7, 0.2, 0.1, 0.9]);
                mol.cint_bas.push(vec![atom as i32, l, 2, 2, 0, exponent, coefficient, 0]);
                let n = 2*(2*l as usize+1);
                mol.cint_fdqc.push(vec![mol.num_basis, n]);
                mol.num_basis += n;
            }
            ranges.push((start, mol.num_basis-start));
        }
        let cluster_atoms: Vec<_> = positions.into_iter().map(|position|
            core::GeometryAtom { number:6, position }).collect();
        let cell_atoms = mol.geom.unit_cell_index.iter().map(|&i| cluster_atoms[i].clone()).collect();
        let p = Prepared { lattice:[[3.0,0.2,0.0],[0.4,4.0,0.0],[0.1,0.3,5.0]],
            cell_atoms, cluster_atoms, cell_shells:vec![], ao_ranges:ranges,
            cutoff:3.0, buffer:0.0, cell_layers:None, edge_layers:None, spatial_average:false };
        (mol, p)
    }

    #[test]
    fn virtual_native_spd_blocks_preserve_order_contractions_and_source_arrays() {
        for spherical in [true, false] {
            let (mol, p) = native_fixture(spherical);
            let saved_env = mol.cint_env.clone();
            let original = mol.int_ij_matrixupper("ovlp".into()).to_matrixfull().unwrap();
            let mut virtual_cell = NativeOverlap::new(&mol, &p).unwrap();
            let zero = virtual_cell.at([0;3]).unwrap();
            let indices: Vec<_> = mol.geom.unit_cell_index.iter().flat_map(|&a| {
                let (i,n) = p.ao_ranges[a]; i..i+n
            }).collect();
            let n = indices.len();
            for j in 0..n { for i in 0..n {
                assert!((zero[i+j*n]-original.data[indices[i]+indices[j]*n]).abs()<1e-12);
            }}
            let forward = virtual_cell.at([1,-1,1]).unwrap();
            let reverse = virtual_cell.at([-1,1,-1]).unwrap();
            for j in 0..n { for i in 0..n {
                assert!((forward[i+j*n]-reverse[j+i*n]).abs()<1e-12);
            }}
            assert_eq!(zero, virtual_cell.at([0;3]).unwrap());
            assert_eq!(saved_env, mol.cint_env);
            assert_eq!(virtual_cell.minimum_exponent, 0.4);
        }
    }

    #[test]
    fn virtual_native_basis_rejects_bad_pointers_exponents_and_shell_order() {
        let (mut mol, p) = native_fixture(true);
        mol.cint_bas[0][5] = -1;
        assert!(NativeOverlap::new(&mol, &p).is_err());
        let (mut mol, p) = native_fixture(true);
        mol.cint_env[mol.cint_bas[0][5] as usize] = -0.4;
        assert!(NativeOverlap::new(&mol, &p).is_err());
        let (mut mol, p) = native_fixture(true);
        mol.cint_fdqc[0][0] = 1;
        assert!(NativeOverlap::new(&mol, &p).is_err());
    }
}
