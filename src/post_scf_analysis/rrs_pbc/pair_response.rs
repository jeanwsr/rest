//! Matching native-Gaussian metadata for finite-basis pair response.
//!
//! No new SCF calculation is performed here. The opt-in one-dimensional
//! Coulomb extension evaluates selected native 2c/3c RI integrals and by default
//! stores fitted density coefficients plus periodic-kernel data. The sidecar binds
//! native AO metadata and actual source atom pairs to the exported H(R)/S(R).
//! tools4pbc evaluates arbitrary-Q Gaussian matrix elements and the finite-AO
//! commutator; this is not a claim of complete-basis optical response.

#[path = "pair_coulomb.rs"]
mod coulomb;

use rest_libcint::CintType;
use serde_json::{json, Value};

use crate::molecule_io::Molecule;
use crate::scf_io::SCF;
use super::{Error, PairRun, write_vector};

fn checked_pointer(pointer: i32, count: usize, env_len: usize) -> Result<(), Error> {
    let start = usize::try_from(pointer).map_err(|_| "negative native CINT pointer")?;
    if start.checked_add(count).ok_or("native CINT pointer overflow")? > env_len {
        return Err("native CINT pointer exceeds the exported environment".into());
    }
    Ok(())
}

/// Check the complete source basis, including capping and ghost centers.
/// Called before SCF as well as at export: the response decoder reads every
/// native shell, even when that center is absent from the periodic pair set.
pub(super) fn check_native_basis(mol: &Molecule) -> Result<&'static str, Error> {
    let cint_type = match &mol.cint_type {
        CintType::Spheric => "spheric",
        CintType::Cartesian => "cartesian",
        CintType::Spinor => return Err("pair response metadata does not support spinor AOs".into()),
    };
    if mol.num_basis == 0 || mol.cint_atm.is_empty() || mol.cint_bas.is_empty()
        || mol.cint_env.iter().any(|x| !x.is_finite())
        || mol.cint_atm.iter().any(|row| row.len() != 6)
        || mol.cint_bas.iter().any(|row| row.len() != 8)
        || mol.basis4elem.len() != mol.cint_atm.len() {
        return Err("inconsistent native Gaussian metadata for pair response".into());
    }
    for atom in &mol.cint_atm {
        checked_pointer(atom[1], 3, mol.cint_env.len())?;
    }
    let mut ao_counts = vec![0usize; mol.cint_atm.len()];
    for shell in &mol.cint_bas {
        let atom = usize::try_from(shell[0]).map_err(|_| "negative shell atom index")?;
        let l = usize::try_from(shell[1]).map_err(|_| "negative shell angular momentum")?;
        let nprim = usize::try_from(shell[2]).map_err(|_| "negative primitive count")?;
        let nctr = usize::try_from(shell[3]).map_err(|_| "negative contraction count")?;
        if atom >= ao_counts.len() || l > 20 || nprim == 0 || nctr == 0 {
            return Err("invalid native CINT shell dimensions".into());
        }
        if l > 2 || shell[4] != 0 {
            return Err(format!("pair response requires real s/p/d source shells; native atom {atom} has l={l}, kappa={}", shell[4]).into());
        }
        if l == 2 && cint_type != "spheric" {
            return Err("Pair d-shell response requires basis_type=spheric; Cartesian d is not supported.".into());
        }
        checked_pointer(shell[5], nprim, mol.cint_env.len())?;
        checked_pointer(shell[6], nprim.checked_mul(nctr).ok_or("native coefficient count overflow")?, mol.cint_env.len())?;
        let angular_count = if cint_type == "spheric" { 2*l+1 } else { (l+1)*(l+2)/2 };
        ao_counts[atom] = ao_counts[atom].checked_add(angular_count.checked_mul(nctr)
            .ok_or("native shell AO count overflow")?).ok_or("native atom AO count overflow")?;
    }
    let mut offset = 0usize;
    for (basis, &count) in mol.basis4elem.iter().zip(&ao_counts) {
        if basis.global_index != (offset, count) {
            return Err("native CINT shell order disagrees with atom AO ranges".into());
        }
        offset = offset.checked_add(count).ok_or("native total AO count overflow")?;
    }
    if offset != mol.num_basis {
        return Err("native CINT AO dimension disagrees with the SCF matrices".into());
    }
    coulomb::check_input(mol)?;
    Ok(cint_type)
}

fn native_basis_metadata(scf: &SCF, run: &PairRun) -> Result<Value, Error> {
    let mol = &scf.mol;
    let cint_type = check_native_basis(mol)?;
    let operations = run.audit.get("operations").filter(|value| value.is_array())
        .ok_or("pair response requires the exact audited symmetry operations")?;
    let pair_rows: Vec<_> = run.pair_model.pairs.iter().map(|pair| json!({
        "R": pair.key.r, "atoms": [pair.key.a, pair.key.b],
        "distance_bohr": pair.distance, "source_atom_pairs": pair.source_atom_pairs,
        "sample_count": pair.sample_count, "orbit_id": pair.orbit_id,
        "orbit_size": pair.orbit_size, "orbit_total_samples": pair.orbit_total_samples,
    })).collect();
    let mapping: Vec<_> = run.pair_model.mapping.mapped.iter().map(|atom| json!({
        "cluster_index": atom.cluster_index, "cell_atom": atom.cell_atom,
        "cell": atom.cell, "boundary_distance_bohr": atom.boundary_distance,
    })).collect();
    let mut metadata = json!({
        "schema": "rest.rrs_pbc.response_basis.v1",
        "producer": "REST", "producer_version": env!("CARGO_PKG_VERSION"),
        "convention": "finite_gaussian_pair_commutator_v1",
        "length_unit": "bohr", "energy_unit": "hartree",
        "fourier_phase": "exp(-i Q dot r)", "p_order": ["x", "y", "z"],
        "d_order": ["xy", "yz", "z2", "xz", "x2-y2"],
        "selection": run.audit["selection"],
        "cint_type": cint_type, "nao": mol.num_basis,
        "cint_atm": mol.cint_atm, "cint_bas": mol.cint_bas, "cint_env": mol.cint_env,
        "basis4elem": mol.basis4elem,
        "cluster_ao_ranges": mol.basis4elem.iter().map(|basis| basis.global_index).collect::<Vec<_>>(),
        "real_atom_count": mol.geom.elem.len(),
        "full_overlap_dataset": "full_overlap", "full_overlap_order": "F",
        "lattice_bohr": run.lattice, "positions_bohr": run.positions,
        "elements": run.elements, "periodic_dim": mol.geom.pbc_dim,
        "unit_cell_indices": mol.geom.unit_cell_index,
        "cell_ao_offsets": run.pair_model.cell_ao_offsets, "shell_layout": run.orbital_layout,
        "electron_count": run.electron_count, "spin_channel": mol.spin_channel,
        "pair_rows": pair_rows, "mapping": mapping, "operations": operations,
        "sample_weighting": run.audit["sample_weighting"],
        "boundary_buffer_bohr": run.audit["boundary_buffer_bohr"],
        "cutoff_bohr": run.audit["cutoff_bohr"],
        "binding": "exact H/S coefficients, R set, pair support/counts, orbital layout, lattice and AO centers; saved k mesh is provenance",
        "response_scope": "finite Gaussian AO model; arbitrary-Q density/position integrals and finite-basis commutator response; no complete-basis claim",
    });
    metadata["source_sampling"] = run.audit["source_sampling"].clone();
    metadata["spatial_average"] = run.audit["spatial_average"].clone();
    Ok(metadata)
}

fn write_response_file(path: &str, run: &PairRun, spins: usize, basis: &Value,
                       full_overlap: &[f64]) -> Result<(), Error> {
    let nao = basis.get("nao").and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok()).ok_or("response metadata requires a native AO dimension")?;
    if !(1..=2).contains(&spins) || nao == 0
        || full_overlap.len() != nao.checked_mul(nao).ok_or("native overlap dimension overflow")?
        || full_overlap.iter().any(|x| !x.is_finite()) {
        return Err("invalid full native overlap for pair response".into());
    }
    // Serialize before creating the file, so invalid metadata does not leave a
    // file carrying a valid schema marker but no usable Gaussian definition.
    let json_bytes = serde_json::to_vec(basis)?;
    let file = hdf5::File::create(path)?;
    file.new_attr::<u32>().create("rrs_pbc_response_schema")?.write_scalar(&1u32)?;
    file.new_attr::<u32>().create("rrs_pbc_matrix_schema")?.write_scalar(&1u32)?;
    file.new_attr::<u8>().create("finite_basis_response")?.write_scalar(&1u8)?;
    write_vector(&file, "response_basis_json", &json_bytes)?;
    write_vector(&file, "full_overlap", full_overlap)?;
    // Exact, small electronic coefficients bind the sidecar to its operator.
    // Eigenvectors are deliberately omitted; a denser postprocessing k mesh
    // must not invalidate otherwise identical H/S and native AO provenance.
    for block in &run.pair_model.real_space_blocks {
        let name = format!("{}_{}_{}", block.r[0], block.r[1], block.r[2]);
        for spin in 0..spins {
            let key = if spins == 1 { name.clone() } else { format!("{name}_{spin}") };
            write_vector(&file, &key, &block.hamiltonians[spin])?;
        }
        write_vector(&file, &format!("ovlp_{name}"), &block.overlap)?;
    }
    let r_vectors: Vec<i32> = run.pair_model.real_space_blocks.iter().flat_map(|block| block.r).collect();
    file.new_dataset::<i32>().shape([run.pair_model.real_space_blocks.len(), 3])
        .create("r_vectors")?.write_raw(&r_vectors)?;
    let support: Vec<i32> = run.pair_model.pairs.iter().flat_map(|pair|
        [pair.key.r[0],pair.key.r[1],pair.key.r[2],pair.key.a as i32,pair.key.b as i32]).collect();
    file.new_dataset::<i32>().shape([run.pair_model.pairs.len(), 5])
        .create("pair_support")?.write_raw(&support)?;
    let counts: Vec<u64> = run.pair_model.pairs.iter().map(|pair| pair.sample_count as u64).collect();
    write_vector(&file, "pair_sample_counts", &counts)?;
    write_vector(&file, "orbital_layout", &serde_json::to_vec(&run.orbital_layout)?)?;
    write_vector(&file, "pair_audit_json", &serde_json::to_vec(&run.audit)?)?;
    let flat_k: Vec<f64> = run.k_points.iter().flatten().copied().collect();
    write_vector(&file, "k_points", &flat_k)?;
    write_vector(&file, "nbands", &run.nbands)?;
    file.flush()?;
    Ok(())
}

pub(super) fn write_response_bundle(path: &str, scf: &SCF, run: &PairRun) -> Result<(), Error> {
    let basis = native_basis_metadata(scf, run)?;
    let full_overlap = scf.ovlp.to_matrixfull().ok_or("native overlap could not be expanded")?;
    write_response_file(path, run, scf.mol.spin_channel, &basis, &full_overlap.data)?;
    if scf.mol.ctrl.pbc_coulomb_enabled(&scf.mol.geom) {
        let file = hdf5::File::open_rw(path)?;
        let response_json = file.dataset("response_basis_json")?.read_raw::<u8>()?;
        coulomb::export(&file, &scf.mol, run, &response_json)?;
        file.flush()?;
    }
    Ok(())
}
