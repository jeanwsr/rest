//! Matching native-Gaussian metadata for finite-basis pair response.
//!
//! No new SCF calculation is performed here. The opt-in one-dimensional
//! Coulomb extension evaluates selected native 2c/3c RI integrals and by default
//! stores fitted density coefficients plus periodic-kernel data. The sidecar binds
//! native AO metadata and actual source atom pairs to the exported H(R)/S(R).
//! tools4pbc evaluates arbitrary-Q Gaussian matrix elements and the finite-AO
//! commutator; this is not a claim of complete-basis optical response.

#[path = "rrs_pbc_pair_coulomb.rs"]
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

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::core::{GeometryAtom, PairInput, SymmetryOperation, build_pair_model};

    #[test]
    fn response_metadata_preserves_coefficients_and_native_overlap() {
        let cell = [GeometryAtom { number: 2, position: [0.0; 3] }];
        let h = [-0.4]; let s = [1.0];
        let operations = [SymmetryOperation { rotation: [[1,0,0],[0,1,0],[0,0,1]], translation: [0.0; 3] }];
        let model = build_pair_model(PairInput {
            lattice: [[2.0,0.0,0.0],[0.0,5.0,0.0],[0.0,0.0,7.0]], periodic_dim: 1,
            cell_atoms: &cell, cluster_atoms: &cell, cell_shells: &[vec![0]],
            cluster_ao_ranges: &[(0,1)], nao: 1, hamiltonians: &[&h], overlap: &s,
            operations: &operations, cutoff: 0.5, boundary_buffer: 0.0, tolerance: 1e-6,
        }).unwrap();
        let run = PairRun { k_points: vec![vec![0.0;3]], eigenvalues: [vec![],vec![]],
            vectors: [vec![],vec![]], fock: Default::default(), overlap: Default::default(),
            lattice: vec![vec![2.0,0.0,0.0],vec![0.0,5.0,0.0],vec![0.0,0.0,7.0]],
            positions: vec![vec![0.0;3]], nbands: vec![1], elements: vec!["He".into()],
            electron_count: 2.0, orbital_layout: vec![vec![0]], pair_model: model,
            audit: json!({"operations": [{"rotation": [[1,0,0],[0,1,0],[0,0,1]], "translation": [0.0,0.0,0.0]}]}),
        };
        let basis = json!({"schema": "rest.rrs_pbc.response_basis.v1", "nao": 1,
            "producer": "REST", "producer_version": env!("CARGO_PKG_VERSION"),
            "convention": "finite_gaussian_pair_commutator_v1",
            "full_overlap_dataset": "full_overlap", "full_overlap_order": "F"});
        let path = std::env::temp_dir().join(format!("rest-pair-response-{}.h5", std::process::id()));
        write_response_file(path.to_str().unwrap(), &run, 1, &basis, &s).unwrap();
        {
            let file = hdf5::File::open(&path).unwrap();
            assert_eq!(file.attr("rrs_pbc_response_schema").unwrap().read_scalar::<u32>().unwrap(), 1);
            assert!(!file.attr_names().unwrap().contains(&"rrs_pbc_pair_schema".into()));
            assert_eq!(file.dataset("0_0_0").unwrap().read_raw::<f64>().unwrap(), h);
            assert_eq!(file.dataset("ovlp_0_0_0").unwrap().read_raw::<f64>().unwrap(), s);
            assert_eq!(file.dataset("full_overlap").unwrap().read_raw::<f64>().unwrap(), s);
            assert_eq!(file.dataset("pair_support").unwrap().shape(), [1,5]);
            assert_eq!(file.dataset("pair_support").unwrap().read_raw::<i32>().unwrap(), [0,0,0,0,0]);
            assert_eq!(file.dataset("pair_sample_counts").unwrap().read_raw::<u64>().unwrap(), [1]);
            let bytes = file.dataset("response_basis_json").unwrap().read_raw::<u8>().unwrap();
            assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap(), basis);
            assert!(!file.member_names().unwrap().contains(&"vr_real".into()));
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn response_rejects_invalid_native_cint_pointers() {
        assert!(checked_pointer(-1, 3, 20).is_err());
        assert!(checked_pointer(19, 3, 20).is_err());
        assert!(checked_pointer(17, 3, 20).is_ok());
    }

    fn source_with_unmapped_shell(l: usize, nctr: usize, cartesian: bool) -> Molecule {
        use crate::basis_io::{BasCell, Basis4Elem};
        let mut mol = Molecule::init_mol();
        mol.cint_type = if cartesian { CintType::Cartesian } else { CintType::Spheric };
        // One real s center plus a ghost not used as a primitive representative.
        mol.geom.elem = vec!["He".into()];
        mol.geom.unit_cell_index = vec![0];
        mol.cint_atm = vec![vec![2,20,1,0,0,0],vec![0,23,1,0,0,0]];
        mol.cint_env = vec![0.0; 27];
        mol.cint_env[23] = 3.0;
        mol.cint_env[26] = 0.7;
        mol.cint_env.extend(vec![0.4; nctr.max(1)]);
        mol.cint_bas = vec![vec![0,0,1,1,0,26,27,0],vec![1,l as i32,1,nctr as i32,0,26,27,0]];
        let size = nctr * if cartesian { (l+1)*(l+2)/2 } else { 2*l+1 };
        mol.num_basis = 1+size;
        for (angular, contractions, range) in [(0,1,(0,1)),(l,nctr,(1,size))] {
            mol.basis4elem.push(Basis4Elem {
                electron_shells: vec![BasCell { function_type: None, region: None,
                    angular_momentum: vec![angular as i32], exponents: vec![0.7],
                    coefficients: vec![vec![0.4]; contractions], native_coefficients: vec![vec![0.4]; contractions] }],
                references: None, ecp_potentials: None, ecp_electrons: None, global_index: range,
            });
        }
        mol
    }

    #[test]
    fn native_preflight_checks_unmapped_shells_and_preserves_spd_contractions() {
        for l in 0..=2 {
            let mol = source_with_unmapped_shell(l,2,false);
            assert_eq!(check_native_basis(&mol).unwrap(), "spheric");
            assert_eq!(mol.num_basis, 1+2*(2*l+1));
        }
        for l in 0..=1 {
            assert_eq!(check_native_basis(&source_with_unmapped_shell(l,2,true)).unwrap(), "cartesian");
        }
        assert!(check_native_basis(&source_with_unmapped_shell(2,2,true)).unwrap_err().to_string().contains("Cartesian d"));
        assert!(check_native_basis(&source_with_unmapped_shell(3,1,false)).unwrap_err().to_string().contains("native atom 1 has l=3"));
        let mut malformed = source_with_unmapped_shell(2,2,false);
        malformed.basis4elem[1].global_index.1 = 5;
        assert!(check_native_basis(&malformed).unwrap_err().to_string().contains("AO ranges"));
    }
}
