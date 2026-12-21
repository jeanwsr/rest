//! Ignored, environment-driven native molecule/preflight integration fixture.
//! Builds Molecule and evaluates overlap only; never constructs or executes SCF.
use super::*;
use std::path::PathBuf;

fn write_json(path: &PathBuf, value: &Value) {
    if let Some(parent) = path.parent() { std::fs::create_dir_all(parent).unwrap(); }
    std::fs::write(path, serde_json::to_vec_pretty(value).unwrap()).unwrap();
}

#[test]
#[ignore = "needs REST_RRS_PREFLIGHT_INPUT and an explicit expected outcome; no SCF"]
fn native_overlap_preflight_fixture() {
    let input = std::env::var("REST_RRS_PREFLIGHT_INPUT")
        .expect("set REST_RRS_PREFLIGHT_INPUT to an isolated fixture input");
    let expected = std::env::var("REST_RRS_PREFLIGHT_EXPECT")
        .expect("set REST_RRS_PREFLIGHT_EXPECT to pass/overlap_reject/geometry_reject/skipped");
    assert!(["pass", "overlap_reject", "geometry_reject", "skipped"].contains(&expected.as_str()));
    let output = PathBuf::from(std::env::var("REST_RRS_PREFLIGHT_OUTPUT")
        .expect("set REST_RRS_PREFLIGHT_OUTPUT to the fixture result JSON"));
    let input_bytes = std::fs::read(&input).unwrap();
    let mol = Molecule::build(input.clone(), None).expect("fixture Molecule::build must succeed");
    assert!(!mol.ctrl.has_chkfile, "fixture must not read or write a checkpoint");
    assert_eq!(mol.ctrl.guessfile, "none");
    assert_eq!(mol.ctrl.initial_guess, "sad");
    assert!(mol.ctrl.external_init_guess.is_none(), "fixture cannot use an external initial guess");
    let initial_env = mol.cint_env.clone();
    let initial_atoms = mol.cint_atm.clone();
    let initial_shells = mol.cint_bas.clone();
    let result = check(&mol);
    let message = result.as_ref().err().cloned();
    let actual = if let Some(error) = &message {
        if error.contains("rrs_pbc_cell_layers is not fully supported")
            || error.contains("Central-cell extraction is not fully supported") {
            "geometry_reject"
        } else if error.contains("overlap truncation rejected before SCF") {
            "overlap_reject"
        } else { "unexpected_error" }
    } else if !mol.geom.rrs_pbc_overlap_check { "skipped" } else { "pass" };
    let mut report = json!({
        "schema":"rest.native_overlap_preflight_fixture.v1", "input":input,
        "expected":expected, "actual":actual, "matched_expectation":actual==expected,
        "molecular_nao":mol.num_basis, "real_atom_count":mol.geom.elem.len(),
        "overlap_check":mol.geom.rrs_pbc_overlap_check,
        "overlap_tolerance":mol.geom.rrs_pbc_overlap_tol,
        "SCF_constructed":false, "SCF_executed":false,
        "Hamiltonian_constructed":false, "test_export_integrals_evaluated":false,
        "error":message,
    });
    write_json(&output, &report);
    assert_eq!(actual, expected, "unexpected native preflight result: {report}");

    // Both exits are intentional. In particular, a geometry rejection never
    // reaches an explicit molecular-S or virtual-cell integral in this hook.
    if actual != "geometry_reject" && actual != "skipped" {
        if let Ok(export_path) = std::env::var("REST_RRS_PREFLIGHT_S_EXPORT") {
            let (prepared, operations, plan) = check_geometry(&mol).unwrap();
            let source_s = mol.int_ij_matrixupper("ovlp".into()).to_matrixfull().unwrap();
            let model = core::build_overlap_model_with_selection(PairInput {
                lattice:prepared.lattice, periodic_dim:mol.geom.pbc_dim,
                cell_atoms:&prepared.cell_atoms, cluster_atoms:&prepared.cluster_atoms,
                cell_shells:&prepared.cell_shells, cluster_ao_ranges:&prepared.ao_ranges,
                nao:mol.num_basis, hamiltonians:&[], overlap:&source_s.data,
                operations:&operations, cutoff:prepared.cutoff,
                boundary_buffer:prepared.buffer, tolerance:TOLERANCE,
            }, &plan).unwrap();
            assert!(model.real_space_blocks.iter().all(|block| block.hamiltonians.is_empty()));
            let translations:Vec<_> = model.real_space_blocks.iter().map(|b| b.r).collect();
            let reference = overlap::reference_blocks_for_test(&mol, &prepared, &translations).unwrap();
            let selected:Vec<_> = model.real_space_blocks.iter()
                .map(|b| json!({"r":b.r,"overlap":b.overlap})).collect();
            let reference:Vec<_> = translations.iter().zip(reference)
                .map(|(r,s)| json!({"r":r,"overlap":s})).collect();
            let pairs:Vec<_> = model.pairs.iter().map(|p| json!({"r":p.key.r,
                "atoms":[p.key.a,p.key.b],"sample_count":p.sample_count,
                "source_atom_pairs":p.source_atom_pairs})).collect();
            let export = json!({
                "schema":"rest.native_overlap_preflight_S_export.v1",
                "matrix_order":"F", "length_unit":"bohr",
                "molecular_nao":mol.num_basis,"nao":model.cell_ao_offsets.last(),
                "cell_ao_offsets":model.cell_ao_offsets,"shell_layout":prepared.cell_shells,
                "lattice_bohr":prepared.lattice,
                "positions_bohr":prepared.cell_atoms.iter().map(|a|a.position).collect::<Vec<_>>(),
                "selected":selected,"reference":reference,"pairs":pairs,
                "eligible_atom_indices":plan.eligible_indices.iter().copied().collect::<Vec<_>>(),
                "ideal_pair_keys":plan.ideal_keys.len(),"retained_pair_keys":model.pairs.len(),
                "all_hamiltonian_channels_empty":true,
                "reference_definition":"direct native libcint primitive-cell overlap at each R; complete subblocks before selected-pair masking",
            });
            write_json(&PathBuf::from(&export_path), &export);
            report["test_export_integrals_evaluated"] = json!(true);
            report["S_export"] = json!(export_path);
            report["retained_pair_keys"] = json!(model.pairs.len());
            report["R_blocks"] = json!(translations.len());
        }
    }
    assert_eq!(input_bytes, std::fs::read(&input).unwrap());
    assert_eq!(initial_env, mol.cint_env);
    assert_eq!(initial_atoms, mol.cint_atm);
    assert_eq!(initial_shells, mol.cint_bas);
    report["input_and_native_basis_unchanged"] = json!(true);
    write_json(&output, &report);
    println!("RRS_NATIVE_PREFLIGHT_FIXTURE {}", serde_json::to_string(&report).unwrap());
}
