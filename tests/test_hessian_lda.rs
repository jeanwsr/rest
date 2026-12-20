//! Regression for the AO row selected in the LDA kernel contribution.
use pyrest::ctrl_io;
use pyrest::hessian::rks::add_vxc_h_partial;
use pyrest::molecule_io::Molecule;
use pyrest::scf_io::{self, SCF};
use std::path::Path;

const WATER: &str = r#"
[ctrl]
    print_level = 0
    num_threads = 1
    xc = "svwn"
    eri_type = "ri-v"
    initial_guess = "hcore"
    charge = 0.0
    spin = 1.0
    spin_polarization = false

[geom]
    name = "H2O"
    unit = "angstrom"
    position = """
        O   0.00000000   0.00000000   0.11709209
        H   0.75677522   0.00000000  -0.46836837
        H  -0.75677522   0.00000000  -0.46836837
    """
"#;

#[test]
fn lda_xc_partial_has_symmetric_same_atom_blocks() {
    let mut keys = toml::from_str::<serde_json::Value>(WATER).unwrap();
    let pool = Path::new(env!("CARGO_MANIFEST_DIR")).join("basis-set-pool");
    for (key, basis) in [
        ("basis_path", "def2-svp"),
        ("auxbas_path", "def2-svp-rifit"),
    ] {
        keys["ctrl"][key] = serde_json::to_value(pool.join(basis)).unwrap();
    }
    let (ctrl, geom) = ctrl_io::parse_ctl_from_json(&keys).unwrap();
    let mol = Molecule::build_native(ctrl, geom, None).unwrap();
    let mut scf = SCF::build(mol, &None);
    scf_io::scf_without_build(&mut scf, &None);
    assert!(scf.scf_converged);
    assert!(!scf.mol.dfadef.use_density_gradient());

    let mut partial = [0.0; 81];
    add_vxc_h_partial(&scf, &mut partial, &mut Vec::new());
    assert!(partial.iter().all(|x| x.is_finite()));
    // The H atoms have a nonzero xz coupling. Off-atom blocks are
    // mirrored by the caller and cannot expose this transposition.
    assert!(partial[3 * 9 + 5].abs() > 1e-4);
    for start in [0, 3, 6] {
        for i in start..start + 3 {
            for j in start..i {
                let delta = (partial[9 * i + j] - partial[9 * j + i]).abs();
                assert!(
                    delta < 1e-10,
                    "LDA XC partial ({i},{j}) differs by {delta:e}"
                );
            }
        }
    }
}
