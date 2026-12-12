//! The same SCF object must discard its resident RI tensor on a geometry rebuild.
use super::*;
use crate::{ctrl_io, molecule_io::Molecule};
use std::path::PathBuf;

fn water(basis: &std::path::Path, x: f64) -> Result<SCF> {
    let input = format!(
        r#"
[ctrl]
print_level=0
num_threads=2
spin=1.0
charge=0.0
spin_polarization=false
eri_type="ri-v"
algorithm_jk="ri-incore"
use_ri_symm=true
xc="hf"
basis_path="{}"
auxbas_path="{}"
initial_guess="pao"
[ctrl.ri_jk]
pair_screen_threshold=0.0
[geom]
name="H2O"
unit="Angstrom"
position="""
O 0.0 0.0 0.0
H {x} 0.55 0.10
H -0.70 0.60 -0.05
"""
"#,
        basis.join("def2-svp").display(),
        basis.join("def2-universal-jkfit").display()
    );
    let json: serde_json::Value = toml::from_str(&input)?;
    let (ctrl, geometry) = ctrl_io::parse_ctl_from_json(&json)?;
    Ok(SCF::build(
        Molecule::build_native(ctrl, geometry, None)?,
        &None,
    ))
}

fn max_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            let difference = (x - y).abs();
            assert!(difference.is_finite());
            difference
        })
        .fold(0.0, f64::max)
}

fn uploads(scf: &SCF) -> usize {
    scf.cuda_ri_k.0.lock().unwrap().as_ref().unwrap().uploads
}

fn compare_k(scf: &mut SCF, expected_uploads: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let cpu_j = scf.generate_vj_with_ri_v_sync(1.0, &None)[0].data.clone();
    let cpu_k = scf.generate_vk_with_ri_v_cpu(-0.5, false, &None)[0]
        .data
        .clone();
    for _ in 0..2 {
        let gpu_k = scf.try_generate_vk_with_ri_v(-0.5, false, &None)?;
        let k_error = max_difference(&gpu_k[0].data, &cpu_k);
        assert!(k_error < 1e-10, "K error {k_error:e}");
        assert_eq!(uploads(scf), expected_uploads);
        eprintln!(
            "geometry uploads={expected_uploads} K_error={k_error:.3e}"
        );
    }
    Ok((cpu_j, cpu_k))
}

#[test]
fn molecular_geometry_rebuild_reuploads_ri_k_once() -> Result<()> {
    if std::env::var_os("REST_TEST_CUDA").is_none() {
        eprintln!("skipping CUDA geometry test; set REST_TEST_CUDA=1 to require a GPU");
        return Ok(());
    }
    let basis = std::env::var_os("REST_BASIS_DIR").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("basis-set-pool"),
        PathBuf::from,
    );
    let mut scf = water(&basis, 0.75)?;
    let first_ri = scf.rimatr.as_ref().unwrap().0.clone();
    // Hold D and C fixed, so differences in J and K isolate the changed RI integrals.
    let density = scf.density_matrix.clone();
    let coefficients = scf.eigenvectors.clone();
    let occupations = scf.occupation.clone();
    scf.try_enable_cuda_ri_k(0, 7, None, &None)?;
    let (first_j, first_k) = compare_k(&mut scf, 1)?;

    let fresh = water(&basis, 0.95)?;
    let fresh_ri = &fresh.rimatr.as_ref().unwrap().0;
    assert_eq!(first_ri.size(), fresh_ri.size());
    let ri_change = max_difference(&first_ri.data, &fresh_ri.data);
    assert!(
        ri_change > 1e-6,
        "geometry must change RI, delta={ri_change:e}"
    );
    scf.mol.geom.position = fresh.mol.geom.position.clone();
    super::super::initialize_scf(&mut scf, &None);
    assert_eq!(uploads(&scf), 1, "initial guess must remain CPU");
    let rebuilt_ri = &scf.rimatr.as_ref().unwrap().0;
    let rebuild_error = max_difference(&rebuilt_ri.data, &fresh_ri.data);
    assert!(
        rebuild_error < 1e-10,
        "rebuilt RI differs from fresh molecule: {rebuild_error:e}"
    );
    scf.density_matrix = density;
    scf.eigenvectors = coefficients;
    scf.occupation = occupations;
    let (second_j, second_k) = compare_k(&mut scf, 2)?;
    let j_change = max_difference(&first_j, &second_j);
    let k_change = max_difference(&first_k, &second_k);
    assert!(
        j_change > 1e-6 && k_change > 1e-6,
        "geometry must change J and K: {j_change:e}, {k_change:e}"
    );
    eprintln!("geometry RI_change={ri_change:.3e} fresh_RI_error={rebuild_error:.3e} J_change={j_change:.3e} K_change={k_change:.3e} uploads=2");
    Ok(())
}
