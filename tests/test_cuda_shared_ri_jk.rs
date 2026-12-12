//! A single CUDA RI upload serves Coulomb and exchange on converged orbitals.
#![cfg(feature = "experimental-cuda-ri-k")]

use anyhow::{Context, Result};
use pyrest::{ctrl_io, molecule_io::Molecule, ri_jk::cuda_k::CudaRiK, scf_io};
use rest_tensors::MatrixFull;
use std::path::PathBuf;

const WATER: &str = r#"
[ctrl]
print_level = 0
num_threads = 2
grid_generation_level = 3
eri_type = "ri-v"
algorithm_jk = "ri-incore"
use_ri_symm = true
incremental_fock = false
charge = 0.0
spin = 1.0
spin_polarization = false
[ctrl.ri_jk]
pair_screen_threshold = 0.0
c3_screen_threshold = 0.0
[geom]
name = "water_dimer"
unit = "angstrom"
position = '''
O  0.0000000   0.0000000  0.0
H  0.9572000   0.0000000  0.0
H -0.2399870   0.9272970  0.0
O  2.9100000   0.0000000  0.0
H  3.4958000   0.7572000  0.0
H  3.4958000  -0.7572000  0.0
'''
"#;

fn max_error(actual: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(a, b)| {
            let error = (a - b).abs();
            assert!(error.is_finite());
            error
        })
        .fold(0.0, f64::max)
}

#[test]
fn shared_gpu_reuses_ri_for_j_and_k() -> Result<()> {
    if std::env::var_os("REST_TEST_CUDA").is_none() {
        eprintln!("skipping GPU test; set REST_TEST_CUDA=1 to require a device");
        return Ok(());
    }
    let basis = std::env::var_os("REST_BASIS_DIR").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("basis-set-pool"),
        PathBuf::from,
    );
    for (version, method) in ["hf", "b3lypg", "xyg3"].into_iter().enumerate() {
        let mut input: serde_json::Value = toml::from_str(WATER)?;
        input["ctrl"]["xc"] = method.into();
        input["ctrl"]["basis_path"] = basis.join("def2-svp").to_string_lossy().as_ref().into();
        input["ctrl"]["auxbas_path"] = basis
            .join("def2-universal-jkfit")
            .to_string_lossy()
            .as_ref()
            .into();
        let (ctrl, geometry) = ctrl_io::parse_ctl_from_json(&input)?;
        let molecule = Molecule::build_native(ctrl, geometry, None)?;
        let mut scf = scf_io::scf(molecule, &None)?;
        assert!(scf.scf_converged, "{method}");
        let nao = scf.mol.num_basis;
        let nocc = scf.occupation[0]
            .iter()
            .take_while(|&&occ| occ == 2.0)
            .count();
        let naux = scf.mol.num_auxbas;
        let npair = nao * (nao + 1) / 2;
        let (ri, _, _) = scf.rimatr.as_ref().context("missing RI-AO")?;
        let batch = 8;
        assert_ne!(naux % batch, 0);
        let version = version as u64 + 1;
        let mut gpu = CudaRiK::new_shared_with_budget(0, nao, nocc, batch, ri, version, None)?;
        assert_eq!(gpu.ri_upload_count(), 1);
        assert_eq!(gpu.ri_version(), Some(version));
        let existing_k_bytes = 4 * 1024 * 1024
            + 8 * (npair * naux
                + nao * nao * batch
                + nao * nocc
                + 2 * nao * nocc * batch
                + nao * nao);
        assert_eq!(
            gpu.device_allocation_bytes(),
            existing_k_bytes + 8 * (npair + naux)
        );
        let ri_upload_bytes = 8 * ri.data.len();
        assert_eq!(gpu.ri_upload_bytes(), ri_upload_bytes);
        let (j, j_time) = gpu.evaluate_j_profiled(&scf.density_matrix[0], -0.7)?;
        let j_cpu = scf.generate_vj_with_ri_v_sync(-0.7, &None);
        let j_error = max_error(&j, &j_cpu[0].data);
        let (k, k_time) = gpu.evaluate_profiled(
            &scf.eigenvectors[0].data[..nao * nocc],
            &scf.occupation[0][..nocc],
            -0.5,
        )?;
        let k_cpu = scf.generate_vk_with_ri_v(-0.5, false, &None);
        let k_error = max_error(&k, &k_cpu[0].data);
        assert!(
            j_error < 1e-10 && k_error < 1e-10,
            "{method}: {j_error} / {k_error}"
        );
        let (j_next, _) = gpu.evaluate_j_profiled(&scf.density_matrix[0], -0.7)?;
        assert!(max_error(&j, &j_next) < 1e-12);
        assert_eq!((j_time.h2d_bytes, j_time.d2h_bytes), (8 * npair, 8 * npair));
        assert_eq!(
            (k_time.h2d_bytes, k_time.d2h_bytes),
            (8 * nao * nocc, 8 * nao * nao)
        );
        for ms in [j_time.h2d_ms, j_time.compute_ms, j_time.d2h_ms] {
            assert!(ms.is_finite() && ms >= 0.0);
        }
        assert!(j_time.compute_ms > 0.0 && j_time.host_wall_ms > 0.0);
        assert!(gpu
            .evaluate_j(&MatrixFull::new([nao, nao - 1], 0.0), 1.0)
            .is_err());
        assert!(gpu.evaluate_j(&scf.density_matrix[0], f64::NAN).is_err());
        assert_eq!(gpu.ri_upload_count(), 1);
        assert_eq!(gpu.ri_version(), Some(version));
        println!("{method} nao={nao} naux={naux} version={version} uploads={} upload_bytes={} device_bytes={} J_error_Ha={j_error:.6e} K_error_Ha={k_error:.6e} J={j_time:?} K={k_time:?}", gpu.ri_upload_count(), gpu.ri_upload_bytes(), gpu.device_allocation_bytes());
    }
    Ok(())
}

#[test]
fn shared_owned_memory_rejected_before_cuda_loading() -> Result<()> {
    let ri = MatrixFull::new([6, 5], 1.0_f64);
    let planned = 4 * 1024 * 1024 + 8 * (30 + 18 + 6 + 12 + 12 + 9 + 6 + 5);
    let result = CudaRiK::new_shared_with_budget(0, 3, 2, 2, &ri, 11, Some(planned - 1));
    let error = result
        .err()
        .context("one-byte shortfall must fail")?
        .to_string();
    assert!(
        error.contains(&format!("required {planned} bytes")),
        "{error}"
    );
    let wrong = MatrixFull::new([5, 6], 1.0);
    let error = CudaRiK::new_shared_with_budget(0, 3, 2, 2, &wrong, 11, None)
        .err()
        .context("wrong RI shape must fail")?
        .to_string();
    assert!(error.contains("packed RI row count"), "{error}");
    Ok(())
}

#[test]
fn shared_recreation_reads_the_new_ri_version() -> Result<()> {
    if std::env::var_os("REST_TEST_CUDA").is_none() {
        eprintln!("skipping GPU test; set REST_TEST_CUDA=1 to require a device");
        return Ok(());
    }

    let mut ri = MatrixFull::from_vec([1, 3], vec![1.0, 2.0, 3.0]).unwrap();
    let density = MatrixFull::new([1, 1], 0.5);
    let mut first = CudaRiK::new_shared_with_budget(0, 1, 1, 2, &ri, 41, None)?;
    assert_eq!(first.ri_version(), Some(41));
    assert_eq!(first.ri_upload_count(), 1);
    assert!(max_error(&first.evaluate_j(&density, 1.0)?, &[7.0]) < 1e-12);

    // Keep the host allocation and shape. Only its contents and version change.
    let host_address = ri.data.as_ptr();
    ri.data[1] = 4.0;
    assert_eq!(ri.data.as_ptr(), host_address);
    assert!(max_error(&first.evaluate_j(&density, 1.0)?, &[7.0]) < 1e-12);
    drop(first);

    let mut second = CudaRiK::new_shared_with_budget(0, 1, 1, 2, &ri, 42, None)?;
    assert_eq!(second.ri_version(), Some(42));
    assert_eq!(second.ri_upload_count(), 1);
    assert!(max_error(&second.evaluate_j(&density, 1.0)?, &[13.0]) < 1e-12);
    assert!(max_error(&second.evaluate(&[0.5], &[2.0], 1.0)?, &[13.0]) < 1e-12);
    Ok(())
}
