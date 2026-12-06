//! Integration test for the experimental RI-K primitive on converged REST orbitals.
//! Run with `REST_TEST_CUDA=1` and `--features experimental-cuda-ri-k`.
#![cfg(feature = "experimental-cuda-ri-k")]

use anyhow::{ensure, Context, Result};
use cudarc::driver::{sys::CUevent_flags::CU_EVENT_DEFAULT, CudaContext};
use pyrest::ctrl_io::{self, ri_jk_io::AlgorithmJK};
use pyrest::molecule_io::Molecule;
use pyrest::ri_jk::cuda_k::CudaRiK;
use pyrest::{ri_pt2, scf_io};
use std::path::PathBuf;
use std::time::Instant;

// Asymmetric water geometry from tests/analdrv/multipole/h2o_hf.rs.
const WATER: &str = r#"
[ctrl]
    print_level = 0
    num_threads = 2
    grid_generation_level = 2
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

[ctrl.ri_pt2]
    engine = "cpu"
    new_driver = true

[geom]
    name = "H2O"
    unit = "Angstrom"
    position = """
    O  0.0   0.0   0.0
    H  0.75  0.55  0.10
    H -0.70  0.60 -0.05
    """
"#;

const K_TOL_HA: f64 = 1.0e-10;
const EXCHANGE_TOL_HA: f64 = 1.0e-9;

#[test]
fn cuda_ri_k_matches_converged_closed_shell_water() -> Result<()> {
    if std::env::var_os("REST_TEST_CUDA").is_none() {
        eprintln!("skipping GPU test; set REST_TEST_CUDA=1 to require a device");
        return Ok(());
    }

    let basis_root = std::env::var_os("REST_BASIS_DIR").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("basis-set-pool"),
        PathBuf::from,
    );
    let basis = basis_root.join("def2-svp");
    let aux = basis_root.join("def2-universal-jkfit");
    for directory in [&basis, &aux] {
        for element in ["H", "O"] {
            let path = directory.join(format!("{element}.json"));
            ensure!(path.is_file(), "missing test basis {}", path.display());
        }
    }

    for method in ["hf", "b3lypg", "xyg3"] {
        let mut input: serde_json::Value = toml::from_str(WATER)?;
        input["ctrl"]["xc"] = method.into();
        input["ctrl"]["basis_path"] = basis.to_string_lossy().as_ref().into();
        input["ctrl"]["auxbas_path"] = aux.to_string_lossy().as_ref().into();
        let (ctrl, geometry) = ctrl_io::parse_ctl_from_json(&input)?;
        let molecule = Molecule::build_native(ctrl, geometry, None)?;
        let mut scf = scf_io::scf(molecule, &None)?;
        assert!(scf.scf_converged, "{method} SCF did not converge");
        assert_eq!(scf.mol.spin_channel, 1, "{method}");
        assert_eq!(scf.algorithm_jk, AlgorithmJK::RIIncore, "{method}");
        assert!(scf.rimatr_pair_map.is_none(), "{method}");
        assert!(!scf.mol.ctrl.use_dm_only, "{method}");

        let nao = scf.mol.num_basis;
        let npair = nao * (nao + 1) / 2;
        let (ri, _, _) = scf.rimatr.as_ref().context("missing full RI-AO tensor")?;
        let naux = scf.mol.num_auxbas;
        assert_eq!(ri.size, [npair, naux], "{method}");

        let occupations = &scf.occupation[0];
        let nocc = occupations.iter().take_while(|&&value| value == 2.0).count();
        assert_eq!(nocc, 5, "{method}");
        assert!(occupations[nocc..].iter().all(|&value| value == 0.0));
        let coeff = &scf.eigenvectors[0].data[..nao * nocc];
        let occupations = &occupations[..nocc];

        // A non-divisor of the auxiliary dimension exercises the final short batch.
        let batch = 11;
        assert_ne!(naux % batch, 0);
        let mut cuda = CudaRiK::new(0, nao, naux, nocc, batch, &ri.data)
            .with_context(|| format!("{method} CUDA RI-K initialization"))?;
        let full_exchange = cuda.evaluate(coeff, occupations, 1.0)?;
        let fock_scale = if method == "hf" {
            -0.5
        } else {
            -0.5 * scf.mol.dfadef.dfa_hybrid_scf
        };
        assert!(fock_scale < 0.0, "{method} must use exact exchange");

        // CudaRiK and these events use device 0's primary context and default stream.
        let event_context = CudaContext::new(0)?;
        let stream = event_context.default_stream();
        let start_event = event_context.new_event(Some(CU_EVENT_DEFAULT))?;
        let end_event = event_context.new_event(Some(CU_EVENT_DEFAULT))?;
        start_event.record(&stream)?;
        let host_start = Instant::now();
        let fock_exchange = cuda.evaluate(coeff, occupations, fock_scale)?;
        let host_ms = host_start.elapsed().as_secs_f64() * 1000.0;
        end_event.record(&stream)?;
        let event_ms = start_event.elapsed_ms(&end_event)?;
        assert!(event_ms.is_finite() && event_ms > 0.0, "{method} CUDA event time");

        let mut matrix_error = 0.0_f64;
        for (scale, matrix) in [(1.0, &full_exchange), (fock_scale, &fock_exchange)] {
            let cpu = scf.generate_vk_with_ri_v(scale, false, &None);
            assert_eq!(cpu[0].data.len(), npair);
            assert_eq!(matrix.len(), npair);
            for (index, (&actual, &expected)) in matrix.iter().zip(&cpu[0].data).enumerate() {
                let error = (actual - expected).abs();
                assert!(
                    error < K_TOL_HA,
                    "{method} packed K[{index}], scale {scale}, absolute error {error:.3e} Ha"
                );
                matrix_error = matrix_error.max(error);
            }
        }

        // Restricted exact exchange for a spin-summed density is -Tr(D K)/4.
        let density = &scf.density_matrix[0].data;
        let mut trace = 0.0;
        for col in 0..nao {
            for row in 0..=col {
                let packed = col * (col + 1) / 2 + row;
                let symmetry = if row == col { 1.0 } else { 2.0 };
                trace += symmetry * density[col * nao + row] * full_exchange[packed];
            }
        }
        let gpu_x_hf = -0.25 * trace;
        let cpu_x_hf = scf.evaluate_exact_exchange_ri_v(&None);
        let exchange_error = (gpu_x_hf - cpu_x_hf).abs();
        assert!(exchange_error < EXCHANGE_TOL_HA, "{method} {exchange_error:.3e} Ha");
        if method == "xyg3" {
            let total = ri_pt2::xdh_calculations(&mut scf, &None)?;
            let reported = scf.energies["x_hf"][0];
            assert!(total.is_finite(), "XYG3 total energy {total}");
            assert!((gpu_x_hf - reported).abs() < EXCHANGE_TOL_HA);
        }
        println!(
            "{method} nao={nao} naux={naux} nocc={nocc} batch={batch} fock_scale={fock_scale} \
             max_k_error_ha={matrix_error:.6e} cpu_x_hf_ha={cpu_x_hf:.14} \
             gpu_x_hf_ha={gpu_x_hf:.14} x_hf_error_ha={exchange_error:.6e} \
             cuda_event_ms={event_ms:.6} host_wall_ms={host_ms:.6} \
             scope=warmed_evaluate_resident_ri_including_coeff_upload_and_k_readback"
        );
    }
    Ok(())
}
