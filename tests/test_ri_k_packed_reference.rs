//! Independent small reference for the packed RI-K path used in SCF.

use pyrest::scf_io::vk_upper_with_rimatr_sync_mpi;
use rest_tensors::MatrixFull;

// Columns are auxiliary functions; within a column the entries are
// (00, 01, 11, 02, 12, 22). Five columns give a last batch of length one.
const RI: [[i32; 6]; 5] = [
    [1, 2, 3, 4, 5, 6],
    [-2, 1, 0, 3, -1, 2],
    [3, -1, 2, 0, 4, -2],
    [1, 0, -1, 2, 1, 3],
    [-1, 2, 1, -2, 3, 1],
];
const C: [[f64; 2]; 3] = [[0.8, -0.6], [0.6, 0.8], [0.5, -0.25]];
const OCC: [f64; 2] = [1.5, 0.4];
const SCALE: f64 = -0.7;

fn pair(a: usize, b: usize) -> usize {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    hi * (hi + 1) / 2 + lo
}

fn direct(mu: usize, nu: usize) -> f64 {
    // Deliberately sum four indices: no unpack/GEMM/SYRK implementation shared
    // with REST, and no packed-density weighting assumptions.
    let mut sum = 0.0;
    for column in RI {
        for i in 0..2 {
            for lambda in 0..3 {
                for sigma in 0..3 {
                    sum += (column[pair(mu, lambda)] as f64 / 5.0)
                        * (column[pair(nu, sigma)] as f64 / 5.0)
                        * C[lambda][i]
                        * C[sigma][i]
                        * OCC[i];
                }
            }
        }
    }
    SCALE * sum
}

fn rest_k(start: usize, end: usize) -> Vec<f64> {
    let mut ri = MatrixFull::new([6, end - start], 0.0);
    for (p, column) in RI[start..end].iter().enumerate() {
        for (row, value) in column.iter().enumerate() {
            ri.data[p * 6 + row] = *value as f64 / 5.0;
        }
    }
    // The unscreened coefficient kernel only requires the first RI matrix.
    let map = MatrixFull::new([3, 3], 0_usize);
    let rimatr = Some((ri, map, vec![]));

    let mut coeff = MatrixFull::new([3, 2], 0.0);
    for i in 0..2 {
        for mu in 0..3 {
            coeff.data[i * 3 + mu] = C[mu][i];
        }
    }
    let eigenvectors = [coeff.clone(), coeff];
    let occupations = [OCC.to_vec(), vec![0.0, 0.0]];
    let electrons = [1.9, 1.9, 0.0];
    vk_upper_with_rimatr_sync_mpi(
        &rimatr,
        &eigenvectors,
        &electrons,
        &occupations,
        1,
        SCALE,
        &None,
    )[0]
        .data
        .clone()
}

#[test]
fn packed_ri_k_matches_direct_sum_and_unequal_auxiliary_shards() {
    // Independently calculated rational results, in packed-upper order.
    let expected = [-1.158192, -1.016456, -2.327808, -1.936648, -2.5816, -4.963616];
    let full = rest_k(0, 5);
    let shards = [rest_k(0, 2), rest_k(2, 4), rest_k(4, 5)];

    for nu in 0..3 {
        for mu in 0..=nu {
            let k = pair(mu, nu);
            let reference = direct(mu, nu);
            let combined: f64 = shards.iter().map(|part| part[k]).sum();
            assert!((reference - expected[k]).abs() < 1e-12, "reference ({mu},{nu})");
            assert!((full[k] - reference).abs() < 1e-12, "full ({mu},{nu})");
            assert!((combined - reference).abs() < 1e-12, "shards ({mu},{nu})");
        }
    }
}

#[cfg(feature = "experimental-cuda-ri-k")]
#[test]
fn cuda_ri_k_matches_packed_reference() -> anyhow::Result<()> {
    use pyrest::ri_jk::cuda_k::CudaRiK;

    if std::env::var_os("REST_TEST_CUDA").is_none() {
        eprintln!("skipping GPU test; set REST_TEST_CUDA=1 to require a device");
        return Ok(());
    }
    let packed: Vec<f64> = RI.iter().flatten().map(|v| *v as f64 / 5.0).collect();
    let coeff: Vec<f64> = (0..2).flat_map(|i| (0..3).map(move |mu| C[mu][i])).collect();
    let expected: Vec<_> = (0..3).flat_map(|nu| (0..=nu).map(move |mu| direct(mu, nu))).collect();
    for batch in [1, 2, 3, 5, 9] {
        let mut kernel = CudaRiK::new(0, 3, 5, 2, batch, &packed)?;
        for scale in [SCALE, 1.0] {
            let actual = kernel.evaluate(&coeff, &OCC, scale)?;
            assert_eq!(actual.len(), expected.len());
            for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert!((actual - expected * scale / SCALE).abs() < 1e-11, "batch {batch}, element {index}");
            }
        }
        let half_occ = kernel.evaluate(&coeff, &[OCC[0] / 2.0, OCC[1] / 2.0], SCALE)?;
        for (actual, expected) in half_occ.iter().zip(&expected) {
            assert!((actual - expected / 2.0).abs() < 1e-11);
        }
        let zero = kernel.evaluate(&coeff, &[0.0, 0.0], 1.0)?;
        assert!(zero.iter().all(|value| value.abs() < 1e-12));
        assert!(kernel.evaluate(&coeff[..5], &OCC, SCALE).is_err());
        assert!(kernel.evaluate(&coeff, &[-1.0, 0.0], SCALE).is_err());
        assert!(kernel.evaluate(&coeff, &OCC, f64::NAN).is_err());
    }
    assert!(CudaRiK::new(0, 3, 5, 2, 0, &packed).is_err());
    assert!(CudaRiK::new(0, 3, 5, 2, 2, &packed[..29]).is_err());
    assert!(CudaRiK::new((i32::MAX as usize) + 1, 3, 5, 2, 2, &packed).is_err());
    if let Ok(wrapped_ordinal) = usize::try_from(1u64 << 32) {
        let error = CudaRiK::new(wrapped_ordinal, 3, 5, 2, 2, &packed).err().expect("ordinal must be rejected");
        assert!(format!("{error:#}").contains("ordinal exceeds driver limit"));
    }
    Ok(())
}
