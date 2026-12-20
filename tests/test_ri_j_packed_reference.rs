//! Direct dense reference for the production packed RI-J contraction.
use pyrest::scf_io::vj_upper_with_rimatr_sync_mpi;
use rest_tensors::MatrixFull;

// Five auxiliary columns, packed as (00, 01, 11, 02, 12, 22).
const RI: [[i32; 6]; 5] = [
    [1, 2, 3, 4, 5, 6],
    [-2, 1, 0, 3, -1, 2],
    [3, -1, 2, 0, 4, -2],
    [1, 0, -1, 2, 1, 3],
    [-1, 2, 1, -2, 3, 1],
];
// Independent spin densities, each with positive and negative off-diagonals.
const D: [[[f64; 3]; 3]; 2] = [
    [[1.2, 0.4, -0.2], [0.4, 0.9, 0.3], [-0.2, 0.3, 0.7]],
    [[0.5, -0.1, 0.2], [-0.1, 0.6, -0.4], [0.2, -0.4, 0.8]],
];

fn pair(a: usize, b: usize) -> usize {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    hi * (hi + 1) / 2 + lo
}

fn direct_range(
    density: &[[f64; 3]; 3],
    mu: usize,
    nu: usize,
    scale: f64,
    range: std::ops::Range<usize>,
) -> f64 {
    // Full dense contraction, independently summing both off-diagonal AO orders.
    let mut sum = 0.0;
    for column in &RI[range] {
        for lambda in 0..3 {
            for sigma in 0..3 {
                sum += column[pair(mu, nu)] as f64 / 5.0 * column[pair(lambda, sigma)] as f64 / 5.0
                    * density[lambda][sigma];
            }
        }
    }
    scale * sum
}

fn direct(density: &[[f64; 3]; 3], mu: usize, nu: usize, scale: f64) -> f64 {
    direct_range(density, mu, nu, scale, 0..5)
}

fn rest_j(start: usize, end: usize, density: &[[[f64; 3]; 3]], scale: f64) -> Vec<Vec<f64>> {
    let mut ri = MatrixFull::new([6, end - start], 0.0);
    for (p, column) in RI[start..end].iter().enumerate() {
        for (row, value) in column.iter().enumerate() {
            ri.data[p * 6 + row] = *value as f64 / 5.0;
        }
    }
    let rimatr = Some((ri, MatrixFull::new([3, 3], 0usize), vec![]));
    let dm: Vec<_> = density
        .iter()
        .map(|values| {
            let mut matrix = MatrixFull::new([3, 3], 0.0);
            for col in 0..3 {
                for row in 0..3 {
                    matrix.data[col * 3 + row] = values[row][col];
                }
            }
            matrix
        })
        .collect();
    vj_upper_with_rimatr_sync_mpi(&rimatr, &dm, dm.len(), scale, &None)
        .into_iter()
        .take(dm.len())
        .map(|matrix| matrix.data)
        .collect()
}

fn check(scale: f64) {
    // Independent exact rational values for unit scale, each in packed order.
    let fixed = [
        [
            59.0 / 50.0,
            119.0 / 125.0,
            469.0 / 250.0,
            168.0 / 125.0,
            959.0 / 250.0,
            313.0 / 125.0,
        ],
        [
            -6.0 / 125.0,
            3.0 / 10.0,
            41.0 / 250.0,
            172.0 / 125.0,
            57.0 / 250.0,
            193.0 / 125.0,
        ],
    ];
    let full = rest_j(0, 5, &D, scale);
    let shards = [
        rest_j(0, 2, &D, scale),
        rest_j(2, 4, &D, scale),
        rest_j(4, 5, &D, scale),
    ];
    for spin in 0..2 {
        assert_eq!(full[spin].len(), 6);
        for nu in 0..3 {
            for mu in 0..=nu {
                let index = pair(mu, nu);
                let expected = direct(&D[spin], mu, nu, scale);
                let merged: f64 = shards.iter().map(|part| part[spin][index]).sum();
                for (part, range) in shards.iter().zip([0..2, 2..4, 4..5]) {
                    let shard_expected = direct_range(&D[spin], mu, nu, scale, range);
                    assert!(
                        (part[spin][index] - shard_expected).abs() < 1e-12,
                        "production shard spin {spin} ({mu},{nu})"
                    );
                }
                assert!(
                    (expected - scale * fixed[spin][index]).abs() < 1e-12,
                    "independent reference spin {spin} ({mu},{nu})"
                );
                assert!(
                    (full[spin][index] - expected).abs() < 1e-12,
                    "production full spin {spin} ({mu},{nu}): got {}, expected {expected}",
                    full[spin][index]
                );
                assert!(
                    (merged - expected).abs() < 1e-12,
                    "production shards spin {spin} ({mu},{nu})"
                );
            }
        }
    }
}

#[test]
fn packed_j_unit_scale_matches_dense_and_unequal_shards() {
    check(1.0);
}

#[test]
fn packed_j_nonunit_scale_matches_dense_and_unequal_shards() {
    for scale in [-0.7, 0.0, 1.3] {
        check(scale);
    }
}

#[test]
fn packed_j_counts_both_offdiagonal_density_entries() {
    let mut density = [[[0.0; 3]; 3]; 1];
    density[0][0][1] = 0.75;
    density[0][1][0] = 0.75;
    let j = rest_j(0, 5, &density, 1.0);
    for nu in 0..3 {
        for mu in 0..=nu {
            let expected = direct(&density[0], mu, nu, 1.0);
            assert!((j[0][pair(mu, nu)] - expected).abs() < 1e-12, "({mu},{nu})");
        }
    }
}
