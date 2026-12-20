use super::*;
use crate::mpi_io::MPIData;
use anyhow::{ensure, Context};
use mpi::collective::SystemOperation;

// Column-major RI, ordered as (00, 01, 11, 02, 12, 22).
const RI: [[f64; 6]; 5] = [
    [0.2, 0.4, 0.6, 0.8, 1.0, 1.2],
    [-0.4, 0.2, 0.0, 0.6, -0.2, 0.4],
    [0.6, -0.2, 0.4, 0.0, 0.8, -0.4],
    [0.2, 0.0, -0.2, 0.4, 0.2, 0.6],
    [-0.2, 0.4, 0.2, -0.4, 0.6, 0.2],
];
const COEFF: [[f64; 3]; 2] = [[1.0, 0.5, -0.25], [0.25, -0.5, 0.75]];
const J_SCALE: f64 = -0.7;
const K_SCALE: f64 = 0.4;

fn pair(row: usize, col: usize) -> usize {
    let hi = row.max(col);
    hi * (hi + 1) / 2 + row.min(col)
}

fn dense_reference(density: &MatrixFull<f64>) -> ([f64; 6], [f64; 6]) {
    let mut j = [0.0; 6];
    let mut k = [0.0; 6];
    for col in 0..3 {
        for row in 0..=col {
            let packed = pair(row, col);
            for ri in RI {
                for nu in 0..3 {
                    for mu in 0..3 {
                        let dm = density.data[mu + 3 * nu];
                        j[packed] += J_SCALE * ri[packed] * ri[pair(mu, nu)] * dm;
                        k[packed] += K_SCALE * ri[pair(row, mu)] * ri[pair(col, nu)] * dm;
                    }
                }
            }
        }
    }
    (j, k)
}

fn reduce(local: &[f64], op: &MPIOperator) -> [f64; 6] {
    let mut sum = [0.0; 6];
    crate::mpi_io::mpi_allreduce(&op.world, local, &mut sum, &SystemOperation::sum());
    sum
}

fn check(kind: &str, gpu: &[f64], cpu: &[f64], direct: &[f64], rank: usize) -> Result<()> {
    ensure!(
        gpu.len() == 6 && cpu.len() == 6,
        "expected six upper-triangle elements"
    );
    for (i, ((&gpu, &cpu), &direct)) in gpu.iter().zip(cpu).zip(direct).enumerate() {
        let gpu_cpu = (gpu - cpu).abs();
        let gpu_direct = (gpu - direct).abs();
        let cpu_direct = (cpu - direct).abs();
        eprintln!(
            "[dual-matrix] rank={rank} kind={kind} element={i} gpu={gpu:.16e} \
             cpu_sum={cpu:.16e} direct={direct:.16e} gpu_cpu_abs={gpu_cpu:.3e} \
             gpu_direct_abs={gpu_direct:.3e} cpu_direct_abs={cpu_direct:.3e}"
        );
        ensure!(
            [gpu_cpu, gpu_direct, cpu_direct]
                .iter()
                .all(|&error| error < 1e-10),
            "rank {rank} {kind}[{i}] exceeds the 1e-10 Ha tolerance"
        );
    }
    Ok(())
}

/// Run this exact test under two MPI ranks, each masked to a different device.
#[test]
fn dual_v100_reduces_uneven_ri_jk_shards() -> Result<()> {
    if std::env::var_os("REST_TEST_CUDA_MPI_MATRIX").is_none() {
        eprintln!("Set REST_TEST_CUDA_MPI_MATRIX=1 to run this two-GPU test");
        return Ok(());
    }
    let (mpi, mpi_data) = MPIData::initialization();
    let op = mpi.as_ref().context("expected two MPI ranks")?;
    ensure!(op.size == 2, "expected exactly two MPI ranks");
    let mut mpi_data = mpi_data.context("missing MPI distribution")?;
    let columns = [0..3, 3..5];
    let range = columns[op.rank].clone();
    mpi_data.auxbas = Some(columns.to_vec());

    let mut molecule = Molecule::init_mol();
    molecule.ctrl.eri_type = "ri_v".into();
    molecule.ctrl.use_ri_symm = true;
    molecule.ctrl.ri_jk.cuda_mpi = true;
    molecule.ctrl.ri_jk.pair_screen_threshold = 0.0;
    molecule.ctrl.occupation_type = OCCType::INTEGER;
    molecule.ctrl.use_dm_only = false;
    molecule.ctrl.spin = 1.0;
    molecule.num_basis = 3;
    molecule.num_state = 3;
    molecule.num_auxbas = 5;
    molecule.num_elec = [4.0, 2.0, 2.0];
    molecule.mpi_data = Some(mpi_data);

    let mut scf = SCF::init_scf(&molecule);
    scf.algorithm_jk = AlgorithmJK::RIIncore;
    let ri = MatrixFull::from_vec([6, range.len()], RI[range.clone()].concat()).unwrap();
    scf.rimatr = Some((ri, MatrixFull::new([3, 3], 0), vec![]));
    scf.eigenvectors[0] = MatrixFull::from_vec([3, 2], COEFF.concat()).unwrap();
    scf.occupation[0] = vec![2.0, 2.0, 0.0];
    let mut density = MatrixFull::new([3, 3], 0.0);
    for col in 0..3 {
        for row in 0..3 {
            density.data[row + 3 * col] = 2.0 * COEFF.iter().map(|c| c[row] * c[col]).sum::<f64>();
        }
    }
    let (direct_j, direct_k) = dense_reference(&density);
    scf.density_matrix[0] = density;
    // No MPI operator here: each CPU contraction uses its own RI subset.
    let local_cpu_j = scf.generate_vj_with_ri_v_sync(J_SCALE, &None);
    let local_cpu_k = scf.generate_vk_with_ri_v_cpu(K_SCALE, false, &None);
    eprintln!(
        "[dual-matrix] rank={} local_cpu_j={:?} local_cpu_k={:?}",
        op.rank, local_cpu_j[0].data, local_cpu_k[0].data
    );
    let cpu_j = reduce(&local_cpu_j[0].data, op);
    let cpu_k = reduce(&local_cpu_k[0].data, op);

    scf.try_enable_cuda_ri_k(0, 2, None, &mpi)?;
    let gpu_j = scf.try_generate_vj_with_ri_v_sync(J_SCALE, &mpi)?;
    let gpu_k = scf.try_generate_vk_with_ri_v(K_SCALE, false, &mpi)?;
    let gpu_check = (|| -> Result<()> {
        check("J", &gpu_j[0].data, &cpu_j, &direct_j, op.rank)?;
        check("K", &gpu_k[0].data, &cpu_k, &direct_k, op.rank)?;
        let cache = scf.cuda_ri_k.0.lock().unwrap();
        let state = cache.as_ref().context("missing RI cache")?;
        let kernel = &state
            .entry
            .as_ref()
            .context("missing RI cache entry")?
            .kernel;
        let expected = 6 * range.len() * std::mem::size_of::<f64>();
        ensure!(
            state.uploads == 1 && kernel.ri_upload_bytes() == expected,
            "unexpected RI upload"
        );
        eprintln!(
            "[dual-matrix] rank={} columns={}..{} upload_count={} ri_bytes={} reductions=2 packed_bytes={}",
            op.rank, range.start, range.end, state.uploads, kernel.ri_upload_bytes(),
            6 * std::mem::size_of::<f64>()
        );
        Ok(())
    })();
    agree(gpu_check, &mpi, "dual-GPU upper-triangle comparison")?;
    Ok(())
}
