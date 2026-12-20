//! Memory preflight for the opt-in distributed CUDA RI prototype.

/// Conservative accounting for the explicitly allocated RI work arrays, in bytes.
/// Includes replicated metric/factor/eigensolver workspace, packed-pair maps,
/// local shell-aligned RHS and temporary buffers, output and largest receive.
/// Library scratch, MPI internals and allocator overhead are outside this estimate.
pub fn estimate_bytes(nao: usize, naux: usize, pairs: usize, local_rows: usize,
                      local_aux: usize, max_rows: usize, max_shell_rows: usize, workers: usize) -> f64 {
    let (n, a, p, r, c, m) = (nao as f64, naux as f64, pairs as f64,
                                local_rows as f64, local_aux as f64, max_rows as f64);
    let metric = 8.0 * a * a;
    let maps = n * n + 2.0 * p;
    // The builder keeps the local raw matrix and all channel results alive until
    // the parallel shell loop finishes. Active shell integral workspaces are
    // bounded by four packed-shell blocks per worker (rectangular diagonal shells
    // can be nearly twice the corresponding packed shell). The solve can hold
    // three local blocks at once; use the larger phase, not their sum.
    let active = (4.0 * r).min(4.0 * max_shell_rows as f64 * workers.max(1) as f64);
    let row_buffers = (2.0 * r + active).max(3.0 * r) * a;
    let output_and_receive = p * c + m * c;
    8.0 * (metric + maps + row_buffers + output_and_receive)
}

pub fn fits(local_required: f64, process_available: f64,
            total_required: f64, shared_available: f64) -> bool {
    [local_required, process_available, total_required, shared_available]
        .iter().all(|x| x.is_finite() && *x >= 0.0)
        && local_required <= process_available && total_required <= shared_available
}

fn partition_supported(pairs: Option<usize>, nao: usize, naux: usize, ranks: usize) -> bool {
    ranks > 0 && pairs.map_or(false, |p| p >= ranks && nao > 0 && naux >= ranks)
}

/// All ranks must enter together. Treat every rank as sharing one host: this is
/// intentionally pessimistic on multi-node jobs but avoids overcommitting a node.
/// The caller must limit this to packed, non-RSH, non-ScaLAPACK CUDA MPI.
#[cfg(feature = "mpi")]
pub fn check_distributed(mol: &crate::molecule_io::Molecule, op: &crate::mpi_io::MPIOperator) {
    use crate::mpi_io::mpi_allreduce;
    use crate::utilities::memory_batch::{detect_available_memory_mb, detect_used_memory_mb};
    use mpi::collective::SystemOperation;
    let mib = 1024.0 * 1024.0;
    let nao = mol.num_basis;
    let naux = mol.num_auxbas;
    let pairs = nao.checked_add(1).and_then(|n| nao.checked_mul(n)).map(|n| n / 2);
    #[cfg(feature = "scalapack")]
    let distributed_metric = crate::mpi_io::j2c_distributed::use_distributed_j2c(
        &mol.ctrl.j2c_decomp, naux, op.size);
    #[cfg(not(feature = "scalapack"))]
    let distributed_metric = false;
    let valid = !mol.dfadef.is_rsh() && !distributed_metric
        && partition_supported(pairs, nao, naux, op.size)
        && mol.mpi_data.as_ref().map_or(false, |d| d.size == op.size && d.rank == op.rank)
        && !mol.cint_fdqc.is_empty();
    let mut all_valid = [0_i32];
    mpi_allreduce(&op.world, &[i32::from(valid)], &mut all_valid, &SystemOperation::min());
    assert!(all_valid[0] == 1, "MPI CUDA RI host preflight: unsupported RSH/ScaLAPACK path or invalid MPI partition inputs");
    let pairs = pairs.unwrap();
    let shared = detect_available_memory_mb() * mib;
    let process = mol.ctrl.max_memory
        .map(|m| (m - detect_used_memory_mb("proc")).max(0.0) * mib)
        .unwrap_or(shared);
    // distribute_rimatr_tasks itself builds the full AO pair maps.
    let map_bytes = 8.0 * ((nao as f64).powi(2) + 2.0 * pairs as f64);
    let mut map_total = [0.0];
    let mut shared_min = [0.0];
    let mut map_ok = [0_i32];
    mpi_allreduce(&op.world, &[map_bytes], &mut map_total, &SystemOperation::sum());
    mpi_allreduce(&op.world, &[shared], &mut shared_min, &SystemOperation::min());
    let local_map_ok = fits(map_bytes, process, map_total[0], shared_min[0]);
    #[cfg(feature = "dual-ri-acceptance")]
    if std::env::var_os("REST_TEST_HOST_PREFLIGHT").is_some() {
        eprintln!("[ri-jk-acceptance] host rank={} stage=partition-maps local_ok={local_map_ok} required_bytes={map_bytes:.0} process_available_bytes={process:.0}", op.rank);
    }
    mpi_allreduce(&op.world, &[i32::from(local_map_ok)], &mut map_ok, &SystemOperation::min());
    assert!(map_ok[0] == 1, "MPI CUDA RI host preflight: insufficient memory for partition maps");
    let mut distribution = mol.mpi_data.as_ref().unwrap().clone();
    distribution.distribute_rimatr_tasks(naux, nao, mol.cint_fdqc.clone());
    let rows = distribution.baspar.as_ref().unwrap();
    let aux = distribution.auxbas.as_ref().unwrap();
    let local = rows[op.rank].0.len();
    let max_rows = rows.iter().map(|x| x.0.len()).max().unwrap_or(0);
    let (_, first_shell, last_shell) = &rows[op.rank];
    let max_shell_rows = if local == 0 { 0 } else {
        (*first_shell..=*last_shell).map(|i| {
            let start = mol.cint_fdqc[i][0];
            let end = start + mol.cint_fdqc[i][1];
            end * (end + 1) / 2 - start * (start + 1) / 2
        }).max().unwrap_or(0)
    };
    let required = estimate_bytes(nao, naux, pairs, local, aux[op.rank].len(), max_rows,
                                  max_shell_rows, rayon::current_num_threads());
    let mut total = [0.0];
    let mut all_ok = [0_i32];
    mpi_allreduce(&op.world, &[required], &mut total, &SystemOperation::sum());
    mpi_allreduce(&op.world, &[i32::from(fits(required, process, total[0], shared_min[0]))],
                  &mut all_ok, &SystemOperation::min());
    eprintln!("MPI CUDA RI host preflight rank {}: rows={}, aux={}, estimated={:.1} MiB, process available={:.1} MiB, all-rank estimate={:.1} MiB, host available={:.1} MiB", op.rank, local, aux[op.rank].len(), required / mib, process / mib, total[0] / mib, shared_min[0] / mib);
    assert!(all_ok[0] == 1, "MPI CUDA RI host preflight: insufficient estimated host memory on at least one rank");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_rows_and_aux_columns_are_both_accounted() {
        let a = estimate_bytes(100, 200, 250, 120, 20, 150, 10, 2);
        let more_rows = estimate_bytes(100, 200, 250, 180, 20, 180, 10, 2);
        let more_cols = estimate_bytes(100, 200, 250, 120, 40, 150, 10, 2);
        assert!(a.is_finite() && a > 8.0 * 250.0 * 20.0);
        assert!(more_rows > a && more_cols > a);
    }

    #[test]
    fn shell_workspaces_are_bounded_by_rows_and_workers() {
        let one = estimate_bytes(100, 200, 250, 120, 20, 150, 10, 1);
        let many = estimate_bytes(100, 200, 250, 120, 20, 150, 10, 12);
        let capped = estimate_bytes(100, 200, 250, 120, 20, 150, 10, 80);
        assert!(one < many);
        assert_eq!(many, capped);
    }

    #[test]
    fn empty_aux_shard_is_rejected() {
        assert!(!partition_supported(Some(20), 5, 1, 2));
        assert!(partition_supported(Some(20), 5, 2, 2));
        assert!(!partition_supported(Some(1), 1, 2, 2));
        assert!(!partition_supported(None, 5, 2, 2));
    }

    #[test]
    fn process_and_shared_limits_are_independent() {
        assert!(fits(100.0, 100.0, 200.0, 200.0));
        assert!(fits(100.0, 101.0, 190.0, 200.0));
        assert!(!fits(100.0, 99.0, 190.0, 200.0));
        assert!(!fits(100.0, 101.0, 201.0, 200.0));
        assert!(!fits(f64::NAN, 101.0, 190.0, 200.0));
    }
}
