use std::fs::File;
use std::io::Write;
use crate::scf_io::{SCF};
use num::Integer;
use num_complex::Complex;
use rest_tensors::{MatrixFull};
use std::ffi::c_char;
use std::f64::consts::PI;
use rayon::prelude::*;
use approx::abs_diff_eq;
use std::collections::HashMap;
use std::collections::HashSet;
use crate::constants::BOHR;
use crate::geom_io::{GeomUnit,get_charge};
use crate::molecule_io::Molecule;
use hdf5::{self};
use rest_tensors::{RIFull};
use rest_libcint::rest_libcint_wrapper::{int1e_r, int1e_ipovlp};
//use rest_libcint::prelude::{int1e_r_sph,int1e_ipovlp_sph};
use serde::{Deserialize, Serialize};
use std::process::Command;
//use crate::initial_guess::ml_guess::find_current_python;

// Opt-in replacement path; all legacy routines below remain available.
#[path = "rrs_pbc_pair.rs"]
mod pair;

include!("rrs_pbc_upstream_spectrum.rs");

/// Return k points and spin-up energies. Legacy max_step inputs retain their
/// historical grid, while pair inputs use the same fractional mesh as the export.
pub fn rrs_pbc_new(scf: &SCF, index_map: HashMap<(i32, i32, i32), Vec<usize>>)
    -> (Vec<Vec<f64>>, Vec<Vec<f64>>)
{
    let geom = &scf.mol.geom;
    if geom.rrs_pbc_pair_cutoff.is_some() || geom.rrs_pbc_cell_layers.is_some() {
        let run = pair::calculate(scf)
            .unwrap_or_else(|error| panic!("RRS-PBC pair extraction: {error}"));
        let [alpha, _] = run.eigenvalues;
        (run.k_points, alpha)
    } else {
        legacy_rrs_pbc_new(scf, index_map)
    }
}

#[derive(Serialize)]
pub struct SpglibInput {
    lattice: Vec<Vec<f64>>,
    positions: Vec<Vec<f64>>,
    numbers: Vec<i32>,
    mesh: (i32, i32, i32),
    gamma_center: bool
}

#[derive(Deserialize, Debug)]
pub struct SpglibOutput {
    symmetry: String,
    grid: Vec<Vec<f64>>,        // fractional coordinates
    mapping: Vec<i32>,
    ir_grid: Vec<Vec<f64>>,     // fractional coordinates
    counts: Vec<i32>
}

pub fn gen_grid(lattice: Vec<Vec<f64>>, positions: Vec<Vec<f64>>, numbers: Vec<i32>, mesh: (i32,i32,i32), gamma_center: bool) -> Result<(SpglibOutput), Box<dyn std::error::Error>> {
    let project_root = std::env!("CARGO_MANIFEST_DIR");
    let file_path = std::path::Path::new(project_root).parent().unwrap().join(file!());
    let current_dir = file_path.parent().unwrap();
    let wrapper_path = current_dir
        .join("spglib_wrapper.py");

    let python_command = find_current_python().unwrap();

    let input = SpglibInput {
        lattice,
        positions,
        numbers,
        mesh,
        gamma_center
    };
    let input_json = serde_json::to_string(&input)?;
    let output = Command::new(python_command.as_str())
        .arg(wrapper_path.to_str().unwrap())
        .arg(&input_json)
        .output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("Python script failed: {}", stderr).into());
    }
    let stdout = String::from_utf8(output.stdout)?;
    let result: SpglibOutput = serde_json::from_str(&stdout)?;
    Ok(result)
}

pub fn get_dipole_and_momentum(scf_data: &SCF, index_map: HashMap<(i32,i32,i32),Vec<usize>>, unit_hamiltonian_size: usize) {
    // save dipole matrix and momentum matrix in hdf5 file
    let mol = &scf_data.mol;
    // handle dipole
    let nao = mol.num_basis;
    let mut cint = mol.initialize_cint(false);
    // tsr_int1e_r: [N,N,3] for x, y, z three directions
    let tsr_int1e_r = {
        let (out, shape) = cint.integral_s1::<int1e_r>(None);
        RIFull::from_vec(shape.try_into().unwrap(), out).unwrap()
    };
    // target: <0M|r|RN>, [unit_hamiltonian_size, unit_hamiltonian_size, 3]
    // and <0M|p|RN>
    // where R ~ num_unit
    // saved as RIFull for each unit
    let num_unit = index_map.len();
    // get hamiltonian_map and core_index
    let mut hamiltonian_map: HashMap<(i32,i32,i32),Vec<usize>> = HashMap::new();
    for (key,elem_index) in index_map {
        let mut hamiltonian_index: Vec<usize> = vec![];
        elem_index.iter().for_each(|elem| {
            let tmp = scf_data.mol.basis4elem[*elem].global_index.clone();
            for some in tmp.0..(tmp.0+tmp.1) {
                hamiltonian_index.push(some);
            };
        });
        hamiltonian_map.insert(key,hamiltonian_index); // hamiltonian_index contains the index
    };
    let core_index = hamiltonian_map.get(&(0,0,0)).unwrap();
    // start split
    let mut dipole_tensor = vec![RIFull::new([unit_hamiltonian_size,unit_hamiltonian_size,3], 0.0); num_unit];
    let mut lattice_vector = vec![vec![0 as i32; 3]; num_unit];
    // get dipole tensors and lattice vectors
    let entries: Vec<_> = hamiltonian_map.iter().collect();
    let results: Vec<(RIFull<f64>, Vec<i32>)> = entries
        .par_iter()
        .map(|(key, value)| {
            let mut tmp = RIFull::new([unit_hamiltonian_size, unit_hamiltonian_size, 3], 0.0);
            for (i, r_idx) in core_index.iter().enumerate() {
                for (j, c_idx) in value.iter().enumerate() {
                    tmp[[i, j, 0]] = tsr_int1e_r[[*r_idx, *c_idx, 0]];
                    tmp[[i, j, 1]] = tsr_int1e_r[[*r_idx, *c_idx, 1]];
                    tmp[[i, j, 2]] = tsr_int1e_r[[*r_idx, *c_idx, 2]];
                }
            }
            (tmp, vec![key.0, key.1, key.2])
        })
        .collect();
    for (idx, (tensor, lattice)) in results.into_iter().enumerate() {
        dipole_tensor[idx] = tensor;
        lattice_vector[idx] = lattice;
    }
    // save key(R), and dipole tensors
    // key(R) is saved as string, ex. "0_0_0"
    let file_name = scf_data.mol.geom.name.clone() + &String::from("_dipole")  + &String::from(".h5");
    let mut h5file = hdf5::File::create(&file_name).unwrap();
    // key and dipole
    lattice_vector.iter().zip(dipole_tensor.iter()).for_each(|(lattice, dipole)| {
        let string_lattice = format!("{}_{}_{}",lattice[0],lattice[1],lattice[2]);
        let tmp_dipole_ds = h5file.new_dataset::<f64>().shape(&[unit_hamiltonian_size*unit_hamiltonian_size*3]).create(string_lattice.as_str()).unwrap();
        let tmp_flat_dipole = &dipole.data;
        tmp_dipole_ds.write(&tmp_flat_dipole).unwrap();
    });

    // repeat with momentum
    let tsr_int1e_ipovlp = {
        let (out, shape) = cint.integral_s1::<int1e_ipovlp>(None);
        RIFull::from_vec(shape.try_into().unwrap(), out).unwrap()
    };
    let mut momentum_tensor = vec![RIFull::new([unit_hamiltonian_size,unit_hamiltonian_size,3], 0.0); num_unit];
    let mut lattice_vector = vec![vec![0 as i32; 3]; num_unit];
    let entries: Vec<_> = hamiltonian_map.iter().collect();
    let results: Vec<(RIFull<f64>, Vec<i32>)> = entries
        .par_iter()
        .map(|(key, value)| {
            let mut tmp = RIFull::new([unit_hamiltonian_size, unit_hamiltonian_size, 3], 0.0);
            for (i, r_idx) in core_index.iter().enumerate() {
                for (j, c_idx) in value.iter().enumerate() {
                    tmp[[i, j, 0]] = tsr_int1e_ipovlp[[*r_idx, *c_idx, 0]];
                    tmp[[i, j, 1]] = tsr_int1e_ipovlp[[*r_idx, *c_idx, 1]];
                    tmp[[i, j, 2]] = tsr_int1e_ipovlp[[*r_idx, *c_idx, 2]];
                }
            }
            (tmp, vec![key.0, key.1, key.2])
        })
        .collect();
    for (idx, (tensor, lattice)) in results.into_iter().enumerate() {
        momentum_tensor[idx] = tensor;
        lattice_vector[idx] = lattice;
    }
    // save key(R) ipovlp tensors
    // key(R) is saved as string, ex. "0_0_0"
    let file_name = scf_data.mol.geom.name.clone() + &String::from("_ipovlp")  + &String::from(".h5");
    let mut h5file = hdf5::File::create(&file_name).unwrap();
    // key and momentum
    lattice_vector.iter().zip(momentum_tensor.iter()).for_each(|(lattice, momentum)| {
        let string_lattice = format!("{}_{}_{}",lattice[0],lattice[1],lattice[2]);
        let tmp_momentum_ds = h5file.new_dataset::<f64>().shape(&[unit_hamiltonian_size*unit_hamiltonian_size*3]).create(string_lattice.as_str()).unwrap();
        let tmp_flat_momentum = &momentum.data;
        tmp_momentum_ds.write(&tmp_flat_momentum).unwrap();
    });
    println!("Dipole and ipovlp matrix has been stored.");
}

// ---------------------------------------------------------------------------
// Fourier overlap (Gaussian x plane wave) integrals, output as R-blocks.
//   F^K_R[mu,nu] = <0M| exp(-i K.r) |R N>,  K = q + G
// The integrals are evaluated analytically for Cartesian Gaussians in the
// libcint convention (same normalization as cartesian_gto_cint) and then
// transformed to the spherical basis with the c2s matrix (REST uses spherical
// GTOs).  Output: <name>_fourier.h5 with, for each K, per-R real/imag blocks
// [N_unit, N_unit] (column-major), plus the K-vector list.
// ---------------------------------------------------------------------------

fn fourier_binom(n: usize, k: usize) -> usize {
    if k > n { return 0; }
    let mut num = 1usize;
    let mut den = 1usize;
    for i in 0..k {
        num *= n - i;
        den *= i + 1;
    }
    num / den
}

fn fourier_double_fact(n: i32) -> f64 {
    if n <= 1 { return 1.0; }
    let mut v = 1.0;
    let mut x = n as f64;
    while x > 1.0 {
        v *= x;
        x -= 2.0;
    }
    v
}

// M_k = int_-inf^inf u^k exp(-p u^2) exp(-i K u) du
//     = sqrt(pi/p) exp(-K^2/(4p)) (-i/(2 sqrt(p)))^k H_k(K/(2 sqrt(p)))
fn fourier_moment(k: usize, p: f64, kx: f64) -> Complex<f64> {
    let sp = p.sqrt();
    let q = kx / (2.0 * sp);
    let herm = match k {
        0 => 1.0,
        1 => 2.0 * q,
        2 => 4.0 * q * q - 2.0,
        3 => 8.0 * q * q * q - 12.0 * q,
        4 => 16.0 * q * q * q * q - 48.0 * q * q + 12.0,
        _ => { panic!("fourier_moment: unsupported k = {:?}", k); }
    };
    let pref = (PI / p).sqrt() * (-(kx * kx) / (4.0 * p)).exp();
    let fac = Complex::new(0.0, -1.0 / (2.0 * sp));
    fac.powi(k as i32) * (pref * herm)
}

// one Cartesian component:
//   int (x-Ax)^lxa (x-Bx)^lxb exp(-a(x-Ax)^2) exp(-b(x-Bx)^2) exp(-i Kx x) dx
fn fourier_1d(lxa: usize, lxb: usize, alpha: f64, beta: f64, ax: f64, bx: f64, kx: f64) -> Complex<f64> {
    let p = alpha + beta;
    let xp = (alpha * ax + beta * bx) / p;
    let sab = (-((alpha * beta / p) * (ax - bx) * (ax - bx))).exp();
    let mut acc = Complex::new(0.0, 0.0);
    for ka in 0..=lxa {
        for kb in 0..=lxb {
            let ba = fourier_binom(lxa, ka) as f64;
            let bb = fourier_binom(lxb, kb) as f64;
            let ta = (xp - ax).powi((lxa - ka) as i32);
            let tb = (xp - bx).powi((lxb - kb) as i32);
            let m = fourier_moment(ka + kb, p, kx);
            acc += Complex::new(ba * bb * ta * tb, 0.0) * m;
        }
    }
    acc * sab * Complex::new(0.0, -(kx * xp)).exp()
}

// libcint Cartesian component order for a shell with angular momentum l
fn fourier_cart_components(l: usize) -> Vec<(usize, usize, usize)> {
    let mut v = vec![];
    for lx in (0..=l).rev() {
        let rl = l - lx;
        for ly in (0..=rl).rev() {
            let lz = rl - ly;
            v.push((lx, ly, lz));
        }
    }
    v
}

// Cartesian primitive used in the raw Fourier integrals: x^lx y^ly z^lz e^{-a r^2}.
// No normalization factor here -- the basis functions are normalized by their
// own K=0 self-overlap afterwards (see func_norm below), which is how the
// libcint-contracted spherical functions acquire unit norm.
fn fourier_prim_norm(_alpha: f64, _l: usize, _lx: usize, _ly: usize, _lz: usize) -> f64 {
    1.0
}

struct FouShell {
    center: [f64; 3],
    l: usize,
    exponents: Vec<f64>,
    coeffs: Vec<f64>,
    func_start: usize,
}

fn fourier_prim_pair(alpha: f64, la: usize, comp_a: (usize,usize,usize), ca: [f64;3],
                     beta: f64, lb: usize, comp_b: (usize,usize,usize), cb: [f64;3],
                     kvec: [f64;3]) -> Complex<f64> {
    let na = fourier_prim_norm(alpha, la, comp_a.0, comp_a.1, comp_a.2);
    let nb = fourier_prim_norm(beta, lb, comp_b.0, comp_b.1, comp_b.2);
    let ix = fourier_1d(comp_a.0, comp_b.0, alpha, beta, ca[0], cb[0], kvec[0]);
    let iy = fourier_1d(comp_a.1, comp_b.1, alpha, beta, ca[1], cb[1], kvec[1]);
    let iz = fourier_1d(comp_a.2, comp_b.2, alpha, beta, ca[2], cb[2], kvec[2]);
    ix * iy * iz * (na * nb)
}

// Fourier overlap block [ns_a, ns_b] (spherical) between two shells
fn fourier_shell_pair(a: &FouShell, b: &FouShell, kvec: [f64;3]) -> Vec<Complex<f64>> {
    let comp_a = fourier_cart_components(a.l);
    let comp_b = fourier_cart_components(b.l);
    let nc_a = comp_a.len();
    let nc_b = comp_b.len();
    let ns_a = 2 * a.l + 1;
    let ns_b = 2 * b.l + 1;
    let mut o_cart = vec![Complex::new(0.0, 0.0); nc_a * nc_b];
    for (i, pa) in a.exponents.iter().enumerate() {
        for (j, pb) in b.exponents.iter().enumerate() {
            let wa = a.coeffs[i];
            let wb = b.coeffs[j];
            for (ca_idx, ca_comp) in comp_a.iter().enumerate() {
                for (cb_idx, cb_comp) in comp_b.iter().enumerate() {
                    let val = fourier_prim_pair(*pa, a.l, *ca_comp, a.center,
                                                *pb, b.l, *cb_comp, b.center, kvec);
                    o_cart[ca_idx + cb_idx * nc_a] += Complex::new(wa * wb, 0.0) * val;
                }
            }
        }
    }
    // spherical block = c2s_a^T . o_cart . c2s_b
    let c2s_a = crate::constants::c2s::c2s_matrix(a.l);
    let c2s_b = crate::constants::c2s::c2s_matrix(b.l);
    let mut o_sph = vec![Complex::new(0.0, 0.0); ns_a * ns_b];
    for mu in 0..ns_a {
        for nu in 0..ns_b {
            let mut acc = Complex::new(0.0, 0.0);
            for ca_idx in 0..nc_a {
                for cb_idx in 0..nc_b {
                    let ca = c2s_a.data[ca_idx + mu * nc_a];
                    let cb = c2s_b.data[cb_idx + nu * nc_b];
                    acc += Complex::new(ca * cb, 0.0) * o_cart[ca_idx + cb_idx * nc_a];
                }
            }
            o_sph[mu + nu * ns_a] = acc;
        }
    }
    o_sph
}

fn fourier_build_shells(scf: &SCF) -> Vec<FouShell> {
    let atm = &scf.mol.cint_atm;
    let bas = &scf.mol.cint_bas;
    let env = &scf.mol.cint_env;
    let mut shells = vec![];
    let mut func_start = 0usize;
    for ib in bas {
        let atom = ib[0] as usize;
        let l = ib[1] as usize;
        let nprim = ib[2] as usize;
        let nctr = ib[3] as usize;
        let ptr_exp = ib[5] as usize;
        let ptr_coeff = ib[6] as usize;
        let ptr_coord = atm[atom][1] as usize;
        let center = [env[ptr_coord], env[ptr_coord + 1], env[ptr_coord + 2]];
        let exponents = env[ptr_exp..ptr_exp + nprim].to_vec();
        let ns = 2 * l + 1;
        for k in 0..nctr {
            let coeffs = env[ptr_coeff + k * nprim..ptr_coeff + (k + 1) * nprim].to_vec();
            shells.push(FouShell { center, l, exponents: exponents.clone(), coeffs, func_start });
            func_start += ns;
        }
    }
    shells
}

fn fourier_generate_k_vectors(mol: &Molecule, g_cut: i32,
                              q_vectors: &[Vec<f64>],
                              extra: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    // returns (K vectors, q vectors).  For each q (including the zero vector,
    // appended automatically) the K set is { q + G : G in the reciprocal-lattice
    // cutoff }.
    let pbc_dim = mol.geom.pbc_dim;
    let factor = match mol.geom.unit {
        GeomUnit::Angstrom => BOHR,
        GeomUnit::Bohr => 1.0,
    };
    let v = &mol.geom.rrs_pbc_vec.data;
    let mut a = vec![vec![0.0; 3]; 3];
    for i in 0..pbc_dim {
        for j in 0..3 { a[i][j] = v[i * 3 + j] / factor; }
    }
    if pbc_dim == 1 {
        a[1] = vec![-a[0][1], a[0][0], a[0][2]];
        a[2] = cross_product(&a[0], &a[1]);
    } else if pbc_dim == 2 {
        a[2] = cross_product(&a[0], &a[1]);
    }
    let vol = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    let b1 = cross_product(&a[1], &a[2]);
    let b2 = cross_product(&a[2], &a[0]);
    let b3 = cross_product(&a[0], &a[1]);
    let b = [b1, b2, b3];
    // build the G set (q = 0)
    let mut gset: Vec<Vec<f64>> = vec![];
    let mut add_g = |g: Vec<f64>| {
        if !gset.iter().any(|x| (0..3).all(|i| (x[i] - g[i]).abs() < 1e-8)) {
            gset.push(g);
        }
    };
    let ranges: [Vec<i32>; 3] = [
        if pbc_dim >= 1 { (-g_cut..=g_cut).collect() } else { vec![0] },
        if pbc_dim >= 2 { (-g_cut..=g_cut).collect() } else { vec![0] },
        if pbc_dim >= 3 { (-g_cut..=g_cut).collect() } else { vec![0] },
    ];
    for &n1 in &ranges[0] {
        for &n2 in &ranges[1] {
            for &n3 in &ranges[2] {
                let g = vec![
                    2.0 * PI / vol * (n1 as f64 * b[0][0] + n2 as f64 * b[1][0] + n3 as f64 * b[2][0]),
                    2.0 * PI / vol * (n1 as f64 * b[0][1] + n2 as f64 * b[1][1] + n3 as f64 * b[2][1]),
                    2.0 * PI / vol * (n1 as f64 * b[0][2] + n2 as f64 * b[1][2] + n3 as f64 * b[2][2]),
                ];
                add_g(g);
            }
        }
    }
    // collect the q vectors (zero vector first, then the requested ones; if none
    // are requested, add a small finite q along the first reciprocal vector so
    // that the dielectric matrix is computed away from the singular q -> 0 head)
    let mut qs: Vec<Vec<f64>> = vec![vec![0.0, 0.0, 0.0]];
    for q in q_vectors {
        if !qs.iter().any(|x| (0..3).all(|i| (x[i] - q[i]).abs() < 1e-8)) {
            qs.push(q.clone());
        }
    }
    if qs.len() == 1 {
        qs.push(vec![0.05 * 2.0 * PI / vol * b[0][0],
                     0.05 * 2.0 * PI / vol * b[0][1],
                     0.05 * 2.0 * PI / vol * b[0][2]]);
    }
    let mut ks: Vec<Vec<f64>> = vec![];
    let mut add = |k: Vec<f64>| {
        if !ks.iter().any(|x| (0..3).all(|i| (x[i] - k[i]).abs() < 1e-8)) {
            ks.push(k);
        }
    };
    for q in &qs {
        for g in &gset {
            add(vec![q[0] + g[0], q[1] + g[1], q[2] + g[2]]);
        }
    }
    for k in extra { add(k.clone()); }
    (ks, qs)
}

/// Compute the Gaussian x plane-wave overlap R-blocks and store them in
/// `<name>_fourier.h5`.  `g_cut` controls the reciprocal-lattice cutoff; for
/// each q in `q_vectors` (plus q = 0) the K set {q + G} is stored.
pub fn get_fourier_overlap(scf_data: &SCF,
                           index_map: HashMap<(i32,i32,i32),Vec<usize>>,
                           unit_hamiltonian_size: usize,
                           g_cut: i32,
                           q_vectors: &[Vec<f64>]) {
    let mol = &scf_data.mol;
    let shells = fourier_build_shells(scf_data);
    let num_basis = mol.num_basis;
    let shell_total = shells.last().map(|s| s.func_start + 2 * s.l + 1).unwrap_or(0);
    assert_eq!(shell_total, num_basis, "fourier: shell function count mismatch");

    // hamiltonian_map and core_index (same as get_dipole_and_momentum)
    let mut hamiltonian_map: HashMap<(i32,i32,i32),Vec<usize>> = HashMap::new();
    for (key, elem_index) in index_map {
        let mut hamiltonian_index: Vec<usize> = vec![];
        elem_index.iter().for_each(|elem| {
            let tmp = mol.basis4elem[*elem].global_index.clone();
            for some in tmp.0..(tmp.0 + tmp.1) {
                hamiltonian_index.push(some);
            };
        });
        hamiltonian_map.insert(key, hamiltonian_index);
    }
    let core_index = hamiltonian_map.get(&(0,0,0)).unwrap().clone();
    assert_eq!(core_index.len(), unit_hamiltonian_size);
    let core_set: HashSet<usize> = core_index.iter().cloned().collect();
    let unit_func_to_local: HashMap<usize, usize> =
        core_index.iter().enumerate().map(|(i, f)| (*f, i)).collect();
    // unit-cell shells (shells whose function range intersects the unit cell)
    let unit_shells: Vec<usize> = shells.iter().enumerate()
        .filter(|(_, s)| (s.func_start..s.func_start + 2 * s.l + 1).any(|f| core_set.contains(&f)))
        .map(|(i, _)| i)
        .collect();

    // per-function normalization: 1/sqrt( <phi|phi> ) from the raw K=0 self-overlap.
    // A Gaussian's self-overlap does not depend on its center, so the same factor
    // applies to every translated copy of a unit-cell function.
    let mut func_norm = vec![0.0f64; num_basis];
    for s in &shells {
        let self_block = fourier_shell_pair(s, s, [0.0, 0.0, 0.0]);
        let ns = 2 * s.l + 1;
        for comp in 0..ns {
            let self_ovlp = self_block[comp + comp * ns].re;
            func_norm[s.func_start + comp] = 1.0 / self_ovlp.sqrt();
        }
    }

    let (k_vectors, q_vectors) = fourier_generate_k_vectors(mol, g_cut, q_vectors, &[]);
    let n_k = k_vectors.len();
    let n_q = q_vectors.len();
    let file_name = mol.geom.name.clone() + &String::from("_fourier.h5");
    let mut h5file = hdf5::File::create(&file_name).unwrap();
    let k_ds = h5file.new_dataset::<f64>().shape(&[n_k * 3]).create("k_vectors").unwrap();
    let flat_k: Vec<f64> = k_vectors.iter().flatten().copied().collect();
    k_ds.write(&flat_k).unwrap();
    let q_ds = h5file.new_dataset::<f64>().shape(&[n_q * 3]).create("q_vectors").unwrap();
    let flat_q: Vec<f64> = q_vectors.iter().flatten().copied().collect();
    q_ds.write(&flat_q).unwrap();

    let ovlp = scf_data.ovlp.to_matrixfull().unwrap();
    for (ki, kvec) in k_vectors.iter().enumerate() {
        let is_zero_k = kvec.iter().all(|x| x.abs() < 1e-8);
        // O[mu_local, n_global] for mu in the unit cell, n in the full supercell
        let mut o_full = vec![Complex::new(0.0, 0.0); unit_hamiltonian_size * num_basis];
        for &si in &unit_shells {
            let sa = &shells[si];
            for sb in shells.iter() {
                let block = fourier_shell_pair(sa, sb, [kvec[0], kvec[1], kvec[2]]);
                for (ma, m) in (sa.func_start..sa.func_start + 2 * sa.l + 1).enumerate() {
                    if !core_set.contains(&m) { continue; }
                    let row = unit_func_to_local[&m];
                    let nmu = func_norm[m];
                    for (nb, n) in (sb.func_start..sb.func_start + 2 * sb.l + 1).enumerate() {
                        let val = block[ma + nb * (2 * sa.l + 1)] * nmu * func_norm[n];
                        o_full[row + n * unit_hamiltonian_size] = val;
                    }
                }
            }
        }
        for (r_key, cols) in &hamiltonian_map {
            let mut rblock_real = vec![0.0; unit_hamiltonian_size * unit_hamiltonian_size];
            let mut rblock_imag = vec![0.0; unit_hamiltonian_size * unit_hamiltonian_size];
            for (row, _) in core_index.iter().enumerate() {
                for (col_local, n) in cols.iter().enumerate() {
                    let val = o_full[row + n * unit_hamiltonian_size];
                    rblock_real[row + col_local * unit_hamiltonian_size] = val.re;
                    rblock_imag[row + col_local * unit_hamiltonian_size] = val.im;
                }
            }
            let prefix = format!("K{}_{}_{}_{}", ki, r_key.0, r_key.1, r_key.2);
            let ds = h5file.new_dataset::<f64>()
                .shape(&[unit_hamiltonian_size * unit_hamiltonian_size])
                .create(format!("{}_real", prefix).as_str()).unwrap();
            ds.write(&rblock_real).unwrap();
            let ds = h5file.new_dataset::<f64>()
                .shape(&[unit_hamiltonian_size * unit_hamiltonian_size])
                .create(format!("{}_imag", prefix).as_str()).unwrap();
            ds.write(&rblock_imag).unwrap();
        }
        if is_zero_k {
            // self-check: the K=0, R=0 block must equal the unit-cell block of
            // the (spherical) overlap matrix used by REST
            let cols0 = hamiltonian_map.get(&(0,0,0)).unwrap();
            let mut max_dev = 0.0f64;
            for (row, r) in core_index.iter().enumerate() {
                for (col_local, c) in cols0.iter().enumerate() {
                    let val = o_full[row + c * unit_hamiltonian_size];
                    let ref_val = ovlp.data[*r + *c * num_basis];
                    max_dev = max_dev.max((val.re - ref_val).abs()).max(val.im.abs());
                }
            }
            println!("Fourier overlap self-check (K=0, R=0 vs scf.ovlp): max deviation = {:e}", max_dev);
        }
    }
    println!("Fourier overlap matrices ({} K vectors) are successfully saved in {}",&n_k,&file_name);
}

//TODO: add open-shell
pub fn rrs_pbc_output(scf_data: &SCF, unit_cell_elem: Vec<String>, index_map: HashMap<(i32,i32,i32),Vec<usize>>) {
    if scf_data.mol.geom.rrs_pbc_pair_cutoff.is_some() || scf_data.mol.geom.rrs_pbc_cell_layers.is_some() {
        pair::output(scf_data).unwrap_or_else(|error| panic!("RRS-PBC pair extraction: {error}"));
        return;
    }
    // The original CLI exposes a single spin channel and a spectrum only.
    // The extended writer handles explicit exports and open-shell results.
    let mol = &scf_data.mol;
    if !mol.ctrl.pbc_max_step_extended && mol.spin_channel == 1
        && !mol.ctrl.spin_polarization && (mol.ctrl.spin - 1.0).abs() <= 1.0e-6
    {
        legacy_rrs_pbc_output(scf_data, unit_cell_elem, index_map);
        return;
    }
    println!("RRS-PBC method invoked");
    let (k_points, ir_k_points, mapping, eigenvalues, vr, fold_fock, fold_ovlp, lattice, positions, nbands)= rrs_pbc_new_detailed(&scf_data,index_map.clone());
    // get unit_hamiltonian_size
    let unit_hamiltonian_size = eigenvalues[0][0].len();
    let num_ir_k_points = ir_k_points.len();
    let num_k_points = k_points.len();
    get_dipole_and_momentum(&scf_data,index_map.clone(),unit_hamiltonian_size);
    if scf_data.mol.ctrl.save_pbc_matrix {
        // Fourier overlap R-blocks (K = q + G) for the full dielectric matrix.
        // g_cut = 1 gives the first shell of reciprocal-lattice vectors; a small
        // finite q is included so the dielectric matrix is computed away from the
        // singular q -> 0 head.
        let g_cut = 1;
        let q_vectors: Vec<Vec<f64>> = vec![];
        get_fourier_overlap(&scf_data,index_map.clone(),unit_hamiltonian_size,g_cut,&q_vectors);
    }

    // treat ir_k_points to k_points
    let mut full_eigenvalues = [vec![],vec![]];
    // get map from mapping to ir_k_points
    let mut mapping_copy = mapping.clone();
    mapping_copy.sort();
    mapping_copy.dedup();
    assert_eq!(num_ir_k_points,mapping_copy.len());
    let mapping_to_ir: HashMap<i32, i32> = mapping_copy
        .iter()
        .enumerate()
        .map(|(idx, &val)| (val, idx as i32))
        .collect();
    // number of physical bands for each full k-point (same for both spins)
    let mut full_nbands: Vec<usize> = vec![0;num_k_points];
    full_nbands.par_iter_mut()
        .zip(mapping.par_iter())
        .for_each(|(nb, m)| {
            let ir_idx = mapping_to_ir.get(m).unwrap();
            *nb = nbands[*ir_idx as usize] as usize;
        });
    for ispin in 0..scf_data.mol.spin_channel {
        let mut tmp_eigenvalues = vec![vec![0.0;unit_hamiltonian_size];num_k_points];
        tmp_eigenvalues.par_iter_mut()
            .zip(mapping.par_iter())
            .for_each(|(eig, m)| {
                let ir_idx = mapping_to_ir.get(m).unwrap();
                let ir_idx = *ir_idx as usize;
                *eig = eigenvalues[ispin][ir_idx].clone();
            });
        full_eigenvalues[ispin] = tmp_eigenvalues;
    }
    let charge_vec = get_charge(&unit_cell_elem);
    let mut cell_charge = 0.0;
    charge_vec.iter().for_each(|c| { cell_charge += c});
    // add charge outside (per unit cell)
    let cell_charge_outside = scf_data.mol.ctrl.charge / (fold_ovlp.len() as f64);
    cell_charge += cell_charge_outside;
    println!("RRS-PBC complete");
    if !&scf_data.mol.ctrl.save_pbc_eigenval {
        println!("RRS-PBC dimension: {:?}",scf_data.mol.geom.pbc_dim);
        println!("Unit Cell: {:?}",unit_cell_elem);
        println!("Cell nelec: {:?}",(cell_charge) as usize);
        println!("Cell spin-channel: {:?}",scf_data.mol.spin_channel);
        println!("Lattice: {:?}",lattice);
        println!("Unit cell positions: {:?}",positions);
        println!("Physical bands: {:?}",nbands);
        if scf_data.mol.spin_channel == 1 {
            k_points.par_iter().zip(full_eigenvalues[0].par_iter()).enumerate().for_each(|(ki,(k,res))| {
                println!("k = {:?}",k);
                println!("Orbital energy = {:?}",&res[0..full_nbands[ki]]);
            });
        } else {
            k_points.par_iter().zip(full_eigenvalues[0].par_iter()).zip(full_eigenvalues[1].par_iter()).enumerate().for_each(|(ki,((k,res1),res2))| {
                println!("k = {:?}",k);
                println!("Orbital energy alpha = {:?}",&res1[0..full_nbands[ki]]);
                println!("Orbital energy beta = {:?}",&res2[0..full_nbands[ki]]);
            });
        }
        println!("Mapping of k points: {:?}",mapping);
    } else {
        let file_name = scf_data.mol.ctrl.pbc_eigenval.clone()
            .unwrap_or_else(|| format!("{}.eigenval", scf_data.mol.geom.name));
        let mut file = File::create(file_name).unwrap();
        writeln!(&mut file,"RRS-PBC dimension: {:?}",scf_data.mol.geom.pbc_dim);
        writeln!(&mut file,"Unit Cell: {:?}",unit_cell_elem);
        writeln!(&mut file,"Cell nelec: {:?}",(cell_charge) as usize);
        writeln!(&mut file,"Cell spin-channel: {:?}",scf_data.mol.spin_channel);
        writeln!(&mut file,"Lattice: {:?}",lattice);
        writeln!(&mut file,"Unit cell positions: {:?}",positions);
        writeln!(&mut file,"Physical bands: {:?}",nbands);
        if scf_data.mol.spin_channel == 1 {
            let result: Vec<String> = k_points.par_iter()
                .zip(full_eigenvalues[0].par_iter())
                .enumerate()
                .map(|(ki,(a_val,b_val))| format!("k = {:?}\nOrbital energy = {:?}\n",a_val,&b_val[0..full_nbands[ki]]))
                .collect();
            let result_string = result.join("");
            writeln!(&mut file,"{}",result_string);
        } else {
            let result: Vec<String> = k_points.par_iter()
                .zip(full_eigenvalues[0].par_iter())
                .zip(full_eigenvalues[1].par_iter())
                .enumerate()
                .map(|(ki,((a_val,b_val),c_val))| format!("k = {:?}\nOrbital energy alpha = {:?}\nOrbital energy beta = {:?}\n",a_val,&b_val[0..full_nbands[ki]],&c_val[0..full_nbands[ki]]))
                .collect();
            let result_string = result.join("");
            writeln!(&mut file,"{}",result_string);
        }
        let extra_str = format!("Mapping of k points: {:?}",mapping);
        writeln!(&mut file,"{}",extra_str);
    };
    // print homo-lumo gap and hoco-luco gap only for closed shell
    if scf_data.mol.spin_channel == 1 {
        let mut hoco_luco_gap = vec![0.0;num_ir_k_points];
        hoco_luco_gap.iter_mut().zip(eigenvalues[0].iter()).for_each(|(h,p)| {
            *h = (p[(cell_charge/2.0) as usize] - p[(cell_charge/2.0) as usize - 1])*27.2113863;
        });
        let min_hlcg = hoco_luco_gap.iter().filter(|&&x| !x.is_nan()).min_by(|a, b| a.partial_cmp(b).unwrap());
        match min_hlcg {
            Some(min_gap) => println!("HOCO-LUCO gap: {:?} eV",min_gap),
            None => println!("HOCO-LUCO gap: not available (all gaps are NaN)"),
        }
        let elec = scf_data.mol.num_elec[0];
        let hlg = (scf_data.eigenvalues[0][(elec/2.0) as usize] - scf_data.eigenvalues[0][(elec/2.0) as usize - 1])*27.2113863;
        println!("HOMO-LUMO gap: {:?} eV",hlg);
    }
    // save fold_fock, vr and energy
    // note that fold_ovlp will not be stored
    // ir_k_points only
    if scf_data.mol.ctrl.save_pbc_matrix {
        if scf_data.mol.spin_channel == 1 {
            let file_name = scf_data.mol.geom.name.clone() + &String::from("_matrix.h5");
            let size_of_matrix = unit_hamiltonian_size * unit_hamiltonian_size;
            // save fold_fock
            let mut h5file = hdf5::File::create(&file_name).unwrap();
            for (lattice, value) in fold_fock {
                let string_lattice = format!("{}_{}_{}",lattice.0,lattice.1,lattice.2);
                let tmp_fock_ds = h5file.new_dataset::<f64>().shape(&[size_of_matrix]).create(string_lattice.as_str()).unwrap();
                let tmp_flat_fock = &value[0];
                tmp_fock_ds.write(&tmp_flat_fock).unwrap();
            }
            // save fold_ovlp (overlap R-blocks) for the generalized eigenvalue
            // problem H(k) c = eps S(k) c used by the Python analysis tools
            for (lattice, value) in fold_ovlp {
                let string_lattice = format!("ovlp_{}_{}_{}",lattice.0,lattice.1,lattice.2);
                let tmp_ds = h5file.new_dataset::<f64>().shape(&[size_of_matrix]).create(string_lattice.as_str()).unwrap();
                tmp_ds.write(&value).unwrap();
            }
            let mut vr_real = vec![vec![0.0;size_of_matrix];num_ir_k_points];
            let mut vr_imaginary = vec![vec![0.0;size_of_matrix];num_ir_k_points];
            vr[0].par_iter()
                .zip(vr_real.par_iter_mut())
                .zip(vr_imaginary.par_iter_mut())
                .for_each(|((v,vre),vim)| {
                    v.par_iter().zip(vre.par_iter_mut()).zip(vim.par_iter_mut()).for_each(|((vv,vrr),vii)| {
                        *vrr = vv.re.clone();
                        *vii = vv.im.clone();
                    });
                });
            //save k_points, ir_k_points and mapping
            let idx_ds = h5file.new_dataset::<f64>().shape(&[num_k_points*3]).create("k_points").unwrap();
            let flat_k: Vec<f64> = k_points.iter().flatten().copied().collect();
            idx_ds.write(&flat_k).unwrap();
            let ir_idx_ds = h5file.new_dataset::<f64>().shape(&[num_ir_k_points*3]).create("ir_k_points").unwrap();
            let flat_ir_k: Vec<f64> = ir_k_points.iter().flatten().copied().collect();
            ir_idx_ds.write(&flat_ir_k).unwrap();
            let mapping_ds = h5file.new_dataset::<i32>().shape(&[num_k_points]).create("mapping").unwrap();
            mapping_ds.write(&mapping).unwrap();
            let nbands_ds = h5file.new_dataset::<i32>().shape(&[num_ir_k_points]).create("nbands").unwrap();
            nbands_ds.write(&nbands).unwrap();
            //save matrix
            let matrix_ds = h5file.new_dataset::<f64>().shape(&[num_ir_k_points*size_of_matrix]).create("vr_real").unwrap();
            let flat_vr_real: Vec<f64> = vr_real.into_iter().flatten().collect();
            matrix_ds.write(&flat_vr_real).unwrap();

            let matrix_ds = h5file.new_dataset::<f64>().shape(&[num_ir_k_points*size_of_matrix]).create("vr_imaginary").unwrap();
            let flat_vr_imaginary: Vec<f64> = vr_imaginary.into_iter().flatten().collect();
            matrix_ds.write(&flat_vr_imaginary).unwrap();

            //save energy
            let matrix_ds = h5file.new_dataset::<f64>().shape(&[num_ir_k_points*unit_hamiltonian_size]).create("energy").unwrap();
            let flat_energy: Vec<f64> = eigenvalues[0].clone().into_iter().flatten().collect();
            matrix_ds.write(&flat_energy).unwrap();
            println!("Matrix from RRS-PBC are successfully saved in {}",&file_name);
        } else {
            let file_name = scf_data.mol.geom.name.clone() + &String::from("_matrix.h5");
            let size_of_matrix = unit_hamiltonian_size * unit_hamiltonian_size;
            // save fold_fock
            let mut h5file = hdf5::File::create(&file_name).unwrap();
            for (lattice, value) in fold_fock {
                for ispin in 0..2 {
                    let string_lattice = format!("{}_{}_{}_{}",lattice.0,lattice.1,lattice.2,ispin);
                    let tmp_fock_ds = h5file.new_dataset::<f64>().shape(&[size_of_matrix]).create(string_lattice.as_str()).unwrap();
                    let tmp_flat_fock = &value[ispin];
                    tmp_fock_ds.write(&tmp_flat_fock).unwrap();
                }
            }
            // save fold_ovlp (overlap R-blocks) for the generalized eigenvalue
            // problem H(k) c = eps S(k) c used by the Python analysis tools
            // (the overlap is identical for both spins)
            for (lattice, value) in fold_ovlp {
                let string_lattice = format!("ovlp_{}_{}_{}",lattice.0,lattice.1,lattice.2);
                let tmp_ds = h5file.new_dataset::<f64>().shape(&[size_of_matrix]).create(string_lattice.as_str()).unwrap();
                tmp_ds.write(&value).unwrap();
            }
            //save k_points, ir_k_points and mapping
            let idx_ds = h5file.new_dataset::<f64>().shape(&[num_k_points*3]).create("k_points").unwrap();
            let flat_k: Vec<f64> = k_points.iter().flatten().copied().collect();
            idx_ds.write(&flat_k).unwrap();
            let ir_idx_ds = h5file.new_dataset::<f64>().shape(&[num_ir_k_points*3]).create("ir_k_points").unwrap();
            let flat_ir_k: Vec<f64> = ir_k_points.iter().flatten().copied().collect();
            ir_idx_ds.write(&flat_ir_k).unwrap();
            let mapping_ds = h5file.new_dataset::<i32>().shape(&[num_k_points]).create("mapping").unwrap();
            mapping_ds.write(&mapping).unwrap();
            let nbands_ds = h5file.new_dataset::<i32>().shape(&[num_ir_k_points]).create("nbands").unwrap();
            nbands_ds.write(&nbands).unwrap();
            //save matrix
            for ispin in 0..2 {
                let mut vr_real = vec![vec![0.0;size_of_matrix];num_ir_k_points];
                let mut vr_imaginary = vec![vec![0.0;size_of_matrix];num_ir_k_points];
                vr[ispin].par_iter()
                    .zip(vr_real.par_iter_mut())
                    .zip(vr_imaginary.par_iter_mut())
                    .for_each(|((v,vre),vim)| {
                        v.par_iter().zip(vre.par_iter_mut()).zip(vim.par_iter_mut()).for_each(|((vv,vrr),vii)| {
                            *vrr = vv.re.clone();
                            *vii = vv.im.clone();
                        });
                    });

                let matrix_ds = h5file.new_dataset::<f64>().shape(&[num_ir_k_points*size_of_matrix]).create(format!("vr_real_{}",ispin).as_str()).unwrap();
                let flat_vr_real: Vec<f64> = vr_real.into_iter().flatten().collect();
                matrix_ds.write(&flat_vr_real).unwrap();

                let matrix_ds = h5file.new_dataset::<f64>().shape(&[num_ir_k_points*size_of_matrix]).create(format!("vr_imaginary_{}",ispin).as_str()).unwrap();
                let flat_vr_imaginary: Vec<f64> = vr_imaginary.into_iter().flatten().collect();
                matrix_ds.write(&flat_vr_imaginary).unwrap();

                //save energy
                let matrix_ds = h5file.new_dataset::<f64>().shape(&[num_ir_k_points*unit_hamiltonian_size]).create(format!("energy_{}",ispin).as_str()).unwrap();
                let flat_energy: Vec<f64> = eigenvalues[ispin].clone().into_iter().flatten().collect();
                matrix_ds.write(&flat_energy).unwrap();
            }
            println!("Matrix from RRS-PBC are successfully saved in {}",&file_name);
        }
    };
}

pub fn rrs_pbc_check(mol: &Molecule) {
    if mol.geom.rrs_pbc_pair_cutoff.is_some() || mol.geom.rrs_pbc_cell_layers.is_some() {
        pair::check(mol).unwrap_or_else(|error| panic!("RRS-PBC pair input: {error}"));
        return;
    }
    // a basic check for RRS-PBC
    // the spin / charge check will be done after rrs_pbc_match
//    let spin = mol.ctrl.spin;
//    if !(abs_diff_eq!(spin,1.0,epsilon=1e-6)) {
//        panic!("Error: RRS-PBC is only supported for closed-shell systems currently.");
//    }
    let rrs_pbc_dim = mol.geom.pbc_dim;
    let pbc_vec_dim = mol.geom.rrs_pbc_vec.data.len();
    if pbc_vec_dim < (rrs_pbc_dim * (3 as usize)) {
        panic!("RRS-PBC vector does not match PBC dimension! Find vector length = {:?} and dimension = {:?}.",pbc_vec_dim,rrs_pbc_dim);
    }
    if pbc_vec_dim > (rrs_pbc_dim * (3 as usize)) {
        println!("Warning: RRS-PBC vector is too long.");
    }
    let step_len = mol.geom.max_step.len();
    let k_points_len = mol.geom.k_points.len();
    if step_len < rrs_pbc_dim {
        panic!("Max step vector does not match PBC dimension! Find vector length = {:?} and dimension = {:?}.",step_len,rrs_pbc_dim);
    }
    if step_len > rrs_pbc_dim {
        println!("Warning: max step vector is too long.");
    }
    if k_points_len < rrs_pbc_dim {
        panic!("K_points vector does not match PBC dimension! Find vector length = {:?} and dimension = {:?}.",k_points_len,rrs_pbc_dim);
    }
    if k_points_len > rrs_pbc_dim {
        println!("Warning: k_points vector is too long.");
    }
}

pub fn rrs_pbc_match(mol: &Molecule) -> (HashMap<(i32,i32,i32),Vec<usize>>, Vec<String>) {
    if mol.geom.rrs_pbc_pair_cutoff.is_some() || mol.geom.rrs_pbc_cell_layers.is_some() {
        return pair::matching(mol).unwrap_or_else(|error| panic!("RRS-PBC pair mapping: {error}"));
    }
    //unit: GeomUnit
    //rrs_pbc_dim: usize
    //position: MatrixFull<f64>
    //unit_cell_index: Vec<usize>
    //rrs_pbc_vec: MatrixFull<f64>
    //max_step: Vec<usize>
    let unit = mol.geom.unit.clone();
    let rrs_pbc_dim = mol.geom.pbc_dim;
    let position = mol.geom.position.clone();
    let unit_cell_index = mol.geom.unit_cell_index.clone();
    let rrs_pbc_vec = mol.geom.rrs_pbc_vec.clone();
    let max_step = mol.geom.max_step.clone();
    let mut full_elem: Vec<String> = vec![];
    mol.geom.elem.iter().for_each(|elem| {
        full_elem.push(String::from(elem.clone()));
    });

    if rrs_pbc_dim > 3 || rrs_pbc_dim <= 0 {
        panic!("Illegal RRS-PBC dim: {:?}",rrs_pbc_dim);
    };
    //transfer position to Vec<Vec>>
    let vec_pos = position.data;
    let num_elem = vec_pos.len() / 3;
    let mut tot_pos = vec![vec![0.0;3];num_elem]; //[N_elem,3]
    for i in 0..num_elem {
        let tmp = vec_pos[3*i..(3*i+3)].to_vec();
        let mut tmp2 = &mut tot_pos[i];
        tmp2.iter_mut().zip(tmp.iter()).for_each(|(dst,src)| {
            *dst = *src;
        });
    };
    //transfer rrs_pbc_vec to Vec<Vec<>>
    let vec_rrs_pbc_vec = rrs_pbc_vec.data;
    let mut tot_pbc_vec = vec![vec![0.0;3];3]; //[3,3]
    let factor = match unit {
        GeomUnit::Angstrom => BOHR,
        GeomUnit::Bohr => 1.0,
    };
    for i in 0..rrs_pbc_dim {
        let tmp = vec_rrs_pbc_vec[3*i..(3*i+3)].to_vec();
        let mut tmp2 = &mut tot_pbc_vec[i];
        tmp2.iter_mut().zip(tmp.iter()).for_each(|(dst,src)| {
            *dst = *src / factor;
        });
    };
    //get core position
    let num_unit_elem = unit_cell_index.len();
    let mut unit_elem_vec = vec![];
    unit_cell_index.iter().for_each(|idx| {
        unit_elem_vec.push(full_elem[*idx].clone());
    });
    let mut core_unit_positon = vec![vec![0.0;3];num_unit_elem]; //N_units,3
    unit_cell_index.iter().zip(core_unit_positon.iter_mut()).for_each(|(c,cp)| {
        *cp = vec_pos[3*c..(3*c+3)].to_vec();
    });
    let mut index_map: HashMap<(i32,i32,i32), Vec<usize>> = HashMap::new(); //(p_value) -> elem_idx
    let mut steps = (0 as i32,0 as i32, 0 as i32);
    if rrs_pbc_dim == 1 {
        steps = (max_step[0] as i32,0 as i32,0 as i32);
    } else if rrs_pbc_dim == 2 {
        steps = (max_step[0] as i32,max_step[1] as i32,0 as i32);
    } else if rrs_pbc_dim == 3 {
        steps = (max_step[0] as i32,max_step[1] as i32,max_step[2] as i32);
    } else {
        panic!("Illegal RRS-PBC dim!");
    };

    //both edge will be considered
    for step_x in (-steps.0)..(steps.0 + 1 as i32) {
        for step_y in (-steps.1)..(steps.1 + 1 as i32) {
            for step_z in (-steps.2)..(steps.2 + 1 as i32) {
                let tmp_p_value = (step_x,step_y,step_z);
                let mut tmp_elem_idx = vec![];
                
                let mut tmp_unit = vec![vec![0.0;3];num_unit_elem];
                tmp_unit.iter_mut().enumerate().zip(core_unit_positon.iter()).for_each(|((dst_idx,dst),src)| {
                    dst.iter_mut().zip(src.iter()).zip(tot_pbc_vec[0].iter()).zip(tot_pbc_vec[1].iter()).zip(tot_pbc_vec[2].iter()).for_each(|((((dd,ss),x),y),z)| {
                        *dd = *ss + (step_x as f64) * *x + (step_y as f64) * *y + (step_z as f64) * *z;
                    });
                    //try to match tmp_unit
                    tot_pos.iter().enumerate().for_each(|(pidx,p)| {
                        let bool_match = abs_diff_eq!(p[0],dst[0],epsilon=1e-6) && abs_diff_eq!(p[1],dst[1],epsilon=1e-6) && abs_diff_eq!(p[2],dst[2],epsilon=1e-6) && (full_elem[pidx] == unit_elem_vec[dst_idx]);
                        if bool_match {
                            tmp_elem_idx.push(pidx);
                        };
                    });
                });
                if tmp_elem_idx.len() == num_unit_elem { //match successfully
                    index_map.entry(tmp_p_value).or_insert(tmp_elem_idx);
                } else {
                    println!("Warning: RRS-PBC step path {:?} is not found.",(step_x,step_y,step_z));
                }
            }
        }
    }
    // check spin / charge
    let ncell = index_map.len() as i32;
    let spin = mol.ctrl.spin;
    let charge = mol.ctrl.charge;
    if abs_diff_eq!(spin,1.0,epsilon=1e-6) {
        let (nspin, other) = (spin.round() as i32 - 1i32).div_rem(&ncell);
        assert_eq!(other,0i32);
    };
    if abs_diff_eq!(charge,0.0,epsilon=1e-6) {
        let (ncharge, other) = (charge.round() as i32).div_rem(&ncell);
        assert_eq!(other,0i32);
    };
    (index_map,unit_elem_vec)
}

// rrs_pbc_new return:
// 1. k_points(fractional coordinates)
// 2. ir_k_points(fractional coordinates)
// 3. mapping
// 4. eigenvalues of ir_k_points
// 5. eigenvectors of ir_k_points
// 6. fold_fock
// 7. fold_ovlp
// 8. lattice
// 9. unit_cell positions
// 10. nbands: number of physical bands (kept directions after the canonical
//     orthonormalization removes near-linear-dependent ones) for each ir
//     k-point.  It is spin-independent.  The eigenvalue/eigenvector arrays are
//     padded to the full unit-cell basis size N (dropped directions get a
//     large placeholder eigenvalue 1e8 and a zero eigenvector column); only
//     the first nbands[k] of them are physical.
pub fn rrs_pbc_new_detailed(scf: &SCF,index_map: HashMap<(i32,i32,i32),Vec<usize>>) -> (
        Vec<Vec<f64>>,                                      // [N_k, 3]
        Vec<Vec<f64>>,                                      // [N_ir_k, 3]
        Vec<i32>,                                           // [N_k]
        [Vec<Vec<f64>>;2],                                  // <[N_ir_k, N]> for each spin
        [Vec<Vec<Complex<f64>>>;2],                         // <[N_ir_k, N, N] -> [N_ir_k, N*N]> for each spin
        HashMap<(i32,i32,i32),[Vec<f64>;2]>,                // <N_r => [N, N] -> [N*N]> for each spin
        HashMap<(i32,i32,i32),Vec<f64>>,                    // N_r => [N, N] -> [N*N], ovlp remain the same
        Vec<Vec<f64>>,                                      // [3, 3]
        Vec<Vec<f64>>,                                      // [N_atm_in_cell, 3]
        Vec<i32>,                                           // [N_ir_k], physical bands per ir k-point
    ) {
    if scf.mol.geom.rrs_pbc_pair_cutoff.is_some() || scf.mol.geom.rrs_pbc_cell_layers.is_some() {
        let result = pair::calculate(scf).unwrap_or_else(|error| panic!("RRS-PBC pair extraction: {error}"));
        let mapping = (0..result.k_points.len() as i32).collect();
        return (result.k_points.clone(), result.k_points, mapping, result.eigenvalues,
            result.vectors, result.fock, result.overlap, result.lattice, result.positions, result.nbands);
    }
    // set rrs_pbc_vec to Bohr and transfer to lattice([3, 3])
    let rrs_pbc_vec = scf.mol.geom.rrs_pbc_vec.clone();
    let rrs_pbc_dim = scf.mol.geom.pbc_dim;
    if rrs_pbc_dim > 3 {
        panic!("Find illegal PBC dimension: {:?}",rrs_pbc_dim);
    }
    let unit = scf.mol.geom.unit.clone();
    let factor = match unit {
        GeomUnit::Angstrom => BOHR,
        GeomUnit::Bohr => 1.0,
    };
    let mut vec_rrs_pbc_vec = rrs_pbc_vec.data.clone();
    vec_rrs_pbc_vec.iter_mut().for_each(|v| {
        *v /= factor;
    });
    let mut lattice = vec![vec![0.0;3];3];
    for eff_dim in 0usize..rrs_pbc_dim {
        for idx in 0usize..3usize {
            lattice[eff_dim][idx] = vec_rrs_pbc_vec[eff_dim * 3usize + idx].clone();
        }
    }
    // add pseudo vector, vertical to real vector
    if rrs_pbc_dim == 1 {
        let ps_1 = vec![-vec_rrs_pbc_vec[1],vec_rrs_pbc_vec[0],vec_rrs_pbc_vec[2]];
        let ps_2 = cross_product(&lattice[0], &ps_1);
        lattice[1] = ps_1.clone();
        lattice[2] = ps_2.clone();
    } else if rrs_pbc_dim == 2 {
        let ps = cross_product(&lattice[0], &lattice[1]);
        lattice[2] = ps.clone();
    }
    // set k_points and ir_k_points within spglib
    let mut mesh: Vec<i32> = vec![1 as i32; 3];
    for idx in 0usize..rrs_pbc_dim {
        mesh[idx] = scf.mol.geom.k_points[0] as i32;
    }
    let mesh = (mesh[0], mesh[1], mesh[2]);
    let gamma_center = scf.mol.geom.gamma_center.clone();
    let natm_in_unit = scf.mol.geom.unit_cell_index.len();
    let charge_vec = get_charge(&scf.mol.geom.elem);
    let mut positions: Vec<Vec<f64>> = vec![vec![0.0;3];natm_in_unit];
    let mut numbers = vec![0 as i32;natm_in_unit];
    scf.mol.geom.unit_cell_index.iter().zip(positions.iter_mut()).zip(numbers.iter_mut()).for_each(|((atm_idx, pos),num)| {
        let index_start = (atm_idx * 3) as usize;
        let index_end = index_start + 3;
        *pos = scf.mol.geom.position.data[index_start..index_end].to_vec();
        *num = charge_vec[*atm_idx].round() as i32;
    });

    let k_points_result = gen_grid(lattice.clone(), positions.clone(), numbers, mesh, gamma_center).unwrap();
    // match elem to index in hamiltonian
    let mut hamiltonian_map: HashMap<(i32,i32,i32),Vec<(usize,usize)>> = HashMap::new();
    let mut num_units = 0 as usize;
    for (key,elem_index) in index_map {
        num_units += 1;
        let mut hamiltonian_index = vec![(0 as usize,0 as usize);elem_index.len()];
        elem_index.iter().zip(hamiltonian_index.iter_mut()).for_each(|(elem, ham)| {
            *ham = scf.mol.basis4elem[*elem].global_index.clone();
        });
        hamiltonian_map.insert(key,hamiltonian_index); //same as basis4elem, (start_idx, length)
    }
    //get unit hamiltonian size and core_index
    let mut unit_hamiltonian_size = 0 as usize;
    let mut core_index: Vec<usize> = vec![];
    hamiltonian_map.get(&(0,0,0)).unwrap().iter().for_each(|tup| {
        unit_hamiltonian_size += tup.1;
        for i in (tup.0)..(tup.0+tup.1) {
            core_index.push(i);
        };
    });
    //fold hamiltonian and overlap to <0M|H|RN> and <0M|RN>
    //save as hashmap
    //TODO: add open-shell
    let mut fold_fock: HashMap<(i32,i32,i32),[Vec<f64>;2]> = HashMap::new();
    let mut fold_ovlp: HashMap<(i32,i32,i32),Vec<f64>> = HashMap::new();
    let ovlp = scf.ovlp.to_matrixfull().unwrap();
    for (key,row) in hamiltonian_map.clone() {
        let mut tmp_index = vec![];
        row.iter().for_each(|tup| {
            for i in (tup.0)..(tup.0+tup.1) {
                tmp_index.push(i);
            };
        });
        let mut tmp_fock = [vec![],vec![]];
        let mut tmp_ovlp = vec![0.0;unit_hamiltonian_size*unit_hamiltonian_size];
        for ispin in 0..scf.mol.spin_channel {
            let fock = scf.hamiltonian[ispin].to_matrixfull().unwrap();
            let mut tmp_f = vec![0.0;unit_hamiltonian_size*unit_hamiltonian_size];
            let hamiltonian_size = fock.size[0];
            tmp_index.iter().enumerate().for_each(|(c_idx,c)| {
                core_index.iter().enumerate().for_each(|(r_idx,r)| {
                    tmp_f[r_idx+c_idx*unit_hamiltonian_size] = fock.data[*r + *c * hamiltonian_size].clone();
                    tmp_ovlp[r_idx+c_idx*unit_hamiltonian_size] = ovlp.data[*r + *c * hamiltonian_size].clone();
                });
            });
            tmp_fock[ispin] = tmp_f;
        };
        fold_fock.insert(key,tmp_fock);
        fold_ovlp.insert(key,tmp_ovlp);
    }
    let fold_fock_copy = fold_fock.clone();
    let fold_ovlp_copy = fold_ovlp.clone();
    // new version
    let num_ir_k_points = k_points_result.ir_grid.len();
    // k_points_result.grid save all k_points
    // k_points_result.ir_grid save ir-k_points and it has the same order as ir_w, ir_vr, k_fock and k_ovlp
    let mut vr = [vec![],vec![]];
    let mut w = [vec![],vec![]];
    let mut nbands: Vec<i32> = vec![0 as i32;num_ir_k_points];
    for ispin in 0..scf.mol.spin_channel {
        let mut k_fock = vec![vec![Complex::new(0.0,0.0);unit_hamiltonian_size*unit_hamiltonian_size];num_ir_k_points];
        let mut k_ovlp = vec![vec![Complex::new(0.0,0.0);unit_hamiltonian_size*unit_hamiltonian_size];num_ir_k_points];
        // k_fock = \sum_R \exp(ikR) <0M|H|RN>
        k_fock.par_iter_mut()
            .zip(k_ovlp.par_iter_mut())
            .zip(k_points_result.ir_grid.par_iter())
            .for_each(|((kf,ko),k)| {
                let mut tmp_fock = vec![Complex::new(0.0,0.0);unit_hamiltonian_size*unit_hamiltonian_size];
                fold_fock.iter().for_each(|(p,f)| {
                    let tmp_factor = 2.0 * PI * ((p.0 as f64) * k[0] + (p.1 as f64) * k[1] + (p.2 as f64) * k[2]);
                    let pre_factor = Complex::new(0.0,tmp_factor).exp();
                    tmp_fock.iter_mut()
                        .zip(f[ispin].iter())
                        .for_each(|(tf,ff)| {
                            *tf += pre_factor * Complex::new(*ff, 0.0);
                        });
                });
                let mut tmp_ovlp = vec![Complex::new(0.0,0.0);unit_hamiltonian_size*unit_hamiltonian_size];
                fold_ovlp.iter().for_each(|(p,o)| {
                    let tmp_factor = 2.0 * PI * ((p.0 as f64) * k[0] + (p.1 as f64) * k[1] + (p.2 as f64) * k[2]);
                    let pre_factor = Complex::new(0.0,tmp_factor).exp();
                    tmp_ovlp.iter_mut()
                        .zip(o.iter())
                        .for_each(|(to,oo)| {
                            *to += pre_factor * Complex::new(*oo, 0.0);
                        });
                });
                *kf = tmp_fock;
                *ko = tmp_ovlp;
        });
        // make all k_xxx hermitian
        // remake with MatrixFull and MatrixUpper
        // new version
        let mut k_fock_query = vec![MatrixFull::empty();num_ir_k_points];
        let mut k_ovlp_query = vec![MatrixFull::empty();num_ir_k_points];
        k_fock_query.par_iter_mut().zip(
            k_ovlp_query.par_iter_mut()).zip(
            k_fock.into_par_iter()).zip(
            k_ovlp.into_par_iter()).for_each(
            |(((ukf,uko),kf),ko)| {
                let mut pf = vec![Complex::new(0.0,0.0);unit_hamiltonian_size*unit_hamiltonian_size];
                for i in 0..unit_hamiltonian_size {
                    for j in 0..unit_hamiltonian_size {
                        pf[i+j*unit_hamiltonian_size] = (kf[i+j*unit_hamiltonian_size] + kf[j+i*unit_hamiltonian_size].conj())/2.0;
                    };
                };
                let tmp = MatrixFull::from_vec([unit_hamiltonian_size,unit_hamiltonian_size],pf).unwrap();
                *ukf = tmp;

                let mut po = vec![Complex::new(0.0,0.0);unit_hamiltonian_size*unit_hamiltonian_size];
                for i in 0..unit_hamiltonian_size {
                    for j in 0..unit_hamiltonian_size {
                        po[i+j*unit_hamiltonian_size] = (ko[i+j*unit_hamiltonian_size] + ko[j+i*unit_hamiltonian_size].conj())/2.0;
                    };
                };
                let tmp = MatrixFull::from_vec([unit_hamiltonian_size,unit_hamiltonian_size],po).unwrap();
                *uko = tmp;
        });
        // solve eigenvalues via canonical orthonormalization
        // S(k) = U diag(lambda) U^\dagger, keep lambda >= canonical_threshold
        // W = U_keep * lambda_keep^{-1/2}, then H'(k) = W^\dagger H(k) W
        // solve the standard eigenproblem H'(k) C'(k) = eps(k) C'(k) and C(k) = W C'(k)
        let mut tmp_vr = vec![vec![Complex::new(0.0,0.0);unit_hamiltonian_size*unit_hamiltonian_size];num_ir_k_points];
        let mut tmp_w = vec![vec![0.0;unit_hamiltonian_size];num_ir_k_points];
        let canonical_threshold = 1.0e-8;
        k_fock_query.par_iter_mut()
            .zip(k_ovlp_query.par_iter_mut())
            .zip(tmp_w.par_iter_mut())
            .zip(tmp_vr.par_iter_mut())
            .zip(k_points_result.ir_grid.par_iter())
            .zip(nbands.par_iter_mut())
            .for_each(|(((((hf,ho),ww),vvr),k),nb)| {
                let jobz = b'V' as c_char;
                let uplo = b'U' as c_char;
                let n = unit_hamiltonian_size.clone() as i32;
                // Step 1: diagonalize S(k) with ZHEEVD (divide-and-conquer)
                let mut s_w = vec![0.0;unit_hamiltonian_size];
                let mut a_s = ho.data.clone();
                let mut rwork_s = vec![0.0;1 + 5*unit_hamiltonian_size + 2*unit_hamiltonian_size*unit_hamiltonian_size];
                let mut iwork_s = vec![0 as i32;3 + 5*unit_hamiltonian_size];
                let lrwork_s = rwork_s.len() as i32;
                let liwork_s = iwork_s.len() as i32;
                let mut work_s = vec![Complex::new(0.0,0.0);1];
                let mut lwork_s = -1 as i32;
                let mut info = 0 as i32;
                unsafe {
                    zheevd_(&jobz,&uplo,&n,a_s.as_mut_ptr(),&n,s_w.as_mut_ptr(),work_s.as_mut_ptr(),&lwork_s,rwork_s.as_mut_ptr(),&lrwork_s,iwork_s.as_mut_ptr(),&liwork_s,&mut info);
                    lwork_s = work_s[0].re as i32;
                    let mut work_s2 = vec![Complex::new(0.0,0.0);lwork_s as usize];
                    zheevd_(&jobz,&uplo,&n,a_s.as_mut_ptr(),&n,s_w.as_mut_ptr(),work_s2.as_mut_ptr(),&lwork_s,rwork_s.as_mut_ptr(),&lrwork_s,iwork_s.as_mut_ptr(),&liwork_s,&mut info);
                }
                if info != 0 {
                    println!("ZHEEVD on S(k) returns INFO: {:?}",info);
                }
                // Step 2: find kept directions (lambda >= threshold).
                // NOTE: s_w is sorted ascending, so negative eigenvalues (an
                // artifact of the truncated Bloch sum of an indefinite folded
                // overlap) sort to the front.  Only the actual retained indices
                // are used to build W below.
                let mut keep: Vec<usize> = vec![];
                s_w.iter().enumerate().for_each(|(j, &lambda)| {
                    if lambda >= canonical_threshold {
                        keep.push(j);
                    }
                });
                let m = keep.len();
                *nb = m as i32;
                if m < unit_hamiltonian_size {
                    println!("Canonical orthonormalization at k = {:?} drops {:?}/{:?} linearly dependent directions.",k,unit_hamiltonian_size-m,unit_hamiltonian_size);
                }
                // Step 3: W = U_keep * lambda_keep^{-1/2}, stored as N*M (column-major)
                let mut w_mat = vec![Complex::new(0.0,0.0);unit_hamiltonian_size*m];
                (0..m).for_each(|q| {
                    let j = keep[q];
                    let factor = (1.0/s_w[j]).sqrt();
                    (0..unit_hamiltonian_size).for_each(|i| {
                        w_mat[i + q*unit_hamiltonian_size] = a_s[i + j*unit_hamiltonian_size] * factor;
                    });
                });
                // Step 4: H'(k) = W^\dagger H(k) W
                let mut tmp_hw = vec![Complex::new(0.0,0.0);unit_hamiltonian_size*m];
                (0..m).for_each(|j| {
                    (0..unit_hamiltonian_size).for_each(|i| {
                        let mut acc = Complex::new(0.0,0.0);
                        (0..unit_hamiltonian_size).for_each(|kk| {
                            acc += hf.data[i + kk*unit_hamiltonian_size] * w_mat[kk + j*unit_hamiltonian_size];
                        });
                        tmp_hw[i + j*unit_hamiltonian_size] = acc;
                    });
                });
                let mut hp = vec![Complex::new(0.0,0.0);m*m];
                (0..m).for_each(|j| {
                    (0..m).for_each(|i| {
                        let mut acc = Complex::new(0.0,0.0);
                        (0..unit_hamiltonian_size).for_each(|kk| {
                            acc += w_mat[kk + i*unit_hamiltonian_size].conj() * tmp_hw[kk + j*unit_hamiltonian_size];
                        });
                        hp[i + j*m] = acc;
                    });
                });
                // Step 5: solve H'(k) C'(k) = eps(k) C'(k) with ZHEEVD (divide-and-conquer)
                let mut w_red = vec![0.0;m];
                let mut rwork_red = vec![0.0;1 + 5*m + 2*m*m];
                let mut iwork_red = vec![0 as i32;3 + 5*m];
                let lrwork_red = rwork_red.len() as i32;
                let liwork_red = iwork_red.len() as i32;
                let mut work_red = vec![Complex::new(0.0,0.0);1];
                let mut lwork_red = -1 as i32;
                let n_red = m as i32;
                unsafe {
                    zheevd_(&jobz,&uplo,&n_red,hp.as_mut_ptr(),&n_red,w_red.as_mut_ptr(),work_red.as_mut_ptr(),&lwork_red,rwork_red.as_mut_ptr(),&lrwork_red,iwork_red.as_mut_ptr(),&liwork_red,&mut info);
                    lwork_red = work_red[0].re as i32;
                    let mut work_red2 = vec![Complex::new(0.0,0.0);lwork_red as usize];
                    zheevd_(&jobz,&uplo,&n_red,hp.as_mut_ptr(),&n_red,w_red.as_mut_ptr(),work_red2.as_mut_ptr(),&lwork_red,rwork_red.as_mut_ptr(),&lrwork_red,iwork_red.as_mut_ptr(),&liwork_red,&mut info);
                }
                if info != 0 {
                    println!("ZHEEVD on H'(k) returns INFO: {:?}",info);
                }
                // Step 6: C(k) = W C'(k), stored into the N*N storage (dropped columns are zeroed)
                vvr.fill(Complex::new(0.0,0.0));
                (0..m).for_each(|j| {
                    (0..unit_hamiltonian_size).for_each(|i| {
                        let mut acc = Complex::new(0.0,0.0);
                        (0..m).for_each(|kk| {
                            acc += w_mat[i + kk*unit_hamiltonian_size] * hp[kk + j*m];
                        });
                        vvr[i + j*unit_hamiltonian_size] = acc;
                    });
                });
                // eigenvalues: the dropped directions get a large positive value
                (0..m).for_each(|i| {
                    ww[i] = w_red[i];
                });
                (m..unit_hamiltonian_size).for_each(|i| {
                    ww[i] = 1.0e8;
                });
            });
        vr[ispin] = tmp_vr;
        w[ispin] = tmp_w;
    }
    (k_points_result.grid, k_points_result.ir_grid, k_points_result.mapping, w, vr, fold_fock_copy, fold_ovlp_copy, lattice, positions, nbands)
}

pub fn cross_product(vec1: &Vec<f64>, vec2: &Vec<f64>) -> Vec<f64> {
    let l1 = vec1.len();
    let l2 = vec2.len();
    let mut v3 = vec![];
    if (l1 == 3) && (l2 == 3) {
        v3 = vec![vec1[1] * vec2[2] - vec1[2] * vec2[1],vec1[2] * vec2[0] - vec1[0] * vec2[2],vec1[0] * vec2[1] - vec1[1] * vec2[0]];
    } else {
        panic!("Cross product if only implemented for 3-Vec. Find dim1 = {:?} and dim2 = {:?}",l1,l2);
    }
    v3
}

#[link(name="lapack")]
extern "C" {
    fn zgemm_(
        transa: *const c_char,
        transb: *const c_char,
        m: *const i32,
        n: *const i32,
        k: *const i32,
        alpha: *const Complex<f64>,
        a: *const Complex<f64>,
        lda: *const i32,
        b: *const Complex<f64>,
        ldb: *const i32,
        beta: *const Complex<f64>,
        c: *mut Complex<f64>,
        ldc: *const i32,
    );
}

#[link(name="lapack")]
extern "C" {
    fn zgeev_(
        jobvl: *const c_char,
        jobvr: *const c_char,
        n: *const i32,
        a: *const Complex<f64>,
        lda: *const i32,
        w: *mut Complex<f64>,
        vl: *mut Complex<f64>,
        ldvl: *const i32,
        vr: *mut Complex<f64>,
        ldvr: *const i32,
        work: *mut Complex<f64>,
        lwork: *const i32,
        rwork: *mut f64,
        info: *mut i32,
        );
}

#[link(name="lapack")]
extern "C" {
    fn zpotrf_(
        uplo: *const c_char,
        n: *const i32,
        a: *mut Complex<f64>,
        lda: *const i32,
        info: *mut i32);
}

#[link(name="lapack")]
extern "C" {
    fn ztrtrs_(
        uplo: *const c_char,
        trans: *const c_char,
        diag: *const c_char,
        n: *const i32,
        nrhs: *const i32,
        a: *mut Complex<f64>,
        lda: *const i32,
        b: *mut Complex<f64>,
        ldb: *const i32,
        info: *mut i32);
}

#[link(name="lapack")]
extern "C" {
    fn zggev_(
        jobvl: *const c_char,
        jobvr: *const c_char,
        n: *const i32,
        a: *mut Complex<f64>,
        lda: *const i32,
        b: *mut Complex<f64>,
        ldb: *const i32,
        alpha: *mut Complex<f64>,
        beta: *mut Complex<f64>,
        vl: *mut Complex<f64>,
        ldvl: *const i32,
        vr: *mut Complex<f64>,
        ldvr: *const i32,
        work: *mut Complex<f64>,
        lwork: *const i32,
        rwork: *mut f64,
        info: *mut i32,
        );
}

// ZHEGVD computes all the eigenvalues, and optionally, the eigenvectors
// of a complex generalized Hermitian-definite eigenproblem, of the form
// A*x=(lambda)*B*x,  A*Bx=(lambda)*x,  or B*A*x=(lambda)*x.  Here A and
// B are assumed to be Hermitian and B is also positive definite.
// If eigenvectors are desired, it uses a divide and conquer algorithm.
// I hope it will normalize vr
#[link(name="lapack")]
extern "C" {
    fn zhegvd_(
        itype: *const i32,
        jobz: *const c_char,
        uplo: *const c_char,
        n: *const i32,
        a: *mut Complex<f64>,
        lda: *const i32,
        b: *mut Complex<f64>,
        ldb: *const i32,
        w: *mut f64,
        work: *mut Complex<f64>,
        lwork: *const i32,
        rwork: *mut f64,
        lrwork: *const i32,
        iwork: *mut i32,
        liwork: *const i32,
        info: *mut i32,
    );
}

// ZHEEV computes all the eigenvalues, and optionally, the eigenvectors,
// of a complex Hermitian standard eigenproblem, of the form A*x=(lambda)*x.
// If eigenvectors are desired, it uses the QR algorithm.
#[link(name="lapack")]
extern "C" {
    fn zheev_(
        jobz: *const c_char,
        uplo: *const c_char,
        n: *const i32,
        a: *mut Complex<f64>,
        lda: *const i32,
        w: *mut f64,
        work: *mut Complex<f64>,
        lwork: *const i32,
        rwork: *mut f64,
        info: *mut i32,
    );
}

// ZHEEVD computes all the eigenvalues, and optionally, the eigenvectors,
// of a complex Hermitian standard eigenproblem, of the form A*x=(lambda)*x.
// If eigenvectors are desired, it uses a divide-and-conquer algorithm, which
// is more robust than the QR algorithm (ZHEEV) for clustered spectra.
#[link(name="lapack")]
extern "C" {
    fn zheevd_(
        jobz: *const c_char,
        uplo: *const c_char,
        n: *const i32,
        a: *mut Complex<f64>,
        lda: *const i32,
        w: *mut f64,
        work: *mut Complex<f64>,
        lwork: *const i32,
        rwork: *mut f64,
        lrwork: *const i32,
        iwork: *mut i32,
        liwork: *const i32,
        info: *mut i32,
    );
}

pub fn find_current_python() -> Option<String> {
    println!("=========================================================");
    println!("Check Python interpreter");
    let python_commands = ["python", "python3"];
    for cmd in &python_commands {
        match Command::new(cmd).arg("--version").output() {
            Ok(output) => {
                let version = String::from_utf8_lossy(&output.stdout);
                println!("Find {}: {}", cmd, version.trim());
                println!("=========================================================");
                return Some(cmd.to_string());
            },
            Err(_) => {}
        }
    }
    println!("Could not find python or python3!");
    None
}
