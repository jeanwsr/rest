//! Coulomb response data for the recorded finite 1D pair densities.
//! The default exports a fitted density representation; the legacy raw-integral
//! writer is retained behind an explicit diagnostic option.
//!
//! Only selected pair-density/auxiliary three-center integrals are evaluated.
//! This module never forms four-center ERIs or a full cluster AO x AO x aux
//! tensor.  All metric and three-center numbers use the full 1/r12 kernel,
//! independently of the SCF exchange functional. In density_fit mode they are
//! consumed by the constrained fit and are not persisted.
//!
//! For a Cartesian orthogonal operation C, real native harmonics satisfy
//! Y(C r)=D(C)Y(r).  Consequently the pair projection D(C) f(C^-1(r-t)) D(C)^T
//! can be integrated as native harmonics at centers C A+t and C B+t, retaining
//! the source radial coefficients and contraction order.  No auxiliary rotation
//! or assumption that different source atoms have identical radial data is used.
//! The final translated Hermitian-reversal average is applied to the densities
//! before integration, exactly as for the Gaussian S, D and finite-Q sidecar.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_int;
use std::ptr::{null, null_mut};
use std::str::FromStr;

use hdf5::types::VarLenUnicode;
use rest_libcint::ffi::cint_ffi;
use rest_libcint::CintType;
use serde::Deserialize;
use serde_json::json;

#[path = "rrs_pbc_pair_density.rs"]
mod density;
#[path = "rrs_pbc_quality.rs"]
mod quality;

use super::super::core::PairKey;
use super::super::{Error, PairRun};
use crate::molecule_io::Molecule;

// Native angular representation support, not a resource limit.
const MAX_AUX_ANGULAR: usize = 12;
const NEAR_FIELD_TOLERANCE: f64 = 1.0e-10;
const NEAR_FIELD_TAIL_LAYERS: usize = 2;
const GEOMETRY_TOLERANCE: f64 = 1.0e-6;
type Vec3 = [f64; 3];
type Mat3 = [[f64; 3]; 3];

#[derive(Clone)]
struct Shell {
    l: usize,
    nctr: usize,
    exponents: Vec<f64>,
    coefficients: Vec<f64>,
    offset: usize,
}

impl Shell {
    fn size(&self) -> usize {
        (2 * self.l + 1) * self.nctr
    }
}

#[derive(Clone)]
struct AtomBasis {
    number: i32,
    shells: Vec<Shell>,
    nao: usize,
}

#[derive(Default)]
struct Native {
    atm: Vec<[i32; 6]>,
    bas: Vec<[i32; 8]>,
    env: Vec<f64>,
}

impl Native {
    fn new() -> Self {
        // In particular PTR_RANGE_OMEGA remains zero: always the full kernel.
        Self {
            env: vec![0.0; 20],
            ..Self::default()
        }
    }

    fn append_shell(&mut self, number: i32, center: Vec3, shell: &Shell) -> Result<usize, Error> {
        let atom = checked_i32(self.atm.len())?;
        let coordinate = checked_i32(self.env.len())?;
        let extra_env = 3usize.checked_add(shell.exponents.len())
            .and_then(|n| n.checked_add(shell.coefficients.len()))
            .ok_or("native shell environment size overflow")?;
        checked_i32(self.env.len().checked_add(extra_env).ok_or("native environment size overflow")?)?;
        checked_i32(self.atm.len().checked_add(1).ok_or("native atom count overflow")?)?;
        checked_i32(self.bas.len().checked_add(1).ok_or("native shell count overflow")?)?;
        reserve(&mut self.env, extra_env, "native integral environment")?;
        reserve(&mut self.atm, 1, "native integral atoms")?;
        reserve(&mut self.bas, 1, "native integral shells")?;
        self.env.extend(center);
        self.atm.push([number, coordinate, 1, 0, 0, 0]);
        let exponent = checked_i32(self.env.len())?;
        self.env.extend(&shell.exponents);
        let coefficient = checked_i32(self.env.len())?;
        self.env.extend(&shell.coefficients);
        let index = self.bas.len();
        self.bas.push([
            atom,
            checked_i32(shell.l)?,
            checked_i32(shell.exponents.len())?,
            checked_i32(shell.nctr)?,
            0,
            exponent,
            coefficient,
            0,
        ]);
        Ok(index)
    }
}

#[derive(Clone)]
struct AuxShell {
    number: i32,
    center: Vec3,
    shell: Shell,
    domain_offset: usize,
}

struct AuxDomain {
    native: Native,
    primitive_native: Native,
    shells: Vec<AuxShell>,
    cell_indices: Vec<[i32; 3]>,
    primitive_indices: Vec<i32>,
    primitive_atoms: Vec<i32>,
    shell_ranges: Vec<[u64; 2]>,
    primitive_shell_ranges: Vec<[u64; 2]>,
    charge: Vec<f64>,
    dipole: Vec<Vec3>,
    nao: usize,
    primitive_nao: usize,
    required_half_width: usize,
    half_width: i32,
}

struct NearFieldPlan {
    original: Vec<AuxShell>,
    smooth: Vec<AuxShell>,
    smooth_native: Native,
    beta: f64,
    axial_extent: f64,
    nominal_half_width: usize,
    minimum_exported_half_width: usize,
    exported_half_width: usize,
    matrix_size: usize,
    shell_calls: usize,
}

struct NearFieldOutput {
    translations: Vec<[i32; 3]>,
    correction: Vec<f64>,
    maximum_abs_by_translation: Vec<f64>,
}

#[derive(Deserialize)]
struct InputOperation {
    rotation: [[i32; 3]; 3],
    translation: Vec3,
}

struct Operation {
    rotation: [[i32; 3]; 3],
    cartesian: Mat3,
    permutation: Vec<usize>,
    shifts: Vec<[i32; 3]>,
    affine: Vec<Vec3>,
}

/// Keys deduplicate only bit-identical positions and radial basis definitions.
/// They never round sampled centers or replace radial functions by core ones.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ComponentKey {
    pair: PairKey,
    left_basis: usize,
    right_basis: usize,
    left_center: [u64; 3],
    right_center: [u64; 3],
}

pub(super) fn check_input(mol: &Molecule) -> Result<(), Error> {
    if !mol.ctrl.pbc_coulomb_enabled(&mol.geom) {
        if mol.ctrl.has_pbc_coulomb_layer_options() {
            let reason = if mol.ctrl.save_pbc_coulomb {
                mol.ctrl.pbc_coulomb_unavailable_reason(&mol.geom)
                    .unwrap_or("Coulomb layer options require an applicable 1D RRS model")
            } else {
                "pbc_coulomb_aux_layers and pbc_coulomb_near_layers require save_pbc_coulomb=true"
            };
            return Err(reason.into());
        }
        return Ok(());
    }
    if !matches!(mol.ctrl.pbc_coulomb_representation.as_str(), "density_fit" | "raw_integrals") {
        return Err("pbc_coulomb_representation must be density_fit or raw_integrals".into());
    }
    if !mol.ctrl.pbc_coulomb_fit_rcond.is_finite() || mol.ctrl.pbc_coulomb_fit_rcond<=0.0
        || mol.ctrl.pbc_coulomb_fit_rcond>=1.0e-3 {
        return Err("pbc_coulomb_fit_rcond requires 0 < value < 1e-3".into());
    }
    select_half_width(0, mol.ctrl.pbc_coulomb_aux_layers, "pbc_coulomb_aux_layers", 0)?;
    select_half_width(1, mol.ctrl.pbc_coulomb_near_layers, "pbc_coulomb_near_layers", 0)?;
    if !matches!(mol.cint_type, CintType::Spheric)
        || !mol.ctrl.auxbas_type.eq_ignore_ascii_case("spheric")
    {
        return Err("save_pbc_coulomb requires real spherical orbital and auxiliary bases".into());
    }
    if !mol.ctrl.use_auxbas || mol.cint_aux_bas.is_empty() || mol.cint_aux_env.is_empty() {
        return Err("save_pbc_coulomb requires the initialized REST auxiliary basis".into());
    }
    let mut full_env = mol.cint_env.clone();
    full_env.extend(&mol.cint_aux_env);
    for &atom in &mol.geom.unit_cell_index {
        let orbital = read_atom_basis(atom, &mol.cint_bas, &mol.cint_env, mol, 2)?;
        let auxiliary = read_atom_basis(
            atom,
            &mol.cint_aux_bas,
            &full_env,
            mol,
            MAX_AUX_ANGULAR,
        )?;
        if orbital.nao == 0 || auxiliary.nao == 0 {
            return Err(format!("primitive atom {atom} has no orbital or auxiliary functions").into());
        }
    }
    memory_budget(mol)?;
    Ok(())
}

fn checked_i32(value: usize) -> Result<i32, Error> {
    i32::try_from(value).map_err(|_| "native integral index exceeds i32".into())
}

fn checked_translation(value: i64) -> Result<i32, Error> {
    i32::try_from(value).map_err(|_| "Coulomb pair translation exceeds i32".into())
}

fn select_half_width(
    required: usize,
    requested: Option<usize>,
    name: &str,
    minimum: usize,
) -> Result<usize, Error> {
    if required < minimum {
        return Err(format!("{name} automatically requires {required} layers, below the minimum {minimum}").into());
    }
    let selected = requested.unwrap_or(required);
    if selected < minimum {
        return Err(format!("{name} must be at least {minimum}").into());
    }
    if selected < required {
        eprintln!("WARNING RRS-PBC: {name}={selected} is below the automatic recommendation {required}; continuing with the explicitly requested domain and recording a convergence warning.");
    }
    // Cell translations are stored as signed 32-bit native/HDF5 indices.
    checked_i32(selected)?;
    Ok(selected)
}

fn finite_slice(env: &[f64], pointer: i32, count: usize) -> Result<Vec<f64>, Error> {
    let start = usize::try_from(pointer).map_err(|_| "negative native auxiliary pointer")?;
    let end = start.checked_add(count).ok_or("native auxiliary pointer overflow")?;
    let values = env.get(start..end).ok_or("native auxiliary pointer outside combined environment")?;
    if values.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite native Gaussian radial data".into());
    }
    let mut copied = Vec::new();
    reserve(&mut copied, count, "native Gaussian radial data")?;
    copied.extend_from_slice(values);
    Ok(copied)
}

fn read_atom_basis(
    atom: usize,
    bas: &[Vec<i32>],
    env: &[f64],
    mol: &Molecule,
    maximum_l: usize,
) -> Result<AtomBasis, Error> {
    let number = *mol.cint_atm.get(atom).and_then(|a| a.first()).ok_or("missing native source atom")?;
    let mut result = AtomBasis { number, shells: Vec::new(), nao: 0 };
    for row in bas {
        if row.len() != 8 {
            return Err("native shell must contain eight libcint slots".into());
        }
        if row[0] != checked_i32(atom)? {
            continue;
        }
        let l = usize::try_from(row[1]).map_err(|_| "negative native angular momentum")?;
        let nprim = usize::try_from(row[2]).map_err(|_| "negative native primitive count")?;
        let nctr = usize::try_from(row[3]).map_err(|_| "negative native contraction count")?;
        if l > maximum_l || row[4] != 0 || nprim == 0 || nctr == 0 {
            return Err("unsupported or malformed real native Gaussian shell".into());
        }
        let exponents = finite_slice(env, row[5], nprim)?;
        if exponents.iter().any(|&x| x <= 0.0) {
            return Err("native Gaussian exponents must be positive".into());
        }
        let coefficients = finite_slice(env, row[6], nprim.checked_mul(nctr).ok_or("native coefficient count overflow")?)?;
        let size = l.checked_mul(2).and_then(|n| n.checked_add(1))
            .and_then(|n| n.checked_mul(nctr)).ok_or("native shell AO count overflow")?;
        let shell = Shell { l, nctr, exponents, coefficients, offset: result.nao };
        result.nao = result.nao.checked_add(size).ok_or("atom AO count overflow")?;
        reserve(&mut result.shells, 1, "atom shells")?;
        result.shells.push(shell);
    }
    Ok(result)
}

fn memory_budget(mol: &Molecule) -> Result<Option<usize>, Error> {
    export_memory_budget(mol.ctrl.max_memory)
}

fn export_memory_budget(max_memory_mb: Option<f64>) -> Result<Option<usize>, Error> {
    match max_memory_mb {
        Some(mb) if mb.is_finite() && mb > 0.0 => {
            let bytes = mb * 1_000_000.0;
            if !bytes.is_finite() || bytes >= usize::MAX as f64 || bytes < 1.0 {
                return Err("max_memory byte count is outside the platform integer range".into());
            }
            Ok(Some(bytes as usize))
        }
        Some(_) => Err("save_pbc_coulomb requires a finite positive max_memory when provided".into()),
        // No implicit export cap: actual allocations remain subject to the
        // allocator and operating system. This is not a process-RSS guarantee.
        None => Ok(None),
    }
}

fn byte_count<T>(length: usize) -> Result<usize, Error> {
    length.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| "RI allocation byte count overflow".into())
}

fn dense_layout(aux_nao: usize, pair_count: usize, near_size: usize) -> Result<(usize,usize,usize), Error> {
    let metric_size=aux_nao.checked_mul(aux_nao).ok_or("RI metric dimension overflow")?;
    let three_size=pair_count.checked_mul(aux_nao).ok_or("selected three-center dimension overflow")?;
    let moment_size=pair_count.checked_mul(4).ok_or("pair moment dimension overflow")?;
    let storage_bytes=metric_size.checked_add(three_size)
        .and_then(|n|n.checked_add(near_size)).and_then(|n|n.checked_add(moment_size))
        .and_then(|n|n.checked_mul(std::mem::size_of::<f64>())).ok_or("RI export memory overflow")?;
    Ok((metric_size,three_size,storage_bytes))
}

fn reserve<T>(values: &mut Vec<T>, additional: usize, name: &str) -> Result<(), Error> {
    values.try_reserve(additional).map_err(|error| format!("unable to reserve {name}: {error}").into())
}

fn filled_vec<T: Clone>(length: usize, value: T, name: &str) -> Result<Vec<T>, Error> {
    byte_count::<T>(length)?;
    let mut values = Vec::new();
    values.try_reserve_exact(length).map_err(|error| format!("unable to reserve {name}: {error}"))?;
    values.resize(length, value);
    Ok(values)
}

fn flatten_rows<T: Copy, const N: usize>(rows: &[[T; N]]) -> Result<Vec<T>, Error> {
    let length = rows.len().checked_mul(N).ok_or("flattened RI metadata dimension overflow")?;
    let mut flat = Vec::new();
    reserve(&mut flat, length, "flattened RI metadata")?;
    flat.extend(rows.iter().flatten().copied());
    Ok(flat)
}

fn remaining_budget(budget: Option<usize>, used: usize, name: &str) -> Result<Option<usize>, Error> {
    budget.map(|limit| limit.checked_sub(used).ok_or_else(|| format!(
        "{name} needs at least {:.1} MB, exceeding the explicit max_memory allowance of {:.1} MB",
        used as f64 / 1.0e6, limit as f64 / 1.0e6).into())).transpose()
}

fn dot(a: Vec3, b: Vec3) -> f64 { (0..3).map(|i| a[i] * b[i]).sum() }
fn add(a: Vec3, b: Vec3) -> Vec3 { std::array::from_fn(|i| a[i] + b[i]) }
fn sub(a: Vec3, b: Vec3) -> Vec3 { std::array::from_fn(|i| a[i] - b[i]) }
fn row_mul(a: Vec3, m: &Mat3) -> Vec3 { std::array::from_fn(|j| (0..3).map(|i| a[i] * m[i][j]).sum()) }
fn col_mul(m: &Mat3, a: Vec3) -> Vec3 { std::array::from_fn(|i| dot(m[i], a)) }
fn transpose(m: &Mat3) -> Mat3 { std::array::from_fn(|i| std::array::from_fn(|j| m[j][i])) }
fn multiply(a: &Mat3, b: &Mat3) -> Mat3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}
fn inverse(a: &Mat3) -> Result<Mat3, Error> {
    let d = a[0][0] * (a[1][1]*a[2][2]-a[1][2]*a[2][1])
        - a[0][1] * (a[1][0]*a[2][2]-a[1][2]*a[2][0])
        + a[0][2] * (a[1][0]*a[2][1]-a[1][1]*a[2][0]);
    if !d.is_finite() || d.abs() < 1.0e-12 { return Err("singular response lattice".into()); }
    Ok([
        [(a[1][1]*a[2][2]-a[1][2]*a[2][1])/d,(a[0][2]*a[2][1]-a[0][1]*a[2][2])/d,(a[0][1]*a[1][2]-a[0][2]*a[1][1])/d],
        [(a[1][2]*a[2][0]-a[1][0]*a[2][2])/d,(a[0][0]*a[2][2]-a[0][2]*a[2][0])/d,(a[0][2]*a[1][0]-a[0][0]*a[1][2])/d],
        [(a[1][0]*a[2][1]-a[1][1]*a[2][0])/d,(a[0][1]*a[2][0]-a[0][0]*a[2][1])/d,(a[0][0]*a[1][1]-a[0][1]*a[1][0])/d],
    ])
}
fn position(mol: &Molecule, atom: usize) -> Result<Vec3, Error> {
    let pointer = *mol.cint_atm.get(atom).and_then(|r| r.get(1)).ok_or("missing native coordinate pointer")?;
    let v = finite_slice(&mol.cint_env, pointer, 3)?;
    Ok([v[0],v[1],v[2]])
}
fn bits(x: Vec3) -> [u64; 3] { x.map(|v| if v == 0.0 { 0.0_f64.to_bits() } else { v.to_bits() }) }
fn from_bits(x: [u64; 3]) -> Vec3 { x.map(f64::from_bits) }

fn resolve_operations(mol: &Molecule, run: &PairRun, lattice: &Mat3) -> Result<Vec<Operation>, Error> {
    let raw: Vec<InputOperation> = serde_json::from_value(run.audit["operations"].clone())?;
    if raw.is_empty() { return Err("Coulomb export requires the audited crystal operations".into()); }
    let inv = inverse(lattice)?;
    let centers: Vec<Vec3> = run.positions.iter().map(|p| [p[0],p[1],p[2]]).collect();
    let fractional: Vec<_> = centers.iter().map(|&r| row_mul(r,&inv)).collect();
    let mut result = Vec::new();
    for op in raw {
        let w = op.rotation.map(|row| row.map(f64::from));
        let cartesian = multiply(&multiply(&transpose(lattice),&w),&transpose(&inv));
        let orthogonal = multiply(&transpose(&cartesian),&cartesian);
        if (0..3).any(|i| (0..3).any(|j| (orthogonal[i][j]-if i==j {1.0} else {0.0}).abs()>1.0e-9)) {
            return Err("audited operation is not Cartesian orthogonal".into());
        }
        let mut resolved = Operation { rotation: op.rotation, cartesian, permutation: Vec::new(), shifts: Vec::new(), affine: Vec::new() };
        for a in 0..centers.len() {
            let transformed = add(col_mul(&w,fractional[a]),op.translation);
            let mut matches = Vec::new();
            for b in 0..centers.len() {
                if mol.cint_atm[mol.geom.unit_cell_index[a]][0] != mol.cint_atm[mol.geom.unit_cell_index[b]][0] { continue; }
                let delta = sub(transformed,fractional[b]);
                let mut shift = [0;3];
                for d in 0..3 {
                    if !delta[d].is_finite() || delta[d].round().abs() > i32::MAX as f64 { return Err("invalid symmetry atom shift".into()); }
                    shift[d] = delta[d].round() as i32;
                }
                let residual = row_mul(sub(delta,shift.map(f64::from)),lattice);
                if dot(residual,residual).sqrt()<=GEOMETRY_TOLERANCE { matches.push((b,shift)); }
            }
            if matches.len()!=1 { return Err("audited operation does not uniquely map a Coulomb source atom".into()); }
            let (b,shift)=matches[0];
            if run.orbital_layout[a]!=run.orbital_layout[b] { return Err("symmetry-related orbital layouts differ".into()); }
            resolved.permutation.push(b);resolved.shifts.push(shift);
            resolved.affine.push(row_mul(sub(op.translation,shift.map(f64::from)),lattice));
        }
        result.push(resolved);
    }
    Ok(result)
}

fn basis_key(basis: &AtomBasis) -> Vec<u64> {
    let mut key=vec![basis.number as u64,basis.shells.len() as u64];
    for s in &basis.shells {
        key.extend([s.l as u64,s.nctr as u64,s.exponents.len() as u64]);
        key.extend(s.exponents.iter().chain(&s.coefficients).map(|v|v.to_bits()));
    }
    key
}

fn components(mol:&Molecule,run:&PairRun,lattice:&Mat3) -> Result<(Vec<AtomBasis>,BTreeMap<ComponentKey,f64>,usize),Error> {
    let operations=resolve_operations(mol,run,lattice)?;
    let mappings:BTreeMap<_,_>=run.pair_model.mapping.mapped.iter().map(|m|(m.cluster_index,m)).collect();
    let support:BTreeSet<_>=run.pair_model.pairs.iter().map(|p|p.key).collect();
    let mut bases=Vec::new();let mut intern=BTreeMap::new();let mut atom_ids=BTreeMap::new();
    for pair in &run.pair_model.pairs { for sample in &pair.source_atom_pairs { for &atom in sample {
        if atom_ids.contains_key(&atom) {continue;}
        let basis=read_atom_basis(atom,&mol.cint_bas,&mol.cint_env,mol,2)?;
        let key=basis_key(&basis);
        let id=if let Some(&id)=intern.get(&key) {id} else {let id=bases.len();intern.insert(key,id);bases.push(basis);id};
        atom_ids.insert(atom,id);
    }}}
    let mut result=BTreeMap::new();let mut raw_components=0usize;
    for pair in &run.pair_model.pairs {
        if pair.sample_count==0 || pair.sample_count!=pair.source_atom_pairs.len() {return Err("invalid audited pair sample count".into());}
        let weight=0.5/(operations.len() as f64*pair.sample_count as f64);
        for op in &operations {
            let mut target_r=[0;3];
            for d in 0..3 {
                let r=(0..3).map(|j|i64::from(op.rotation[d][j])*i64::from(pair.key.r[j])).sum::<i64>()
                    +i64::from(op.shifts[pair.key.b][d])-i64::from(op.shifts[pair.key.a][d]);
                target_r[d]=checked_translation(r)?;
            }
            let target=PairKey{r:target_r,a:op.permutation[pair.key.a],b:op.permutation[pair.key.b]};
            let mut reverse_r=[0;3];
            for d in 0..3 {reverse_r[d]=checked_translation(-i64::from(target_r[d]))?;}
            let reverse=PairKey{r:reverse_r,a:target.b,b:target.a};
            if !support.contains(&target)||!support.contains(&reverse)||target_r[1]!=0||target_r[2]!=0 {return Err("1D Coulomb pair support lacks a spatial or Hermitian partner".into());}
            let rt=row_mul(target_r.map(f64::from),lattice);
            for &[i,j] in &pair.source_atom_pairs {
                let mi=mappings.get(&i).ok_or("unmapped Coulomb source atom")?;
                let mj=mappings.get(&j).ok_or("unmapped Coulomb source atom")?;
                if mi.cell_atom!=pair.key.a||mj.cell_atom!=pair.key.b {return Err("Coulomb source pair disagrees with audited primitive atoms".into());}
                let origin=row_mul(mi.cell.map(f64::from),lattice);
                let left=add(col_mul(&op.cartesian,sub(position(mol,i)?,origin)),op.affine[pair.key.a]);
                let right=add(col_mul(&op.cartesian,sub(position(mol,j)?,origin)),op.affine[pair.key.a]);
                let expected_left=[run.positions[target.a][0],run.positions[target.a][1],run.positions[target.a][2]];
                let expected_right=add([run.positions[target.b][0],run.positions[target.b][1],run.positions[target.b][2]],rt);
                if dot(sub(left,expected_left),sub(left,expected_left)).sqrt()>8.0*GEOMETRY_TOLERANCE
                    ||dot(sub(right,expected_right),sub(right,expected_right)).sqrt()>8.0*GEOMETRY_TOLERANCE {return Err("Coulomb source geometry fails the transformed AO-center identity".into());}
                let direct=ComponentKey{pair:target,left_basis:atom_ids[&i],right_basis:atom_ids[&j],left_center:bits(left),right_center:bits(right)};
                let reversed=ComponentKey{pair:reverse,left_basis:atom_ids[&j],right_basis:atom_ids[&i],left_center:bits(sub(right,rt)),right_center:bits(sub(left,rt))};
                *result.entry(direct).or_insert(0.0)+=weight;
                *result.entry(reversed).or_insert(0.0)+=weight;
                raw_components=raw_components.checked_add(2).ok_or("Coulomb component count overflow")?;
            }
        }
    }
    let mut weights:BTreeMap<PairKey,f64>=BTreeMap::new();
    for (key,&weight) in &result {*weights.entry(key.pair).or_insert(0.0)+=weight;}
    if support.iter().any(|p|(weights.get(p).copied().unwrap_or(0.0)-1.0).abs()>1.0e-9) {return Err("selected Coulomb density weights do not sum to one per pair".into());}
    Ok((bases,result,raw_components))
}

fn aux_moments(shell:&Shell,center:Vec3)->(Vec<f64>,Vec<Vec3>) {
    // Integrals over all space: l>0 has zero charge; only l=1 has a
    // center-relative dipole. Higher-l radial shells are retained unchanged.
    let mut charge=vec![0.0;shell.size()];let mut dipole=vec![[0.0;3];shell.size()];
    let np=shell.exponents.len();
    for ctr in 0..shell.nctr {
        if shell.l==0 {
            let value=(0..np).map(|p|shell.coefficients[ctr*np+p]*(std::f64::consts::PI/shell.exponents[p]).powf(1.5)/(4.0*std::f64::consts::PI).sqrt()).sum::<f64>();
            charge[ctr]=value;dipole[ctr]=center.map(|x|value*x);
        } else if shell.l==1 {
            let value=(0..np).map(|p|shell.coefficients[ctr*np+p]*(std::f64::consts::PI/shell.exponents[p]).powf(1.5)
                *(3.0/(4.0*std::f64::consts::PI)).sqrt()/(2.0*shell.exponents[p])).sum::<f64>();
            for axis in 0..3 {dipole[ctr*3+axis][axis]=value;}
        }
    }
    (charge,dipole)
}

fn auxiliary_domain(mol:&Molecule,run:&PairRun,lattice:&Mat3)->Result<AuxDomain,Error> {
    let necessary=run.pair_model.pairs.iter().map(|p|i64::from(p.key.r[0]).abs()).max().unwrap_or(0);
    let required_half_width=usize::try_from(necessary).map_err(|_|"necessary auxiliary half-width overflow")?;
    let width=select_half_width(required_half_width,mol.ctrl.pbc_coulomb_aux_layers,"pbc_coulomb_aux_layers",0)?;
    let cells=width.checked_mul(2).and_then(|n|n.checked_add(1)).ok_or("auxiliary domain cell count overflow")?;
    let half_width=checked_i32(width)?;
    let mut combined_env=mol.cint_env.clone();combined_env.extend(&mol.cint_aux_env);
    let basis:Vec<_>=mol.geom.unit_cell_index.iter().map(|&atom|read_atom_basis(atom,&mol.cint_aux_bas,&combined_env,mol,MAX_AUX_ANGULAR)).collect::<Result<_,_>>()?;
    let primitive_nao=basis.iter().try_fold(0usize,|n,b|n.checked_add(b.nao)).ok_or("primitive auxiliary dimension overflow")?;
    primitive_nao.checked_mul(primitive_nao).ok_or("primitive auxiliary size overflow")?;
    let nao=primitive_nao.checked_mul(cells).ok_or("auxiliary domain dimension overflow")?;
    if nao==0 {return Err("local auxiliary space has no functions".into());}
    checked_i32(primitive_nao-1)?;
    let mut domain=AuxDomain{native:Native::new(),primitive_native:Native::new(),shells:Vec::new(),cell_indices:Vec::new(),primitive_indices:Vec::new(),
        primitive_atoms:Vec::new(),shell_ranges:Vec::new(),primitive_shell_ranges:Vec::new(),charge:Vec::new(),dipole:Vec::new(),nao,primitive_nao,required_half_width,half_width};
    let primitive_shells=basis.iter().try_fold(0usize,|n,b|n.checked_add(b.shells.len())).ok_or("primitive auxiliary shell count overflow")?;
    let domain_shells=primitive_shells.checked_mul(cells).ok_or("auxiliary domain shell count overflow")?;
    checked_i32(domain_shells)?;
    reserve(&mut domain.shells,domain_shells,"auxiliary shells")?;
    reserve(&mut domain.shell_ranges,domain_shells,"auxiliary shell ranges")?;
    reserve(&mut domain.primitive_shell_ranges,primitive_shells,"primitive auxiliary shell ranges")?;
    reserve(&mut domain.cell_indices,nao,"auxiliary cell indices")?;
    reserve(&mut domain.primitive_indices,nao,"primitive auxiliary indices")?;
    reserve(&mut domain.primitive_atoms,nao,"primitive auxiliary atoms")?;
    reserve(&mut domain.charge,nao,"auxiliary charges")?;
    reserve(&mut domain.dipole,nao,"auxiliary dipoles")?;
    for cell in -half_width..=half_width {
        let mut primitive_offset=0usize;
        for (a,atom_basis) in basis.iter().enumerate() {
            let position=[run.positions[a][0],run.positions[a][1],run.positions[a][2]];
            let center=add(position,lattice[0].map(|x|f64::from(cell)*x));
            for shell in &atom_basis.shells {
                let offset=domain.cell_indices.len();
                domain.native.append_shell(atom_basis.number,center,shell)?;
                if cell==0 {
                    domain.primitive_native.append_shell(atom_basis.number,position,shell)?;
                    domain.primitive_shell_ranges.push([(primitive_offset+shell.offset) as u64,shell.size() as u64]);
                }
                domain.shell_ranges.push([offset as u64,shell.size() as u64]);
                domain.shells.push(AuxShell{number:atom_basis.number,center,shell:shell.clone(),domain_offset:offset});
                for local in 0..shell.size() {
                    domain.cell_indices.push([cell,0,0]);
                    domain.primitive_indices.push(checked_i32(primitive_offset+shell.offset+local)?);
                    domain.primitive_atoms.push(checked_i32(a)?);
                }
                let (charge,dipole)=aux_moments(shell,center);domain.charge.extend(charge);domain.dipole.extend(dipole);
            }
            primitive_offset+=atom_basis.nao;
        }
    }
    Ok(domain)
}

fn near_field_plan(aux:&AuxDomain,lattice:&Mat3,requested_half_width:Option<usize>)->Result<NearFieldPlan,Error> {
    let length=dot(lattice[0],lattice[0]).sqrt();
    if !length.is_finite()||length<=0.0 {return Err("invalid 1D period for Coulomb near-field correction".into());}
    let mut original=Vec::new();
    for shell in &aux.shells {
        if aux.cell_indices[shell.domain_offset][0]==0 {
            let mut primitive=shell.clone();
            primitive.domain_offset=usize::try_from(aux.primitive_indices[shell.domain_offset]).map_err(|_|"negative primitive auxiliary index")?;
            original.push(primitive);
        }
    }
    let minimum_exponent=original.iter().flat_map(|s|s.shell.exponents.iter().copied()).fold(f64::INFINITY,f64::min);
    let beta=(minimum_exponent*0.5).min(1.0/(length*length));
    if !beta.is_finite()||beta<=0.0 {return Err("invalid smooth auxiliary Gaussian exponent".into());}
    let axial_positions:Vec<_>=original.iter().map(|s|dot(s.center,lattice[0])/length).collect();
    let axial_extent=axial_positions.iter().copied().fold(f64::NEG_INFINITY,f64::max)-axial_positions.iter().copied().fold(f64::INFINITY,f64::min);
    let nominal=(axial_extent/length+(2.0*NEAR_FIELD_TOLERANCE.ln().abs()/beta).sqrt()/length).ceil();
    if !nominal.is_finite()||nominal<0.0||nominal>i32::MAX as f64 {
        return Err("near-field axial translation is not a finite nonnegative signed 32-bit index".into());
    }
    let nominal_half_width=nominal as usize;
    let minimum_exported_half_width=nominal_half_width.checked_add(NEAR_FIELD_TAIL_LAYERS).ok_or("near-field axial domain overflow")?;
    let exported_half_width=select_half_width(minimum_exported_half_width,requested_half_width,"pbc_coulomb_near_layers",0)?;
    let matrix_size=exported_half_width.checked_mul(2).and_then(|n|n.checked_add(1)).and_then(|n|n.checked_mul(aux.primitive_nao)).and_then(|n|n.checked_mul(aux.primitive_nao)).ok_or("near-field matrix dimension overflow")?;
    let shell_calls=exported_half_width.checked_add(1).and_then(|n|n.checked_mul(original.len())).and_then(|n|n.checked_mul(original.len())).and_then(|n|n.checked_mul(2)).ok_or("near-field integral count overflow")?;
    let mut smooth=Vec::new();let mut smooth_native=Native::new();
    for shell in &original {
        let mut replacement=shell.clone();
        replacement.shell=smooth_shell(&shell.shell,beta)?;
        smooth_native.append_shell(replacement.number,replacement.center,&replacement.shell)?;
        smooth.push(replacement);
    }
    Ok(NearFieldPlan{original,smooth,smooth_native,beta,axial_extent,nominal_half_width,minimum_exported_half_width,exported_half_width,matrix_size,shell_calls})
}

fn smooth_shell(shell:&Shell,beta:f64)->Result<Shell,Error> {
    if !beta.is_finite()||beta<=0.0 {return Err("smooth auxiliary exponent must be finite and positive".into());}
    let l=shell.l as f64;let nprim=shell.exponents.len();
    let mut coefficients=Vec::new();
    for ctr in 0..shell.nctr {
        let coefficient=beta.powf(l+1.5)*(0..nprim).map(|p|shell.coefficients[ctr*nprim+p]*shell.exponents[p].powf(-l-1.5)).sum::<f64>();
        if !coefficient.is_finite() {return Err("nonfinite multipole-preserving smooth auxiliary coefficient".into());}
        // Preserve zero multipoles as zero functions; never renormalize.
        coefficients.push(coefficient);
    }
    Ok(Shell{l:shell.l,nctr:shell.nctr,exponents:vec![beta],coefficients,offset:shell.offset})
}

fn near_field_integrals(plan:&NearFieldPlan,aux:&AuxDomain,lattice:&Mat3,available:Option<usize>)->Result<NearFieldOutput,Error> {
    let half=checked_i32(plan.exported_half_width)?;
    let translation_count=plan.exported_half_width.checked_mul(2).and_then(|n|n.checked_add(1)).ok_or("near-field translation count overflow")?;
    let mut translations=Vec::new();
    reserve(&mut translations,translation_count,"near-field translations")?;
    translations.extend((-half..=half).map(|r|[r,0,0]));
    let square=aux.primitive_nao.checked_mul(aux.primitive_nao).ok_or("near-field primitive matrix size overflow")?;
    let mut correction=filled_vec(plan.matrix_size,0.0,"near-field correction")?;
    for r in 0..=plan.exported_half_width {
        let shift=lattice[0].map(|x|r as f64*x);
        let positive=(plan.exported_half_width+r)*square;
        let negative=(plan.exported_half_width-r)*square;
        for (ia,left) in plan.original.iter().enumerate() {
            for (ib,right) in plan.original.iter().enumerate() {
                let mut original=Native::new();original.append_shell(left.number,left.center,&left.shell)?;
                original.append_shell(right.number,add(right.center,shift),&right.shell)?;
                let a=&plan.smooth[ia];let b=&plan.smooth[ib];
                let mut smooth=Native::new();smooth.append_shell(a.number,a.center,&a.shell)?;
                smooth.append_shell(b.number,add(b.center,shift),&b.shell)?;
                let ni=left.shell.size();let nj=right.shell.size();
                let raw=shell_integral(&original,Integral::Metric,&[ni,nj],available)?;
                let soft=shell_integral(&smooth,Integral::Metric,&[ni,nj],remaining_budget(available,byte_count::<f64>(raw.len())?,"near-field shell buffers")?)?;
                for j in 0..nj {for i in 0..ni {
                    let value=raw[i+ni*j]-soft[i+ni*j];
                    let row=left.domain_offset+i;let col=right.domain_offset+j;
                    correction[positive+row*aux.primitive_nao+col]=value;
                    if r!=0 {correction[negative+col*aux.primitive_nao+row]=value;}
                }}
            }
        }
    }
    let mut maximum_abs_by_translation=Vec::new();
    reserve(&mut maximum_abs_by_translation,translation_count,"near-field tail diagnostics")?;
    maximum_abs_by_translation.extend(correction.chunks_exact(square).map(|m|m.iter().map(|x|x.abs()).fold(0.0,f64::max)));
    if correction.iter().any(|x|!x.is_finite()) {return Err("nonfinite auxiliary near-field correction".into());}
    Ok(NearFieldOutput{translations,correction,maximum_abs_by_translation})
}

enum Integral { Metric, ThreeCenter, Overlap, Position }

/// Shell-only calls using the exact public libcint C interface.
/// Only an explicitly supplied user memory budget constrains workspace size.
fn shell_integral(native:&Native,kind:Integral,shape:&[usize],available_bytes:Option<usize>)->Result<Vec<f64>,Error> {
    let size=shape.iter().try_fold(1usize,|n,&d|n.checked_mul(d)).ok_or("selected shell dimension overflow")?;
    let bytes=size.checked_mul(8).ok_or("selected shell byte count overflow")?;
    remaining_budget(available_bytes,bytes,"selected shell buffer")?;
    let natm=checked_i32(native.atm.len())?;let nbas=checked_i32(native.bas.len())?;
    let shells=[0_i32,1,2];
    let function=match kind {
        Integral::Metric=>cint_ffi::int2c2e_sph,
        Integral::ThreeCenter=>cint_ffi::int3c2e_sph,
        Integral::Overlap=>cint_ffi::int1e_ovlp_sph,
        Integral::Position=>cint_ffi::int1e_r_sph,
    };
    let cache_size=unsafe {function(null_mut(),null(),shells.as_ptr(),native.atm.as_ptr() as *const c_int,natm,native.bas.as_ptr() as *const c_int,nbas,native.env.as_ptr(),null(),null_mut())};
    let cache_size=usize::try_from(cache_size).map_err(|_|"libcint returned a negative cache size")?;
    let workspace_bytes=cache_size.max(1).checked_mul(8).and_then(|n|n.checked_add(bytes)).ok_or("libcint shell workspace overflow")?;
    remaining_budget(available_bytes,workspace_bytes,"libcint selected-shell workspace")?;
    let mut buffer=filled_vec(size,0.0,"selected shell integral buffer")?;
    let mut cache=filled_vec(cache_size.max(1),0.0,"libcint shell cache")?;
    let status=unsafe {function(buffer.as_mut_ptr(),null(),shells.as_ptr(),native.atm.as_ptr() as *const c_int,natm,native.bas.as_ptr() as *const c_int,nbas,native.env.as_ptr(),null(),cache.as_mut_ptr())};
    if status<0||buffer.iter().any(|v|!v.is_finite()) {return Err("libcint failed to return finite selected Coulomb integrals".into());}
    Ok(buffer)
}

fn write_string(group:&hdf5::Group,name:&str,value:&str)->Result<(),Error> {
    group.new_attr::<VarLenUnicode>().create(name)?.write_scalar(&VarLenUnicode::from_str(value)?)?;
    Ok(())
}

fn write_json(group:&hdf5::Group,name:&str,value:&serde_json::Value)->Result<(),Error> {
    let bytes=serde_json::to_vec(value)?;
    group.new_dataset::<u8>().shape(bytes.len()).create(name)?.write_raw(&bytes)?;
    Ok(())
}

/// Add one complete, versioned group to the already-open response sidecar.
pub(super) fn export(file:&hdf5::File,mol:&Molecule,run:&PairRun,response_json:&[u8])->Result<(),Error> {
    check_input(mol)?;
    if !mol.ctrl.pbc_coulomb_enabled(&mol.geom) { return Ok(()); }
    match mol.ctrl.pbc_coulomb_representation.as_str() {
        "density_fit" => density::export_response(file,mol,run,response_json),
        "raw_integrals" => export_raw_integrals(file,mol,run,response_json),
        _ => Err("unsupported Coulomb export representation".into()),
    }
}

// Retained verbatim raw-integral calculation path for old-format diagnostics.
fn export_raw_integrals(file:&hdf5::File,mol:&Molecule,run:&PairRun,response_json:&[u8])->Result<(),Error> {
    check_input(mol)?;
    if !mol.ctrl.pbc_coulomb_enabled(&mol.geom) {return Ok(());}
    if run.lattice.len()!=3||run.lattice.iter().any(|r|r.len()!=3)||run.positions.iter().any(|r|r.len()!=3) {return Err("invalid response geometry shape for Coulomb export".into());}
    let lattice:Mat3=std::array::from_fn(|i|std::array::from_fn(|j|run.lattice[i][j]));
    let aux=auxiliary_domain(mol,run,&lattice)?;
    let near_plan=near_field_plan(&aux,&lattice,mol.ctrl.pbc_coulomb_near_layers)?;
    let (bases,mixtures,raw_components)=components(mol,run,&lattice)?;
    let mut row_offsets=BTreeMap::new();let mut pair_indices=Vec::new();
    let pair_count=run.pair_model.pairs.iter().try_fold(0usize,|n,pair| {
        let na=run.pair_model.cell_ao_offsets[pair.key.a+1].checked_sub(run.pair_model.cell_ao_offsets[pair.key.a])?;
        let nb=run.pair_model.cell_ao_offsets[pair.key.b+1].checked_sub(run.pair_model.cell_ao_offsets[pair.key.b])?;
        n.checked_add(na.checked_mul(nb)?)
    }).ok_or("selected AO-pair count overflow or invalid offsets")?;
    reserve(&mut pair_indices,pair_count,"selected AO-pair indices")?;
    for pair in &run.pair_model.pairs {
        row_offsets.insert(pair.key,pair_indices.len());
        let start_a=run.pair_model.cell_ao_offsets[pair.key.a];let end_a=run.pair_model.cell_ao_offsets[pair.key.a+1];
        let start_b=run.pair_model.cell_ao_offsets[pair.key.b];let end_b=run.pair_model.cell_ao_offsets[pair.key.b+1];
        for i in start_a..end_a {for j in start_b..end_b {
            pair_indices.push([pair.key.r[0],pair.key.r[1],pair.key.r[2],checked_i32(i)?,checked_i32(j)?]);
        }}
    }
    let n_pair=pair_indices.len();
    let (metric_size,three_size,storage_bytes)=dense_layout(aux.nao,n_pair,near_plan.matrix_size)?;
    let budget=memory_budget(mol)?;
    // Account for the dense output and known metadata payload before allocating
    // the dense matrices. This is a lower-bound estimate, not process RSS;
    // allocator, HDF5, tree-node overhead and the retained SCF data are additional.
    let component_bytes=byte_count::<(ComponentKey,f64)>(mixtures.len())?;
    let native_env_bytes=byte_count::<f64>(aux.native.env.len())?;
    let pair_index_bytes=byte_count::<[i32;5]>(pair_indices.len())?;
    let overhead=component_bytes.checked_add(native_env_bytes)
        .and_then(|n|n.checked_add(pair_index_bytes)).ok_or("RI metadata memory overflow")?;
    let used=storage_bytes.checked_add(overhead).ok_or("RI total memory overflow")?;
    let available=remaining_budget(budget,used,"selected Coulomb RI export")?;
    let metric_calls=aux.shells.len().checked_add(1).and_then(|n|n.checked_mul(aux.shells.len())).map(|n|n/2).ok_or("metric shell call overflow")?;
    let mut selected_calls=0usize;let mut moment_calls=0usize;
    for component in mixtures.keys() {
        let shell_pairs=bases[component.left_basis].shells.len().checked_mul(bases[component.right_basis].shells.len()).ok_or("orbital shell pair count overflow")?;
        let calls=shell_pairs.checked_mul(aux.shells.len()).ok_or("selected shell call overflow")?;
        selected_calls=selected_calls.checked_add(calls).ok_or("selected shell call overflow")?;
        moment_calls=moment_calls.checked_add(shell_pairs.checked_mul(2).ok_or("pair moment call count overflow")?).ok_or("pair moment call count overflow")?;
    }
    let total_calls=selected_calls.checked_add(metric_calls).and_then(|n|n.checked_add(near_plan.shell_calls)).and_then(|n|n.checked_add(moment_calls)).ok_or("integral call count overflow")?;
    let mut metric=filled_vec(metric_size,0.0,"auxiliary Coulomb metric")?;
    let mut three=filled_vec(three_size,0.0,"selected three-center integrals")?;
    let mut pair_charge=filled_vec(n_pair,0.0,"pair-density charges")?;
    let mut pair_dipole=filled_vec(n_pair,[0.0;3],"pair-density dipoles")?;
    for (i,left) in aux.shells.iter().enumerate() {for right in &aux.shells[..=i] {
        let mut native=Native::new();native.append_shell(left.number,left.center,&left.shell)?;native.append_shell(right.number,right.center,&right.shell)?;
        let ni=left.shell.size();let nj=right.shell.size();
        let buffer=shell_integral(&native,Integral::Metric,&[ni,nj],available)?;
        for j in 0..nj {for i in 0..ni {
            let value=buffer[i+ni*j];let row=left.domain_offset+i;let col=right.domain_offset+j;
            metric[row*aux.nao+col]=value;metric[col*aux.nao+row]=value;
        }}
    }}
    for (component,&weight) in &mixtures {
        let left=&bases[component.left_basis];let right=&bases[component.right_basis];
        let row_start=*row_offsets.get(&component.pair).ok_or("missing selected AO pair row")?;
        let expected_left=run.pair_model.cell_ao_offsets[component.pair.a+1]-run.pair_model.cell_ao_offsets[component.pair.a];
        let expected_right=run.pair_model.cell_ao_offsets[component.pair.b+1]-run.pair_model.cell_ao_offsets[component.pair.b];
        if left.nao!=expected_left||right.nao!=expected_right {return Err("transformed native radial shell dimension differs from target AO layout".into());}
        for a in &left.shells {for b in &right.shells {
            let na=a.size();let nb=b.size();
            let mut moment_native=Native::new();
            moment_native.append_shell(left.number,from_bits(component.left_center),a)?;
            moment_native.append_shell(right.number,from_bits(component.right_center),b)?;
            let charge=shell_integral(&moment_native,Integral::Overlap,&[na,nb],available)?;
            let dipole=shell_integral(&moment_native,Integral::Position,&[na,nb,3],remaining_budget(available,byte_count::<f64>(charge.len())?,"pair-moment shell buffers")?)?;
            for j in 0..nb {for i in 0..na {
                let row=row_start+(a.offset+i)*right.nao+b.offset+j;
                pair_charge[row]+=weight*charge[i+na*j];
                for d in 0..3 {pair_dipole[row][d]+=weight*dipole[i+na*(j+nb*d)];}
            }}
            drop(charge);drop(dipole);drop(moment_native);
            for auxiliary in &aux.shells {
            let mut native=Native::new();native.append_shell(left.number,from_bits(component.left_center),a)?;
            native.append_shell(right.number,from_bits(component.right_center),b)?;
            native.append_shell(auxiliary.number,auxiliary.center,&auxiliary.shell)?;
            let na=a.size();let nb=b.size();let nc=auxiliary.shell.size();
            let buffer=shell_integral(&native,Integral::ThreeCenter,&[na,nb,nc],available)?;
            for c in 0..nc {for j in 0..nb {for i in 0..na {
                let row=row_start+(a.offset+i)*right.nao+b.offset+j;
                three[row*aux.nao+auxiliary.domain_offset+c]+=weight*buffer[i+na*(j+nb*c)];
            }}}
        }}}
    }
    if metric.iter().chain(&three).chain(&pair_charge).chain(pair_dipole.iter().flatten())
        .chain(&aux.charge).chain(aux.dipole.iter().flatten()).any(|v|!v.is_finite()) {
        return Err("nonfinite accumulated Coulomb RI output or density moments".into());
    }
    let blocks:BTreeMap<_,_>=run.pair_model.real_space_blocks.iter().map(|b|(b.r,b)).collect();
    let cell_nao=*run.pair_model.cell_ao_offsets.last().ok_or("missing primitive AO offsets")?;
    let mut charge_overlap_max_error=0.0_f64;
    for (row,index) in pair_indices.iter().enumerate() {
        let block=blocks.get(&[index[0],index[1],index[2]]).ok_or("selected Coulomb pair has no overlap block")?;
        let expected=block.overlap[index[3] as usize+cell_nao*index[4] as usize];
        if !expected.is_finite() {return Err("nonfinite target overlap in raw Coulomb export".into());}
        charge_overlap_max_error=charge_overlap_max_error.max((pair_charge[row]-expected).abs());
    }
    let mut quality=quality::QualityAudit::default();
    quality.observe("density_charge_overlap", "raw_coulomb_export",
        "native density charge differs from S(R); retaining computed integrals and moments",
        charge_overlap_max_error,5e-10,serde_json::Value::Null)?;
    quality.recommended_layers("pbc_coulomb_aux_layers",aux.half_width as usize,aux.required_half_width)?;
    quality.recommended_layers("pbc_coulomb_near_layers",near_plan.exported_half_width,near_plan.minimum_exported_half_width)?;
    let near=near_field_integrals(&near_plan,&aux,&lattice,available)?;
    let group=file.create_group("coulomb_ri")?;
    group.new_attr::<u32>().create("schema_version")?.write_scalar(&1u32)?;
    write_string(&group,"schema","rest.rrs_pbc.coulomb_ri.v1")?;
    write_string(&group,"kernel","full_coulomb")?;write_string(&group,"boundary","open_transverse_1d")?;
    write_string(&group,"definition","raw_three_center")?;write_string(&group,"matrix_order","C")?;
    group.new_dataset::<f64>().shape([aux.nao,aux.nao]).create("metric")?.write_raw(&metric)?;
    group.new_dataset::<f64>().shape([n_pair,aux.nao]).create("three_center")?.write_raw(&three)?;
    group.new_dataset::<i32>().shape([n_pair,5]).create("pair_indices")?.write_raw(&flatten_rows(&pair_indices)?)?;
    group.new_dataset::<i32>().shape([aux.nao,3]).create("aux_cell_indices")?.write_raw(&flatten_rows(&aux.cell_indices)?)?;
    group.new_dataset::<i32>().shape(aux.nao).create("primitive_aux_indices")?.write_raw(&aux.primitive_indices)?;
    group.new_dataset::<i32>().shape(aux.nao).create("aux_primitive_atoms")?.write_raw(&aux.primitive_atoms)?;
    group.new_dataset::<f64>().shape(aux.nao).create("aux_charge")?.write_raw(&aux.charge)?;
    group.new_dataset::<f64>().shape([aux.nao,3]).create("aux_dipole")?.write_raw(&flatten_rows(&aux.dipole)?)?;
    group.new_dataset::<f64>().shape(n_pair).create("pair_density_charge")?.write_raw(&pair_charge)?;
    group.new_dataset::<f64>().shape([n_pair,3]).create("pair_density_dipole")?.write_raw(&flatten_rows(&pair_dipole)?)?;
    group.new_dataset::<u8>().shape(response_json.len()).create("source_response_basis_json")?.write_raw(response_json)?;
    group.new_dataset::<i32>().shape([near.translations.len(),3]).create("near_field_R_indices")?.write_raw(&flatten_rows(&near.translations)?)?;
    group.new_dataset::<f64>().shape([near.translations.len(),aux.primitive_nao,aux.primitive_nao]).create("near_field_correction")?.write_raw(&near.correction)?;
    group.new_dataset::<f64>().shape(near.translations.len()).create("near_field_max_abs")?.write_raw(&near.maximum_abs_by_translation)?;
    write_json(&group,"aux_basis_json",&json!({"cint_type":"spheric","cint_atm":aux.native.atm,"cint_bas":aux.native.bas,"cint_env":aux.native.env,
        "nao":aux.nao,"shell_ao_ranges":aux.shell_ranges,"length_unit":"bohr","native_radial_coefficients":true,
        "center_layout":"one native center record per shell; repeated coordinates are intentional", "angular_order":"real libcint spherical; p:x,y,z; d:xy,yz,z2,xz,x2-y2; higher l native libcint"}))?;
    write_json(&group,"primitive_aux_basis_json",&json!({"cint_type":"spheric","cint_atm":aux.primitive_native.atm,"cint_bas":aux.primitive_native.bas,
        "cint_env":aux.primitive_native.env,"nao":aux.primitive_nao,"shell_ao_ranges":aux.primitive_shell_ranges,"length_unit":"bohr","native_radial_coefficients":true}))?;
    write_json(&group,"smooth_aux_basis_json",&json!({"cint_type":"spheric","cint_atm":near_plan.smooth_native.atm,"cint_bas":near_plan.smooth_native.bas,
        "cint_env":near_plan.smooth_native.env,"nao":aux.primitive_nao,"shell_ao_ranges":aux.primitive_shell_ranges,"length_unit":"bohr","native_radial_coefficients":true,
        "beta_bohr_inverse_squared":near_plan.beta,"coefficient_rule":"beta^(l+3/2) sum_p c_p alpha_p^(-l-3/2); no renormalization, zero functions retained"}))?;
    let mut export_audit=json!({"schema":"rest.rrs_pbc.coulomb_ri_audit.v1","kernel":"1/r12; libcint range omega exactly zero",
        "axial_domain_cells":[-aux.half_width,aux.half_width],"domain_rule":"all primitive auxiliary centers in [-N,+N]; N=pbc_coulomb_aux_layers when supplied, otherwise max(abs(R0)); smaller explicit N carries a convergence warning; no transverse copies",
        "auxiliary_required_half_width":aux.required_half_width,"auxiliary_requested_half_width":mol.ctrl.pbc_coulomb_aux_layers,"auxiliary_exported_half_width":aux.half_width,
        "finite_fit_domain":true,"domain_convergence_not_established":true,"primitive_aux_count":aux.primitive_nao,"domain_aux_count":aux.nao,"pair_density_count":n_pair,
        "metric_shell_calls":metric_calls,"selected_three_center_shell_calls":selected_calls,"raw_density_components":raw_components,"bitwise_deduplicated_density_components":mixtures.len(),
        "near_field_2c_shell_calls":near_plan.shell_calls,"pair_moment_1e_shell_calls":moment_calls,"total_native_shell_calls":total_calls,
        "pair_density_charge_vs_exported_overlap_max_error":charge_overlap_max_error,"pair_density_moments":"direct libcint int1e_ovlp_sph/int1e_r_sph of exactly the same projected density mixture; dipoles are absolute primitive-gauge coordinates",
        "near_field_decomposition":{"definition":"D_R=(A0|B_R)_original-(A0_tilde|B_R_tilde)_smooth; BOTH endpoints smoothed in the second integral",
            "physical_kernel":"full 1/r12 in both integrals; numerical compensation, not physical softening","beta_bohr_inverse_squared":near_plan.beta,
            "beta_rule":"min(minimum primitive-aux exponent / 2, 1 / axial_period^2)","nominal_half_width":near_plan.nominal_half_width,
            "minimum_exported_half_width":near_plan.minimum_exported_half_width,"requested_half_width":mol.ctrl.pbc_coulomb_near_layers,
            "exported_half_width":near_plan.exported_half_width,"minimum_extra_tail_layers_each_side":NEAR_FIELD_TAIL_LAYERS,
            "extra_tail_layers_each_side":near_plan.exported_half_width.saturating_sub(near_plan.nominal_half_width),"axial_center_extent_bohr":near_plan.axial_extent,
            "user_control":"pbc_coulomb_near_layers selects the exported half-width; a smaller value than the automatic estimate plus tail layers carries a convergence warning",
            "extent_rule":"ceil(axial_center_extent/L + sqrt(2*abs(log(tol))/beta)/L)","nominal_tolerance":NEAR_FIELD_TOLERANCE,
            "tail_max_abs_dataset":"near_field_max_abs; diagnostic only, no unverified asymptotic error guarantee","periodic_reassembly":"V(q)=V_smooth_FT(q)+sum_R exp(+i q dot R) D_R; performed only in postprocessing"},
        "dense_output_bytes":storage_bytes,"export_allowance_bytes":budget,"maximum_single_shell_bytes":serde_json::Value::Null,
        "resource_policy":"no fixed export or shell cap; max_memory, when supplied, is a user budget; estimates exclude process overhead and retained SCF data",
        "source_sample_weighting":run.audit["sample_weighting"],
        "orbital_transformation":"native angular representation cancels D(C^-1); transform source centers with C and bra-recentering affine shift, retain source radial data and contraction order",
        "auxiliary_rotation":"none; every density is integrated against one fixed finite native auxiliary domain",
        "fit_applied":false,"metric_inverse_applied":false,"four_center_integrals":false,"full_cluster_three_center_tensor":false,
        "binding":"source_response_basis_json is byte-for-byte the parent response_basis_json; exact pair_indices enumerate only recorded non-padding AO pair support"});
    quality.write_to(&mut export_audit);
    write_json(&group,"audit_json",&export_audit)?;
    group.new_attr::<u8>().create("quality_passed")?.write_scalar(&u8::from(export_audit["quality_passed"]==true))?;
    group.new_attr::<u8>().create("complete")?.write_scalar(&1u8)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auxiliary_charge_and_dipole_keep_native_normalization() {
        let center=[0.2,-0.3,0.7];
        for l in 0..=4 {
            let shell=Shell{l,nctr:1,exponents:vec![0.7],coefficients:vec![1.3],offset:0};
            let (charge,dipole)=aux_moments(&shell,center);
            assert_eq!(charge.len(),2*l+1);
            if l==0 {assert!(charge[0]>0.0);for d in 0..3 {assert!((dipole[0][d]-charge[0]*center[d]).abs()<1.0e-14);}}
            if l>0 {assert!(charge.iter().all(|&x|x==0.0));}
            if l==1 {assert!(dipole[0][0]>0.0);assert_eq!(dipole[0][0],dipole[1][1]);assert_eq!(dipole[1][1],dipole[2][2]);}
            if l>1 {assert!(dipole.iter().flatten().all(|&x|x==0.0));}
        }
    }

    #[test]
    fn finite_native_builder_preserves_full_kernel_and_row_lengths() {
        let mut native=Native::new();
        let shell=Shell{l:3,nctr:2,exponents:vec![1.1,0.4],coefficients:vec![0.3,0.2,0.4,-0.1],offset:0};
        native.append_shell(6,[0.0;3],&shell).unwrap();
        assert_eq!(native.env[8],0.0);
        assert_eq!(native.bas[0][1],3);assert_eq!(native.bas[0][3],2);
        assert_eq!(native.env[native.bas[0][5] as usize],1.1);
        assert_eq!(native.env[native.bas[0][6] as usize],0.3);
    }

    #[test]
    fn smoothing_keeps_each_contraction_multipole_and_zero_functions() {
        for l in 0..=6 {
            let shell=Shell{l,nctr:2,exponents:vec![1.2,0.3],coefficients:vec![0.7,-0.4,0.0,0.0],offset:7};
            let smooth=smooth_shell(&shell,0.07).unwrap();
            let exponent=l as f64+1.5;
            let original=0.7*1.2_f64.powf(-exponent)-0.4*0.3_f64.powf(-exponent);
            let recovered=smooth.coefficients[0]*0.07_f64.powf(-exponent);
            assert!((original-recovered).abs()<1.0e-12*original.abs().max(1.0));
            assert_eq!(smooth.coefficients[1],0.0);
            assert_eq!(smooth.nctr,2);assert_eq!(smooth.offset,7);
        }
    }

    #[test]
    fn automatic_export_preserves_nonperiodic_and_legacy_input() {
        let mut mol=Molecule::init_mol();
        assert!(mol.ctrl.save_pbc_matrix && mol.ctrl.save_pbc_coulomb);
        assert!(!mol.ctrl.pbc_coulomb_enabled(&mol.geom));
        assert!(check_input(&mol).is_ok());
        mol.geom.rrs_pbc=true;
        mol.geom.pbc_dim=1;
        assert!(check_input(&mol).is_ok()); // legacy max_step path
        mol.geom.rrs_pbc_cell_layers=Some(1);
        assert!(mol.ctrl.pbc_coulomb_enabled(&mol.geom));
        assert!(check_input(&mol).unwrap_err().to_string().contains("initialized REST auxiliary basis"));
        mol.ctrl.save_pbc_matrix=false;
        assert!(check_input(&mol).is_ok()); // programmatic matrix opt-out
    }

    #[test]
    fn memory_budget_has_no_implicit_export_cap() {
        assert_eq!(export_memory_budget(None).unwrap(),None);
        if usize::BITS >= 64 {
            assert_eq!(export_memory_budget(Some(8000.0)).unwrap(),Some(8_000_000_000_u64 as usize));
        }
        assert!(export_memory_budget(Some(0.0)).is_err());
        assert!(export_memory_budget(Some(f64::NAN)).is_err());
        assert!(export_memory_budget(Some(f64::INFINITY)).is_err());
        assert!(export_memory_budget(Some(f64::MAX)).is_err());
        assert_eq!(remaining_budget(None,usize::MAX,"test").unwrap(),None);
        assert_eq!(remaining_budget(Some(10),10,"test").unwrap(),Some(0));
        assert!(remaining_budget(Some(10),11,"test").is_err());
    }

    #[test]
    fn dense_layout_accepts_large_shapes_without_allocating() {
        if usize::BITS >= 64 {
            let (metric,three,bytes)=dense_layout(8904,281600,0).unwrap();
            assert_eq!(metric,79_281_216);
            assert_eq!(three,2_507_366_400_u64 as usize);
            assert_eq!(bytes,20_702_192_128_u64 as usize);
        }
        assert!(dense_layout(usize::MAX,1,0).is_err());
    }

    #[test]
    fn allocations_report_capacity_overflow_without_large_allocations() {
        assert_eq!(filled_vec(3,0.0_f64,"test").unwrap(),vec![0.0;3]);
        assert!(filled_vec(usize::MAX,0.0_f64,"test").is_err());
    }

    #[test]
    fn optional_domains_cannot_reduce_necessary_support() {
        assert_eq!(select_half_width(0,None,"aux",0).unwrap(),0);
        assert_eq!(select_half_width(3,None,"aux",0).unwrap(),3);
        assert_eq!(select_half_width(3,Some(5),"aux",0).unwrap(),5);
        assert_eq!(select_half_width(3,Some(2),"aux",0).unwrap(),2);
        assert_eq!(select_half_width(65,None,"aux",0).unwrap(),65);
        assert_eq!(select_half_width(512,Some(1024),"aux",0).unwrap(),1024);
        assert_eq!(select_half_width(9,Some(12),"near",1).unwrap(),12);
        assert_eq!(select_half_width(9,Some(8),"near",1).unwrap(),8);
        assert_eq!(select_half_width(9,Some(0),"near",0).unwrap(),0);
        assert_eq!(select_half_width(9,Some(65),"near",1).unwrap(),65);
        assert!(select_half_width(0,Some(i32::MAX as usize+1),"aux",0).is_err());
        let mut mol=Molecule::init_mol();
        mol.ctrl.save_pbc_coulomb=false;
        mol.ctrl.pbc_coulomb_aux_layers=Some(0);
        assert!(check_input(&mol).unwrap_err().to_string().contains("save_pbc_coulomb=true"));
        mol.ctrl.pbc_coulomb_aux_layers=None;
        mol.ctrl.pbc_coulomb_near_layers=Some(3);
        assert!(check_input(&mol).unwrap_err().to_string().contains("save_pbc_coulomb=true"));
    }
}
