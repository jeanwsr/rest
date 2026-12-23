//! Finite, rotation-closed atom-pair reconstruction, independent of SCF types.
//!
//! All Cartesian lengths must use the same unit (the REST adapter uses Bohr).
//! Dense matrices and atom-pair blocks use column-major order. The caller
//! supplies verified per-atom radial shells in native AO order; this version
//! supports `0 = s`, `1 = (px, py, pz)` and libcint real spherical
//! `2 = (dxy, dyz, dz2, dxz, dx2-y2)`. Cartesian d shells are not supported.
//! It never infers shells from AO counts. Different contractions are distinct
//! entries in `cell_shells`.
//!
//! A preflighted plan selects either one actual source with its left endpoint
//! in the designated central cell, or the optional historical spatial mean.
//! An observed zero is a measurement, not a missing sample. A pair survives
//! only if its spatial and Hermitian reverse partners were observed. Source
//! blocks are then projected with the complete finite group, including its
//! stabilizers. No unknown matrix element is completed or extrapolated.
//!
//! Neither this conservative mask nor the group projection guarantees positive
//! S(k). The adapter must check overlap positivity before accepting a spectrum.

use std::collections::{BTreeMap, BTreeSet};

#[path = "pair_layers.rs"]
pub mod layers;
#[path = "pair_selection.rs"]
pub mod selection;

pub type Translation = [i32; 3];
pub type Lattice = [[f64; 3]; 3];
type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Debug)]
pub struct GeometryAtom {
    pub number: i32,
    pub position: [f64; 3],
}

#[derive(Clone, Debug)]
pub struct AtomMapping {
    pub cluster_index: usize,
    pub cell_atom: usize,
    pub cell: Translation,
    /// Cartesian distance to the nearest mapped atom missing a member of its
    /// ideal shortest geometric periodic-neighbor shell; None if none exist.
    pub boundary_distance: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Neighbor {
    pub cell: Translation,
    pub cell_atom: usize,
    pub distance: f64,
}

#[derive(Clone, Debug)]
pub struct MappingResult {
    pub mapped: Vec<AtomMapping>,
    pub unmapped: Vec<usize>,
    pub edge_atom_indices: Vec<usize>,
    pub nearest_shells: Vec<Vec<Neighbor>>,
}

#[derive(Clone, Debug)]
pub struct SymmetryOperation {
    /// Fractional column-vector convention: x' = rotation*x + translation.
    pub rotation: [[i32; 3]; 3],
    pub translation: [f64; 3],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct PairKey {
    pub r: Translation,
    pub a: usize,
    pub b: usize,
}

#[derive(Clone, Debug)]
pub struct PairProvenance {
    pub key: PairKey,
    pub distance: f64,
    /// Number of actual directed cluster observations of this key.
    pub sample_count: usize,
    pub source_atom_pairs: Vec<[usize; 2]>,
    pub orbit_id: usize,
    pub orbit_size: usize,
    /// Sum of counts over distinct keys, without counting stabilizers twice.
    pub orbit_total_samples: usize,
}

#[derive(Clone, Debug)]
pub struct DroppedOrbit {
    pub representative: PairKey,
    pub observed_members: usize,
    pub total_members: usize,
    pub missing_members: Vec<PairKey>,
}

#[derive(Clone, Debug)]
pub struct RealSpaceBlock {
    pub r: Translation,
    /// One full primitive-cell AO matrix per spin channel, column-major.
    /// Empty for an overlap-only model; no Hamiltonian was reconstructed.
    pub hamiltonians: Vec<Vec<f64>>,
    pub overlap: Vec<f64>,
}

#[derive(Clone, Debug, Default)]
pub struct PairStats {
    pub mapped_atoms: usize,
    pub unmapped_atoms: usize,
    pub edge_atoms: usize,
    pub eligible_atoms: usize,
    pub excluded_by_buffer: usize,
    pub raw_pair_samples: usize,
    pub observed_pair_keys: usize,
    pub retained_pair_keys: usize,
    pub discarded_pair_keys: usize,
    pub retained_orbits: usize,
    pub group_size: usize,
    pub ignored_nonperiodic_operations: usize,
    pub hamiltonian_change_max: f64,
    pub overlap_change_max: f64,
    pub hamiltonian_covariance_max: f64,
    pub overlap_covariance_max: f64,
}

#[derive(Clone, Debug)]
pub struct PairModel {
    /// Offsets including the final total AO count.
    pub cell_ao_offsets: Vec<usize>,
    pub real_space_blocks: Vec<RealSpaceBlock>,
    /// This is the structural atom-pair support. Zeros in other subblocks of
    /// the packed R arrays are padding, not additional observations.
    pub pairs: Vec<PairProvenance>,
    pub dropped_orbits: Vec<DroppedOrbit>,
    pub mapping: MappingResult,
    pub stats: PairStats,
}

pub struct PairInput<'a> {
    pub lattice: Lattice,
    pub periodic_dim: usize,
    pub cell_atoms: &'a [GeometryAtom],
    pub cluster_atoms: &'a [GeometryAtom],
    pub cell_shells: &'a [Vec<u8>],
    /// (first global AO, number of AOs), one range per cluster atom.
    pub cluster_ao_ranges: &'a [(usize, usize)],
    pub nao: usize,
    pub hamiltonians: &'a [&'a [f64]],
    pub overlap: &'a [f64],
    pub operations: &'a [SymmetryOperation],
    pub cutoff: f64,
    pub boundary_buffer: f64,
    pub tolerance: f64,
}

#[derive(Clone)]
struct ResolvedOperation {
    source: SymmetryOperation,
    permutation: Vec<usize>,
    shifts: Vec<Translation>,
    /// One square column-major D_a for each source atom.
    orbital: Vec<Vec<f64>>,
}

#[derive(Clone)]
struct PairMatrices {
    h: Vec<Vec<f64>>,
    s: Vec<f64>,
    samples: Vec<[usize; 2]>,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}
fn norm(a: [f64; 3]) -> f64 { dot(a, a).sqrt() }
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn row_mul(x: [f64; 3], a: &Lattice) -> [f64; 3] {
    std::array::from_fn(|j| (0..3).map(|i| x[i] * a[i][j]).sum())
}
fn transpose(a: &Lattice) -> Lattice {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}
fn multiply(a: &Lattice, b: &Lattice) -> Lattice {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k]*b[k][j]).sum()))
}
fn inverse(a: &Lattice) -> Result<Lattice> {
    if !a.iter().flatten().all(|x| x.is_finite()) { return Err("Nonfinite lattice.".into()); }
    let det = a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])
        -a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])
        +a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0]);
    if !det.is_finite() || det.abs() < 1e-14 { return Err("Singular lattice, including auxiliary vectors.".into()); }
    let mut result = [[0.0;3];3];
    for i in 0..3 { for j in 0..3 {
        let rows: Vec<_> = (0..3).filter(|&x| x != j).collect();
        let cols: Vec<_> = (0..3).filter(|&x| x != i).collect();
        result[i][j] = (if (i+j)%2 == 0 {1.0} else {-1.0})
            *(a[rows[0]][cols[0]]*a[rows[1]][cols[1]]-a[rows[0]][cols[1]]*a[rows[1]][cols[0]])/det;
    }}
    Ok(result)
}
fn integer(x: f64) -> Result<i32> {
    if !x.is_finite() || x < i32::MIN as f64 + 1.0 || x > i32::MAX as f64 - 1.0 {
        return Err("Lattice translation exceeds the supported i32 range.".into());
    }
    Ok(x as i32)
}
fn checked_i32(x: i64) -> Result<i32> {
    i32::try_from(x).map_err(|_| "Lattice translation overflow.".into())
}
fn add_r(a: Translation, b: Translation) -> Result<Translation> {
    Ok([checked_i32(a[0] as i64+b[0] as i64)?, checked_i32(a[1] as i64+b[1] as i64)?, checked_i32(a[2] as i64+b[2] as i64)?])
}
fn reverse(key: PairKey) -> Result<PairKey> {
    Ok(PairKey {r:[checked_i32(-(key.r[0] as i64))?,checked_i32(-(key.r[1] as i64))?,checked_i32(-(key.r[2] as i64))?],a:key.b,b:key.a})
}
fn validate_geometry(lattice: &Lattice, dim: usize, cell: &[GeometryAtom], cluster: &[GeometryAtom], tol: f64) -> Result<Lattice> {
    if !(1..=3).contains(&dim) || cell.is_empty() || cluster.is_empty() {
        return Err("Need dimension 1..3, a nonempty primitive basis and a nonempty cluster.".into());
    }
    if !tol.is_finite() || tol <= 0.0 { return Err("Geometry tolerance must be positive and finite.".into()); }
    if cell.iter().chain(cluster).any(|a| a.number <= 0 || !a.position.iter().all(|x| x.is_finite())) {
        return Err("Invalid atomic number or nonfinite atomic coordinate.".into());
    }
    inverse(lattice)
}

/// Map all real cluster atoms to the unwrapped primitive basis and detect its
/// geometric edge. "Edge" means a missing member of the shortest ideal
/// periodic-neighbor shell; it is not an element-dependent chemical bond model.
pub fn map_cluster_atoms(lattice: Lattice, periodic_dim: usize, cell_atoms: &[GeometryAtom], cluster_atoms: &[GeometryAtom], tolerance: f64) -> Result<MappingResult> {
    let inv = validate_geometry(&lattice, periodic_dim, cell_atoms, cluster_atoms, tolerance)?;
    let mut mapped = Vec::new();
    let mut unmapped = Vec::new();
    let mut sites = BTreeMap::new();
    for (index, atom) in cluster_atoms.iter().enumerate() {
        let mut candidates = Vec::new();
        for (a, reference) in cell_atoms.iter().enumerate() {
            if atom.number != reference.number { continue; }
            let displacement = sub(atom.position, reference.position);
            let fractional = row_mul(displacement, &inv);
            let mut r = [0;3];
            for d in 0..periodic_dim { r[d] = integer(fractional[d].round())?; }
            if norm(sub(displacement, row_mul(r.map(f64::from), &lattice))) <= tolerance {
                candidates.push((r,a));
            }
        }
        if candidates.len() > 1 { return Err(format!("Cluster atom {index} maps to more than one primitive site.")); }
        if let Some(&(r,a)) = candidates.first() {
            if sites.insert((r,a),index).is_some() { return Err(format!("Duplicate cluster atoms at periodic site {r:?}/{a}.")); }
            mapped.push(AtomMapping {cluster_index:index,cell_atom:a,cell:r,boundary_distance:None});
        } else { unmapped.push(index); }
    }
    if mapped.is_empty() { return Err("No cluster atoms map to the primitive basis.".into()); }
    let shells = nearest_shells(&lattice, &inv, periodic_dim, cell_atoms, tolerance)?;
    let mut edge = Vec::new();
    for atom in &mapped {
        let mut missing = false;
        for neighbor in &shells[atom.cell_atom] {
            if !sites.contains_key(&(add_r(atom.cell,neighbor.cell)?,neighbor.cell_atom)) { missing = true; break; }
        }
        if missing { edge.push(atom.cluster_index); }
    }
    for atom in &mut mapped {
        atom.boundary_distance = edge.iter().map(|&i| norm(sub(cluster_atoms[atom.cluster_index].position,cluster_atoms[i].position)))
            .reduce(f64::min);
    }
    Ok(MappingResult {mapped,unmapped,edge_atom_indices:edge,nearest_shells:shells})
}

/// Select both-endpoint sampling candidates before running SCF. The same
/// validation is reused by `build_pair_model`, so input checks and extraction
/// cannot disagree about an excessive buffer or an absent primitive atom type.
pub fn eligible_atoms(mapping: &MappingResult, boundary_buffer: f64, tolerance: f64, cell_atom_count: usize) -> Result<Vec<AtomMapping>> {
    if !boundary_buffer.is_finite() || boundary_buffer < 0.0 {
        return Err("Boundary buffer must be finite and nonnegative.".into());
    }
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err("Geometry tolerance must be positive and finite.".into());
    }
    if cell_atom_count == 0 || mapping.mapped.iter().any(|m| m.cell_atom >= cell_atom_count) {
        return Err("Mapping contains an invalid primitive atom index.".into());
    }
    if mapping.mapped.iter().any(|m| m.boundary_distance.map_or(false, |d| !d.is_finite() || d < 0.0)) {
        return Err("Mapping contains an invalid boundary distance.".into());
    }
    if boundary_buffer > 0.0 && mapping.edge_atom_indices.is_empty() {
        return Err("Positive boundary buffer requested but no missing-shortest-shell edge was identified.".into());
    }
    let eligible: Vec<_> = mapping.mapped.iter().filter(|atom| {
        boundary_buffer == 0.0 || atom.boundary_distance.map_or(false, |d| d + tolerance >= boundary_buffer)
    }).cloned().collect();
    for a in 0..cell_atom_count {
        if !eligible.iter().any(|m| m.cell_atom == a) {
            return Err(format!("No eligible samples remain for primitive atom {a}; reduce the boundary buffer."));
        }
    }
    Ok(eligible)
}

fn nearest_shells(lattice: &Lattice, inv: &Lattice, dim: usize, atoms: &[GeometryAtom], tol: f64) -> Result<Vec<Vec<Neighbor>>> {
    // Translating an atom by the shortest primitive vector supplies an upper
    // bound on its nearest neighbor. For |delta| <= radius, fractional
    // components obey |R_d+Delta_tau_frac_d| <= radius*||inv(A)[:,d]||.
    // This bounds every candidate even for very unwrapped basis coordinates.
    let radius = lattice[..dim].iter().map(|r| norm(*r)).fold(f64::INFINITY,f64::min);
    let fractional_extent: [f64;3] = std::array::from_fn(|d| {
        (radius+tol)*(0..3).map(|j| inv[j][d]*inv[j][d]).sum::<f64>().sqrt()
    });
    let mut output = Vec::new();
    for (a, atom) in atoms.iter().enumerate() {
        let mut candidates = Vec::new();
        let mut shortest = f64::INFINITY;
        for (b, other) in atoms.iter().enumerate() {
            let displacement = sub(other.position, atom.position);
            let fractional = row_mul(displacement,inv);
            let mut lo = [0;3]; let mut hi = [0;3];
            let mut combinations = 1usize;
            for d in 0..dim {
                lo[d] = integer((-fractional[d]-fractional_extent[d]-1e-10).ceil())?;
                hi[d] = integer((-fractional[d]+fractional_extent[d]+1e-10).floor())?;
                let width = (hi[d] as i64-lo[d] as i64+1).max(0) as usize;
                combinations = combinations.checked_mul(width).ok_or("Neighbor search size overflow.")?;
            }
            for i in lo[0]..=hi[0] { for j in lo[1]..=hi[1] { for k in lo[2]..=hi[2] {
                let r = [i,j,k];
                if a == b && r == [0;3] { continue; }
                let lattice_part = row_mul(r.map(f64::from),lattice);
                let distance = norm(std::array::from_fn(|d| lattice_part[d]+displacement[d]));
                if distance <= tol { return Err("Primitive basis contains coincident periodic sites.".into()); }
                if distance <= radius+tol {
                    shortest = shortest.min(distance);
                    candidates.push(Neighbor {cell:r,cell_atom:b,distance});
                }
            }}}
        }
        if !shortest.is_finite() { return Err(format!("Could not determine the nearest periodic shell for atom {a}.")); }
        output.push(candidates.into_iter().filter(|n| n.distance <= shortest+tol).collect());
    }
    Ok(output)
}

fn orbital_layout_size(layout: &[u8]) -> Result<usize> {
    if layout.is_empty() { return Err("Empty orbital layout for a primitive atom.".into()); }
    layout.iter().try_fold(0usize,|n,&l| match l {
        0 => n.checked_add(1).ok_or_else(|| "AO count overflow.".into()),
        1 => n.checked_add(3).ok_or_else(|| "AO count overflow.".into()),
        2 => n.checked_add(5).ok_or_else(|| "AO count overflow.".into()),
        _ => Err(format!("Pair reconstruction supports verified s/p/d real spherical shells only; found l={l}.")),
    })
}

fn shell_sizes(shells: &[Vec<u8>], n_atoms: usize) -> Result<Vec<usize>> {
    if shells.len() != n_atoms { return Err("cell_shells must contain one verified radial-shell list per primitive atom.".into()); }
    shells.iter().map(|layout| orbital_layout_size(layout)).collect()
}

fn validate_cartesian_orbital_rotation(q: &Lattice) -> Result<()> {
    if !q.iter().flatten().all(|x| x.is_finite()) {
        return Err("Nonfinite Cartesian orbital rotation.".into());
    }
    let qtq = multiply(&transpose(q), q);
    if (0..3).any(|i| (0..3).any(|j|
        (qtq[i][j] - if i == j { 1.0 } else { 0.0 }).abs() > 1e-8)) {
        return Err("Cartesian orbital rotation must be orthogonal.".into());
    }
    Ok(())
}

/// Real spherical d representation in libcint order (xy, yz, z2, xz, x2-y2).
///
/// Each solid harmonic is x^T T_m x, where the symmetric traceless T_m are
/// Frobenius-orthonormal. The common radial/angular normalization cancels:
/// D_ij(Q) = Tr[T_i Q T_j Q^T], so d(Q x) = D(Q) d(x). Here Q acts actively
/// on Cartesian column vectors in fixed global AO axes; a passive coordinate
/// change uses the inverse map. This agrees with the polar-p convention
/// D_p(Q)=Q, for rotations and improper operations.
/// The returned matrix is column-major, as required by rotate_block.
pub fn real_spherical_d_rotation(q: &Lattice) -> Result<Vec<f64>> {
    validate_cartesian_orbital_rotation(q)?;
    let a = 1.0 / 2.0_f64.sqrt();
    let b = 1.0 / 6.0_f64.sqrt();
    let tensors = [
        [[0.0,a,0.0],[a,0.0,0.0],[0.0,0.0,0.0]],
        [[0.0,0.0,0.0],[0.0,0.0,a],[0.0,a,0.0]],
        [[-b,0.0,0.0],[0.0,-b,0.0],[0.0,0.0,2.0*b]],
        [[0.0,0.0,a],[0.0,0.0,0.0],[a,0.0,0.0]],
        [[a,0.0,0.0],[0.0,-a,0.0],[0.0,0.0,0.0]],
    ];
    let mut result = vec![0.0; 25];
    for (j, tensor) in tensors.iter().enumerate() {
        let rotated = multiply(&multiply(q, tensor), &transpose(q));
        for (i, reference) in tensors.iter().enumerate() {
            result[i + 5*j] = reference.iter().flatten().zip(rotated.iter().flatten())
                .map(|(a,b)| a*b).sum();
        }
    }
    Ok(result)
}

/// Native s/p/d representation, one angular-momentum entry per radial contraction.
///
/// Repeated entries remain separate blocks; rotations never mix distinct radial
/// contractions. The active-map convention is chi(Q x)=D(Q)chi(x), with native
/// p=(x,y,z) and d=(xy,yz,z2,xz,x2-y2) angular order. A source atom-pair block
/// therefore transforms as D_a(Q) H_ab D_b(Q)^T, and overlap transforms identically.
/// This function validates Q even for s-only layouts and returns column-major D.
pub fn real_spherical_orbital_rotation(layout: &[u8], q: &Lattice) -> Result<Vec<f64>> {
    let n = orbital_layout_size(layout)?;
    validate_cartesian_orbital_rotation(q)?;
    let matrix_len = n.checked_mul(n).ok_or("Orbital rotation matrix size overflow.")?;
    let mut orbital = Vec::new();
    orbital.try_reserve_exact(matrix_len)
        .map_err(|_| "Could not allocate orbital rotation matrix.".to_string())?;
    orbital.resize(matrix_len, 0.0);
    let d_rotation = if layout.contains(&2) { Some(real_spherical_d_rotation(q)?) } else { None };
    let mut offset = 0;
    for &l in layout {
        match l {
            0 => { orbital[offset+offset*n] = 1.0; offset += 1; }
            1 => {
                for i in 0..3 {for j in 0..3 {orbital[offset+i+(offset+j)*n] = q[i][j];}}
                offset += 3;
            }
            2 => {
                let shell = d_rotation.as_ref().ok_or("Missing validated d-shell rotation.")?;
                for j in 0..5 {for i in 0..5 {orbital[offset+i+(offset+j)*n] = shell[i+j*5];}}
                offset += 5;
            }
            _ => return Err(format!("Unsupported orbital angular momentum l={l}.")),
        }
    }
    Ok(orbital)
}

fn operation_equal(left: &SymmetryOperation, right: &SymmetryOperation, lattice: &Lattice, tol: f64) -> bool {
    if left.rotation != right.rotation { return false; }
    let d = sub(left.translation,right.translation).map(|x| x-x.round());
    norm(row_mul(d,lattice)) <= tol
}

fn resolve_operations(input: &PairInput<'_>, sizes: &[usize]) -> Result<(Vec<ResolvedOperation>,usize)> {
    let inv = inverse(&input.lattice)?;
    let fractional: Vec<_> = input.cell_atoms.iter().map(|a| row_mul(a.position,&inv)).collect();
    let mut result: Vec<ResolvedOperation> = Vec::new(); let mut ignored = 0;
    for operation in input.operations {
        if !operation.translation.iter().all(|x| x.is_finite()) { return Err("Nonfinite symmetry translation.".into()); }
        if (0..3).any(|i| (0..3).any(|j| (i<input.periodic_dim)!=(j<input.periodic_dim) && operation.rotation[i][j]!=0)) {
            ignored += 1; continue;
        }
        let w = operation.rotation.map(|r| r.map(f64::from));
        let q = multiply(&multiply(&transpose(&input.lattice),&w),&transpose(&inv));
        let qtq = multiply(&transpose(&q),&q);
        if (0..3).any(|i| (0..3).any(|j| (qtq[i][j] - if i==j {1.0} else {0.0}).abs()>1e-8)) {
            return Err("Symmetry rotation does not preserve the Cartesian lattice metric.".into());
        }
        let source = SymmetryOperation {rotation:operation.rotation,translation:operation.translation.map(|x|x.rem_euclid(1.0))};
        let mut permutation = Vec::new(); let mut shifts = Vec::new();
        for (a, position) in fractional.iter().enumerate() {
            let image: [f64;3] = std::array::from_fn(|i| dot(w[i],*position)+source.translation[i]);
            let mut matches = Vec::new();
            for (b, target) in fractional.iter().enumerate() {
                if input.cell_atoms[a].number != input.cell_atoms[b].number {continue;}
                let delta = sub(image,*target);
                let residual = delta.map(|x|x-x.round());
                if norm(row_mul(residual,&input.lattice)) <= input.tolerance {
                    let shift = [integer(delta[0].round())?,integer(delta[1].round())?,integer(delta[2].round())?];
                    matches.push((b,shift));
                }
            }
            if matches.len()!=1 {return Err(format!("Symmetry does not uniquely map primitive atom {a}."));}
            let (b,shift) = matches[0];
            if input.cell_shells[a]!=input.cell_shells[b] {return Err("Symmetry-related atoms have different radial-shell layouts.".into());}
            permutation.push(b); shifts.push(shift);
        }
        if permutation.iter().copied().collect::<BTreeSet<_>>().len()!=sizes.len() {return Err("Symmetry atom map is not a permutation.".into());}
        if shifts.iter().any(|s| (input.periodic_dim..3).any(|d|s[d]!=shifts[0][d])) {ignored+=1;continue;}
        if result.iter().any(|r|operation_equal(&source,&r.source,&input.lattice,input.tolerance)) {continue;}
        let orbital = input.cell_shells.iter()
            .map(|layout| real_spherical_orbital_rotation(layout, &q))
            .collect::<Result<Vec<_>>>()?;
        result.push(ResolvedOperation {source,permutation,shifts,orbital});
    }
    let identity=SymmetryOperation{rotation:[[1,0,0],[0,1,0],[0,0,1]],translation:[0.0;3]};
    if !result.iter().any(|r|operation_equal(&identity,&r.source,&input.lattice,input.tolerance)) {
        return Err("A complete symmetry group including identity is required.".into());
    }
    for left in &result {for right in &result {
        let mut w=[[0;3];3];
        for i in 0..3 {for j in 0..3 {w[i][j]=checked_i32((0..3).map(|k|left.source.rotation[i][k] as i64*right.source.rotation[k][j] as i64).sum())?;}}
        let t=std::array::from_fn(|i|left.source.translation[i]+(0..3).map(|j|left.source.rotation[i][j] as f64*right.source.translation[j]).sum::<f64>());
        let product=SymmetryOperation{rotation:w,translation:t};
        if !result.iter().any(|r|operation_equal(&product,&r.source,&input.lattice,input.tolerance)) {
            return Err("Symmetry operations are not closed under composition; provide the full finite group.".into());
        }
    }}
    Ok((result,ignored))
}

fn rotated_pair(key: PairKey, operation: &ResolvedOperation) -> Result<PairKey> {
    let mut r=[0;3];
    for d in 0..3 {
        r[d]=checked_i32((0..3).map(|j|key.r[j] as i64*operation.source.rotation[d][j] as i64).sum::<i64>()
            +operation.shifts[key.b][d] as i64-operation.shifts[key.a][d] as i64)?;
    }
    Ok(PairKey {r,a:operation.permutation[key.a],b:operation.permutation[key.b]})
}
fn pair_orbit(key: PairKey, operations: &[ResolvedOperation]) -> Result<BTreeSet<PairKey>> {
    let mut orbit=BTreeSet::new();
    for operation in operations {let target=rotated_pair(key,operation)?;orbit.insert(target);orbit.insert(reverse(target)?);}
    Ok(orbit)
}
fn pair_distance(key: PairKey, lattice: &Lattice, atoms: &[GeometryAtom]) -> f64 {
    let r=row_mul(key.r.map(f64::from),lattice);
    norm(std::array::from_fn(|d|r[d]+atoms[key.b].position[d]-atoms[key.a].position[d]))
}
fn rotate_block(block: &[f64], da: &[f64], db: &[f64], na: usize, nb: usize) -> Vec<f64> {
    let mut tmp=vec![0.0;na*nb]; let mut out=vec![0.0;na*nb];
    for j in 0..nb {for i in 0..na {for k in 0..na {tmp[i+j*na]+=da[i+k*na]*block[k+j*na];}}}
    for j in 0..nb {for i in 0..na {for k in 0..nb {out[i+j*na]+=tmp[i+k*na]*db[j+k*nb];}}}
    out
}
fn transpose_block(block: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out=vec![0.0;block.len()];
    for i in 0..rows {for j in 0..cols {out[j+i*cols]=block[i+j*rows];}}
    out
}
fn add_scaled(target: &mut [f64], source: &[f64], scale: f64) {
    for (a,b) in target.iter_mut().zip(source) {*a+=scale*b;}
}
fn max_difference(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x,y)|(x-y).abs()).fold(0.0,f64::max)
}

pub fn build_pair_model(input: PairInput<'_>) -> Result<PairModel> {
    build_pair_model_impl(input, None, MatrixContent::HamiltonianAndOverlap)
}

/// New preflighted support; the original distance-only entry point is retained.
pub fn build_pair_model_with_selection(input: PairInput<'_>, plan: &selection::SelectionPlan) -> Result<PairModel> {
    selection::validate_selection_symmetry(&input,plan)?;
    build_pair_model_impl(input,Some(plan),MatrixContent::HamiltonianAndOverlap)
}

/// Reconstruct only overlap using the exact sampling and projection of H/S.
///
/// The caller must supply an empty Hamiltonian channel list, not a fabricated
/// zero Hamiltonian. Every returned block has an empty `hamiltonians` vector;
/// Hamiltonian-related statistics retain their default zero and are not checks
/// of a Hamiltonian. The ordinary H/S entry points still require at least one
/// Hamiltonian channel. Positive S(k) must be tested separately by the caller.
pub fn build_overlap_model_with_selection(input: PairInput<'_>, plan: &selection::SelectionPlan) -> Result<PairModel> {
    if !input.hamiltonians.is_empty() {
        return Err("Overlap-only reconstruction requires an empty Hamiltonian channel list.".into());
    }
    selection::validate_selection_symmetry(&input,plan)?;
    build_pair_model_impl(input,Some(plan),MatrixContent::OverlapOnly)
}

#[derive(Clone, Copy)]
enum MatrixContent { HamiltonianAndOverlap, OverlapOnly }

fn empty_hamiltonian_channels(channels: usize, size: usize) -> Vec<Vec<f64>> {
    // Unlike vec![vec![0.0; size]; 0], this does not construct even a temporary
    // dense Hamiltonian when the overlap-only caller supplied no channels.
    (0..channels).map(|_| vec![0.0;size]).collect()
}

fn build_pair_model_impl(input: PairInput<'_>, plan: Option<&selection::SelectionPlan>, content: MatrixContent) -> Result<PairModel> {
    if !input.cutoff.is_finite() || input.cutoff<=0.0 {return Err("Pair cutoff must be positive and finite.".into());}
    let mut mapping=map_cluster_atoms(input.lattice,input.periodic_dim,input.cell_atoms,input.cluster_atoms,input.tolerance)?;
    let sizes=shell_sizes(input.cell_shells,input.cell_atoms.len())?;
    let mut offsets=vec![0usize];
    for &n in &sizes {offsets.push(offsets.last().unwrap().checked_add(n).ok_or("Cell AO count overflow.")?);}
    let cell_nao=*offsets.last().unwrap();
    let overlap_only=matches!(content,MatrixContent::OverlapOnly);
    if input.nao==0 || (!overlap_only && input.hamiltonians.is_empty()) || input.cluster_ao_ranges.len()!=input.cluster_atoms.len() {
        return Err(if overlap_only {
            "Need a nonzero AO dimension and AO ranges for every cluster atom."
        } else {
            "Need AO ranges for every cluster atom and at least one Hamiltonian channel."
        }.into());
    }
    let dense_size=input.nao.checked_mul(input.nao).ok_or("Cluster matrix size overflow.")?;
    if input.overlap.len()!=dense_size || !input.overlap.iter().all(|x|x.is_finite())
        || input.hamiltonians.iter().any(|h|h.len()!=dense_size || !h.iter().all(|x|x.is_finite())) {
        return Err(if overlap_only {
            "Cluster overlap must be a finite square column-major matrix of dimension nao."
        } else {
            "Cluster H/S must be finite square column-major matrices of dimension nao."
        }.into());
    }
    let mut covered=BTreeSet::new();
    for &(start,length) in input.cluster_ao_ranges {
        let end=start.checked_add(length).ok_or("AO range overflow.")?;
        if end>input.nao {return Err("Cluster AO range exceeds matrix dimension.".into());}
        for ao in start..end {if !covered.insert(ao) {return Err("Cluster atom AO ranges overlap.".into());}}
    }
    for atom in &mapping.mapped {
        if input.cluster_ao_ranges[atom.cluster_index].1!=sizes[atom.cell_atom] {
            return Err(format!("Mapped cluster atom {} AO count disagrees with primitive atom {} shell layout.",atom.cluster_index,atom.cell_atom));
        }
    }
    let eligible=if let Some(plan)=plan {
        mapping.mapped.iter().filter(|m|plan.eligible_indices.contains(&m.cluster_index)).cloned().collect()
    } else {eligible_atoms(&mapping,input.boundary_buffer,input.tolerance,sizes.len())?};
    let (operations,ignored)=resolve_operations(&input,&sizes)?;
    let channels=input.hamiltonians.len();
    let mut observations:BTreeMap<PairKey,PairMatrices>=BTreeMap::new();
    for left in &eligible {for right in &eligible {
        if plan.map_or(false, |selection| !selection.accepts_left_cell(left.cell)) { continue; }
        let r=[checked_i32(right.cell[0] as i64-left.cell[0] as i64)?,checked_i32(right.cell[1] as i64-left.cell[1] as i64)?,checked_i32(right.cell[2] as i64-left.cell[2] as i64)?];
        let key=PairKey{r,a:left.cell_atom,b:right.cell_atom};
        if let Some(plan)=plan {if !plan.ideal_keys.contains(&key) {continue;}}
        else if pair_distance(key,&input.lattice,input.cell_atoms)>input.cutoff+input.tolerance {continue;}
        let na=sizes[key.a]; let nb=sizes[key.b];
        let target=observations.entry(key).or_insert_with(||PairMatrices {h:empty_hamiltonian_channels(channels,na*nb),s:vec![0.0;na*nb],samples:Vec::new()});
        let left_start=input.cluster_ao_ranges[left.cluster_index].0;
        let right_start=input.cluster_ao_ranges[right.cluster_index].0;
        for j in 0..nb {for i in 0..na {
            let index=left_start+i+(right_start+j)*input.nao;
            target.s[i+j*na]+=input.overlap[index];
            for spin in 0..channels {target.h[spin][i+j*na]+=input.hamiltonians[spin][index];}
        }}
        target.samples.push([left.cluster_index,right.cluster_index]);
    }}
    for matrix in observations.values_mut() {
        if plan.map_or(false, |selection| !selection.spatial_average) {
            if matrix.samples.len() != 1 {
                return Err("Central-cell extraction did not produce exactly one actual source per pair type.".into());
            }
            // The single source already is the requested block; do not pool
            // translated observations. Spatial and Hermitian projection follow.
            continue;
        }
        let n=matrix.samples.len() as f64;
        for x in &mut matrix.s {*x/=n;}
        for h in &mut matrix.h {for x in h {*x/=n;}}
    }
    if let Some(plan)=plan {
        if observations.len()!=plan.sample_counts.len() || observations.iter().any(|(key,row)|plan.sample_counts.get(key)!=Some(&row.samples.len())) {
            return Err("Pair sampling differs from its geometry-only preflight; refusing inconsistent response provenance.".into());
        }
        if plan.require_complete && observations.len()!=plan.ideal_keys.len() {
            return Err("A complete pair model lost required source samples after preflight.".into());
        }
    }
    let mut keep=BTreeSet::new(); let mut visited=BTreeSet::new();
    let mut kept_orbits=Vec::new(); let mut dropped=Vec::new();
    for &key in observations.keys() {
        if visited.contains(&key) {continue;}
        let orbit=pair_orbit(key,&operations)?;
        visited.extend(orbit.iter().copied());
        let missing:Vec<_>=orbit.iter().filter(|k|!observations.contains_key(k)).copied().collect();
        if missing.is_empty() {keep.extend(orbit.iter().copied());kept_orbits.push(orbit);}
        else {dropped.push(DroppedOrbit {representative:*orbit.iter().next().unwrap(),observed_members:orbit.len()-missing.len(),total_members:orbit.len(),missing_members:missing});}
    }
    if keep.is_empty() {return Err("No complete observed atom-pair orbit remains.".into());}
    let mut projected:BTreeMap<PairKey,PairMatrices>=keep.iter().map(|&key| {
        let n=sizes[key.a]*sizes[key.b];
        (key,PairMatrices {h:empty_hamiltonian_channels(channels,n),s:vec![0.0;n],samples:observations[&key].samples.clone()})
    }).collect();
    let group_weight=1.0/operations.len() as f64;
    for operation in &operations {for &key in &keep {
        let target_key=rotated_pair(key,operation)?;
        let source=&observations[&key];
        let target=projected.get_mut(&target_key).ok_or("Internal error: retained orbit not closed.")?;
        let da=&operation.orbital[key.a]; let db=&operation.orbital[key.b];
        add_scaled(&mut target.s,&rotate_block(&source.s,da,db,sizes[key.a],sizes[key.b]),group_weight);
        for spin in 0..channels {add_scaled(&mut target.h[spin],&rotate_block(&source.h[spin],da,db,sizes[key.a],sizes[key.b]),group_weight);}
    }}
    // Reverse observations are retained together. Explicitly include the
    // Hermitian involution in the final projection, so roundoff/asymmetric
    // numerical input cannot produce a non-Hermitian periodic operator.
    for &key in &keep {
        let rev=reverse(key)?;
        if key>rev {continue;}
        let left=projected[&key].clone(); let right=projected[&rev].clone();
        let mut mean=left.clone();
        for (a,b) in mean.s.iter_mut().zip(transpose_block(&right.s,sizes[key.b],sizes[key.a])) {*a=(*a+b)*0.5;}
        for spin in 0..channels {for (a,b) in mean.h[spin].iter_mut().zip(transpose_block(&right.h[spin],sizes[key.b],sizes[key.a])) {*a=(*a+b)*0.5;}}
        projected.insert(key,mean.clone());
        if key!=rev {
            let mut other=right;
            other.s=transpose_block(&mean.s,sizes[key.a],sizes[key.b]);
            for spin in 0..channels {other.h[spin]=transpose_block(&mean.h[spin],sizes[key.a],sizes[key.b]);}
            projected.insert(rev,other);
        }
    }
    let mut stats=PairStats {mapped_atoms:mapping.mapped.len(),unmapped_atoms:mapping.unmapped.len(),edge_atoms:mapping.edge_atom_indices.len(),eligible_atoms:eligible.len(),excluded_by_buffer:mapping.mapped.len()-eligible.len(),raw_pair_samples:observations.values().map(|m|m.samples.len()).sum(),observed_pair_keys:observations.len(),retained_pair_keys:keep.len(),discarded_pair_keys:observations.len()-keep.len(),retained_orbits:kept_orbits.len(),group_size:operations.len(),ignored_nonperiodic_operations:ignored,..PairStats::default()};
    let mut provenance=Vec::new();
    for (orbit_id,orbit) in kept_orbits.iter().enumerate() {
        let total=orbit.iter().map(|k|observations[k].samples.len()).sum();
        for &key in orbit {
            let original=&observations[&key]; let value=&projected[&key];
            stats.overlap_change_max=stats.overlap_change_max.max(max_difference(&original.s,&value.s));
            for spin in 0..channels {stats.hamiltonian_change_max=stats.hamiltonian_change_max.max(max_difference(&original.h[spin],&value.h[spin]));}
            provenance.push(PairProvenance {key,distance:pair_distance(key,&input.lattice,input.cell_atoms),sample_count:original.samples.len(),source_atom_pairs:original.samples.clone(),orbit_id,orbit_size:orbit.len(),orbit_total_samples:total});
        }
    }
    provenance.sort_by_key(|p|p.key);
    for operation in &operations {for &key in &keep {
        let target=&projected[&rotated_pair(key,operation)?]; let source=&projected[&key];
        let da=&operation.orbital[key.a]; let db=&operation.orbital[key.b];
        stats.overlap_covariance_max=stats.overlap_covariance_max.max(max_difference(&target.s,&rotate_block(&source.s,da,db,sizes[key.a],sizes[key.b])));
        for spin in 0..channels {stats.hamiltonian_covariance_max=stats.hamiltonian_covariance_max.max(max_difference(&target.h[spin],&rotate_block(&source.h[spin],da,db,sizes[key.a],sizes[key.b])));}
    }}
    let cell_square=cell_nao.checked_mul(cell_nao).ok_or("Primitive matrix size overflow.")?;
    let mut packed:BTreeMap<Translation,RealSpaceBlock>=BTreeMap::new();
    for (&key,value) in &projected {
        let block=packed.entry(key.r).or_insert_with(||RealSpaceBlock{r:key.r,hamiltonians:empty_hamiltonian_channels(channels,cell_square),overlap:vec![0.0;cell_square]});
        for j in 0..sizes[key.b] {for i in 0..sizes[key.a] {
            let dst=offsets[key.a]+i+(offsets[key.b]+j)*cell_nao;
            let src=i+j*sizes[key.a]; block.overlap[dst]=value.s[src];
            for spin in 0..channels {block.hamiltonians[spin][dst]=value.h[spin][src];}
        }}
    }
    // Keep mappings deterministic even if future mapping implementations change.
    mapping.mapped.sort_by_key(|m|m.cluster_index);
    Ok(PairModel {cell_ao_offsets:offsets,real_space_blocks:packed.into_values().collect(),pairs:provenance,dropped_orbits:dropped,mapping,stats})
}
