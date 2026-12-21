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

#[path = "rrs_pbc_pair_layers.rs"]
pub mod layers;
#[path = "rrs_pbc_pair_selection.rs"]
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

#[cfg(test)]
mod tests {
    use super::*;

    fn identity() -> SymmetryOperation {
        SymmetryOperation { rotation:[[1,0,0],[0,1,0],[0,0,1]], translation:[0.0;3] }
    }
    fn c3() -> Vec<SymmetryOperation> {
        vec![identity(),SymmetryOperation {rotation:[[-1,-1,0],[1,0,0],[0,0,1]],translation:[0.0;3]},
            SymmetryOperation {rotation:[[0,1,0],[-1,-1,0],[0,0,1]],translation:[0.0;3]}]
    }
    fn triangular() -> Lattice { [[1.0,0.0,0.0],[0.5,3.0_f64.sqrt()/2.0,0.0],[0.0,0.0,10.0]] }
    fn atom(position: [f64;3]) -> GeometryAtom { GeometryAtom {number:6,position} }
    fn close(a:f64,b:f64) { assert!((a-b).abs()<1e-11,"{a} != {b}"); }
    fn identity_matrix(n:usize) -> Vec<f64> {
        let mut result=vec![0.0;n*n];for i in 0..n {result[i+i*n]=1.0;}result
    }
    fn from_rows(rows:&[&[f64]]) -> Vec<f64> {
        let n=rows.len();let mut result=vec![0.0;n*n];
        for i in 0..n {for j in 0..n {result[i+j*n]=rows[i][j];}}result
    }
    struct Fixture {
        lattice:Lattice, dim:usize, cell:Vec<GeometryAtom>, cluster:Vec<GeometryAtom>,
        shells:Vec<Vec<u8>>, ranges:Vec<(usize,usize)>, h:Vec<Vec<f64>>, s:Vec<f64>,
        nao:usize, ops:Vec<SymmetryOperation>,
    }
    impl Fixture {
        fn build(&self,cutoff:f64,buffer:f64)->Result<PairModel> {
            let channels:Vec<_>=self.h.iter().map(|h|h.as_slice()).collect();
            build_pair_model(PairInput {lattice:self.lattice,periodic_dim:self.dim,
                cell_atoms:&self.cell,cluster_atoms:&self.cluster,cell_shells:&self.shells,
                cluster_ao_ranges:&self.ranges,nao:self.nao,hamiltonians:&channels,overlap:&self.s,
                operations:&self.ops,cutoff,boundary_buffer:buffer,tolerance:1e-8})
        }

        fn input<'a>(&'a self, channels: &'a [&'a [f64]], cutoff:f64, buffer:f64) -> PairInput<'a> {
            PairInput {lattice:self.lattice,periodic_dim:self.dim,
                cell_atoms:&self.cell,cluster_atoms:&self.cluster,cell_shells:&self.shells,
                cluster_ao_ranges:&self.ranges,nao:self.nao,hamiltonians:channels,overlap:&self.s,
                operations:&self.ops,cutoff,boundary_buffer:buffer,tolerance:1e-8}
        }

        fn distance_plan(&self, cutoff:f64, buffer:f64) -> selection::SelectionPlan {
            selection::prepare_selection(self.lattice,self.dim,&self.cell,&self.cluster,
                &selection::PairRange::Distance(cutoff),selection::BoundarySelection::Distance(buffer),1e-8).unwrap()
        }
    }
    fn line_fixture() -> Fixture {
        let n=5;let mut h=vec![0.0;n*n];
        for i in 0..n {h[i+i*n]=10.0*(i+1) as f64;}
        for i in 0..n-1 {h[i+(i+1)*n]=2.0*i as f64;h[i+1+i*n]=2.0*i as f64;}
        Fixture {lattice:[[1.0,0.0,0.0],[0.0,10.0,0.0],[0.0,0.0,10.0]],dim:1,
            cell:vec![atom([0.0;3])],cluster:(-2..=2).map(|i|atom([i as f64,0.0,0.0])).collect(),
            shells:vec![vec![0]],ranges:(0..n).map(|i|(i,1)).collect(),h:vec![h.clone(),h.iter().map(|x|2.0*x).collect()],
            s:identity_matrix(n),nao:n,ops:vec![identity(),SymmetryOperation {rotation:[[-1,0,0],[0,1,0],[0,0,1]],translation:[0.0;3]}]}
    }
    fn triangle_fixture(complete:bool) -> Fixture {
        let r=if complete {vec![[0,0,0],[1,0,0],[-1,1,0],[0,-1,0],[-1,0,0],[1,-1,0],[0,1,0]]}
              else {vec![[-1,0,0],[0,0,0],[1,0,0]]};
        let lattice=triangular();let n=r.len();let mut h=vec![0.0;n*n];
        for i in 0..n {for j in 0..n {h[i+j*n]=(i+j) as f64*0.1;}}
        Fixture {lattice,dim:2,cell:vec![atom([0.0;3])],
            cluster:r.iter().map(|v|atom(row_mul(v.map(f64::from),&lattice))).collect(),
            shells:vec![vec![0]],ranges:(0..n).map(|i|(i,1)).collect(),h:vec![h],s:identity_matrix(n),nao:n,ops:c3()}
    }
    fn block(model:&PairModel,r:Translation)->&RealSpaceBlock {
        model.real_space_blocks.iter().find(|b|b.r==r).expect("missing R")
    }

    #[test]
    fn central_sampling_keeps_exact_sources_and_optional_mean_keeps_old_results() {
        let mut f=line_fixture();
        let n=f.nao;
        for i in 0..n {f.h[0][i+i*n]=if i==2 {100.0}else{10.0};}
        for (i,value) in [10.0,2.0,4.0,20.0].into_iter().enumerate() {
            f.h[0][i+(i+1)*n]=value;f.h[0][i+1+i*n]=value;
        }
        let center=selection::prepare_selection_with_sampling(f.lattice,f.dim,&f.cell,&f.cluster,
            &selection::PairRange::Distance(1.01),selection::BoundarySelection::Distance(0.),1e-8,false).unwrap();
        let mean=selection::prepare_selection_with_sampling(f.lattice,f.dim,&f.cell,&f.cluster,
            &selection::PairRange::Distance(1.01),selection::BoundarySelection::Distance(0.),1e-8,true).unwrap();
        assert_eq!(center.ideal_keys,mean.ideal_keys);
        assert!(center.sample_counts.values().all(|&n|n==1));
        let channels:Vec<_>=f.h.iter().map(|h|h.as_slice()).collect();
        let central=build_pair_model_with_selection(f.input(&channels,1.01,0.),&center).unwrap();
        let averaged=build_pair_model_with_selection(f.input(&channels,1.01,0.),&mean).unwrap();
        let legacy=f.build(1.01,0.).unwrap();
        for pair in &central.pairs {
            assert_eq!(pair.sample_count,1);
            assert_eq!(pair.source_atom_pairs[0][0],2);
        }
        assert_eq!(block(&central,[0,0,0]).hamiltonians[0],[100.0]);
        assert_eq!(block(&central,[1,0,0]).hamiltonians[0],[3.0]);
        assert_eq!(block(&averaged,[0,0,0]).hamiltonians[0],[28.0]);
        assert_eq!(block(&averaged,[1,0,0]).hamiltonians[0],[9.0]);
        for b in &averaged.real_space_blocks {
            assert_eq!(b.hamiltonians,block(&legacy,b.r).hamiltonians);
            assert_eq!(b.overlap,block(&legacy,b.r).overlap);
        }
        let overlap=build_overlap_model_with_selection(f.input(&[],1.01,0.),&center).unwrap();
        assert_same_overlap_only(&overlap,&central);
        // The designated cell, not the geometric midpoint, defines the source.
        f.cell[0].position=[-1.,0.,0.];
        let shifted=selection::prepare_selection_with_sampling(f.lattice,f.dim,&f.cell,&f.cluster,
            &selection::PairRange::Distance(1.01),selection::BoundarySelection::Distance(0.),1e-8,false).unwrap();
        let channels:Vec<_>=f.h.iter().map(|h|h.as_slice()).collect();
        let model=build_pair_model_with_selection(f.input(&channels,1.01,0.),&shifted).unwrap();
        assert!(model.pairs.iter().all(|pair|pair.source_atom_pairs[0][0]==1));
    }

    #[test]
    fn central_sampling_rejects_missing_or_boundary_excluded_right_endpoints() {
        let f=line_fixture();
        let only_right:Vec<_>=f.cluster.iter().filter(|a|a.position[0]>=0.).cloned().collect();
        let range=selection::PairRange::Distance(1.01);
        let mean=selection::prepare_selection_with_sampling(f.lattice,f.dim,&f.cell,&only_right,
            &range,selection::BoundarySelection::Distance(0.),1e-8,true).unwrap();
        assert!(mean.missing_keys.is_empty());
        let missing=selection::prepare_selection_with_sampling(f.lattice,f.dim,&f.cell,&only_right,
            &range,selection::BoundarySelection::Distance(0.),1e-8,false).err().unwrap();
        assert!(missing.contains("Central-cell extraction is not fully supported"));
        assert!(missing.contains("No translated-source fallback"));
        let excluded=selection::prepare_selection_with_sampling(f.lattice,f.dim,&f.cell,&f.cluster,
            &range,selection::BoundarySelection::EdgeLayers(2),1e-8,false).err().unwrap();
        assert!(excluded.contains("Both endpoints must pass the boundary selection"));
    }

    fn assert_same_overlap_only(overlap:&PairModel, full:&PairModel) {
        assert_eq!(overlap.cell_ao_offsets,full.cell_ao_offsets);
        assert_eq!(overlap.real_space_blocks.len(),full.real_space_blocks.len());
        for (left,right) in overlap.real_space_blocks.iter().zip(&full.real_space_blocks) {
            assert!(left.hamiltonians.is_empty());
            assert_eq!(left.r,right.r);
            assert_eq!(left.overlap.iter().map(|x|x.to_bits()).collect::<Vec<_>>(),
                right.overlap.iter().map(|x|x.to_bits()).collect::<Vec<_>>());
        }
        assert_eq!(overlap.pairs.len(),full.pairs.len());
        for (left,right) in overlap.pairs.iter().zip(&full.pairs) {
            assert_eq!(left.key,right.key);
            assert_eq!(left.distance.to_bits(),right.distance.to_bits());
            assert_eq!(left.sample_count,right.sample_count);
            assert_eq!(left.source_atom_pairs,right.source_atom_pairs);
            assert_eq!((left.orbit_id,left.orbit_size,left.orbit_total_samples),
                (right.orbit_id,right.orbit_size,right.orbit_total_samples));
        }
        assert_eq!(format!("{:?}",overlap.dropped_orbits),format!("{:?}",full.dropped_orbits));
        assert_eq!(format!("{:?}",overlap.mapping),format!("{:?}",full.mapping));
        let mut expected_stats=full.stats.clone();
        expected_stats.hamiltonian_change_max=0.0;
        expected_stats.hamiltonian_covariance_max=0.0;
        assert_eq!(format!("{:?}",overlap.stats),format!("{:?}",expected_stats));
    }

    #[test]
    fn overlap_only_is_bitwise_identical_through_multicenter_spd_projection() {
        let mut f=triangle_fixture(true);
        let per_atom=9;
        f.shells=vec![vec![0,1,2]];
        f.ranges=(0..f.cluster.len()).map(|i|(per_atom*i,per_atom)).collect();
        f.nao=per_atom*f.cluster.len();
        // Deliberately asymmetric and anisotropic entries exercise actual
        // sample averaging, mixed s/p/d rotations and Hermitian reversal.
        f.s=(0..f.nao*f.nao).map(|index| {
            let i=index%f.nao;let j=index/f.nao;
            0.003*((37*i+11*j)%97) as f64+if i==j {0.7} else {0.0}
        }).collect();
        f.h=vec![(0..f.nao*f.nao).map(|i|0.01*(i%29) as f64).collect(),
                 (0..f.nao*f.nao).map(|i|-0.02*(i%17) as f64).collect()];
        let source_s=f.s.iter().map(|x|x.to_bits()).collect::<Vec<_>>();
        let channels:Vec<_>=f.h.iter().map(|h|h.as_slice()).collect();
        let plan=f.distance_plan(1.01,0.0);
        let full=build_pair_model_with_selection(f.input(&channels,1.01,0.0),&plan).unwrap();
        let overlap=build_overlap_model_with_selection(f.input(&[],1.01,0.0),&plan).unwrap();
        assert_same_overlap_only(&overlap,&full);
        assert_same_overlap_only(&overlap,&f.build(1.01,0.0).unwrap());
        assert!(overlap.stats.overlap_change_max>1e-3);
        assert!(overlap.stats.overlap_covariance_max<1e-12);
        assert!(overlap.pairs.iter().any(|pair|pair.sample_count>1));
        assert_eq!(source_s,f.s.iter().map(|x|x.to_bits()).collect::<Vec<_>>());
        let central_plan=selection::prepare_selection_with_sampling(f.lattice,f.dim,&f.cell,&f.cluster,
            &selection::PairRange::Distance(1.01),selection::BoundarySelection::Distance(0.),1e-8,false).unwrap();
        let full=build_pair_model_with_selection(f.input(&channels,1.01,0.),&central_plan).unwrap();
        let overlap=build_overlap_model_with_selection(f.input(&[],1.01,0.),&central_plan).unwrap();
        assert_same_overlap_only(&overlap,&full);
        assert!(full.pairs.iter().all(|pair|pair.sample_count==1&&pair.source_atom_pairs[0][0]==0));
        assert!(full.stats.hamiltonian_covariance_max<1e-12);
    }

    #[test]
    fn overlap_only_respects_cell_layer_plan_and_edge_samples() {
        let mut f=line_fixture();
        f.s=f.h[0].iter().map(|value|0.07*value).collect();
        let region=layers::CellLayerRegion::from_geometry(f.lattice,1,1,1e-8,
            vec![[-1,0,0],[1,0,0]],vec![[-1,0,0],[0,0,0],[1,0,0]],
            vec![[-0.5,0.0,0.0],[0.5,0.0,0.0]]).unwrap();
        let plan=selection::prepare_selection(f.lattice,f.dim,&f.cell,&f.cluster,
            &selection::PairRange::CellLayers(region),selection::BoundarySelection::EdgeLayers(1),1e-8).unwrap();
        assert!(plan.require_complete);
        let channels:Vec<_>=f.h.iter().map(|h|h.as_slice()).collect();
        // The positive legacy-cutoff placeholder must not replace the plan.
        let full=build_pair_model_with_selection(f.input(&channels,0.01,0.0),&plan).unwrap();
        let overlap=build_overlap_model_with_selection(f.input(&[],0.01,0.0),&plan).unwrap();
        assert_same_overlap_only(&overlap,&full);
        assert_eq!(overlap.stats.eligible_atoms,3);
        assert_eq!(overlap.pairs.len(),3);
        let neighbor=overlap.pairs.iter().find(|p|p.key.r==[1,0,0]).unwrap();
        assert_eq!(neighbor.source_atom_pairs,vec![[1,2],[2,3]]);
        assert_eq!(neighbor.distance,1.0);
    }

    #[test]
    fn overlap_only_preserves_legacy_missing_distance_orbits_and_measured_zeros() {
        let f=triangle_fixture(false);
        let plan=f.distance_plan(1.01,0.0);
        assert_eq!(plan.missing_keys.len(),4);
        let overlap=build_overlap_model_with_selection(f.input(&[],1.01,0.0),&plan).unwrap();
        assert_same_overlap_only(&overlap,&f.build(1.01,0.0).unwrap());
        assert_eq!(overlap.pairs.len(),1);
        assert_eq!(overlap.dropped_orbits.len(),1);
        assert_eq!(overlap.dropped_orbits[0].missing_members.len(),4);

        // Wholly unobserved distance orbits remain geometry-plan diagnostics,
        // not fabricated zero samples or new dropped-orbit records.
        let mut one=line_fixture();one.cluster=one.cell.clone();one.ranges=vec![(0,1)];
        one.nao=1;one.s=vec![1.0];one.h=vec![vec![-0.3]];
        let plan=one.distance_plan(2.01,0.0);
        assert_eq!(plan.missing_keys.len(),4);
        let overlap=build_overlap_model_with_selection(one.input(&[],2.01,0.0),&plan).unwrap();
        assert_same_overlap_only(&overlap,&one.build(2.01,0.0).unwrap());
        assert_eq!(overlap.pairs.len(),1);assert!(overlap.dropped_orbits.is_empty());

        let mut zero=triangle_fixture(true);zero.s.fill(0.0);
        let plan=zero.distance_plan(1.01,0.0);
        let overlap=build_overlap_model_with_selection(zero.input(&[],1.01,0.0),&plan).unwrap();
        assert_eq!(overlap.pairs.len(),7);
        assert!(overlap.pairs.iter().all(|p|p.sample_count>0));
        assert!(overlap.real_space_blocks.iter().all(|b|b.hamiltonians.is_empty() && b.overlap.iter().all(|&s|s==0.0)));
    }

    #[test]
    fn overlap_only_rejects_invalid_data_and_preserves_old_empty_h_contract() {
        let f=line_fixture();let plan=f.distance_plan(1.01,0.0);
        let old_error="Need AO ranges for every cluster atom and at least one Hamiltonian channel.";
        assert_eq!(build_pair_model(f.input(&[],1.01,0.0)).unwrap_err(),old_error);
        assert_eq!(build_pair_model_with_selection(f.input(&[],1.01,0.0),&plan).unwrap_err(),old_error);
        let channels:Vec<_>=f.h.iter().map(|h|h.as_slice()).collect();
        assert!(build_overlap_model_with_selection(f.input(&channels,1.01,0.0),&plan)
            .unwrap_err().contains("empty Hamiltonian"));
        for value in [f64::NAN,f64::INFINITY] {
            let mut s=f.s.clone();s[0]=value;
            let mut input=f.input(&[],1.01,0.0);input.overlap=&s;
            assert!(build_overlap_model_with_selection(input,&plan).unwrap_err().contains("finite square"));
        }
        let mut input=f.input(&[],1.01,0.0);input.overlap=&f.s[..f.s.len()-1];
        assert!(build_overlap_model_with_selection(input,&plan).unwrap_err().contains("finite square"));
        let mut input=f.input(&[],1.01,0.0);input.nao=0;
        assert!(build_overlap_model_with_selection(input,&plan).unwrap_err().contains("nonzero AO"));
        let mut input=f.input(&[],1.01,0.0);input.cluster_ao_ranges=&f.ranges[..f.ranges.len()-1];
        assert!(build_overlap_model_with_selection(input,&plan).unwrap_err().contains("AO ranges"));
        assert!(build_overlap_model_with_selection(f.input(&[],0.0,0.0),&plan).unwrap_err().contains("cutoff"));
        let mut stale=f.distance_plan(1.01,0.0);
        *stale.sample_counts.values_mut().next().unwrap()+=1;
        assert!(build_overlap_model_with_selection(f.input(&[],1.01,0.0),&stale).unwrap_err().contains("sampling differs"));
        let mut unclosed=f.distance_plan(1.01,0.0);
        unclosed.ideal_keys.remove(&PairKey{r:[-1,0,0],a:0,b:0});
        assert!(build_overlap_model_with_selection(f.input(&[],1.01,0.0),&unclosed).unwrap_err().contains("not closed"));
    }

    #[test]
    fn multicenter_means_include_zero_samples_and_both_spin_channels() {
        let f=line_fixture();let before=f.h.clone();let model=f.build(1.01,0.0).unwrap();
        assert_eq!(model.stats.mapped_atoms,5);assert_eq!(model.stats.observed_pair_keys,3);
        assert_eq!(model.stats.raw_pair_samples,13);
        close(block(&model,[1,0,0]).hamiltonians[0][0],3.0);
        close(block(&model,[1,0,0]).hamiltonians[1][0],6.0);
        close(block(&model,[0,0,0]).hamiltonians[0][0],30.0);
        close(block(&model,[1,0,0]).overlap[0],0.0);
        let provenance=model.pairs.iter().find(|p|p.key.r==[1,0,0]).unwrap();
        assert_eq!(provenance.sample_count,4);
        assert!(provenance.source_atom_pairs.contains(&[0,1]));
        assert_eq!(f.h,before);
    }

    #[test]
    fn shortest_shell_boundary_and_buffer_apply_to_both_endpoints() {
        let f=line_fixture();let model=f.build(1.01,0.5).unwrap();
        assert_eq!(model.mapping.edge_atom_indices,vec![0,4]);
        assert_eq!(model.stats.eligible_atoms,3);assert_eq!(model.stats.excluded_by_buffer,2);
        let nearest=&model.mapping.nearest_shells[0];
        assert_eq!(nearest.len(),2);for n in nearest {close(n.distance,1.0);}
        let p=model.pairs.iter().find(|p|p.key.r==[1,0,0]).unwrap();
        assert_eq!(p.source_atom_pairs,vec![[1,2],[2,3]]);
        close(block(&model,[1,0,0]).hamiltonians[0][0],3.0);
        let inner=f.build(1.01,1.1).unwrap();
        assert_eq!(inner.stats.eligible_atoms,1);assert_eq!(inner.pairs.len(),1);
        close(block(&inner,[0,0,0]).hamiltonians[0][0],30.0);
        assert!(f.build(1.01,2.1).is_err());
    }

    #[test]
    fn geometry_eligibility_can_reject_inputs_before_any_matrices_exist() {
        let f=line_fixture();
        let mapping=map_cluster_atoms(f.lattice,f.dim,&f.cell,&f.cluster,1e-8).unwrap();
        assert_eq!(eligible_atoms(&mapping,0.0,1e-8,1).unwrap().len(),5);
        assert_eq!(eligible_atoms(&mapping,0.5,1e-8,1).unwrap().len(),3);
        assert!(eligible_atoms(&mapping,2.1,1e-8,1).is_err());
        assert!(eligible_atoms(&mapping,-0.1,1e-8,1).is_err());
        assert!(eligible_atoms(&mapping,0.0,f64::NAN,1).is_err());
        assert!(eligible_atoms(&mapping,0.0,1e-8,0).is_err());
        assert!(eligible_atoms(&mapping,0.0,1e-8,2).unwrap_err().contains("primitive atom 1"));
        let (lattice,cell,cluster)=graphene_geometry();
        let mapping=map_cluster_atoms(lattice,2,&cell,&cluster,1e-8).unwrap();
        let selected=eligible_atoms(&mapping,0.5,1e-8,2).unwrap();
        assert_eq!(selected.len(),36);
        for a in 0..2 {assert_eq!(selected.iter().filter(|m|m.cell_atom==a).count(),18);}
    }

    #[test]
    fn incomplete_rotation_orbit_is_discarded_without_filling_unknowns() {
        let model=triangle_fixture(false).build(1.01,0.0).unwrap();
        assert_eq!(model.stats.observed_pair_keys,3);
        assert_eq!(model.stats.retained_pair_keys,1);
        assert_eq!(model.stats.discarded_pair_keys,2);
        assert_eq!(model.real_space_blocks.len(),1);
        assert_eq!(model.dropped_orbits.len(),1);
        assert_eq!(model.dropped_orbits[0].total_members,6);
        assert_eq!(model.dropped_orbits[0].missing_members.len(),4);
    }

    #[test]
    fn full_orbit_is_retained_and_means_become_covariant_and_hermitian() {
        let model=triangle_fixture(true).build(1.01,0.0).unwrap();
        assert_eq!(model.stats.retained_pair_keys,7);
        assert_eq!(model.stats.discarded_pair_keys,0);
        assert!(model.stats.hamiltonian_covariance_max<1e-12);
        assert!(model.stats.overlap_covariance_max<1e-12);
        let first=block(&model,[1,0,0]).hamiltonians[0][0];
        for b in &model.real_space_blocks {if b.r!=[0;3] {close(b.hamiltonians[0][0],first);}}
        for p in &model.pairs {
            assert!(model.pairs.iter().any(|q|q.key==reverse(p.key).unwrap()));
        }
    }

    #[test]
    fn an_entirely_zero_measured_hopping_orbit_is_not_missing() {
        let mut f=triangle_fixture(true);f.h[0].fill(0.0);
        let model=f.build(1.01,0.0).unwrap();
        assert_eq!(model.stats.retained_pair_keys,7);
        assert!(model.pairs.iter().all(|p|p.sample_count>0));
        assert!(model.real_space_blocks.iter().all(|b|b.hamiltonians[0].iter().all(|&v|v==0.0)));
    }

    #[test]
    fn proper_p_rotation_includes_stabilizer_and_rotates_overlap_too() {
        let h=from_rows(&[&[0.3,0.2,0.5,0.4],&[0.2,1.0,0.6,0.7],&[0.5,0.6,2.0,0.8],&[0.4,0.7,0.8,3.0]]);
        let s=from_rows(&[&[1.0,0.0,0.0,0.1],&[0.0,2.0,0.0,0.0],&[0.0,0.0,4.0,0.0],&[0.1,0.0,0.0,3.0]]);
        let f=Fixture {lattice:triangular(),dim:2,cell:vec![atom([0.0;3])],cluster:vec![atom([0.0;3])],
            shells:vec![vec![0,1]],ranges:vec![(0,4)],h:vec![h],s,nao:4,ops:c3()};
        let model=f.build(0.2,0.0).unwrap();let b=block(&model,[0;3]);
        close(b.hamiltonians[0][1+4],1.5);close(b.hamiltonians[0][2+2*4],1.5);
        close(b.hamiltonians[0][0+3*4],0.4);
        close(b.hamiltonians[0][0+1*4],0.0);close(b.hamiltonians[0][0+2*4],0.0);
        close(b.hamiltonians[0][1+2*4],0.0);
        close(b.overlap[1+4],3.0);close(b.overlap[2+2*4],3.0);close(b.overlap[0+3*4],0.1);
        assert!(model.stats.hamiltonian_covariance_max<1e-12);
    }

    #[test]
    fn inversion_uses_polar_p_parity() {
        let mut f=line_fixture();f.dim=2;f.lattice=triangular();
        f.cell=vec![atom([0.0;3])];f.cluster=f.cell.clone();f.shells=vec![vec![0,1]];
        f.ranges=vec![(0,4)];f.nao=4;
        f.h=vec![from_rows(&[&[1.0,0.1,0.2,0.3],&[0.1,2.0,0.4,0.5],&[0.2,0.4,3.0,0.6],&[0.3,0.5,0.6,4.0]])];
        f.s=identity_matrix(4);f.ops=vec![identity(),SymmetryOperation{rotation:[[-1,0,0],[0,-1,0],[0,0,-1]],translation:[0.0;3]}];
        let model=f.build(0.2,0.0).unwrap();let h=&block(&model,[0;3]).hamiltonians[0];
        for p in 1..4 {close(h[0+p*4],0.0);close(h[p],0.0);}
        close(h[1+2*4],0.4);close(h[2+3*4],0.6);
    }

    fn graphene_geometry() -> (Lattice,Vec<GeometryAtom>,Vec<GeometryAtom>) {
        let lattice=[[3.0_f64.sqrt(),0.0,0.0],[3.0_f64.sqrt()/2.0,1.5,0.0],[0.0,0.0,10.0]];
        let vertices=[[1,1],[0,2],[-1,1],[-1,-1],[0,-2],[1,-1]];
        let mut carbon=BTreeSet::new();
        for i in -2_i32..=2 {for j in -2_i32..=2 {
            if i.abs().max(j.abs()).max((i+j).abs())>2 {continue;}
            for v in vertices {carbon.insert([2*i+j+v[0],3*j+v[1]]);}
        }}
        let mut cluster:Vec<_>=carbon.iter().map(|v|atom([v[0] as f64*3.0_f64.sqrt()/2.0,v[1] as f64/2.0,0.0])).collect();
        let original=cluster.clone();
        for c in &original {
            let neighbors:Vec<_>=original.iter().filter(|b|(norm(sub(b.position,c.position))-1.0).abs()<1e-9).collect();
            if neighbors.len()==2 {
                let sum:[f64;3]=std::array::from_fn(|d|neighbors.iter().map(|b|c.position[d]-b.position[d]).sum());
                let length=norm(sum);
                cluster.push(GeometryAtom{number:1,position:std::array::from_fn(|d|c.position[d]+0.77*sum[d]/length)});
            }
        }
        (lattice,vec![atom([0.0,1.0,0.0]),atom([0.0,-1.0,0.0])],cluster)
    }

    #[test]
    fn c54_geometry_maps_all_carbons_and_identifies_eighteen_edges() {
        let (lattice,cell,cluster)=graphene_geometry();
        assert_eq!(cluster.len(),72);
        let mapping=map_cluster_atoms(lattice,2,&cell,&cluster,1e-8).unwrap();
        assert_eq!(mapping.mapped.len(),54);assert_eq!(mapping.unmapped.len(),18);
        assert_eq!(mapping.edge_atom_indices.len(),18);
        for a in 0..2 {
            assert_eq!(mapping.mapped.iter().filter(|m|m.cell_atom==a).count(),27);
            assert_eq!(mapping.nearest_shells[a].len(),3);
            for n in &mapping.nearest_shells[a] {close(n.distance,1.0);}
        }
        let a_neighbors:BTreeSet<_>=mapping.nearest_shells[0].iter().map(|n|n.cell).collect();
        assert_eq!(a_neighbors,BTreeSet::from([[-1,1,0],[-1,2,0],[0,1,0]]));
    }

    #[test]
    fn nearest_shell_bound_handles_large_unwrapped_basis_gauges() {
        let (lattice,mut cell,cluster)=graphene_geometry();
        for (a,r) in [[7,-4,0],[-6,5,0]].iter().enumerate() {
            let shift=row_mul(r.map(f64::from),&lattice);
            for d in 0..3 {cell[a].position[d]+=shift[d];}
        }
        let mapping=map_cluster_atoms(lattice,2,&cell,&cluster,1e-8).unwrap();
        assert_eq!(mapping.mapped.len(),54);assert_eq!(mapping.edge_atom_indices.len(),18);
        for shell in &mapping.nearest_shells {assert_eq!(shell.len(),3);for n in shell {close(n.distance,1.0);}}
    }

    #[test]
    fn finite_cutoff_is_on_actual_pair_distance_not_integer_r_norm() {
        let (lattice,cell,cluster)=graphene_geometry();
        let n=cluster.len();let mut h=identity_matrix(n);
        for j in 0..n {for i in 0..n {if i!=j {h[i+j*n]=(-norm(sub(cluster[i].position,cluster[j].position))).exp();}}}
        let f=Fixture{lattice,dim:2,cell,cluster,shells:vec![vec![0],vec![0]],ranges:(0..n).map(|i|(i,1)).collect(),
            h:vec![h],s:identity_matrix(n),nao:n,ops:c3()};
        let model=f.build(1.01,0.0).unwrap();
        assert_eq!(model.stats.retained_pair_keys,8); // 2 onsite + 3 AB + 3 BA.
        assert!(model.pairs.iter().all(|p|p.distance<=1.01));
        let p=model.pairs.iter().find(|p|p.key==PairKey{r:[-1,2,0],a:0,b:1}).unwrap();
        close(p.distance,1.0);assert!(p.sample_count>1);
        assert!(model.stats.hamiltonian_covariance_max<1e-12);
        let support:BTreeSet<_>=model.pairs.iter().map(|p|p.key).collect();
        assert!(support.iter().all(|p|support.contains(&reverse(*p).unwrap())));
    }

    #[test]
    fn atom_permutation_and_p_parity_are_applied_together() {
        let cell=vec![atom([-0.2,0.0,0.0]),atom([0.2,0.0,0.0])];
        let mut h=vec![0.0;64];for i in 0..8 {h[i+i*8]=(i+1) as f64;}
        h[0+5*8]=0.2;h[5]=0.2;
        h[4+1*8]=0.6;h[1+4*8]=0.6;
        let f=Fixture{lattice:[[2.0,0.0,0.0],[0.0,10.0,0.0],[0.0,0.0,10.0]],dim:1,
            cluster:cell.clone(),cell,shells:vec![vec![0,1],vec![0,1]],ranges:vec![(0,4),(4,4)],
            h:vec![h],s:identity_matrix(8),nao:8,
            ops:vec![identity(),SymmetryOperation{rotation:[[-1,0,0],[0,-1,0],[0,0,-1]],translation:[0.0;3]}]};
        let model=f.build(0.5,0.0).unwrap();let b=block(&model,[0;3]);
        for i in 0..4 {close(b.hamiltonians[0][i+i*8],(i+3) as f64);}
        close(b.hamiltonians[0][0+5*8],-0.2);
        close(b.hamiltonians[0][4+1*8],0.2);
        assert!(model.stats.hamiltonian_covariance_max<1e-12);
        // A complete isolated dimer has no missing member of its shortest
        // geometric shell. Do not invent an edge for a positive buffer.
        assert!(f.build(0.5,0.01).unwrap_err().contains("no missing-shortest-shell edge"));
    }

    #[test]
    fn three_dimensional_nearest_shell_has_six_cubic_neighbors() {
        let lattice=[[1.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]];
        let cell=vec![atom([0.0;3])];
        let mut cluster=cell.clone();
        for d in 0..3 {for sign in [-1.0,1.0] {let mut p=[0.0;3];p[d]=sign;cluster.push(atom(p));}}
        let mapping=map_cluster_atoms(lattice,3,&cell,&cluster,1e-8).unwrap();
        assert_eq!(mapping.mapped.len(),7);assert_eq!(mapping.nearest_shells[0].len(),6);
        assert_eq!(mapping.edge_atom_indices.len(),6);
        assert!(!mapping.edge_atom_indices.contains(&0));
        close(mapping.mapped[0].boundary_distance.unwrap(),1.0);
    }

    #[test]
    fn rejects_invalid_cutoffs_buffers_layouts_groups_and_ao_ranges() {
        let mut f=line_fixture();
        for cutoff in [0.0,-1.0,f64::NAN,f64::INFINITY] {assert!(f.build(cutoff,0.0).is_err());}
        for buffer in [-0.1,f64::NAN,f64::INFINITY] {assert!(f.build(1.01,buffer).is_err());}
        f.shells=vec![vec![3]];assert!(f.build(1.01,0.0).unwrap_err().contains("s/p/d"));
        f.shells=vec![vec![0,0]];assert!(f.build(1.01,0.0).unwrap_err().contains("AO count"));
        f=line_fixture();f.ranges[1]=(0,1);assert!(f.build(1.01,0.0).unwrap_err().contains("overlap"));
        f=triangle_fixture(true);f.ops=c3()[..2].to_vec();
        assert!(f.build(1.01,0.0).unwrap_err().contains("closed"));
        f=triangle_fixture(true);f.ops=c3()[1..].to_vec();
        assert!(f.build(1.01,0.0).unwrap_err().contains("identity"));
    }

    #[test]
    fn nonfinite_matrices_duplicate_atoms_and_bad_metric_are_rejected() {
        let mut f=line_fixture();f.h[0][0]=f64::NAN;assert!(f.build(1.01,0.0).is_err());
        f=line_fixture();f.cluster[1]=f.cluster[0].clone();
        assert!(f.build(1.01,0.0).unwrap_err().contains("Duplicate"));
        f=triangle_fixture(true);f.ops.push(SymmetryOperation {rotation:[[1,1,0],[0,1,0],[0,0,1]],translation:[0.0;3]});
        assert!(f.build(1.01,0.0).unwrap_err().contains("metric"));
    }

    // Independent Cartesian polynomial oracle: these formulas do not use the
    // traceless-tensor representation implemented by real_spherical_d_rotation.
    fn d_polynomials(x: [f64; 3]) -> [f64; 5] {
        let [x,y,z] = x;
        [2.0_f64.sqrt()*x*y, 2.0_f64.sqrt()*y*z,
            (2.0*z*z-x*x-y*y)/6.0_f64.sqrt(), 2.0_f64.sqrt()*x*z,
            (x*x-y*y)/2.0_f64.sqrt()]
    }
    fn axis_rotation(axis: [f64;3], angle: f64) -> Lattice {
        let u=axis.map(|x|x/norm(axis)); let c=angle.cos();let s=angle.sin();
        let cross=[[0.0,-u[2],u[1]],[u[2],0.0,-u[0]],[-u[1],u[0],0.0]];
        std::array::from_fn(|i|std::array::from_fn(|j|
            (if i==j {c} else {0.0})+(1.0-c)*u[i]*u[j]+s*cross[i][j]))
    }
    fn apply_d(d:&[f64],x:[f64;5])->[f64;5] {
        std::array::from_fn(|i|(0..5).map(|j|d[i+5*j]*x[j]).sum())
    }

    #[test]
    fn d_rotations_match_polynomials_for_arbitrary_nonplanar_and_improper_operations() {
        let q=axis_rotation([1.0,2.0,-3.0],0.731);
        let reflected=multiply(&q,&[[-1.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]]);
        let inversion=[[-1.0,0.0,0.0],[0.0,-1.0,0.0],[0.0,0.0,-1.0]];
        for operation in [q,reflected,inversion] {
            let d=real_spherical_d_rotation(&operation).unwrap();
            let orthogonal=rotate_block(&identity_matrix(5),&d,&d,5,5);
            assert!(max_difference(&orthogonal,&identity_matrix(5))<1e-12);
            for point in [[0.2,-0.7,1.3],[1.0,0.0,0.0],[0.0,1.0,0.0],
                [0.0,0.0,1.0],[0.7,0.3,-0.8],[1.2,1.2,1.2]] {
                let image=std::array::from_fn(|i|dot(operation[i],point));
                let expected=d_polynomials(image);
                let actual=apply_d(&d,d_polynomials(point));
                for i in 0..5 {close(actual[i],expected[i]);}
            }
        }
        assert!(max_difference(&real_spherical_d_rotation(&inversion).unwrap(),&identity_matrix(5))<1e-12);
    }

    #[test]
    fn d_rotations_form_a_representation_under_noncommuting_composition() {
        let a=axis_rotation([1.0,-2.0,0.7],-0.63);
        let b=axis_rotation([-0.4,1.0,2.0],1.19);
        let da=real_spherical_d_rotation(&a).unwrap();
        let db=real_spherical_d_rotation(&b).unwrap();
        let product=real_spherical_d_rotation(&multiply(&a,&b)).unwrap();
        let actual=rotate_block(&db,&da,&identity_matrix(5),5,5);
        assert!(max_difference(&product,&actual)<1e-12);
        let inverse_d=real_spherical_d_rotation(&transpose(&a)).unwrap();
        assert!(max_difference(&inverse_d,&transpose_block(&da,5,5))<1e-12);
    }

    #[test]
    fn d_pair_block_covariance_agrees_with_direct_directional_polynomials() {
        // A separable directional matrix element provides an external oracle
        // for both AO indices and the right-hand transpose of rotate_block.
        let a=[0.2,0.9,-0.6];let b=[-0.7,0.3,1.1];
        let q=axis_rotation([2.0,-0.3,1.0],0.91);
        let da=d_polynomials(a);let db=d_polynomials(b);
        let block:Vec<_>=(0..25).map(|n|da[n%5]*db[n/5]).collect();
        let d=real_spherical_d_rotation(&q).unwrap();
        let rotated=rotate_block(&block,&d,&d,5,5);
        let qa=d_polynomials(std::array::from_fn(|i|dot(q[i],a)));
        let qb=d_polynomials(std::array::from_fn(|i|dot(q[i],b)));
        let expected:Vec<_>=(0..25).map(|n|qa[n%5]*qb[n/5]).collect();
        assert!(max_difference(&rotated,&expected)<1e-12);
    }

    #[test]
    fn cubic_d_projection_has_expected_t2g_and_eg_degeneracies() {
        // Full cubic group on a single site gives exact, known irreducible
        // blocks: (xy,yz,xz) and (z2,x2-y2). This checks the reconstruction path,
        // including stabilizers, independently of its covariance diagnostic.
        let permutations=[[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]];
        let mut ops=Vec::new();
        for permutation in permutations {for sx in [-1,1] {for sy in [-1,1] {for sz in [-1,1] {
            let mut rotation=[[0;3];3];
            for (i,sign) in [sx,sy,sz].iter().enumerate() {rotation[i][permutation[i]]=*sign;}
            ops.push(SymmetryOperation{rotation,translation:[0.0;3]});
        }}}}
        let n=6;let mut h=vec![0.0;n*n];let mut s=vec![0.0;n*n];
        for j in 0..n {for i in 0..n {
            h[i+j*n]=if i==j {i as f64} else {(i+j) as f64*0.013};
            s[i+j*n]=if i==j {(i+1) as f64} else {(i+j) as f64*0.002};
        }}
        let f=Fixture{lattice:[[1.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]],dim:3,
            cell:vec![atom([0.0;3])],cluster:vec![atom([0.0;3])],
            shells:vec![vec![0,2]],ranges:vec![(0,n)],h:vec![h],s,nao:n,ops};
        let model=f.build(0.1,0.0).unwrap();let result=block(&model,[0;3]);
        for j in 0..n {for i in 0..n {
            let expected=if i==0 {0.0} else if [1,2,4].contains(&i) {7.0/3.0} else {4.0};
            close(result.hamiltonians[0][i+j*n],if i==j {expected} else {0.0});
            close(result.overlap[i+j*n],if i==j {expected+1.0} else {0.0});
        }}
        assert_eq!(model.stats.group_size,48);
        assert!(model.stats.hamiltonian_covariance_max<1e-12);
        assert!(model.stats.overlap_covariance_max<1e-12);
    }

    #[test]
    fn spherical_d_shell_counts_reject_a_six_ao_cartesian_layout() {
        assert_eq!(shell_sizes(&[vec![0,0,0,1,1,2]],1).unwrap(),vec![14]);
        let f=Fixture{lattice:triangular(),dim:2,cell:vec![atom([0.0;3])],cluster:vec![atom([0.0;3])],
            shells:vec![vec![2]],ranges:vec![(0,6)],h:vec![identity_matrix(6)],s:identity_matrix(6),nao:6,ops:vec![identity()]};
        assert!(f.build(0.1,0.0).unwrap_err().contains("AO count disagrees"));
        assert!(real_spherical_d_rotation(&[[1.1,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]]).is_err());
    }

    #[test]
    fn mixed_spd_radial_copies_match_direct_polynomials() {
        let layout = [0,1,2,1,2];
        let n = 17;
        let q = axis_rotation([1.0,2.0,-3.0],0.731);
        let mirror = [[1.0,0.0,0.0],[0.0,-1.0,0.0],[0.0,0.0,1.0]];
        let values = |point: [f64;3]| {
            let mut result = vec![1.0];
            result.extend(point);
            result.extend(d_polynomials(point));
            // Distinct scalar radial factors make the repeated contractions
            // distinguishable without introducing an integral-library oracle.
            result.extend(point.map(|x|2.3*x));
            result.extend(d_polynomials(point).map(|x|0.37*x));
            result
        };
        for operation in [q,multiply(&q,&mirror)] {
            let orbital = real_spherical_orbital_rotation(&layout,&operation).unwrap();
            assert_eq!(orbital.len(),n*n);
            for point in [[0.2,-0.7,1.3],[0.7,0.3,-0.8],[1.0,0.0,0.0]] {
                let original = values(point);
                let image = std::array::from_fn(|i|dot(operation[i],point));
                let expected = values(image);
                for i in 0..n {
                    close((0..n).map(|j|orbital[i+j*n]*original[j]).sum(),expected[i]);
                }
            }
            // No rotation may mix radial copies or angular-momentum shells.
            let offsets = [0,1,4,9,12,17];
            for left in 0..layout.len() {for right in 0..layout.len() {
                if left == right {continue;}
                for i in offsets[left]..offsets[left+1] {
                    for j in offsets[right]..offsets[right+1] {assert_eq!(orbital[i+j*n],0.0);}
                }
            }}
            assert_eq!(real_spherical_orbital_rotation(&[2],&operation).unwrap(),
                real_spherical_d_rotation(&operation).unwrap());
        }
    }

    #[test]
    fn mixed_spd_rotations_are_orthogonal_and_preserve_noncommuting_group_law() {
        let layout = [0,1,2,1,2];
        let n = 17;
        let a = axis_rotation([1.0,-2.0,0.7],-0.63);
        let b = multiply(&axis_rotation([-0.4,1.0,2.0],1.19),
            &[[-1.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]]);
        let inversion = [[-1.0,0.0,0.0],[0.0,-1.0,0.0],[0.0,0.0,-1.0]];
        let identity = identity_matrix(n);
        for q in [a,b,inversion] {
            let orbital = real_spherical_orbital_rotation(&layout,&q).unwrap();
            assert!(max_difference(&rotate_block(&identity,&orbital,&orbital,n,n),&identity)<1e-12);
            let inverse_d = real_spherical_orbital_rotation(&layout,&transpose(&q)).unwrap();
            assert!(max_difference(&inverse_d,&transpose_block(&orbital,n,n))<1e-12);
        }
        for (left,right) in [(a,b),(b,a),(b,b)] {
            let expected = real_spherical_orbital_rotation(&layout,&multiply(&left,&right)).unwrap();
            let dl = real_spherical_orbital_rotation(&layout,&left).unwrap();
            let dr = real_spherical_orbital_rotation(&layout,&right).unwrap();
            assert!(max_difference(&expected,&rotate_block(&dr,&dl,&identity,n,n))<1e-12);
        }
    }

    #[test]
    fn orbital_rotation_rejects_empty_unsupported_and_invalid_maps_even_for_s() {
        let identity = [[1.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]];
        assert!(real_spherical_orbital_rotation(&[],&identity).unwrap_err().contains("Empty"));
        for layout in [vec![3],vec![0,1,255]] {
            assert!(real_spherical_orbital_rotation(&layout,&identity).unwrap_err().contains("s/p/d"));
        }
        let scaled = [[1.1,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]];
        let mut nonfinite = identity;
        nonfinite[0][0] = f64::NAN;
        for layout in [vec![0],vec![1],vec![2],vec![0,1,2,1,2]] {
            assert!(real_spherical_orbital_rotation(&layout,&scaled).unwrap_err().contains("orthogonal"));
            assert!(real_spherical_orbital_rotation(&layout,&nonfinite).unwrap_err().contains("Nonfinite"));
        }
        assert_eq!(real_spherical_orbital_rotation(&[0,0],&identity).unwrap(),identity_matrix(2));
    }
}
