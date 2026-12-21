//! Geometry-only sampling plan. The crystal operations come from spglib;
//! WS face geometry comes from SciPy, never a hard-coded crystal family.
use super::*;
use std::collections::VecDeque;

pub enum PairRange {
    Distance(f64),
    CellLayers(layers::CellLayerRegion),
}

#[derive(Clone, Copy)]
pub enum BoundarySelection { Distance(f64), EdgeLayers(usize) }

pub struct SelectionPlan {
    pub ideal_keys: BTreeSet<PairKey>,
    pub sample_counts: BTreeMap<PairKey, usize>,
    pub eligible_indices: BTreeSet<usize>,
    pub edge_depths: BTreeMap<usize, usize>,
    pub missing_keys: Vec<PairKey>,
    pub maximum_pair_distance: f64,
    pub require_complete: bool,
    /// False selects one source with its left endpoint in the designated cell.
    /// True preserves the original mean over all eligible translated sources.
    pub spatial_average: bool,
}

impl SelectionPlan {
    pub fn accepts_left_cell(&self, cell: Translation) -> bool {
        self.spatial_average || cell == [0; 3]
    }

    pub fn source_sampling(&self) -> &'static str {
        if self.spatial_average { "spatial_average" } else { "center_cell" }
    }

    pub fn sample_weighting(&self) -> &'static str {
        if self.spatial_average {
            "uniform within each observed pair type, then uniform over complete group operations"
        } else {
            "one observed source per pair type with the left atom in the designated central cell, then uniform over complete group operations"
        }
    }
}

pub fn edge_depths(mapping: &MappingResult) -> Result<BTreeMap<usize, usize>> {
    let sites: BTreeMap<_,_> = mapping.mapped.iter()
        .map(|m| ((m.cell,m.cell_atom),m.cluster_index)).collect();
    let mut adjacency: BTreeMap<usize,BTreeSet<usize>> = mapping.mapped.iter()
        .map(|m| (m.cluster_index,BTreeSet::new())).collect();
    for atom in &mapping.mapped {
        for neighbor in &mapping.nearest_shells[atom.cell_atom] {
            if let Some(&other)=sites.get(&(add_r(atom.cell,neighbor.cell)?,neighbor.cell_atom)) {
                adjacency.get_mut(&atom.cluster_index).unwrap().insert(other);
                adjacency.get_mut(&other).unwrap().insert(atom.cluster_index);
            }
        }
    }
    let mut depth: BTreeMap<_,_>=mapping.edge_atom_indices.iter().map(|&i|(i,0usize)).collect();
    let mut queue: VecDeque<_>=mapping.edge_atom_indices.iter().copied().collect();
    while let Some(i)=queue.pop_front() {
        for &j in &adjacency[&i] {
            if !depth.contains_key(&j) {
                depth.insert(j,depth[&i]+1);queue.push_back(j);
            }
        }
    }
    if depth.len()!=mapping.mapped.len() {
        return Err("The ideal nearest-neighbor graph has an interior component unreachable from a missing-neighbor edge; edge_layers is undefined. Use a verified boundary_buffer or revise the primitive geometry.".into());
    }
    Ok(depth)
}

pub fn prepare_selection(lattice:Lattice, dim:usize, cell:&[GeometryAtom], cluster:&[GeometryAtom],
    range:&PairRange, boundary:BoundarySelection, tolerance:f64) -> Result<SelectionPlan> {
    // Preserve this original low-level entry point for historical callers.
    // Production input selects its explicit policy through the new entry point.
    prepare_selection_with_sampling(lattice, dim, cell, cluster, range, boundary, tolerance, true)
}

pub fn prepare_selection_with_sampling(lattice:Lattice, dim:usize, cell:&[GeometryAtom], cluster:&[GeometryAtom],
    range:&PairRange, boundary:BoundarySelection, tolerance:f64, spatial_average:bool) -> Result<SelectionPlan> {
    let mapping=map_cluster_atoms(lattice,dim,cell,cluster,tolerance)?;
    let mut depths=BTreeMap::new();
    let eligible:Vec<_>=match boundary {
        BoundarySelection::Distance(buffer)=>eligible_atoms(&mapping,buffer,tolerance,cell.len())?,
        BoundarySelection::EdgeLayers(0)=>eligible_atoms(&mapping,0.0,tolerance,cell.len())?,
        BoundarySelection::EdgeLayers(n)=>{
            depths=edge_depths(&mapping)?;
            let e:Vec<_>=mapping.mapped.iter().filter(|m|depths[&m.cluster_index]>=n).cloned().collect();
            for a in 0..cell.len() {
                if !e.iter().any(|m|m.cell_atom==a) {
                    return Err(format!("rrs_pbc_edge_layers={n} leaves no samples for primitive atom {a}; enlarge the cluster or reduce the excluded rings."));
                }
            }
            e
        }
    };
    let inv=inverse(&lattice)?;
    let radius=match range {
        PairRange::Distance(r) if r.is_finite() && *r>0.0 =>*r,
        PairRange::Distance(_)=>return Err("Pair cutoff must be finite and positive.".into()),
        PairRange::CellLayers(region)=>region.max_radius(),
    };
    let dual:[f64;3]=std::array::from_fn(|j|norm([inv[0][j],inv[1][j],inv[2][j]]));
    let mut ideal=BTreeSet::new();
    for a in 0..cell.len() {for b in 0..cell.len() {
        let delta=sub(cell[b].position,cell[a].position);
        let frac=row_mul(delta,&inv);
        let mut lo=[0;3];let mut hi=[0;3];
        for d in 0..dim {
            lo[d]=integer((-frac[d]-(radius+tolerance)*dual[d]).floor())?;
            hi[d]=integer((-frac[d]+(radius+tolerance)*dual[d]).ceil())?;
        }
        // Enumeration is not rejected by an arbitrary candidate/work budget.
        // Translation bounds have already been checked against the i32 schema.
        for x in lo[0]..=hi[0] {for y in lo[1]..=hi[1] {for z in lo[2]..=hi[2] {
            let key=PairKey{r:[x,y,z],a,b};let translation=row_mul(key.r.map(f64::from),&lattice);
            let d=std::array::from_fn(|axis|translation[axis]+delta[axis]);
            let keep=match range {
                PairRange::Distance(r)=>norm(d)<=*r+tolerance,
                PairRange::CellLayers(region)=>region.contains(d),
            };
            if keep {ideal.insert(key);}
        }}}
    }}
    let mut counts=BTreeMap::new();
    for a in &eligible {for b in &eligible {
        if !spatial_average && a.cell != [0; 3] { continue; }
        let key=PairKey{r:[checked_i32(b.cell[0] as i64-a.cell[0] as i64)?,checked_i32(b.cell[1] as i64-a.cell[1] as i64)?,checked_i32(b.cell[2] as i64-a.cell[2] as i64)?],a:a.cell_atom,b:b.cell_atom};
        if ideal.contains(&key) {*counts.entry(key).or_insert(0usize)+=1;}
    }}
    let missing:Vec<_>=ideal.iter().filter(|key|!counts.contains_key(key)).copied().collect();
    let complete=matches!(range,PairRange::CellLayers(_)) || !spatial_average;
    if complete && !missing.is_empty() {
        let first=missing[0];
        if !spatial_average {
            return Err(format!("Central-cell extraction is not fully supported: {} of {} requested atom-pair types lack an eligible source with the left atom in unit_cell_index (cell [0,0,0]); first missing R={:?}, atoms={}/{}. Both endpoints must pass the boundary selection. Enlarge the cluster, choose an interior unit_cell_index, reduce the range, or revise edge_layers/boundary_buffer. No translated-source fallback was used. Set rrs_pbc_spatial_average=true only to explicitly request the old spatial mean.",missing.len(),ideal.len(),first.r,first.a,first.b));
        }
        return Err(format!("rrs_pbc_cell_layers is not fully supported: {} of {} ideal atom-pair types have no internal samples (first missing R={:?}, atoms={}/{}). Entirely unobserved symmetry orbits are included in this count. Enlarge the cluster, reduce cell_layers, or revise edge_layers; no missing terms were filled with zeros.",missing.len(),ideal.len(),first.r,first.a,first.b));
    }
    if !spatial_average && counts.values().any(|&count| count != 1) {
        return Err("Central-cell extraction requires exactly one actual source for each requested atom-pair type.".into());
    }
    let maximum_pair_distance=ideal.iter().map(|&k|pair_distance(k,&lattice,cell)).fold(0.0,f64::max);
    Ok(SelectionPlan{ideal_keys:ideal,sample_counts:counts,eligible_indices:eligible.iter().map(|m|m.cluster_index).collect(),
        edge_depths:depths,missing_keys:missing,maximum_pair_distance,require_complete:complete,spatial_average})
}

pub fn validate_selection_symmetry(input:&PairInput<'_>,plan:&SelectionPlan)->Result<()> {
    let sizes=shell_sizes(input.cell_shells,input.cell_atoms.len())?;
    let (ops,_)=resolve_operations(input,&sizes)?;
    for &key in &plan.ideal_keys {
        for partner in pair_orbit(key,&ops)? {
            if !plan.ideal_keys.contains(&partner) {
                return Err(format!("The requested support is not closed under the actual crystal space group: {:?} maps to missing {:?}. Check geometric tolerances and the Python cell geometry.",key,partner));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod selection_tests {
    use super::*;
    #[test]
    fn edge_layers_peel_graph_rings_and_keep_zero_distinct() {
        let lattice=[[1.,0.,0.],[0.,9.,0.],[0.,0.,9.]];
        let cell=vec![GeometryAtom{number:1,position:[0.;3]}];
        let atoms:Vec<_>=(-3..=3).map(|i|GeometryAtom{number:1,position:[i as f64,0.,0.]}).collect();
        let m=map_cluster_atoms(lattice,1,&cell,&atoms,1e-8).unwrap();
        assert_eq!(edge_depths(&m).unwrap().values().copied().collect::<Vec<_>>(),vec![0,1,2,3,2,1,0]);
        let p=prepare_selection(lattice,1,&cell,&atoms,&PairRange::Distance(2.1),BoundarySelection::EdgeLayers(1),1e-8).unwrap();
        assert_eq!(p.eligible_indices.len(),5);assert_eq!(p.ideal_keys.len(),5);assert!(p.missing_keys.is_empty());
    }
    #[test]
    fn radial_coverage_counts_wholly_unobserved_orbits_without_changing_legacy_policy() {
        let lattice=[[1.,0.,0.],[0.,9.,0.],[0.,0.,9.]];
        let cell=vec![GeometryAtom{number:1,position:[0.;3]}];
        let p=prepare_selection(lattice,1,&cell,&cell,&PairRange::Distance(2.1),BoundarySelection::Distance(0.),1e-8).unwrap();
        assert_eq!(p.ideal_keys.len(),5);assert_eq!(p.missing_keys.len(),4);assert!(!p.require_complete);
    }
}
