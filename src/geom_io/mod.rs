#![allow(unused)]
use std::collections::binary_heap::Iter;
use std::fs::{File, self};
use std::io::{Write,BufRead, BufReader};
use pyo3::{pyclass, pymethods};
use rest_tensors::MatrixFull;
use rayon::str::Chars;
use regex::{Regex,RegexSet};
use itertools::izip;
use tensors::MathMatrix;
use std::collections::HashMap;
use serde::{Deserialize,Serialize};
use serde_json::Value;
//use tensors::Tensors;

use crate::basis_io::Basis4Elem;
use crate::constants::{BOHR, ATOMIC_RADII, MASS_CHARGE, SPECIES_INFO, SPECIES_NAME};
use crate::external_field::ExtField;
mod pyrest_geom_io;



//const SPECIES_INFO: HashMap<&str, &(f64, f64)> = 
//    (("H",(1.00794,1.0))).collect();



#[derive(Clone)]
#[pyclass]
pub struct GeomCell {
    #[pyo3(get,set)]
    pub name: String,
    #[pyo3(get,set)]
    pub elem: Vec<String>,
    #[pyo3(get,set)]
    pub fix:  Vec<bool>,
    pub unit: GeomUnit,
    //pub position: MatrixXx3<f64>, 
    pub position: MatrixFull<f64>, 
    pub lattice: MatrixFull<f64>,
    #[pyo3(get,set)]
    pub nfree: usize,
    pub pbc: MOrC,
    pub ghost_bs_elem:     Vec<String>,
    pub ghost_bs_pos: MatrixFull<f64>,
    pub ghost_pc_chrg:     Vec<f64>,
    pub ghost_pc_pos: MatrixFull<f64>,
    pub ghost_ep_path:     Vec<String>,
    pub ghost_ep_pos: MatrixFull<f64>,
    #[pyo3(get,set)]
    pub rest : Vec<(usize,String)>,
    pub ext_field: ExtField<f64>,
    // both real and ghost atom positions
    pub rg_position: MatrixFull<f64>,
    pub rg_elem: Vec<String>,
    //keywords for rrs-pbc
    pub rrs_pbc: bool,
    pub unit_cell_index: Vec<usize>,
    pub pbc_dim: usize,
    pub rrs_pbc_vec: MatrixFull<f64>,
    pub max_step: Vec<usize>,
    pub k_points: Vec<usize>,
    pub gamma_center: bool,
    // Optional pair-based RRS-PBC path; lengths retain the input geom.unit.
    pub rrs_pbc_pair_cutoff: Option<f64>,
    pub rrs_pbc_boundary_buffer: f64,
    /// Integer WS face-neighbor layers; mutually exclusive with pair_cutoff.
    pub rrs_pbc_cell_layers: Option<usize>,
    /// Number of outer ideal-neighbor atom rings to exclude from sampling.
    pub rrs_pbc_edge_layers: Option<usize>,
    /// Opt in to averaging equivalent pairs across the cluster. By default
    /// the left endpoint is fixed to the atom specified by unit_cell_index.
    pub rrs_pbc_spatial_average: bool,
    /// Pre-SCF overlap screening, consulted only by the pair-based path.
    pub rrs_pbc_overlap_check: bool,
    /// Relative overlap-metric tolerance; dimensionless and strictly in (0, 1).
    pub rrs_pbc_overlap_tol: f64,
}

//impl GeomCell {
//    pub fn new() -> GeomCell {
//        GeomCell{
//            name            : String::from("a molecule"),
//            nfree           : 0,
//            elem            : vec![], 
//            fix             : vec![],
//            unit            : GeomUnit::Angstrom,
//            //position        : Tensors::new('F',vec![3,1],0.0f64),
//            //lattice         : Tensors::new('F',vec![3,1],0.0f64),
//            position        : MatrixFull::empty(),
//            lattice         : MatrixFull::empty(),
//            pbc             : MOrC::Molecule,
//            rest            : vec![],
//        }
//    }
//}

#[derive(Clone,Copy)]
pub enum MOrC {
    Molecule,
    Crystal,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GeomUnit {
    Angstrom,
    Bohr,
}

pub enum EnergyUnit {
    Hartree,
    EV,
}

pub enum GeomType {
    Cartesian,
    Fraction,
}


pub fn formated_element_name(elem: &String) -> String {
    /// make sure the first letter of the element name is in uppercase.
    let mut tmp_elem = elem.to_lowercase();
    let mut c = tmp_elem.chars();
    match c.next() {
        None => String::new(),
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
    }
}


pub fn get_mass_charge(elem_list: &Vec<String>) -> Vec<(f64,f64)> {

    //let name_mass_charge: HashMap<&String,&(f64,f64)> = element_name.iter().zip(atomic_mass_charge.iter()).collect();
    //SPECIES_NAME.in
    //let name_mass_charge: HashMap<&str,&(f64,f64)> = SPECIES_NAME.iter().zip(MASS_CHARGE.iter())
    //.map(|(name,mc)| (*name,mc)).collect();

    let mut final_list: Vec<(f64,f64)> = vec![];

    for elem in elem_list {
        let formated_elem = formated_element_name(&elem);
        let tmp_result = SPECIES_INFO.get(formated_elem.as_str());
        if let Some(tmp_value) = tmp_result {
            final_list.push(**tmp_value);
        } else {
            panic!("Specify unknown element: {}. Please check the input file", elem);
        }
    }

    final_list
}

pub fn get_charge(elem_list: &Vec<String>) -> Vec<f64> {
    let mass_charge = get_mass_charge(&elem_list);
    let charge: Vec<f64> = mass_charge.into_iter().map(|(m,c)| c).collect();

    charge
}

impl GeomCell {
    pub fn init_geom() -> GeomCell {
        GeomCell{
            name            : String::from("a molecule"),
            nfree           : 0,
            elem            : vec![], 
            fix             : vec![],
            unit            : GeomUnit::Angstrom,
            //position        : Tensors::new('F',vec![3,1],0.0f64),
            //lattice         : Tensors::new('F',vec![3,1],0.0f64),
            position        : MatrixFull::empty(),
            lattice         : MatrixFull::empty(),
            pbc             : MOrC::Molecule,
            rest            : vec![],
            ghost_bs_elem   : vec![],
            ghost_bs_pos    : MatrixFull::empty(),
            ghost_pc_chrg   : vec![],
            ghost_pc_pos    : MatrixFull::empty(),
            ghost_ep_path   : vec![],
            ghost_ep_pos    : MatrixFull::empty(),
            ext_field       : ExtField::empty(),
            rg_elem         : vec![], 
            rg_position     : MatrixFull::empty(),
            rrs_pbc         : false,
            unit_cell_index : vec![],
            pbc_dim         : 1,
            rrs_pbc_vec     : MatrixFull::empty(),
            max_step        : vec![],
            k_points        : vec![],
            gamma_center    : true,
            rrs_pbc_pair_cutoff: None,
            rrs_pbc_boundary_buffer: 0.0,
            rrs_pbc_cell_layers: None,
            rrs_pbc_edge_layers: None,
            rrs_pbc_spatial_average: false,
            rrs_pbc_overlap_check: true,
            rrs_pbc_overlap_tol: 1.0e-3,
        }
    }
    pub fn copy(&mut self, name:String) -> GeomCell {
        let mut new_mol = GeomCell::init_geom();
        new_mol.name = name;
        new_mol.nfree = self.nfree;
        new_mol.unit = self.unit;
        new_mol.position = self.position.to_owned();
        new_mol.lattice = self.lattice.to_owned();
        new_mol.pbc = match &self.pbc {
            MOrC::Crystal => MOrC::Crystal,
            MOrC::Molecule => MOrC::Molecule,
        };
        new_mol.rest = self.rest.to_owned();
        for (elem,fix) in izip!(&mut self.elem, &mut self.fix) {
            new_mol.elem.push(elem.to_string());
            new_mol.fix.push(*fix);
        }
        new_mol.rrs_pbc = self.rrs_pbc;
        new_mol.unit_cell_index = self.unit_cell_index.to_owned();
        new_mol.pbc_dim = self.pbc_dim;
        new_mol.rrs_pbc_vec = self.rrs_pbc_vec.to_owned();
        new_mol.k_points = self.k_points.to_owned();
        new_mol.gamma_center = self.gamma_center.to_owned();
        new_mol.rrs_pbc_pair_cutoff = self.rrs_pbc_pair_cutoff;
        new_mol.rrs_pbc_boundary_buffer = self.rrs_pbc_boundary_buffer;
        new_mol.rrs_pbc_cell_layers = self.rrs_pbc_cell_layers;
        new_mol.rrs_pbc_edge_layers = self.rrs_pbc_edge_layers;
        new_mol.rrs_pbc_spatial_average = self.rrs_pbc_spatial_average;
        new_mol.rrs_pbc_overlap_check = self.rrs_pbc_overlap_check;
        new_mol.rrs_pbc_overlap_tol = self.rrs_pbc_overlap_tol;
        new_mol
    }
    pub fn get_nfree(&self) -> anyhow::Result<usize> {
        Ok(self.nfree)
    }
    pub fn get_elem(&self, index_a:usize) -> anyhow::Result<String> {
        Ok(self.elem[index_a].to_owned())
    }
    pub fn get_elems_iter(&self) ->  std::slice::Iter<'_, std::string::String> {
        self.elem.iter()
    }

    #[deprecated(note = "
        This function should be deprecated due to not counting ECP atom charges.
        Please use `rest::geom_io::calc_nuc_energy` function instead.
    ")]
    pub fn calc_nuc_energy(&self) -> f64 {
        let mass_charge = get_mass_charge(&self.elem);
        let mut nuc_energy = 0.0;
        let tmp_range1 = (0..self.position.size[1]);
        self.position.iter_columns(tmp_range1).enumerate().for_each(|(i,ri)| {
            let i_charge = mass_charge[i].1;
            let tmp_range2 = (0..i);
            self.position.iter_columns(tmp_range2).enumerate().for_each(|(j,rj)| {
                let j_charge = mass_charge[j].1;
                //println!("debug: {:?}, {:?}, i_charge: {:16.4}, j_charge: {:16.4}", &ri,&rj, i_charge, j_charge);
                let dd = ri.iter().zip(rj.iter())
                    .fold(0.0,|acc,(ri,rj)| acc + (ri-rj).powf(2.0)).sqrt();
                nuc_energy += i_charge*j_charge/dd;
            });
        });
        nuc_energy
    }

    #[deprecated(note = "
        This function should be deprecated due to not counting ECP atom charges.
        Please use `rest::grad::rhf::calc_de_nuc` function instead.
    ")]
    pub fn calc_nuc_energy_deriv(&self) -> MatrixFull<f64> {
        let natm = self.elem.len();
        //let mut gs = vec![vec![0.0_f64;3];natm];
        let mut gs = MatrixFull::new([3,natm], 0.0_f64);
        for j in 0..natm {
            let q2 = get_mass_charge(&vec![self.elem[j].clone()])[0].1;
            let r2 = &self.position[(..,j)];
            for i in 0..natm {
                if i != j {
                    let q1 = get_mass_charge(&vec![self.elem[i].clone()])[0].1;
                    let r1 = &self.position[(..,i)];
                    let rdiff: Vec<f64> = r2.iter().zip(r1).map(|(r2,r1)| r1 - r2).collect();
                    let r = rdiff.iter().fold(0.0, |acc, rdiff| acc + rdiff*rdiff).sqrt();
                    //gs[j] -= q1 * q2 * (r2-r1) / r**3
                    //gs[j] += q1 * q2 * (r1-r2) / r**3
                    gs.iter_column_mut(j).zip(rdiff).for_each(|(gs,rdiff)| *gs += q1*q2*rdiff / r.powf(3.0) );
                }
            }
        }
        gs
    }
    
/*
    pub fn calc_nuc_energy_deriv(&self) -> Vec<Vec<f64>> {
        let natm = self.elem.len();
        let mut gs = vec![vec![0.0_f64;3];natm];
        for j in 0..natm {
            let q2 = get_mass_charge(&vec![self.elem[j].clone()])[0].1;
            let r2 = &self.position[(..,j)];
            for i in 0..natm {
                if i != j {
                    let q1 = get_mass_charge(&vec![self.elem[i].clone()])[0].1;
                    let r1 = &self.position[(..,i)];
                    let rdiff: Vec<f64> = r2.iter().zip(r1).map(|(r2,r1)| r1 - r2).collect();
                    let r = rdiff.iter().fold(0.0, |acc, rdiff| acc + rdiff*rdiff).sqrt();
                    //gs[j] -= q1 * q2 * (r2-r1) / r**3
                    //gs[j] += q1 * q2 * (r1-r2) / r**3
                    gs[j].iter_mut().zip(rdiff).for_each(|(gs,rdiff)| *gs += q1*q2*rdiff / r.powf(3.0) );
                }
            }
        }
        gs
    }
 */

    //pub fn get_elems_(&mut self,Vec<T>) ->  std::iter::Enumerate<std::slice::Iter<'_, std::string::String>> {
    //    self.elem.iter().enumerate()
    //}
    
    /// Get atom postion(coordinates) of the given atom index (eg. 1, 2, 3...).
    pub fn get_coord(&self, atm_id: usize) -> Vec<f64> {
        let coord = &self.position[(..,atm_id)];
        coord.to_vec()
    }

    pub fn get_fix(&self, index_a:usize) -> anyhow::Result<bool> {
        Ok(self.fix[index_a])
    }
    pub fn get_relax_index(&self, index_a:usize) -> anyhow::Result<usize> {
        let mut gi:usize = 0;
        let mut ci:usize = 0;
        while ci <= index_a {
            if !self.fix[gi] {ci += 1};
            gi += 1;
        }
        Ok(gi-1)
    }

    pub fn to_geometric_freeze_str(&self) -> Option<String> {
        if self.nfree == self.elem.len() {
            return None;
        }
        let mut s = String::from("$freeze\n");
        for (i, &frozen) in self.fix.iter().enumerate() {
            if frozen {
                s.push_str(&format!("xyz {}\n", i + 1));
            }
        }
        Some(s)
    }

    pub fn get_start_index_of_ghost_atoms(&self) -> usize {
        self.elem.len()
    }

    pub fn resolve_ghost_ep_paths(&mut self, input_dir: &std::path::Path) {
        self.ghost_ep_path = self.ghost_ep_path.iter().map(|p| {
            let path = std::path::PathBuf::from(p);
            if path.is_relative() {
                input_dir.join(path).to_string_lossy().to_string()
            } else {
                p.clone()
            }
        }).collect();
    }

    pub fn geom_shift(&mut self, atm_idx:usize, vec_xyz:Vec<f64>) {
        // update the atom position in the matrix include only real atoms
        let mut given_atm = &mut self.position[(..,atm_idx)];
        given_atm.iter_mut().zip(vec_xyz.iter()).for_each(|(to, from)| {
            *to += from
        });
        // update the atom position in the matrix include both real and ghost atoms
        let mut given_atm = &mut self.rg_position[(..,atm_idx)];
        given_atm.iter_mut().zip(vec_xyz.iter()).for_each(|(to, from)| {
            *to += from
        });
    }
    pub fn geom_update(&mut self, new_position:&[f64], unit: GeomUnit) {
        let factor = match unit {
            GeomUnit::Angstrom => BOHR,
            GeomUnit::Bohr => 1.0,
        };
        if self.position.data.len() != new_position.len() {
            panic!("The length of new position is not equal to the length of old position");
        } 
        // update the position of real atoms in the matrix include only real atoms
        self.position.iter_mut().zip(new_position.iter()).for_each(|(to, from)| {
            *to = *from/factor
        });
        // update the position of real atoms in the matrix include both real and ghost atoms
        self.rg_position.iter_columns_mut(0..self.elem.len()).zip(new_position.chunks_exact(3)).for_each(|(to, from)| {
            to.iter_mut().zip(from.iter()).for_each(|(to, from)| {
                *to = *from/factor
            });
        });
    }


    pub fn parse_position(position:&Vec<Value>,unit:&GeomUnit) -> anyhow::Result<(Vec<String>,Vec<bool>,MatrixFull<f64>,usize)> {
        // re0: the standard Cartesian position format with or without ',' as seperator
        //      no fix atom information
        let re0 = Regex::new(r"(?x)\s*
                            (?P<elem>\w{1,2})\s*,?    # the element
                            \s+
                            (?P<x>[\+-]?\d+.\d+)\s*,? # the 'x' position
                            \s+
                            (?P<y>[\+-]?\d+.\d+)\s*,? # the 'y' position
                            \s+
                            (?P<z>[\+-]?\d+.\d+)\s*,? # the 'z' position
                            \s*").unwrap();
        // re1: the standard Cartesian position format with or without ',' as seperator
        //      info. of fix atom is specified following the element name
        let re1 = Regex::new(r"(?x)\s*
                            (?P<elem>\w{1,2})\s*,?    # the element
                            \s+
                            (?P<fix>\d)\s*,? # 1 for geometry relazation; 0 for fix
                            \s+
                            (?P<x>[\+-]?\d+.\d+)\s*,? # the 'x' position
                            \s+
                            (?P<y>[\+-]?\d+.\d+)\s*,? # the 'y' position
                            \s+
                            (?P<z>[\+-]?\d+.\d+)\s*,? # the 'z' position
                            \s*").unwrap();
        let mut tmp_nfree:usize = 0;
        let mut tmp_ele: Vec<String> = vec![];
        let mut tmp_fix: Vec<bool> = vec![];
        let mut tmp_pos: Vec<f64> = vec![];
        for line in position {
            let tmpp = match line {
                Value::String(tmp_str)=>{tmp_str.clone()},
                other => {String::from("none")}
            };
            if let Some(cap) = re0.captures(&tmpp) {
                tmp_ele.push(cap[1].to_string());
                tmp_pos.push(cap[2].parse().unwrap());
                tmp_pos.push(cap[3].parse().unwrap());
                tmp_pos.push(cap[4].parse().unwrap());
                tmp_fix.push(false);
                tmp_nfree += 1;
            } else if let Some(cap) = re1.captures(&tmpp) {
                tmp_ele.push(cap[1].to_string());
                tmp_pos.push(cap[3].parse().unwrap());
                tmp_pos.push(cap[4].parse().unwrap());
                tmp_pos.push(cap[5].parse().unwrap());
                let tmp_num: i32 = cap[2].parse().unwrap();
                if tmp_num==0 {
                    tmp_fix.push(true);
                } else {
                    tmp_fix.push(false);
                    tmp_nfree += 1;
                }
            } else {
                panic!("Error: unknown geometry format: {}", &tmpp);
            }
        }
        let tmp_size: [usize;2] = [3,tmp_pos.len()/3];
        let mut tmp_pos_tensor = MatrixFull::from_vec(tmp_size, tmp_pos).unwrap();
        if let GeomUnit::Angstrom = unit {
            // To store the geometry position in "Bohr" according to the convention of quantum chemistry. 
            tmp_pos_tensor.self_multiple(BOHR.powf(-1.0));
        };
        Ok((tmp_ele, tmp_fix, tmp_pos_tensor, tmp_nfree))
    }

    pub fn parse_lattice(lattice:&Vec<Value>, unit: &GeomUnit) -> anyhow::Result<MatrixFull<f64>> {
        //
        // re2: the standard Cartesian position format with or without ',' as seperator
        //
        let re2 = Regex::new(r"(?x)\s*
                            (?P<x>[\+-]?\d+.\d+)\s*,? # the 'x' position
                            \s+
                            (?P<y>[\+-]?\d+.\d+)\s*,? # the 'y' position
                            \s+
                            (?P<z>[\+-]?\d+.\d+)\s*,? # the 'z' position
                            \s*").unwrap();
        
        let mut tmp_vec: Vec<f64> = vec![];
        for line in lattice {
            let tmpp = match line {
                Value::String(tmp_str)=>{tmp_str.clone()},
                other => {String::from("none")}
            };
            if let Some(cap) = re2.captures(&tmpp) {
                tmp_vec.push(cap[1].parse().unwrap());
                tmp_vec.push(cap[2].parse().unwrap());
                tmp_vec.push(cap[3].parse().unwrap());
            } else {
                panic!("Error in reading the lattice constant: {}", &tmpp);
            }
        }
        let mut tmp_lat = unsafe{MatrixFull::from_vec_unchecked([3,3],tmp_vec)};
        if let GeomUnit::Angstrom = unit {
            // To store the lattice vector in "Bohr" according to the convention of quantum chemistry. 
            tmp_lat.self_multiple(BOHR.powf(-1.0));
        };
        Ok(tmp_lat)
        //if frac_bool {
        //    new_geom.position = &new_geom.lattice * new_geom.position
        //}; 
    }
    pub fn to_numgrid_io(&self) -> Vec<(f64,f64,f64)> {
        let mut tmp_vec: Vec<(f64,f64,f64)> = vec![];
        self.rg_position.data.chunks_exact(3).for_each(|value| {
            tmp_vec.push((value[0],value[1],value[2]))
        });
        tmp_vec
    }

    pub fn parse_position_from_string_vec(position:&Vec<String>,unit:&GeomUnit) -> anyhow::Result<(Vec<String>,Vec<bool>,MatrixFull<f64>,usize)> {
        // re0: the standard Cartesian position format with or without ',' as seperator
        //      no fix atom information
        let re0 = Regex::new(r"(?x)\s*
                            (?P<elem>\w{1,2})\s*,?    # the element
                            \s+
                            (?P<x>[\+-]?\d+.\d+)\s*,? # the 'x' position
                            \s+
                            (?P<y>[\+-]?\d+.\d+)\s*,? # the 'y' position
                            \s+
                            (?P<z>[\+-]?\d+.\d+)\s*,? # the 'z' position
                            \s*").unwrap();
        // re1: the standard Cartesian position format with or without ',' as seperator
        //      info. of fix atom is specified following the element name
        let re1 = Regex::new(r"(?x)\s*
                            (?P<elem>\w{1,2})\s*,?    # the element
                            \s+
                            (?P<fix>\d)\s*,? # 1 for geometry relazation; 0 for fix
                            \s+
                            (?P<x>[\+-]?\d+.\d+)\s*,? # the 'x' position
                            \s+
                            (?P<y>[\+-]?\d+.\d+)\s*,? # the 'y' position
                            \s+
                            (?P<z>[\+-]?\d+.\d+)\s*,? # the 'z' position
                            \s*").unwrap();
        let mut tmp_nfree:usize = 0;
        let mut tmp_ele: Vec<String> = vec![];
        let mut tmp_fix: Vec<bool> = vec![];
        let mut tmp_pos: Vec<f64> = vec![];
        for line in position {
            let tmpp = line.clone();
            //let tmpp = match line {
            //    Value::String(tmp_str)=>{tmp_str.clone()},
            //    other => {String::from("none")}
            //};
            if let Some(cap) = re0.captures(&tmpp) {
                tmp_ele.push(cap[1].to_string());
                tmp_pos.push(cap[2].parse().unwrap());
                tmp_pos.push(cap[3].parse().unwrap());
                tmp_pos.push(cap[4].parse().unwrap());
                tmp_fix.push(false);
                tmp_nfree += 1;
            } else if let Some(cap) = re1.captures(&tmpp) {
                tmp_ele.push(cap[1].to_string());
                tmp_pos.push(cap[3].parse().unwrap());
                tmp_pos.push(cap[4].parse().unwrap());
                tmp_pos.push(cap[5].parse().unwrap());
                let tmp_num: i32 = cap[2].parse().unwrap();
                if tmp_num==0 {
                    tmp_fix.push(true);
                } else {
                    tmp_fix.push(false);
                    tmp_nfree += 1;
                }
            } else {
                panic!("Error: unknown geometry format: {}", &tmpp);
            }
        }
        let tmp_size: [usize;2] = [3,tmp_pos.len()/3];
        let mut tmp_pos_tensor = MatrixFull::from_vec(tmp_size, tmp_pos).unwrap();
        if let GeomUnit::Angstrom = unit {
            // To store the geometry position in "Bohr" according to the convention of quantum chemistry. 
            tmp_pos_tensor.self_multiple(BOHR.powf(-1.0));
        };
        Ok((tmp_ele, tmp_fix, tmp_pos_tensor, tmp_nfree))
    }


    pub fn parse_position_from_string(position: &String, unit: &GeomUnit) -> anyhow::Result<(Vec<String>,Vec<bool>,MatrixFull<f64>,usize)> {
        // re0: the standard Cartesian position format with or without ',' as seperator
        //      no fix atom information
        let re0 = Regex::new(r"(?x)\s*
                            (?P<elem>\w{1,2})\s*,?    # the element
                            \s+
                            (?P<x>[\+-]?\d+.\d+)\s*,? # the 'x' position
                            \s+
                            (?P<y>[\+-]?\d+.\d+)\s*,? # the 'y' position
                            \s+
                            (?P<z>[\+-]?\d+.\d+)\s*,? # the 'z' position
                            \s*").unwrap();
        // re1: the standard Cartesian position format with or without ',' as seperator
        //      info. of fix atom is specified following the element name
        let re1 = Regex::new(r"(?x)\s*
                            (?P<elem>\w{1,2})\s*,?    # the element
                            \s+
                            (?P<fix>\d)\s*,? # 1 for geometry relazation; 0 for fix
                            \s+
                            (?P<x>[\+-]?\d+.\d+)\s*,? # the 'x' position
                            \s+
                            (?P<y>[\+-]?\d+.\d+)\s*,? # the 'y' position
                            \s+
                            (?P<z>[\+-]?\d+.\d+)\s*,? # the 'z' position
                            \s*").unwrap();
        let mut tmp_nfree:usize = 0;
        let mut tmp_ele: Vec<String> = vec![];
        let mut tmp_fix: Vec<bool> = vec![];
        let mut tmp_pos: Vec<f64> = vec![];
        for xline in position.lines() {
            let line = xline.trim().to_string();
            if let Some(x) = line.chars().next() {
                if x == '#' {
                    continue;
                } else {
                    // check fix-input format first (element + fix + xyz),
                    // fallback to standard format (element + xyz)
                    if let Some(cap) = re1.captures(&line) {
                        tmp_ele.push(cap[1].to_string());
                        tmp_pos.push(cap[3].parse().unwrap());
                        tmp_pos.push(cap[4].parse().unwrap());
                        tmp_pos.push(cap[5].parse().unwrap());
                        let tmp_num: i32 = cap[2].parse().unwrap();
                        if tmp_num==0 {
                            tmp_fix.push(true);
                        } else {
                            tmp_fix.push(false);
                            tmp_nfree += 1;
                        }
                    } else if let Some(cap) = re0.captures(&line) {
                        tmp_ele.push(cap[1].to_string());
                        tmp_pos.push(cap[2].parse().unwrap());
                        tmp_pos.push(cap[3].parse().unwrap());
                        tmp_pos.push(cap[4].parse().unwrap());
                        tmp_fix.push(false);
                        tmp_nfree += 1;
                    } else {
                        panic!("Error: unknown geometry format: {}", &line);
                    }
                }
            }
        }
        let tmp_size: [usize;2] = [3,tmp_pos.len()/3];
        let mut tmp_pos_tensor = MatrixFull::from_vec(tmp_size, tmp_pos).unwrap();
        if let GeomUnit::Angstrom = unit {
            // To store the geometry position in "Bohr" according to the convention of quantum chemistry. 
            tmp_pos_tensor.self_multiple(BOHR.powf(-1.0));
        };
        Ok((tmp_ele, tmp_fix, tmp_pos_tensor, tmp_nfree))

    }

    pub fn parse_ghost_atoms_from_string(position: &String, unit: &GeomUnit) -> 
        anyhow::Result<(Option<(Vec<String>,MatrixFull<f64>)>,
                        Option<(Vec<f64>,MatrixFull<f64>)>,
                        Option<(Vec<String>,MatrixFull<f64>)>)> {
        // There are three types of ghost atoms:
        // type = basis set:     consider the basis set of the element <elem> at the given position 
        // type = point charge:  consider a point charge of <charge> at the given position
        // type = potential:     consider an effective potential stored in <ecp_file> at the given position

        let re0 = Regex::new(r"(?x)\s*
                            basis\sset\s*,?            # the type 
                            \s+
                            (?P<elem>\w{1,2})\s*,?    # the element
                            \s+
                            (?P<x>[\+-]?\d+.\d+)\s*,?            # the 'x' position
                            \s+
                            (?P<y>[\+-]?\d+.\d+)\s*,?            # the 'y' position
                            \s+
                            (?P<z>[\+-]?\d+.\d+)\s*,?            # the 'z' position
                            \s*").unwrap();
        let re1 = Regex::new(r"(?x)\s*
                            point\scharge\s*,?                 # the type 
                            \s+
                            (?P<charge>[\+-]?\d+.\d+)\s*,?       # the point charge 
                            \s+
                            (?P<x>[\+-]?\d+.\d+)\s*,?            # the 'x' position
                            \s+
                            (?P<y>[\+-]?\d+.\d+)\s*,?            # the 'y' position
                            \s+
                            (?P<z>[\+-]?\d+.\d+)\s*,?            # the 'z' position
                            \s*").unwrap();
        let re2 = Regex::new(r"(?x)\s*
                            \s*potential\s*,?                    # the type 
                            \s+
                            (?P<ecp_file>[\w\.\\]+)\s*,?               # the path to the potential file
                            \s+
                            (?P<x>[\+-]?\d+.\d+)\s*,?            # the 'x' position
                            \s+
                            (?P<y>[\+-]?\d+.\d+)\s*,?            # the 'y' position
                            \s+
                            (?P<z>[\+-]?\d+.\d+)\s*,?            # the 'z' position
                            \s*").unwrap();
        let mut tmp_bs_ele: Vec<String> = vec![];
        let mut tmp_bs_pos: Vec<f64> = vec![];
        let mut tmp_pc_chg: Vec<f64> = vec![];
        let mut tmp_pc_pos: Vec<f64> = vec![];
        let mut tmp_ep_pth: Vec<String> = vec![];
        let mut tmp_ep_pos: Vec<f64> = vec![];

        for xline in position.lines() {
            let line = xline.trim().to_string();
            if let Some(x) = line.chars().next() {
                if x == '#' {
                    //println!("debug {:?}", &line);
                    continue;
                } else {
                    // ghost atoms with basis set 
                    for cap in re0.captures_iter(&line) {
                        tmp_bs_ele.push(cap[1].to_string());
                        tmp_bs_pos.push(cap[2].parse().unwrap());
                        tmp_bs_pos.push(cap[3].parse().unwrap());
                        tmp_bs_pos.push(cap[4].parse().unwrap());
                    };
                    // ghost atoms with point charge
                    for cap in re1.captures_iter(&line) {
                        tmp_pc_chg.push(cap[1].parse().unwrap());
                        tmp_pc_pos.push(cap[2].parse().unwrap());
                        tmp_pc_pos.push(cap[3].parse().unwrap());
                        tmp_pc_pos.push(cap[4].parse().unwrap());
                    };
                    // ghost atoms with potential
                    for cap in re2.captures_iter(&line) {
                        tmp_ep_pth.push(cap[1].to_string());
                        tmp_ep_pos.push(cap[2].parse().unwrap());
                        tmp_ep_pos.push(cap[3].parse().unwrap());
                        tmp_ep_pos.push(cap[4].parse().unwrap());
                    };
                }
            }
        }

        let bs_return = if tmp_bs_ele.len() ==0 {
            None
        } else {
            let tmp_size: [usize;2] = [3,tmp_bs_pos.len()/3];
            let mut tmp_pos_tensor = MatrixFull::from_vec(tmp_size, tmp_bs_pos).unwrap();
            if let GeomUnit::Angstrom = unit {
                // To store the geometry position in "Bohr" according to the convention of quantum chemistry. 
                tmp_pos_tensor.self_multiple(BOHR.powf(-1.0));
            };
            Some((tmp_bs_ele, tmp_pos_tensor))
        };

        let pc_return = if tmp_pc_chg.len() ==0 {
            None
        } else {
            let tmp_size: [usize;2] = [3,tmp_pc_pos.len()/3];
            let mut tmp_pos_tensor = MatrixFull::from_vec(tmp_size, tmp_pc_pos).unwrap();
            if let GeomUnit::Angstrom = unit {
                // To store the geometry position in "Bohr" according to the convention of quantum chemistry. 
                tmp_pos_tensor.self_multiple(BOHR.powf(-1.0));
            };
            Some((tmp_pc_chg, tmp_pos_tensor))
        };

        let ep_return = if tmp_ep_pth.len() ==0 {
            None
        } else {
            let tmp_size: [usize;2] = [3,tmp_ep_pos.len()/3];
            let mut tmp_pos_tensor = MatrixFull::from_vec(tmp_size, tmp_ep_pos).unwrap();
            if let GeomUnit::Angstrom = unit {
                // To store the geometry position in "Bohr" according to the convention of quantum chemistry. 
                tmp_pos_tensor.self_multiple(BOHR.powf(-1.0));
            };
            Some((tmp_ep_pth, tmp_pos_tensor))
        };

        //println!("debug bs: {:?}", &bs_return);
        //println!("debug pc: {:?}", &pc_return);
        //println!("debug ep: {:?}", &ep_return);

        Ok((bs_return, pc_return, ep_return))

    }

    pub fn to_xyz(&self, filename: String) {
        let ang = BOHR;
        let mut input = fs::File::create(&filename).unwrap();
        write!(input, "{}\n\n", self.elem.len());
        self.position.iter_columns_full().zip(self.elem.iter()).for_each(|(pos, elem)| {
            write!(input, "{:3}{:16.8}{:16.8}{:16.8}\n", elem, pos[0]*ang,pos[1]*ang,pos[2]*ang);
        });
    }

    pub fn formated_geometry(&self) -> String {
        let ang = BOHR;
        let mut input = String::new();
        //write!(input, "{}\n\n", self.elem.len());
        self.position.iter_columns_full().zip(self.elem.iter()).for_each(|(pos, elem)| {
            //write!(input, "{:3}{:16.8}{:16.8}{:16.8}\n", elem, pos[0]*ang,pos[1]*ang,pos[2]*ang);
            input = format!("{}{:3}{:16.8}{:16.8}{:16.8}\n", input, elem, pos[0]*ang,pos[1]*ang,pos[2]*ang);
        });
        input.pop();
        input
    }
    
    // evaluate the center of mass
    pub fn evaluate_center_of_mass(&self) -> (Vec<f64>, f64) {
        let mut mass_charge = get_mass_charge(&self.elem);
        let mut com = vec![0.0;3];
        let mut mass_sum = 0.0;
        self.position.iter_columns_full().zip(mass_charge.iter()).for_each(|(pos, (mass, charge))| {
            mass_sum += mass;
            com[0] += mass*pos[0];
            com[1] += mass*pos[1];
            com[2] += mass*pos[2];
        });
        com[0] /= mass_sum;
        com[1] /= mass_sum;
        com[2] /= mass_sum;
        (com, mass_sum)
    }

    // evalate the dipole moment of the nuclear charge
    pub fn evaluate_dipole_moment(&self, orig: Option<[f64;3]>) -> ([f64;3], f64) {
        let r_orig = if let Some(u_orig) = orig {
            u_orig.clone()
        } else {
            [0.0;3]
        };
        let mut mass_charge = get_mass_charge(&self.elem);
        let mut dipole = [0.0;3];
        let mut mass_sum = 0.0;
        self.position.iter_columns_full().zip(mass_charge.iter()).for_each(|(pos, (mass, charge))| {
            mass_sum += mass;
            dipole[0] += charge*(pos[0]-r_orig[0]);
            dipole[1] += charge*(pos[1]-r_orig[1]);
            dipole[2] += charge*(pos[2]-r_orig[2]);
        });
        //dipole[0] /= mass_sum;
        //dipole[1] /= mass_sum;
        //dipole[2] /= mass_sum;
        (dipole, mass_sum)
    }

    /// evaluate the distance between two atoms in the geometry
    /// # Arguments
    /// * `i`: the index of the first atom
    /// * `j`: the index of the second atom
    /// # Return
    /// the distance between two atoms
    fn calculate_distance(&self, i: usize, j: usize) -> f64 {
        let ri = self.position.iter_column(i);
        let rj = self.position.iter_column(j);
        let mut dd = ri.zip(rj)
            .fold(0.0,|acc,(ri,rj)| acc + (ri-rj).powf(2.0)).sqrt();
        dd *= BOHR.powf(-1.0);
        dd
    }

    /// check if the atoms are overlapping
    fn check_atom_overlaps(&self, tolerance: f64) -> bool { 
        let n_atoms = self.elem.len();

        for i in 0..n_atoms {
            //let radius_i = *ATOMIC_RADII.get(&self.elem[i].as_str()).unwrap_or(&&1.5);
            for j in (i+1)..n_atoms {
                //let radius_j = *ATOMIC_RADII.get(&self.elem[j].as_str()).unwrap_or(&&1.5);
                let dd = self.calculate_distance(i,j);
                //if dd < radius_i + radius_j - tolerance {
                //    println!("Atom overlap: {} (Index {}) and {} (Index {}), Distance: {:.3} Å, Min. Dist.: {:.3} Å", 
                //            &self.elem[i], i, &self.elem[j], j, dd, radius_i + radius_j - tolerance);
                if dd < tolerance {
                    println!("Atom overlap: {} (Index {}) and {} (Index {}), Distance: {:.3} Å, Min. Dist.: {:.3} Å", 
                            &self.elem[i], i, &self.elem[j], j, dd, tolerance);
                    return true;
                }
            }
        }
        false
    }

    pub fn has_atom_overlap(&self) -> bool {
        self.check_atom_overlaps(0.3)
    }
    


}

pub fn calc_nuc_energy(geom: &GeomCell, basis4elem: &Vec<Basis4Elem>) -> f64 {
    let mass_charge = get_mass_charge(&geom.elem);
    let mut nuc_energy = 0.0;
    let tmp_range1 = (0..geom.position.size[1]);
    geom.position.iter_columns(tmp_range1).enumerate().for_each(|(i,ri)| {
        let mut i_charge = mass_charge[i].1;
        if let Some(i_ecp) = basis4elem.get(i).unwrap().ecp_electrons {
            i_charge -= i_ecp as f64;
        };
        let tmp_range2 = (0..i);
        geom.position.iter_columns(tmp_range2).enumerate().for_each(|(j,rj)| {
            let mut j_charge = mass_charge[j].1;
            if let Some(j_ecp) = basis4elem.get(j).unwrap().ecp_electrons {
                j_charge -= j_ecp as f64;
            };
            let dd = ri.iter().zip(rj.iter())
                .fold(0.0,|acc,(ri,rj)| acc + (ri-rj).powf(2.0)).sqrt();
            nuc_energy += i_charge*j_charge/dd;
        });
    });

    nuc_energy
}
pub fn calc_nuc_energy_with_point_charges(geom: &GeomCell, basis4elem: &Vec<Basis4Elem>) -> f64 {
    let mass_charge = get_mass_charge(&geom.elem);
    let mut nuc_energy = 0.0;
    let tmp_range1 = (0..geom.position.size[1]);
    if geom.ghost_pc_chrg.len() > 0 {
        geom.ghost_pc_chrg.iter().zip(geom.ghost_pc_pos.iter_columns_full()).enumerate()
        .for_each(|(i,(chg, ri))| {
            // calculate the nuclear energy between the real and ghost atoms
            geom.position.iter_columns_full().enumerate().for_each(|(j,rj)| {
                let mut j_charge = mass_charge[j].1;
                if let Some(j_ecp) = basis4elem.get(j).unwrap().ecp_electrons {
                    j_charge -= j_ecp as f64;
                };
                let dd = ri.iter().zip(rj.iter())
                    .fold(0.0, |acc, (ri, rj)| acc + (ri-rj).powf(2.0)).sqrt();

                // MARK: do not count the interaction with the charge at the same position
                if dd.abs() > 1.0E-8 {
                    nuc_energy += *chg*j_charge/dd;
                }
            });
            //// calculate the nuclear energy between the ghost atoms
            //geom.ghost_pc_chrg[0..i].iter().zip(geom.ghost_pc_pos.iter_columns(0..i)).enumerate()
            //.for_each(|(j,(chg_j, rj))| {
            //    let dd = ri.iter().zip(rj.iter())
            //        .fold(0.0, |acc, (ri, rj)| acc + (ri-rj).powf(2.0)).sqrt();
            //    nuc_energy += *chg*chg_j/dd;
            //});
        });
    };
    nuc_energy
}

pub fn calc_nuc_energy_with_ext_field(geom: &GeomCell, basis4elem: &Vec<Basis4Elem>) -> f64 {
    if geom.ext_field.dipole.is_none() {
        return 0.0;
    }

    let atom_charge = get_charge(&geom.elem);
    let ecp_charge = basis4elem.iter().map(|x| x.ecp_electrons.unwrap_or(0)).collect::<Vec<usize>>();
    let eff_charge = izip!(atom_charge, ecp_charge).map(|(x, y)| x - y as f64).collect::<Vec<f64>>();
    let natm = eff_charge.len();
    let ext_field_dipole = geom.ext_field.dipole.unwrap();
    let position = &geom.position;

    let mut nuc_energy = 0.0;
    for n in 0..natm {
        for t in 0..3 {
            let mut tmp = 0.0;
            nuc_energy += eff_charge[n] * position[[t, n]] * ext_field_dipole[t];
        }
    }
    return nuc_energy;
}


#[test]
fn test_string_parse_1() {
    let geom_str = "
        C   -6.1218053484 -0.7171513386  0.0000000000
        C   -4.9442285958 -1.4113046519  0.0000000000
        C   -3.6803098659 -0.7276441672  0.0000000000
        C   -2.4688049693 -1.4084918967  0.0000000000
        C   -1.2270315983 -0.7284607452  0.0000000000
        C    0.0000000000 -1.4090846909  0.0000000000
        C    1.2270315983 -0.7284607452  0.0000000000
        C    2.4688049693 -1.4084918967  0.0000000000
        C    3.6803098659 -0.7276441672  0.0000000000
        C    4.9442285958 -1.4113046519  0.0000000000
        C    6.1218053484 -0.7171513386  0.0000000000
        C    6.1218053484  0.7171513386  0.0000000000
        C    4.9442285958  1.4113046519  0.0000000000
        C    3.6803098659  0.7276441672  0.0000000000
        C    2.4688049693  1.4084918967  0.0000000000
        C    1.2270315983  0.7284607452  0.0000000000
        C    0.0000000000  1.4090846909  0.0000000000
        C   -1.2270315983  0.7284607452  0.0000000000
        C   -2.4688049693  1.4084918967  0.0000000000
        C   -3.6803098659  0.7276441672  0.0000000000
        C   -4.9442285958  1.4113046519  0.0000000000
        C   -6.1218053484  0.7171513386  0.0000000000
        H   -7.0692917090 -1.2490690741  0.0000000000
        H   -4.9430735200 -2.4988605526  0.0000000000
        H   -2.4690554105 -2.4968374995  0.0000000000
        H    0.0000000000 -2.4973235097  0.0000000000
        H    2.4690554105 -2.4968374995  0.0000000000
        H    4.9430735200 -2.4988605526  0.0000000000
        H    7.0692917090 -1.2490690741  0.0000000000
        H    7.0692917090  1.2490690741  0.0000000000
        H    4.9430735200  2.4988605526  0.0000000000
        H    2.4690554105  2.4968374995  0.0000000000
        H    0.0000000000  2.4973235097  0.0000000000
        H   -2.4690554105  2.4968374995  0.0000000000
        H   -4.9430735200  2.4988605526  0.0000000000
        H   -7.0692917090  1.2490690741  0.0000000000
    ".to_string();
    // re0: the standard Cartesian position format with or without ',' as seperator
    //      no fix atom information
    let re0 = Regex::new(r"(?x)\s*
                        (?P<elem>\w{1,2})\s*,?    # the element
                        \s+
                        (?P<x>[\+-]?\d+.\d+)\s*,? # the 'x' position
                        \s+
                        (?P<y>[\+-]?\d+.\d+)\s*,? # the 'y' position
                        \s+
                        (?P<z>[\+-]?\d+.\d+)\s*,? # the 'z' position
                        \s*").unwrap();
    // re1: the standard Cartesian position format with or without ',' as seperator
    //      info. of fix atom is specified following the element name
    let re1 = Regex::new(r"(?x)\s*
                        (?P<elem>\w{1,2})\s*,?    # the element
                        \s+
                        (?P<fix>\d)\s*,? # 1 for geometry relazation; 0 for fix
                        \s+
                        (?P<x>[\+-]?\d+.\d+)\s*,? # the 'x' position
                        \s+
                        (?P<y>[\+-]?\d+.\d+)\s*,? # the 'y' position
                        \s+
                        (?P<z>[\+-]?\d+.\d+)\s*,? # the 'z' position
                        \s*").unwrap();
    let re_set = RegexSet::new(&[
        // first
        r"(?x)\s*
        (?P<elem>\w{1,2})\s*,?    # the element
        \s+
        (?P<x>[\+-]?\d+.\d+)\s*,? # the 'x' position
        \s+
        (?P<y>[\+-]?\d+.\d+)\s*,? # the 'y' position
        \s+
        (?P<z>[\+-]?\d+.\d+)\s*,? # the 'z' position
        \s*",
        // second
        r"(?x)\s*
        (?P<elem>\w{1,2})\s*,?    # the element
        \s+
        (?P<fix>\d)\s*,? # 1 for geometry relazation; 0 for fix
        \s+
        (?P<x>[\+-]?\d+.\d+)\s*,? # the 'x' position
        \s+
        (?P<y>[\+-]?\d+.\d+)\s*,? # the 'y' position
        \s+
        (?P<z>[\+-]?\d+.\d+)\s*,? # the 'z' position
        \s*"
    ]).unwrap();
    //if let Some(cap) = re0.captures(&geom_str) {
    //    println!("{:?}", &cap);
    //}
    for cap in re1.captures_iter(&geom_str) {
        println!("{}, {}, {}, {}", 
            cap[1].to_string(), 
            cap[2].to_string(), 
            cap[3].to_string(), 
            cap[4].to_string());
    }
}
#[test]
pub fn test_parse() {
    let position = "   point charge -0.523 +1.0000 1.0 1.0\n    point charge 1.3 0.3 0.2 1.33\n".to_string();
    let position_2 = "   point charge -0.523\n    point charge 1.3\n".to_string();

    let re1 = Regex::new(r"(?x)\s*
                            point\scharge\s*,?                 # the type 
                            \s+
                            (?P<c>[\+-]?\d+.\d+)\s*,?       # the point charge 
                            \s+
                            (?P<x>[\+-]?\d+.\d+)\s*,?            # the 'x' position
                            \s+
                            (?P<y>[\+-]?\d+.\d+)\s*,?            # the 'y' position
                            \s+
                            (?P<z>[\+-]?\d+.\d+)                 # the 'z' position
                            \s*").unwrap();
    let re2 = Regex::new(r"(?x)\s*
                            point\scharge\s*(?P<charge>[\+-]?\d+.\d+)
                            "
                            /*
                            \s+
                            (?P<x>[\+-]?\d+.\d+)            # the 'x' position
                            \s+
                            (?P<y>[\+-]?\d+.\d+)            # the 'y' position
                            \s+
                            (?P<z>[\+-]?\d+.\d+)                 # the 'z' position
                            \s*"
                            */
                            ).unwrap();
    for x in re2.capture_names() {
        match x {
            Some(v) => println!("{}", v),
            None => println!("None"),
        }
    };
    for cap in re1.captures_iter(&position) {
        println!("debug: re1_cap: {:?}", &cap);
        //println!("{}, {}, {}, {}", 
        //    cap[1].to_string(), 
        //    cap[2].to_string(), 
        //    cap[3].to_string(), 
        //    cap[4].to_string());
    }

    let info = "RMSDs between (ECP, ENXC) and (ECP, GEP): (      0.00000000,       0.00000000)".to_string();

    let re3 = Regex::new(
        r"RMSDs\sbetween\s\(ECP, ENXC\)\sand\s\(ECP, GEP\):\s\(\s*(?P<rmsd1>\d+.\d+),\s*(?P<rmsd2>\d+.\d+)\)"
    ).unwrap();

    for cap in re3.captures_iter(&info) {
        println!("debug: re3_cap: {:?}", &cap);
        println!("{}, {}", cap["rmsd1"].to_string(), cap["rmsd2"].to_string());
    }
}

fn parse_rrs_pbc_layers(value: &Value, keyword: &str) -> anyhow::Result<usize> {
    let layers = value.as_u64().and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| anyhow::anyhow!("geom.{keyword} must be a nonnegative integer (not a float or string)"))?;
    Ok(layers)
}

fn parse_rrs_pbc_distance(value: &Value, keyword: &str, positive: bool) -> anyhow::Result<f64> {
    let requirement = if positive { "positive" } else { "nonnegative" };
    let message = || format!(
        "geom.{} must be a finite {} number or numeric string, in geom.unit",
        keyword, requirement
    );
    let distance = match value {
        Value::Number(number) => number.as_f64().ok_or_else(|| anyhow::anyhow!(message()))?,
        Value::String(text) => text.trim().parse::<f64>()
            .map_err(|_| anyhow::anyhow!(message()))?,
        _ => anyhow::bail!(message()),
    };
    if !distance.is_finite() || (positive && distance <= 0.0) || (!positive && distance < 0.0) {
        anyhow::bail!(message());
    }
    Ok(distance)
}

fn parse_rrs_pbc_overlap_tol(value: &Value) -> anyhow::Result<f64> {
    let message = "geom.rrs_pbc_overlap_tol must be a finite number strictly between 0 and 1 (not a string or boolean)";
    let tolerance = value.as_f64().ok_or_else(|| anyhow::anyhow!(message))?;
    if !tolerance.is_finite() || tolerance <= 0.0 || tolerance >= 1.0 {
        anyhow::bail!(message);
    }
    Ok(tolerance)
}

pub fn parse_geom_keywords(tmp_keys: &serde_json::Value) -> anyhow::Result<GeomCell> {
    //let tmp_cont = fs::read_to_string(&filename[..])?;
    //let tmp_keys: serde_json::Value = serde_json::from_str(&tmp_cont[..])?;
    let mut tmp_geomcell = GeomCell::init_geom();

    //==================================================================
    //
    //  parse the keywords from the "geom" block
    //
    //==================================================================
    match tmp_keys.get("geom").unwrap_or(&serde_json::Value::Null) {
        serde_json::Value::Object(tmp_geom) => {
            tmp_geomcell.name = match tmp_geom.get("name").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::String(tmp_str) => {tmp_str.clone()},
                other => {String::from("none")},
            };
            //for rrs_pbc
            tmp_geomcell.rrs_pbc = match tmp_geom.get("rrs_pbc").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Bool(tmp_str) => {*tmp_str},
                other => {false},
            };
            let explicit_overlap_options = tmp_geom.contains_key("rrs_pbc_overlap_check")
                || tmp_geom.contains_key("rrs_pbc_overlap_tol");
            if explicit_overlap_options && !tmp_geomcell.rrs_pbc {
                anyhow::bail!("geom.rrs_pbc_overlap_check and geom.rrs_pbc_overlap_tol require geom.rrs_pbc = true");
            }
            // New opt-in lengths remain in geom.unit; conversion belongs to
            // the pair-based RRS-PBC path, after geometry units are resolved.
            if !tmp_geomcell.rrs_pbc && (tmp_geom.contains_key("rrs_pbc_pair_cutoff")
                || tmp_geom.contains_key("rrs_pbc_boundary_buffer")
                || tmp_geom.contains_key("rrs_pbc_cell_layers") || tmp_geom.contains_key("rrs_pbc_edge_layers")) {
                anyhow::bail!("geom.rrs_pbc_pair_cutoff, geom.rrs_pbc_boundary_buffer and layer parameters require geom.rrs_pbc = true");
            }
            if tmp_geom.contains_key("rrs_pbc_cell_layers") && tmp_geom.contains_key("rrs_pbc_pair_cutoff") {
                anyhow::bail!("geom.rrs_pbc_cell_layers and geom.rrs_pbc_pair_cutoff are mutually exclusive");
            }
            if tmp_geom.contains_key("rrs_pbc_edge_layers") && tmp_geom.contains_key("rrs_pbc_boundary_buffer") {
                anyhow::bail!("geom.rrs_pbc_edge_layers and geom.rrs_pbc_boundary_buffer are mutually exclusive, including explicit zero");
            }
            tmp_geomcell.rrs_pbc_cell_layers = tmp_geom.get("rrs_pbc_cell_layers")
                .map(|value| parse_rrs_pbc_layers(value, "rrs_pbc_cell_layers")).transpose()?;
            tmp_geomcell.rrs_pbc_edge_layers = tmp_geom.get("rrs_pbc_edge_layers")
                .map(|value| parse_rrs_pbc_layers(value, "rrs_pbc_edge_layers")).transpose()?;
            tmp_geomcell.rrs_pbc_pair_cutoff = tmp_geom.get("rrs_pbc_pair_cutoff")
                .map(|value| parse_rrs_pbc_distance(value, "rrs_pbc_pair_cutoff", true))
                .transpose()?;
            tmp_geomcell.rrs_pbc_boundary_buffer = tmp_geom.get("rrs_pbc_boundary_buffer")
                .map(|value| parse_rrs_pbc_distance(value, "rrs_pbc_boundary_buffer", false))
                .transpose()?.unwrap_or(0.0);
            tmp_geomcell.rrs_pbc_spatial_average = tmp_geom.get("rrs_pbc_spatial_average")
                .map(|value| value.as_bool().ok_or_else(|| anyhow::anyhow!(
                    "geom.rrs_pbc_spatial_average must be a boolean (true or false)")))
                .transpose()?.unwrap_or(false);
            if tmp_geom.contains_key("rrs_pbc_spatial_average") && (!tmp_geomcell.rrs_pbc
                || (tmp_geomcell.rrs_pbc_pair_cutoff.is_none() && tmp_geomcell.rrs_pbc_cell_layers.is_none())) {
                anyhow::bail!("geom.rrs_pbc_spatial_average requires the pair-based RRS-PBC path: set geom.rrs_pbc=true and geom.rrs_pbc_cell_layers or geom.rrs_pbc_pair_cutoff; the legacy max_step path is unchanged");
            }
            if tmp_geomcell.rrs_pbc_edge_layers.is_some() && tmp_geomcell.rrs_pbc_pair_cutoff.is_none()
                && tmp_geomcell.rrs_pbc_cell_layers.is_none() {
                anyhow::bail!("geom.rrs_pbc_edge_layers requires geom.rrs_pbc_cell_layers or geom.rrs_pbc_pair_cutoff");
            }
            if tmp_geomcell.rrs_pbc_boundary_buffer > 0.0 && tmp_geomcell.rrs_pbc_pair_cutoff.is_none()
                && tmp_geomcell.rrs_pbc_cell_layers.is_none() {
                anyhow::bail!("geom.rrs_pbc_boundary_buffer > 0 requires geom.rrs_pbc_pair_cutoff; set a positive pair cutoff to enable the pair-based RRS-PBC path");
            }
            tmp_geomcell.rrs_pbc_overlap_check = tmp_geom.get("rrs_pbc_overlap_check")
                .map(|value| value.as_bool().ok_or_else(|| anyhow::anyhow!(
                    "geom.rrs_pbc_overlap_check must be a boolean (true or false)")))
                .transpose()?.unwrap_or(true);
            // Validate an explicitly supplied tolerance even when screening is disabled.
            tmp_geomcell.rrs_pbc_overlap_tol = tmp_geom.get("rrs_pbc_overlap_tol")
                .map(parse_rrs_pbc_overlap_tol).transpose()?.unwrap_or(1.0e-3);
            if explicit_overlap_options && tmp_geomcell.rrs_pbc_pair_cutoff.is_none()
                && tmp_geomcell.rrs_pbc_cell_layers.is_none() {
                anyhow::bail!("geom.rrs_pbc_overlap_check and geom.rrs_pbc_overlap_tol require the pair-based RRS-PBC path: set geom.rrs_pbc_cell_layers or geom.rrs_pbc_pair_cutoff; the legacy max_step path is unchanged");
            }
            tmp_geomcell.pbc_dim = match tmp_geom.get("pbc_dim").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::String(tmp_str) => {tmp_str.to_lowercase().parse().unwrap_or(1_usize)},
                serde_json::Value::Number(tmp_num) => {tmp_num.as_i64().unwrap_or(1) as usize},
                other => {1_usize}
            };
            tmp_geomcell.rrs_pbc_vec = match tmp_geom.get("rrs_pbc_vec").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Array(tmp_op) => {
                    let tmp_vec: Vec<f64> = tmp_op.iter().map(|x| {
                        match x {
                            serde_json::Value::String(tmp_str) => {tmp_str.parse().unwrap_or(0.0)},
                            serde_json::Value::Number(tmp_num) => {tmp_num.as_f64().unwrap_or(0.0)},
                            other => {0.0},
                        }
                    }).collect::<Vec<f64>>();
                    MatrixFull::from_vec([tmp_geomcell.pbc_dim,3],tmp_vec).unwrap()
                },
                other => {MatrixFull::empty()},
            };
            tmp_geomcell.unit_cell_index = match tmp_geom.get("unit_cell_index").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Number(tmp_op) => {vec![tmp_op.as_f64().unwrap_or(0.0) as usize]},
                serde_json::Value::String(tmp_op) => {
                    let val = tmp_op.parse::<usize>().unwrap_or(0);
                    vec![val]
                },
                serde_json::Value::Array(tmp_op) => {
                    let vals = tmp_op.iter().filter_map(|v| Some(v.as_f64().unwrap_or(0.0) as usize)).collect::<Vec<usize>>();
                    vals
                },
                other => {vec![]},
            };
            tmp_geomcell.max_step = match tmp_geom.get("max_step").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Number(tmp_op) => {vec![tmp_op.as_f64().unwrap_or(0.0) as usize]},
                serde_json::Value::String(tmp_op) => {
                    let val = tmp_op.parse::<usize>().unwrap_or(0);
                    vec![val]
                },
                serde_json::Value::Array(tmp_op) => {
                    let vals = tmp_op.iter().filter_map(|v| Some(v.as_f64().unwrap_or(0.0) as usize)).collect::<Vec<usize>>();
                    vals
                },
                other => {vec![]},
            };
            tmp_geomcell.k_points = match tmp_geom.get("k_points").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Number(tmp_op) => {vec![tmp_op.as_f64().unwrap_or(0.0) as usize]},
                serde_json::Value::String(tmp_op) => {
                    let val = tmp_op.parse::<usize>().unwrap_or(0);
                    vec![val]
                },
                serde_json::Value::Array(tmp_op) => {
                    let vals = tmp_op.iter().filter_map(|v| Some(v.as_f64().unwrap_or(0.0) as usize)).collect::<Vec<usize>>();
                    vals
                },
                other => {vec![]},
            };
            tmp_geomcell.gamma_center = match tmp_geom.get("gamma_center").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Bool(tmp_str) => {*tmp_str},
                other => {true},
            };
            //rrs_pbc end
            let tmp_unit = match tmp_geom.get("unit").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::String(tmp_str) => {tmp_str.to_lowercase()},
                other => {String::from("angstrom")},
            };
            if tmp_unit.to_lowercase()==String::from("angstrom") {
                tmp_geomcell.unit=GeomUnit::Angstrom;
            } else if tmp_unit.to_lowercase()==String::from("bohr") {
                tmp_geomcell.unit=GeomUnit::Bohr
            } else {
                println!("Warning:: unknown geometry unit is specified: {}. Angstrom will be used", tmp_unit);
                tmp_geomcell.unit=GeomUnit::Angstrom;
            };
            //(tmp_geomcell.elem, tmp_geomcell.fix, tmp_geomcell.position, tmp_geomcell.nfree, )
            match tmp_geom.get("position").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Array(tmp_vec) => {
                    let tmp_unit = tmp_geomcell.unit.clone();
                    
                    let (tmp1,tmp2,tmp3,tmp4) = GeomCell::parse_position(tmp_vec, &tmp_unit)?;

                    tmp_geomcell.elem = tmp1;
                    tmp_geomcell.fix = tmp2;
                    tmp_geomcell.position = tmp3;
                    tmp_geomcell.nfree = tmp4;
                    // real items in to real + ghost items
                    tmp_geomcell.rg_elem = tmp_geomcell.elem.clone();
                    tmp_geomcell.rg_position = tmp_geomcell.position.clone();
                },
                serde_json::Value::String(tmp_str) => {
                    let tmp_unit = tmp_geomcell.unit.clone();
                    
                    let (tmp1,tmp2,tmp3,tmp4) = GeomCell::parse_position_from_string(tmp_str, &tmp_unit)?;

                    tmp_geomcell.elem = tmp1;
                    tmp_geomcell.fix = tmp2;
                    tmp_geomcell.position = tmp3;
                    tmp_geomcell.nfree = tmp4;
                    // real items in to real + ghost items
                    tmp_geomcell.rg_elem = tmp_geomcell.elem.clone();
                    tmp_geomcell.rg_position = tmp_geomcell.position.clone();

                }
                other => {
                    panic!("Error in reading the geometry position")
                }
            };
            match tmp_geom.get("lattice").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Array(tmp_vec) => {
                    let tmp_unit = tmp_geomcell.unit.clone();
                    tmp_geomcell.lattice = GeomCell::parse_lattice(tmp_vec, &tmp_unit)?;
                    tmp_geomcell.pbc = MOrC::Crystal;
                    panic!("Find lattice vectors. PBC calculations should be turn on, which, however, is not yet implemented");
                },
                other => {
                    //if tmp_input.print_level>0 {
                    //    println!("It is a cluster calculation for finite molecules");
                    //}
                    tmp_geomcell.pbc = MOrC::Molecule;
                }
            }
            match tmp_geom.get("ghost").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::String(tmp_str) => {
                    let tmp_unit = tmp_geomcell.unit.clone();
                    let (bs, pc, ep) = GeomCell::parse_ghost_atoms_from_string(tmp_str, &tmp_unit)?;
                    if let Some((bs_elem, bs_pos)) = bs {
                        tmp_geomcell.ghost_bs_elem = bs_elem;
                        tmp_geomcell.ghost_bs_pos = bs_pos;
                        //println!("{:?}", &tmp_geomcell.ghost_bs_pos);
                        //println!("{:?}", &tmp_geomcell.rg_position);

                        tmp_geomcell.rg_elem.extend_from_slice(&tmp_geomcell.ghost_bs_elem);
                        tmp_geomcell.rg_position.append_column(&tmp_geomcell.ghost_bs_pos);

                    } else {
                        tmp_geomcell.ghost_bs_elem = vec![];
                        tmp_geomcell.ghost_bs_pos = MatrixFull::empty();
                    }
                    if let Some((pc_chrg, pc_pos)) = pc {
                        tmp_geomcell.ghost_pc_chrg = pc_chrg;
                        tmp_geomcell.ghost_pc_pos = pc_pos;
                    } else {
                        tmp_geomcell.ghost_pc_chrg = vec![];
                        tmp_geomcell.ghost_pc_pos = MatrixFull::empty();
                    }
                    if let Some((ep_path, ep_pos)) = ep {
                        tmp_geomcell.ghost_ep_path = ep_path;
                        tmp_geomcell.ghost_ep_pos = ep_pos;
                    } else {
                        tmp_geomcell.ghost_ep_path = vec![];
                        tmp_geomcell.ghost_ep_pos = MatrixFull::empty();
                    }
                },
                other => {
                    //println!("debug: cannot recognize ghost");
                    tmp_geomcell.ghost_bs_elem = vec![];
                    tmp_geomcell.ghost_bs_pos = MatrixFull::empty();
                    tmp_geomcell.ghost_pc_chrg = vec![];
                    tmp_geomcell.ghost_pc_pos = MatrixFull::empty();
                    tmp_geomcell.ghost_ep_path = vec![];
                    tmp_geomcell.ghost_ep_pos = MatrixFull::empty();
                }
            }

            // ext_field_dipole: [x, y, z]
            match tmp_geom.get("ext_field_dipole").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Array(tmp_arr) => {
                    assert_eq!(tmp_arr.len(), 3, "Dipole is 3-component (x, y, z) vector");
                    let mut tmp_array = [0.0; 3];
                    tmp_array.iter_mut().zip(tmp_arr.iter()).for_each(|(to, from)| {
                        match from {
                            serde_json::Value::String(tmp_str) => {*to = tmp_str.parse().unwrap_or(0.0)},
                            serde_json::Value::Number(tmp_num) => {*to = tmp_num.as_f64().unwrap_or(0.0)},
                            other => panic!("Not recognized type for ext_field_dipole"),
                        }
                    });
                    tmp_geomcell.ext_field.dipole = Some(tmp_array);
                }
                _ => {},
            };
        },
        other => {
            panic!("Error:: no 'geom' keyword or some inproper settings of 'geom' keyword in the input file");
        },
    }
    Ok(tmp_geomcell)
    
}

#[cfg(test)]
mod rrs_pbc_pair_keyword_tests {
    use super::{parse_geom_keywords, parse_rrs_pbc_layers, GeomCell, GeomUnit};
    use serde_json::{json, Value};

    fn input() -> Value {
        json!({"geom": {
            "name": "pair-cutoff-test",
            "rrs_pbc": true,
            "pbc_dim": 2,
            "rrs_pbc_vec": [2.46, 0.0, 0.0, 1.23, 2.13, 0.0],
            "unit_cell_index": [0, 1],
            "max_step": [2, 3],
            "k_points": [12, 18],
            "unit": "Angstrom",
            "position": "C 0.0 0.0 0.0\nC 0.0 1.42 0.0\n"
        }})
    }

    fn parse_error(value: &Value) -> String {
        match parse_geom_keywords(value) {
            Ok(_) => panic!("Expected invalid pair-cutoff keywords to be rejected"),
            Err(error) => error.to_string(),
        }
    }

    #[test]
    fn spatial_average_defaults_off_and_explicit_values_survive_copy() {
        assert!(!GeomCell::init_geom().rrs_pbc_spatial_average);
        let mut value=input();
        value["geom"]["rrs_pbc_cell_layers"]=json!(1);
        assert!(!parse_geom_keywords(&value).unwrap().rrs_pbc_spatial_average);
        for average in [false,true] {
            value["geom"]["rrs_pbc_spatial_average"]=json!(average);
            let mut parsed=parse_geom_keywords(&value).unwrap();
            assert_eq!(parsed.rrs_pbc_spatial_average,average);
            assert_eq!(parsed.copy("copied".into()).rrs_pbc_spatial_average,average);
        }
        for invalid in [json!(0),json!(1),json!("true"),json!("false"),json!(null),json!([])] {
            value["geom"]["rrs_pbc_spatial_average"]=invalid;
            assert!(parse_error(&value).contains("must be a boolean"));
        }
    }

    #[test]
    fn spatial_average_requires_modern_pair_input_when_explicit() {
        let mut value=input();
        value["geom"]["rrs_pbc_spatial_average"]=json!(false);
        assert!(parse_error(&value).contains("requires the pair-based RRS-PBC path"));
        value["geom"]["rrs_pbc_pair_cutoff"]=json!(5.0);
        assert!(parse_geom_keywords(&value).is_ok());
        value["geom"].as_object_mut().unwrap().remove("rrs_pbc_pair_cutoff");
        value["geom"]["rrs_pbc"]=json!(false);
        assert!(parse_error(&value).contains("requires the pair-based RRS-PBC path"));
        value["geom"].as_object_mut().unwrap().remove("rrs_pbc_spatial_average");
        assert!(parse_geom_keywords(&value).is_ok());
    }

    #[test]
    fn integer_cell_and_edge_layers_are_independent_of_length_units_and_copy() {
        for unit in ["Angstrom", "Bohr"] {
            let mut value=input(); value["geom"]["unit"]=json!(unit);
            value["geom"]["rrs_pbc_cell_layers"]=json!(3);
            value["geom"]["rrs_pbc_edge_layers"]=json!(1);
            let mut geom=parse_geom_keywords(&value).unwrap();
            assert_eq!(geom.rrs_pbc_cell_layers,Some(3));
            assert_eq!(geom.rrs_pbc_edge_layers,Some(1));
            let copied=geom.copy("copy".into());
            assert_eq!(copied.rrs_pbc_cell_layers,Some(3));
            assert_eq!(copied.rrs_pbc_edge_layers,Some(1));
            value["geom"]["rrs_pbc_cell_layers"]=json!(0);
            assert_eq!(parse_geom_keywords(&value).unwrap().rrs_pbc_cell_layers,Some(0));
        }
    }

    #[test]
    fn layer_counts_above_the_former_resource_cap_are_accepted() {
        for key in ["rrs_pbc_cell_layers", "rrs_pbc_edge_layers"] {
            for layers in [129usize, 1024] {
                assert_eq!(parse_rrs_pbc_layers(&json!(layers), key).unwrap(), layers);
            }
        }
    }

    #[test]
    fn layer_parameters_reject_fractional_coercions_and_conflicting_modes() {
        for key in ["rrs_pbc_cell_layers","rrs_pbc_edge_layers"] {
            for bad in [json!(-1),json!(1.5),json!(1.0),json!(true),json!("3"),json!(null)] {
                let mut value=input();value["geom"]["rrs_pbc_cell_layers"]=json!(3);
                value["geom"][key]=bad;
                assert!(parse_error(&value).contains(key));
            }
        }
        let mut value=input();value["geom"]["rrs_pbc_cell_layers"]=json!(3);
        value["geom"]["rrs_pbc_pair_cutoff"]=json!(8.0);
        assert!(parse_error(&value).contains("mutually exclusive"));
        value["geom"].as_object_mut().unwrap().remove("rrs_pbc_pair_cutoff");
        value["geom"]["rrs_pbc_edge_layers"]=json!(1);
        value["geom"]["rrs_pbc_boundary_buffer"]=json!(0);
        assert!(parse_error(&value).contains("mutually exclusive"));
    }

    #[test]
    fn absent_keywords_keep_legacy_defaults_and_grid_parameters() {
        let empty = GeomCell::init_geom();
        assert_eq!(empty.rrs_pbc_pair_cutoff, None);
        assert_eq!(empty.rrs_pbc_boundary_buffer, 0.0);
        assert!(empty.rrs_pbc_overlap_check);
        assert_eq!(empty.rrs_pbc_overlap_tol, 1.0e-3);
        let geom = parse_geom_keywords(&input()).unwrap();
        assert_eq!(geom.rrs_pbc_pair_cutoff, None);
        assert_eq!(geom.rrs_pbc_boundary_buffer, 0.0);
        assert_eq!(geom.rrs_pbc_cell_layers, None);
        assert!(geom.rrs_pbc_overlap_check);
        assert_eq!(geom.rrs_pbc_overlap_tol, 1.0e-3);
        assert_eq!(geom.max_step, vec![2, 3]);
        assert_eq!(geom.k_points, vec![12, 18]);
        assert_eq!(geom.unit_cell_index, vec![0, 1]);
        assert!(geom.rrs_pbc);
    }

    #[test]
    fn ordinary_molecule_without_new_keywords_is_unchanged() {
        let mut value = input();
        value["geom"]["rrs_pbc"] = json!(false);
        let geom = parse_geom_keywords(&value).unwrap();
        assert!(!geom.rrs_pbc);
        assert_eq!(geom.rrs_pbc_pair_cutoff, None);
        assert_eq!(geom.rrs_pbc_cell_layers, None);
        assert_eq!(geom.rrs_pbc_boundary_buffer, 0.0);
        assert!(geom.rrs_pbc_overlap_check);
        assert_eq!(geom.rrs_pbc_overlap_tol, 1.0e-3);
    }

    #[test]
    fn overlap_defaults_apply_to_both_pair_modes_without_changing_selection() {
        for (key, selection) in [("rrs_pbc_cell_layers", json!(3)),
                                 ("rrs_pbc_pair_cutoff", json!(8.0))] {
            let mut value = input();
            value["geom"][key] = selection;
            let geom = parse_geom_keywords(&value).unwrap();
            assert!(geom.rrs_pbc_overlap_check);
            assert_eq!(geom.rrs_pbc_overlap_tol, 1.0e-3);
            assert_eq!(geom.rrs_pbc_cell_layers, if key == "rrs_pbc_cell_layers" { Some(3) } else { None });
            assert_eq!(geom.rrs_pbc_pair_cutoff, if key == "rrs_pbc_pair_cutoff" { Some(8.0) } else { None });
        }
    }

    #[test]
    fn overlap_options_override_and_survive_clone_and_named_copy() {
        for enabled in [true, false] {
            let mut value = input();
            value["geom"]["rrs_pbc_cell_layers"] = json!(4);
            value["geom"]["rrs_pbc_overlap_check"] = json!(enabled);
            value["geom"]["rrs_pbc_overlap_tol"] = json!(2.5e-4);
            let mut geom = parse_geom_keywords(&value).unwrap();
            let copied = geom.copy("overlap-copy".to_string());
            let cloned = geom.clone();
            for other in [&geom, &copied, &cloned] {
                assert_eq!(other.rrs_pbc_overlap_check, enabled);
                assert_eq!(other.rrs_pbc_overlap_tol, 2.5e-4);
                assert_eq!(other.rrs_pbc_cell_layers, Some(4));
            }
        }
    }

    #[test]
    fn overlap_check_requires_an_actual_boolean() {
        for invalid in [json!("true"), json!("false"), json!(0), json!(1),
                        json!(0.0), json!(null), json!([]), json!({})] {
            let mut value = input();
            value["geom"]["rrs_pbc_pair_cutoff"] = json!(8.0);
            value["geom"]["rrs_pbc_overlap_check"] = invalid;
            let error = parse_error(&value);
            assert!(error.contains("geom.rrs_pbc_overlap_check must be a boolean"), "{}", error);
        }
    }

    #[test]
    fn overlap_tolerance_rejects_wrong_types_and_invalid_bounds_even_when_disabled() {
        for enabled in [true, false] {
            for invalid in [json!(0), json!(-1.0e-3), json!(1), json!(1.0), json!(2.0),
                            json!("0.001"), json!("NaN"), json!("inf"),
                            json!(true), json!(false), json!(null), json!([]), json!({})] {
                let mut value = input();
                value["geom"]["rrs_pbc_cell_layers"] = json!(4);
                value["geom"]["rrs_pbc_overlap_check"] = json!(enabled);
                value["geom"]["rrs_pbc_overlap_tol"] = invalid;
                let error = parse_error(&value);
                assert!(error.contains("geom.rrs_pbc_overlap_tol"), "{}", error);
                assert!(error.contains("finite number strictly between 0 and 1"), "{}", error);
            }
        }
    }

    #[test]
    fn explicit_overlap_options_require_rrs_and_pair_mode_including_disabled_check() {
        for (key, setting) in [("rrs_pbc_overlap_check", json!(true)),
                               ("rrs_pbc_overlap_check", json!(false)),
                               ("rrs_pbc_overlap_tol", json!(1.0e-3))] {
            for rrs_setting in [Some(json!(false)), None] {
                let mut value = input();
                if let Some(setting) = rrs_setting {
                    value["geom"]["rrs_pbc"] = setting;
                } else {
                    value["geom"].as_object_mut().unwrap().remove("rrs_pbc");
                }
                value["geom"][key] = setting.clone();
                value["geom"]["rrs_pbc_cell_layers"] = json!(4);
                assert!(parse_error(&value).contains("require geom.rrs_pbc = true"));
            }
            let mut legacy = input();
            legacy["geom"][key] = setting;
            let error = parse_error(&legacy);
            assert!(error.contains("require the pair-based RRS-PBC path"), "{}", error);
            assert!(error.contains("legacy max_step path is unchanged"), "{}", error);
        }
    }

    #[test]
    fn numeric_lengths_and_numeric_strings_are_accepted() {
        let mut numeric = input();
        numeric["geom"]["rrs_pbc_pair_cutoff"] = json!(3.5);
        numeric["geom"]["rrs_pbc_boundary_buffer"] = json!(0.75);
        let geom = parse_geom_keywords(&numeric).unwrap();
        assert_eq!(geom.rrs_pbc_pair_cutoff, Some(3.5));
        assert_eq!(geom.rrs_pbc_boundary_buffer, 0.75);

        let mut strings = input();
        strings["geom"]["rrs_pbc_pair_cutoff"] = json!(" 3.5e0 ");
        strings["geom"]["rrs_pbc_boundary_buffer"] = json!("7.5e-1");
        let geom = parse_geom_keywords(&strings).unwrap();
        assert_eq!(geom.rrs_pbc_pair_cutoff, Some(3.5));
        assert_eq!(geom.rrs_pbc_boundary_buffer, 0.75);
    }

    #[test]
    fn cutoff_alone_enables_the_path_with_default_zero_buffer() {
        let mut value = input();
        value["geom"]["rrs_pbc_pair_cutoff"] = json!(4);
        let geom = parse_geom_keywords(&value).unwrap();
        assert_eq!(geom.rrs_pbc_pair_cutoff, Some(4.0));
        assert_eq!(geom.rrs_pbc_boundary_buffer, 0.0);
    }

    #[test]
    fn lengths_retain_input_units_for_angstrom_and_bohr() {
        for unit in ["Angstrom", "Bohr"] {
            let mut value = input();
            value["geom"]["unit"] = json!(unit);
            value["geom"]["rrs_pbc_pair_cutoff"] = json!(3.5);
            value["geom"]["rrs_pbc_boundary_buffer"] = json!(0.75);
            let geom = parse_geom_keywords(&value).unwrap();
            assert_eq!(geom.rrs_pbc_pair_cutoff, Some(3.5));
            assert_eq!(geom.rrs_pbc_boundary_buffer, 0.75);
            if unit == "Angstrom" {
                assert!(matches!(geom.unit, GeomUnit::Angstrom));
            } else {
                assert!(matches!(geom.unit, GeomUnit::Bohr));
            }
        }
    }

    #[test]
    fn invalid_cutoffs_report_the_keyword_and_positive_finite_requirement() {
        for invalid in [json!(0), json!(-1.0), json!("0"), json!("-2.0"),
                        json!("NaN"), json!("inf"), json!("-inf"),
                        json!("not-a-number"), json!(null), json!(true), json!([3.0])] {
            let mut value = input();
            value["geom"]["rrs_pbc_pair_cutoff"] = invalid;
            let error = parse_error(&value);
            assert!(error.contains("geom.rrs_pbc_pair_cutoff"), "{}", error);
            assert!(error.contains("finite positive"), "{}", error);
        }
    }

    #[test]
    fn invalid_buffers_report_the_keyword_and_nonnegative_finite_requirement() {
        for invalid in [json!(-1.0), json!("-0.1"), json!("NaN"), json!("inf"),
                        json!("-inf"), json!("bad"), json!(null), json!(false), json!({})] {
            let mut value = input();
            value["geom"]["rrs_pbc_pair_cutoff"] = json!(3.5);
            value["geom"]["rrs_pbc_boundary_buffer"] = invalid;
            let error = parse_error(&value);
            assert!(error.contains("geom.rrs_pbc_boundary_buffer"), "{}", error);
            assert!(error.contains("finite nonnegative"), "{}", error);
        }
    }

    #[test]
    fn positive_buffer_requires_a_cutoff_but_explicit_zero_keeps_legacy_path() {
        let mut positive = input();
        positive["geom"]["rrs_pbc_boundary_buffer"] = json!(0.2);
        let error = parse_error(&positive);
        assert!(error.contains("rrs_pbc_boundary_buffer > 0"), "{}", error);
        assert!(error.contains("requires geom.rrs_pbc_pair_cutoff"), "{}", error);
        for zero in [json!(0), json!("0.0")] {
            let mut value = input();
            value["geom"]["rrs_pbc_boundary_buffer"] = zero;
            let geom = parse_geom_keywords(&value).unwrap();
            assert_eq!(geom.rrs_pbc_pair_cutoff, None);
            assert_eq!(geom.rrs_pbc_boundary_buffer, 0.0);
        }
    }

    #[test]
    fn explicit_new_keywords_require_rrs_pbc_even_when_buffer_is_zero() {
        for (keyword, number) in [("rrs_pbc_pair_cutoff", 3.5),
                                  ("rrs_pbc_boundary_buffer", 0.0)] {
            let mut value = input();
            value["geom"]["rrs_pbc"] = json!(false);
            value["geom"][keyword] = json!(number);
            let error = parse_error(&value);
            assert!(error.contains("require geom.rrs_pbc = true"), "{}", error);
        }
    }

    #[test]
    fn clone_and_named_copy_preserve_new_fields_and_units() {
        let mut value = input();
        value["geom"]["unit"] = json!("Bohr");
        value["geom"]["rrs_pbc_pair_cutoff"] = json!(7.0);
        value["geom"]["rrs_pbc_boundary_buffer"] = json!(1.5);
        let mut geom = parse_geom_keywords(&value).unwrap();
        let cloned = geom.clone();
        let copied = geom.copy("copy-test".to_string());
        for other in [&cloned, &copied] {
            assert_eq!(other.rrs_pbc_pair_cutoff, Some(7.0));
            assert_eq!(other.rrs_pbc_boundary_buffer, 1.5);
            assert!(matches!(other.unit, GeomUnit::Bohr));
            assert!(other.rrs_pbc);
        }
        assert_eq!(copied.name, "copy-test");
        assert_eq!(geom.name, "pair-cutoff-test");
        let mut legacy = parse_geom_keywords(&input()).unwrap();
        assert_eq!(legacy.copy("legacy-copy".to_string()).rrs_pbc_pair_cutoff, None);
    }
}
