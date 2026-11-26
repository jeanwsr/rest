// use pyo3::types::PyDict;
// use pyo3::{Py, PyResult, Python};
use serde::{Deserialize,Serialize};
// use crate::geom_io::GeomCell;
// use crate::ctrl_io::InputKeywords;

// =====================================================
//  Structured constraints for geomeTRIC optimization
// =====================================================

/// One structured geomeTRIC constraint, parsed from one entry of the
/// `[[geometric_pyo3.constraints]]` array-of-tables (equivalently the inline
/// array `constraints = [{...}, {...}]` inside `[geometric_pyo3]`).
///
/// Mirrors geomeTRIC's constraint grammar (`prepare.py::parse_constraints`):
/// distances / Cartesian targets in Ångström, angles / dihedrals / rotation
/// angles in degrees, atom indices 1-based (order matters for angle/dihedral).
/// See the `constraints` field of [`GeomeTRIC`] for the full syntax.
#[derive(Debug,Clone,Serialize,Deserialize)]
pub struct GeometricConstraint {
    /// "freeze" (hold the coordinate at its current value), "set" (drive it
    /// to a target value) or "scan" (1-D grid of sequential optimizations).
    pub mode: String,
    /// Constraint type: "distance", "angle", "dihedral", "x", "y", "z",
    /// "xy", "xz", "yz", "xyz", "trans-x".."trans-xyz", "rotation",
    /// "centroid_distance".
    pub ctype: String,
    /// 1-based atom indices. Two/three/four entries for distance/angle/dihedral
    /// (space-separated, order matters); one comma-joined spec group for the
    /// x-family / trans-* / rotation types (e.g. [1, 2, 5] renders "1,2,5").
    pub atoms: Option<Vec<usize>>,
    /// `centroid_distance` only: first atom group (rendered comma-joined).
    pub atoms_a: Option<Vec<usize>>,
    /// `centroid_distance` only: second atom group (rendered comma-joined).
    pub atoms_b: Option<Vec<usize>>,
    /// `rotation` set/scan only: rotation axis [ux, uy, uz].
    pub axis: Option<Vec<f64>>,
    /// `set` only: target value(s) — one number per component of the type
    /// (1 for distance/angle/..., 2 for xy, 3 for xyz).
    pub value: Option<Vec<f64>>,
    /// `scan` only: grid start value(s).
    pub start: Option<Vec<f64>>,
    /// `scan` only: grid stop value(s).
    pub stop: Option<Vec<f64>>,
    /// `scan` only: number of grid points (>= 2).
    pub nsteps: Option<i64>,
}

impl GeometricConstraint {
    /// Number of value components carried by multi-component Cartesian types
    /// (None for types that take a single value or special handling).
    fn n_components(&self) -> Option<usize> {
        match self.ctype.as_str() {
            "x" | "y" | "z" | "trans-x" | "trans-y" | "trans-z" => Some(1),
            "xy" | "xz" | "yz" | "trans-xy" | "trans-xz" | "trans-yz" => Some(2),
            "xyz" | "trans-xyz" => Some(3),
            _ => None,
        }
    }

    /// Validate one constraint spec, panicking with a precise message on any
    /// error. A constraint that is silently ignored or mis-rendered would
    /// corrupt the optimization, so all user errors must surface here.
    pub fn validate(&self) {
        if self.mode.is_empty() {
            panic!("Error:: Each [[geometric_pyo3.constraints]] entry requires mode = \"freeze\"/\"set\"/\"scan\".");
        }
        if !matches!(self.mode.as_str(), "freeze" | "set" | "scan") {
            panic!("Error:: Invalid constraint mode \"{}\" in [[geometric_pyo3.constraints]]: must be \"freeze\", \"set\" or \"scan\".", self.mode);
        }
        if self.ctype.is_empty() {
            panic!("Error:: Each [[geometric_pyo3.constraints]] entry requires type = \"distance\"/\"angle\"/\"dihedral\"/\"x\"/.../\"rotation\"/\"centroid_distance\".");
        }
        // Atom-index sanity (1-based).
        for group in [self.atoms.as_deref(), self.atoms_a.as_deref(), self.atoms_b.as_deref()] {
            if let Some(atoms) = group {
                if atoms.iter().any(|&a| a == 0) {
                    panic!("Error:: Constraint atom indices are 1-based (0 found in {:?}).", atoms);
                }
            }
        }
        // Type-specific atom-spec checks.
        match self.ctype.as_str() {
            "distance" | "angle" | "dihedral" => {
                let natoms = match self.ctype.as_str() {
                    "distance" => 2, "angle" => 3, _ => 4,
                };
                let atoms = self.atoms.as_ref().unwrap_or_else(|| panic!(
                    "Error:: Constraint type \"{}\" requires an \"atoms\" array of {} 1-based indices.",
                    self.ctype, natoms));
                if atoms.len() != natoms {
                    panic!("Error:: Constraint type \"{}\" requires exactly {} atoms, got {} ({:?}).",
                        self.ctype, natoms, atoms.len(), atoms);
                }
                self.check_no_group_types();
            }
            "x" | "y" | "z" | "xy" | "xz" | "yz" | "xyz"
            | "trans-x" | "trans-y" | "trans-z" | "trans-xy" | "trans-xz" | "trans-yz" | "trans-xyz"
            | "rotation" => {
                let atoms = self.atoms.as_ref().unwrap_or_else(|| panic!(
                    "Error:: Constraint type \"{}\" requires an \"atoms\" array (rendered as one comma-joined group).",
                    self.ctype));
                if atoms.is_empty() {
                    panic!("Error:: Constraint type \"{}\" requires at least one atom.", self.ctype);
                }
                self.check_no_group_types();
            }
            "centroid_distance" => {
                if self.atoms.is_some() {
                    panic!("Error:: Constraint type \"centroid_distance\" uses \"atoms_a\" and \"atoms_b\" groups, not \"atoms\".");
                }
                for (key, group) in [("atoms_a", &self.atoms_a), ("atoms_b", &self.atoms_b)] {
                    let group = group.as_ref().unwrap_or_else(|| panic!(
                        "Error:: Constraint type \"centroid_distance\" requires \"{}\" (a non-empty atoms array).", key));
                    if group.is_empty() {
                        panic!("Error:: Constraint type \"centroid_distance\": \"{}\" must be non-empty.", key);
                    }
                }
            }
            other => panic!(
                "Error:: Unsupported constraint type \"{}\" in [[geometric_pyo3.constraints]]. \
                 Valid types: \"distance\", \"angle\", \"dihedral\", \"x\", \"y\", \"z\", \"xy\", \
                 \"xz\", \"yz\", \"xyz\", \"trans-x\", \"trans-y\", \"trans-z\", \"trans-xy\", \
                 \"trans-xz\", \"trans-yz\", \"trans-xyz\", \"rotation\", \"centroid_distance\".",
                other),
        }
        // Value / scan checks.
        let is_rotation = self.ctype == "rotation";
        match self.mode.as_str() {
            "freeze" => {
                for key in ["value", "start", "stop", "nsteps"] {
                    if self.has(key) {
                        panic!("Error:: \"freeze\" constraints hold the current value and must not carry \"{}\".", key);
                    }
                }
                if self.axis.is_some() {
                    panic!("Error:: \"freeze\" constraints must not carry \"axis\".");
                }
            }
            "set" => {
                for key in ["start", "stop", "nsteps"] {
                    if self.has(key) {
                        panic!("Error:: \"set\" constraints use \"value\" (and \"axis\" for rotation), not \"{}\".", key);
                    }
                }
                if is_rotation {
                    let axis = self.axis.as_ref().unwrap_or_else(|| panic!(
                        "Error:: A \"set\" constraint of type \"rotation\" requires \"axis\" = [ux, uy, uz]."));
                    if axis.len() != 3 {
                        panic!("Error:: Constraint \"axis\" must have 3 components, got {}.", axis.len());
                    }
                    self.value.as_ref().unwrap_or_else(|| panic!(
                        "Error:: A \"set\" constraint of type \"rotation\" requires \"value\" = theta (degrees)."));
                    self.check_value_len(1);
                } else {
                    if self.axis.is_some() {
                        panic!("Error:: \"axis\" is only valid for constraints of type \"rotation\".");
                    }
                    let ncomp = self.n_components().unwrap_or(1);
                    self.value.as_ref().unwrap_or_else(|| panic!(
                        "Error:: A \"set\" constraint of type \"{}\" requires \"value\" ({} {}).",
                        self.ctype, if ncomp > 1 { "numbers, " } else { "number, " },
                        self.value_unit()));
                    self.check_value_len(ncomp);
                }
            }
            "scan" => {
                if self.value.is_some() {
                    panic!("Error:: \"scan\" constraints use \"start\"/\"stop\"/\"nsteps\", not \"value\".");
                }
                let nsteps = self.nsteps.unwrap_or_else(|| panic!(
                    "Error:: A \"scan\" constraint of type \"{}\" requires \"nsteps\" (number of grid points, >= 2).",
                    self.ctype));
                if nsteps < 2 {
                    panic!("Error:: Constraint \"nsteps\" must be >= 2 (got {}): a scan needs at least a start and a stop point.", nsteps);
                }
                if is_rotation {
                    let axis = self.axis.as_ref().unwrap_or_else(|| panic!(
                        "Error:: A \"scan\" constraint of type \"rotation\" requires \"axis\" = [ux, uy, uz]."));
                    if axis.len() != 3 {
                        panic!("Error:: Constraint \"axis\" must have 3 components, got {}.", axis.len());
                    }
                    self.start.as_ref().unwrap_or_else(|| panic!(
                        "Error:: A \"scan\" constraint of type \"rotation\" requires \"start\" = theta_1 (degrees)."));
                    self.stop.as_ref().unwrap_or_else(|| panic!(
                        "Error:: A \"scan\" constraint of type \"rotation\" requires \"stop\" = theta_2 (degrees)."));
                    self.check_scan_len(1);
                } else {
                    if self.axis.is_some() {
                        panic!("Error:: \"axis\" is only valid for constraints of type \"rotation\".");
                    }
                    let ncomp = self.n_components().unwrap_or(1);
                    self.start.as_ref().unwrap_or_else(|| panic!(
                        "Error:: A \"scan\" constraint of type \"{}\" requires \"start\" ({} {}).",
                        self.ctype, if ncomp > 1 { "numbers, " } else { "number, " },
                        self.value_unit()));
                    self.stop.as_ref().unwrap_or_else(|| panic!(
                        "Error:: A \"scan\" constraint of type \"{}\" requires \"stop\" ({} {}).",
                        self.ctype, if ncomp > 1 { "numbers, " } else { "number, " },
                        self.value_unit()));
                    self.check_scan_len(ncomp);
                }
            }
            _ => unreachable!(),
        }
    }

    /// True if the optional field named by `snake_case_key` is present.
    fn has(&self, key: &str) -> bool {
        match key {
            "value" => self.value.is_some(),
            "start" => self.start.is_some(),
            "stop" => self.stop.is_some(),
            "nsteps" => self.nsteps.is_some(),
            _ => false,
        }
    }

    /// Unit string for the type's value (for error messages).
    fn value_unit(&self) -> &'static str {
        match self.ctype.as_str() {
            "distance" | "centroid_distance" | "x" | "y" | "z" | "xy" | "xz" | "yz" | "xyz"
            | "trans-x" | "trans-y" | "trans-z" | "trans-xy" | "trans-xz" | "trans-yz" | "trans-xyz"
                => "Angstrom",
            "angle" | "dihedral" => "degrees",
            "rotation" => "degrees",
            _ => "",
        }
    }

    /// atoms_a / atoms_b only apply to centroid_distance; atoms only via
    /// the rendered line for the other types.
    fn check_no_group_types(&self) {
        if self.atoms_a.is_some() || self.atoms_b.is_some() {
            panic!("Error:: \"atoms_a\"/\"atoms_b\" are only valid for constraint type \"centroid_distance\".");
        }
    }

    fn check_value_len(&self, ncomp: usize) {
        let value = self.value.as_ref().unwrap();
        if value.len() != ncomp {
            panic!("Error:: Constraint type \"{}\" requires {} \"value\" number(s), got {}.",
                self.ctype, ncomp, value.len());
        }
    }

    fn check_scan_len(&self, ncomp: usize) {
        let start = self.start.as_ref().unwrap();
        let stop = self.stop.as_ref().unwrap();
        if start.len() != ncomp || stop.len() != ncomp {
            panic!("Error:: Constraint type \"{}\" requires {} \"start\" and {} \"stop\" numbers, got {} and {}.",
                self.ctype, ncomp, ncomp, start.len(), stop.len());
        }
    }

    /// Render one constraint line (without the `$mode` section header),
    /// in geomeTRIC's constraints-file syntax. Assumes `validate()` passed.
    pub fn to_line(&self) -> String {
        let mut s = String::new();
        s.push_str(&self.ctype);
        // Atom-spec part.
        match self.ctype.as_str() {
            "distance" | "angle" | "dihedral" => {
                for a in self.atoms.as_ref().unwrap() { s.push_str(&format!(" {}", a)); }
            }
            "centroid_distance" => {
                s.push_str(&format!(" {} {}",
                    join_atoms(self.atoms_a.as_ref().unwrap()),
                    join_atoms(self.atoms_b.as_ref().unwrap())));
            }
            _ => {
                // x-family / trans-* / rotation: single comma-joined group spec.
                s.push_str(&format!(" {}", join_atoms(self.atoms.as_ref().unwrap())));
            }
        }
        // Value part.
        match self.mode.as_str() {
            "freeze" => {}
            "set" => {
                if self.ctype == "rotation" {
                    let axis = self.axis.as_ref().unwrap();
                    let theta = self.value.as_ref().unwrap()[0];
                    s.push_str(&format!(" {} {} {} {}", axis[0], axis[1], axis[2], theta));
                } else {
                    for v in self.value.as_ref().unwrap() { s.push_str(&format!(" {}", v)); }
                }
            }
            "scan" => {
                if self.ctype == "rotation" {
                    let axis = self.axis.as_ref().unwrap();
                    let start = self.start.as_ref().unwrap()[0];
                    let stop = self.stop.as_ref().unwrap()[0];
                    s.push_str(&format!(" {} {} {} {} {} {}",
                        axis[0], axis[1], axis[2], start, stop, self.nsteps.unwrap()));
                } else {
                    for v in self.start.as_ref().unwrap() { s.push_str(&format!(" {}", v)); }
                    for v in self.stop.as_ref().unwrap() { s.push_str(&format!(" {}", v)); }
                    s.push_str(&format!(" {}", self.nsteps.unwrap()));
                }
            }
            _ => unreachable!(),
        }
        s
    }
}

/// Comma-join an atom group into geomeTRIC's single group-spec token.
fn join_atoms(atoms: &[usize]) -> String {
    atoms.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(",")
}

/// Parse a TOML integer array (or a single integer) into 1-based atom indices.
fn parse_usize_vec(v: Option<&serde_json::Value>) -> Option<Vec<usize>> {
    match v {
        Some(serde_json::Value::Array(arr)) => {
            Some(arr.iter().filter_map(|x| x.as_u64().map(|i| i as usize)).collect())
        }
        Some(serde_json::Value::Number(n)) => n.as_u64().map(|i| vec![i as usize]),
        _ => None,
    }
}

/// Parse a TOML float (or integer) or array thereof into value components.
fn parse_f64_vec(v: Option<&serde_json::Value>) -> Option<Vec<f64>> {
    match v {
        Some(serde_json::Value::Number(n)) => n.as_f64().map(|f| vec![f]),
        Some(serde_json::Value::Array(arr)) => {
            Some(arr.iter().filter_map(|x| x.as_f64()).collect())
        }
        _ => None,
    }
}

#[derive(Debug,Clone,Serialize, Deserialize)]
pub struct GeomeTRIC {
    // convergence criteria
    pub maxiter              : i32,
    pub convergence_energy   : f64,
    pub convergence_grms     : f64,
    pub convergence_gmax     : f64,
    pub convergence_drms     : f64,
    pub convergence_dmax     : f64,
    // internal cordinate (IC) system
    pub coordsys : String,      // "cart", "prim", "dlc", "hdlc", "tric" (defualt), "tric-p"
    // job type options
    pub transition: bool,       // optimize a transition state, default is false
    pub irc: bool,              // find intrinsic reaction coordinate pathway starting from a transition state 
    pub irc_direction : String, // "forward", "backward", "both" (default)
    // Hessian and trust-radius algorithm options
    pub hessian: String,        // "never" (defalt for minimization), "first" (default for transition state and IRC),
                                //  "last", "first+last", "stop" (do not optimize), "each" (costly)
    pub reset: bool,            // Reset approximate Hessian to guess when eigenvalues are below epsilon;
                                //  default true for energy minimization, false for TS
    pub trust: f64,             // Starting value of the trust radius; default 0.1 Å
    pub tmax: f64,              // Maximum value of trust radius; default 0.3 Å
    pub tmin: f64,              // Minimum value of trust radius; default 1e-4
    pub epsilon: f64,           // Small eigenvalue threshold for resetting Hessian; default 1e-5
    pub subfrctor: i32,         // Project net force and torque from gradient: 0=never, 1=auto (default), 2=always;
                                //  useful for QM/MM systems where net torque causes spurious slow rotation
    pub usedmax: bool,          // Use max displacement component (instead of RMS) when applying trust radius;
                                //  suitable for systems with highly anisotropic force constants
    pub frequency: bool,        // perform a frequency and thermochemical analysis whenever a Hessian calculation is requested; 
                                // default value is true
    pub thermo: [f64; 2],       // [Temperature, Pressure] 
    // output options
    pub prefix: String,         // Specify the base name of files and temporary folders generated by geomeTRIC
    pub verbose: i32,           // 0: concise and default, 1: normal, 2: verbose, 3: low-level function output
    // Hessian computation
    pub analytic_hessian: bool, // If true, use REST analytical Hessian instead of geomeTRIC numerical finite-difference
    pub use_analdrv: Option<bool>,  // Use analytical derivative module (analdrv) for Hessian computation.
                                    // Default None, which means usually uses driver `analdrv`; but if `[hessian]` section is present, then prefer `[hessian]` section.
                                    // If set to true, always use `analdrv` for Hessian computation; if set to false, always use `[hessian]` section.
    pub fac: Option<f64>,           // Multiplicative factor to covalent-radii criterion for bond detection
                                    // in geomeTRIC's build_topology (REST-internal, not forwarded to run_optimization).
                                    // Default None -> geomeTRIC default 1.2. Lower values (e.g. 0.9) prune spurious
                                    // long-range contacts such as ionic Sr-O in perovskite clusters, which sharply
                                    // reduces the number of redundant internal coordinates (distances/angles/dihedrals).
    pub radii: Option<Vec<(String, f64)>>, // Per-element covalent-radii overrides for bond detection
                                    // (REST-internal, written to molecule.top_settings['radii']).
                                    // e.g. [("Sr", 0.0)] makes Sr form no bonds, useful for ionically-bonded cations
                                    // in clusters/surfaces. Default None -> geomeTRIC's built-in covalent radii.
    pub check: Option<i32>,         // Interval (in optimization steps) for rebuilding the internal coordinate system,
                                    // forwarded to geomeTRIC's run_optimization as the "check" parameter.
                                    // Default None (= 0, disabled). For large/condensed systems where the DLC basis
                                    // becomes stale as geometry evolves (causing Grad_T to diverge from the true force),
                                    // set to e.g. 10 to refresh the coordinate system every 10 steps.
    pub constraints: Vec<GeometricConstraint>, // Structured optimization constraints, REST-style
                                    // alternative to geomeTRIC's constraints file, from the
                                    // `[[geometric_pyo3.constraints]]` array-of-tables (or the
                                    // equivalent inline array `constraints = [{...}, ...]`).
                                    // REST-internal: rendered to a constraints file and merged with
                                    // the auto-generated `$freeze` section from [geom] fix flags in
                                    // main_driver, then handed to geomeTRIC via the "constraints"
                                    // kwarg. Each entry: mode = "freeze" | "set" | "scan",
                                    // type = "distance" | "angle" | "dihedral" | "x" | "y" | "z" |
                                    // "xy" | "xz" | "yz" | "xyz" | "trans-x".."trans-xyz" |
                                    // "rotation" | "centroid_distance", atoms = [1-based indices]
                                    // ("atoms_a"/"atoms_b" for centroid_distance), and for "set":
                                    // value (target, Angstrom / degrees; "axis" for rotation);
                                    // for "scan": start, stop, nsteps (>= 2).
                                    // Semantics: "freeze" holds the coordinate at its CURRENT value;
                                    // "set" drives it to a target value; "scan" runs a 1-D grid of
                                    // sequential constrained optimizations (several scan constraints
                                    // expand to the Cartesian-product grid). Distances / Cartesian
                                    // targets in Angstrom, angles / dihedrals / rotation thetas in
                                    // degrees. Constraints require coordsys in {tric (default),
                                    // dlc, hdlc} (checked in main_driver).
}

impl Default for GeomeTRIC {
    fn default() -> Self {
        GeomeTRIC {
            maxiter              : 300,
            convergence_energy   : 1.0e-6, // Eh
            convergence_grms     : 3.0e-4, // Eh/Bohr
            convergence_gmax     : 4.5e-4, // Eh/Bohr
            convergence_drms     : 1.2e-3, // Angstrom
            convergence_dmax     : 1.8e-3, // Angstrom
            coordsys : "tric".to_string(),
            transition: false,
            irc: false,
            irc_direction : "both".to_string(),
            hessian: "never".to_string(),
            reset: true,
            trust: 0.1,
            tmax: 0.3,
            tmin: 1.0e-4,
            epsilon: 1.0e-5,
            subfrctor: 1,
            usedmax: false,
            frequency: false,
            thermo: [300.0, 1.0],
            prefix: "GeomeTRIC".to_string(),
            verbose: 0,
            analytic_hessian: false,
            use_analdrv: None,
            fac: None,
            radii: None,
            check: None,
            constraints: Vec::new(),
        }
    }
}

impl GeomeTRIC { 
    pub fn to_toml(&self) -> toml::Value {

        let mut table = toml::map::Map::new();
        
        table.insert("maxiter".to_string(), toml::Value::Integer(self.maxiter as i64));
        table.insert("convergence_energy".to_string(), toml::Value::Float(self.convergence_energy));
        table.insert("convergence_grms".to_string(), toml::Value::Float(self.convergence_grms));
        table.insert("convergence_gmax".to_string(), toml::Value::Float(self.convergence_gmax));
        table.insert("convergence_drms".to_string(), toml::Value::Float(self.convergence_drms));
        table.insert("convergence_dmax".to_string(), toml::Value::Float(self.convergence_dmax));
        table.insert("coordsys".to_string(), toml::Value::String(self.coordsys.clone()));
        table.insert("transition".to_string(), toml::Value::Boolean(self.transition));
        table.insert("irc".to_string(), toml::Value::Boolean(self.irc));
        table.insert("irc_direction".to_string(), toml::Value::String(self.irc_direction.clone()));
        table.insert("hessian".to_string(), toml::Value::String(self.hessian.clone()));
        table.insert("reset".to_string(), toml::Value::Boolean(self.reset));
        table.insert("trust".to_string(), toml::Value::Float(self.trust));
        table.insert("tmax".to_string(), toml::Value::Float(self.tmax));
        table.insert("tmin".to_string(), toml::Value::Float(self.tmin));
        table.insert("epsilon".to_string(), toml::Value::Float(self.epsilon));
        table.insert("subfrctor".to_string(), toml::Value::Integer(self.subfrctor as i64));
        table.insert("usedmax".to_string(), toml::Value::Boolean(self.usedmax));
        table.insert("frequency".to_string(), toml::Value::Boolean(self.frequency));
        
        // 对于 thermo 数组，需要转换为 TOML 数组
        let thermo_array = toml::Value::Array(
            self.thermo.iter().map(|&x| toml::Value::Float(x)).collect()
        );
        table.insert("thermo".to_string(), thermo_array);
        
        table.insert("prefix".to_string(), toml::Value::String(self.prefix.clone()));
        table.insert("verbose".to_string(), toml::Value::Integer(self.verbose as i64));
        if let Some(c) = self.check {
            table.insert("check".to_string(), toml::Value::Integer(c as i64));
        }

        toml::Value::Table(table)

    }

    /// Render all structured constraints into a geomeTRIC constraints-file
    /// string (the format geomeTRIC's `parse_constraints` consumes). Lines are
    /// grouped under `$freeze` / `$set` / `$scan` section headers; geomeTRIC's
    /// parser is a line-state machine, so these sections concatenate cleanly
    /// with the `$freeze` block generated from `[geom]` fix flags.
    /// Returns None when no constraints are specified.
    pub fn to_constraint_string(&self) -> Option<String> {
        if self.constraints.is_empty() { return None; }
        let mut out = String::new();
        for mode in ["freeze", "set", "scan"] {
            let lines: Vec<&GeometricConstraint> =
                self.constraints.iter().filter(|c| c.mode == mode).collect();
            if !lines.is_empty() {
                out.push_str(&format!("${}\n", mode));
                for c in lines {
                    out.push_str(&c.to_line());
                    out.push('\n');
                }
            }
        }
        Some(out)
    }
}

pub fn parse_geometric_keywords(tmp_keys: &serde_json::Value) -> anyhow::Result<Option<GeomeTRIC>> { 
    match tmp_keys.get("geometric_pyo3").unwrap_or(&serde_json::Value::Null) {
        serde_json::Value::Object(tmp_ctrl) => {
            let mut geometric = GeomeTRIC::default();
            geometric.verbose = match tmp_ctrl.get("verbose").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::String(tmp_str) => {tmp_str.to_lowercase().parse().unwrap_or(0)},
                serde_json::Value::Number(tmp_num) => {tmp_num.as_i64().unwrap_or(0) as i32},
                other => {0},
            };
            geometric.prefix = match tmp_ctrl.get("prefix").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::String(s) => s.clone(),
                other => String::from("GeomeTRIC"),
            };
            // =====================================
            //  Keywords for convergence criteria 
            // =====================================
            geometric.maxiter = match tmp_ctrl.get("maxiter").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::String(tmp_str) => {tmp_str.to_lowercase().parse().unwrap_or(300)},
                serde_json::Value::Number(tmp_num) => {tmp_num.as_i64().unwrap_or(300) as i32},
                other => {300},
            };
            geometric.convergence_energy = match tmp_ctrl.get("convergence_energy").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Number(tmp_num) => {tmp_num.as_f64().unwrap_or(1.0e-6)},
                other => {1.0e-6},
            };
            geometric.convergence_grms = match tmp_ctrl.get("convergence_grms").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Number(tmp_num) => {tmp_num.as_f64().unwrap_or(3.0e-4)},
                other => {3.0e-4},
            };
            geometric.convergence_gmax = match tmp_ctrl.get("convergence_gmax").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Number(tmp_num) => {tmp_num.as_f64().unwrap_or(4.5e-4)},
                other => {4.5e-4},
            };
            geometric.convergence_drms = match tmp_ctrl.get("convergence_drms").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Number(tmp_num) => {tmp_num.as_f64().unwrap_or(1.2e-3)},
                other => {1.2e-3},
            };
            geometric.convergence_dmax = match tmp_ctrl.get("convergence_dmax").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Number(tmp_num) => {tmp_num.as_f64().unwrap_or(1.8e-3)},
                other => {1.8e-3},
            };
            geometric.coordsys = match tmp_ctrl.get("coordsys").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::String(s) => s.clone(),
                other => String::from("tric"),
            };
            geometric.transition = match tmp_ctrl.get("transition").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Bool(s) => *s,
                other => false,
            };
            geometric.irc = match tmp_ctrl.get("irc").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Bool(s) => *s,
                other => false,
            };
            geometric.irc_direction = match tmp_ctrl.get("irc_direction").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::String(s) => s.clone(),
                other => String::from("both"),
            };
            geometric.hessian = match tmp_ctrl.get("hessian").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::String(s) => s.clone(),
                other => String::from("never"),
            };
            geometric.reset = match tmp_ctrl.get("reset").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Bool(s) => *s,
                other => true,
            };
            geometric.trust = match tmp_ctrl.get("trust").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Number(tmp_num) => {tmp_num.as_f64().unwrap_or(0.1)},
                other => {0.1},
            };
            geometric.tmax = match tmp_ctrl.get("tmax").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Number(tmp_num) => {tmp_num.as_f64().unwrap_or(0.3)},
                other => {0.3},
            };
            geometric.tmin = match tmp_ctrl.get("tmin").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Number(tmp_num) => {tmp_num.as_f64().unwrap_or(1.0e-4)},
                other => {1.0e-4},
            };
            geometric.epsilon = match tmp_ctrl.get("epsilon").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Number(tmp_num) => {tmp_num.as_f64().unwrap_or(1.0e-5)},
                other => {1.0e-5},
            };
            geometric.subfrctor = match tmp_ctrl.get("subfrctor").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Number(tmp_num) => {tmp_num.as_i64().unwrap_or(1) as i32},
                other => {1},
            };
            geometric.usedmax = match tmp_ctrl.get("usedmax").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Bool(s) => *s,
                other => false,
            };
            geometric.frequency = match tmp_ctrl.get("frequency").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Bool(s) => *s,
                other => true,
            };
            geometric.thermo = match tmp_ctrl.get("thermo").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Array(s) => {
                    [s[0].as_f64().unwrap_or(300.0), s[1].as_f64().unwrap_or(1.0)]
                },
                other => [300.0, 1.0],
            };
            geometric.analytic_hessian = match tmp_ctrl.get("analytic_hessian").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Bool(b) => *b,
                other => false,
            };
            geometric.use_analdrv = match tmp_ctrl.get("use_analdrv").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Bool(b) => Some(*b),
                other => None,
            };
            geometric.fac = match tmp_ctrl.get("fac").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Number(tmp_num) => tmp_num.as_f64(),
                other => None,
            };
            geometric.radii = match tmp_ctrl.get("radii").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Object(map) => {
                    Some(map.iter().filter_map(|(k, v)| v.as_f64().map(|f| (k.clone(), f))).collect())
                },
                other => None,
            };
            geometric.check = match tmp_ctrl.get("check").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Number(tmp_num) => tmp_num.as_i64().map(|i| i as i32),
                other => None,
            };
            // ── Structured constraints: `[[geometric_pyo3.constraints]]` ──
            // Each entry is validated immediately: a constraint that is
            // silently ignored (typo'd mode/type, missing atoms or value)
            // would corrupt the optimization result, so every user error
            // must surface at parse time with a precise message.
            geometric.constraints = match tmp_ctrl.get("constraints").unwrap_or(&serde_json::Value::Null) {
                serde_json::Value::Array(arr) => arr.iter().map(|entry| {
                    let obj = entry.as_object().unwrap_or_else(|| panic!(
                        "Error:: Each [[geometric_pyo3.constraints]] entry must be a table, e.g. \
                         {{mode = \"freeze\", type = \"distance\", atoms = [1, 2]}}."));
                    let cons = GeometricConstraint {
                        mode: obj.get("mode").and_then(|v| v.as_str()).unwrap_or_default().to_lowercase(),
                        ctype: obj.get("type").and_then(|v| v.as_str()).unwrap_or_default().to_lowercase(),
                        atoms: parse_usize_vec(obj.get("atoms")),
                        atoms_a: parse_usize_vec(obj.get("atoms_a")),
                        atoms_b: parse_usize_vec(obj.get("atoms_b")),
                        axis: parse_f64_vec(obj.get("axis")),
                        value: parse_f64_vec(obj.get("value")),
                        start: parse_f64_vec(obj.get("start")),
                        stop: parse_f64_vec(obj.get("stop")),
                        nsteps: obj.get("nsteps").and_then(|v| v.as_i64()),
                    };
                    cons.validate();
                    cons
                }).collect(),
                serde_json::Value::Null => Vec::new(),
                other => panic!(
                    "Error:: [geometric_pyo3] \"constraints\" must be an array of constraint tables, \
                     e.g. constraints = [{{mode = \"freeze\", type = \"distance\", atoms = [1, 2]}}], \
                     but a {} value was given.",
                    match other {
                        serde_json::Value::String(_) => "string",
                        serde_json::Value::Number(_) => "number",
                        serde_json::Value::Bool(_) => "boolean",
                        _ => "non-array",
                    }),
            };
            return Ok(Some(geometric));
        },
        other => {
            return Ok(None);
        },
    }
    
}