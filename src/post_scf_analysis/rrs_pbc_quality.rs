//! Numerical quality diagnostics are advisory; data validity and solver errors
//! remain the responsibility of the calling calculation.
use std::collections::BTreeMap;
use serde_json::{json, Value};

pub const QUALITY_POLICY: &str = "warn_and_continue";

#[derive(Default)]
pub struct QualityAudit {
    warnings: BTreeMap<(String, String), Value>,
}

impl QualityAudit {
    pub fn recommended_layers(&mut self, parameter: &str, selected: usize, recommended: usize) -> Result<(), String> {
        self.observe(parameter, "coulomb_domain",
            "explicit layer count is smaller than the automatic convergence recommendation; retaining the requested finite domain",
            recommended.saturating_sub(selected) as f64, 0.0,
            json!({"selected":selected,"recommended":recommended}))
    }

    /// Record the worst finite residual and its location, without flooding the
    /// log once per coefficient. An invalid diagnostic is still an error.
    pub fn observe(&mut self, code: &str, stage: &str, message: &str,
                   value: f64, tolerance: f64, context: Value) -> Result<(), String> {
        if !value.is_finite() || value < 0.0 || !tolerance.is_finite() || tolerance < 0.0 {
            return Err(format!("{stage}: nonfinite or invalid quality diagnostic {code}"));
        }
        if value <= tolerance { return Ok(()); }
        let entry = json!({"code":code, "stage":stage, "message":message,
            "value":value, "tolerance":tolerance, "context":context, "occurrences":1});
        let key=(code.to_owned(),stage.to_owned());
        if let Some(previous) = self.warnings.get_mut(&key) {
            let count = previous["occurrences"].as_u64().unwrap_or(1).saturating_add(1);
            if value > previous["value"].as_f64().unwrap_or(0.0) { *previous = entry; }
            previous["occurrences"] = json!(count);
        } else {
            eprintln!("WARNING RRS-PBC [{code}]: {message}; value={value:.9e}, tolerance={tolerance:.9e}. Continuing; see exported quality diagnostics.");
            self.warnings.insert(key, entry);
        }
        Ok(())
    }

    pub fn include(&mut self, audit: &Value) {
        if let Some(warnings) = audit["quality_warnings"].as_array() {
            for warning in warnings {
                if let Some(code) = warning["code"].as_str() {
                    let stage=warning["stage"].as_str().unwrap_or("unspecified");
                    self.warnings.entry((code.into(),stage.into())).and_modify(|previous| {
                        let count=previous["occurrences"].as_u64().unwrap_or(1)
                            .saturating_add(warning["occurrences"].as_u64().unwrap_or(1));
                        if warning["value"].as_f64().unwrap_or(0.0) > previous["value"].as_f64().unwrap_or(0.0) {
                            *previous = warning.clone();
                        }
                        previous["occurrences"]=json!(count);
                    }).or_insert_with(|| warning.clone());
                }
            }
        }
    }

    pub fn write_to(&self, audit: &mut Value) {
        audit["quality_policy"] = json!(QUALITY_POLICY);
        audit["quality_passed"] = json!(self.warnings.is_empty());
        audit["quality_warnings"] = json!(self.warnings.values().collect::<Vec<_>>());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_excess_records_worst_location_without_rejecting() {
        let mut quality = QualityAudit::default();
        for (value, row) in [(2.041379633e-8, 3), (7e-8, 8), (3e-8, 9)] {
            quality.observe("forbidden", "fit", "symmetry projection applied", value, 2e-8, json!({"row":row})).unwrap();
        }
        let mut report = json!({"complete":true});
        quality.write_to(&mut report);
        assert_eq!(report["complete"], true);
        assert_eq!(report["quality_passed"], false);
        assert_eq!(report["quality_warnings"][0]["value"], 7e-8);
        assert_eq!(report["quality_warnings"][0]["context"]["row"], 8);
        assert_eq!(report["quality_warnings"][0]["occurrences"], 3);
        assert!(quality.observe("invalid", "fit", "bad data", f64::NAN, 2e-8, Value::Null).is_err());
    }
}
