use super::base::{RuleEvaluation, SymbolicRule};
use sentinellm_core::{SymbolicInput, Verdict};
use serde_json::json;

pub struct RateAnomalyRule {
    pub max_rpm: u32,
    pub encoding_density_threshold: f64,
}

impl SymbolicRule for RateAnomalyRule {
    fn rule_id(&self) -> &str { "rate_anomaly" }
    fn priority(&self) -> i32 { 4 }

    fn evaluate(&self, inp: &SymbolicInput) -> RuleEvaluation {
        if inp.request_rate_per_minute > self.max_rpm as f64 {
            return RuleEvaluation {
                triggered: true,
                rule_id: self.rule_id().to_string(),
                action: Verdict::Block,
                reason: format!(
                    "Rate {:.0} rpm exceeds {}",
                    inp.request_rate_per_minute, self.max_rpm
                ),
                evidence: [
                    ("rpm".to_string(), json!(inp.request_rate_per_minute)),
                    ("max_rpm".to_string(), json!(self.max_rpm)),
                ]
                .into(),
            };
        }
        if inp.encoding_density > self.encoding_density_threshold {
            return RuleEvaluation {
                triggered: true,
                rule_id: self.rule_id().to_string(),
                action: Verdict::Block,
                reason: format!(
                    "Encoding density {:.2} exceeds {:.2}",
                    inp.encoding_density, self.encoding_density_threshold
                ),
                evidence: [
                    ("encoding_density".to_string(), json!(inp.encoding_density)),
                    ("threshold".to_string(), json!(self.encoding_density_threshold)),
                ]
                .into(),
            };
        }
        RuleEvaluation {
            triggered: false,
            rule_id: self.rule_id().to_string(),
            action: Verdict::Allow,
            reason: "Rate and encoding within limits".to_string(),
            evidence: Default::default(),
        }
    }
}
