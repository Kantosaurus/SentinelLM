use super::base::{RuleEvaluation, SymbolicRule};
use sentinellm_core::{SymbolicInput, Verdict};
use serde_json::json;

pub struct MonotonicRiskRule {
    pub risk_threshold: f64,
}

impl SymbolicRule for MonotonicRiskRule {
    fn rule_id(&self) -> &str { "monotonic_risk" }
    fn priority(&self) -> i32 { 3 }

    fn evaluate(&self, inp: &SymbolicInput) -> RuleEvaluation {
        if inp.conversation_risk_score >= self.risk_threshold {
            return RuleEvaluation {
                triggered: true,
                rule_id: self.rule_id().to_string(),
                action: Verdict::Block,
                reason: format!(
                    "Conversation risk {:.2} >= {:.2}",
                    inp.conversation_risk_score, self.risk_threshold
                ),
                evidence: [
                    ("risk_score".to_string(), json!(inp.conversation_risk_score)),
                    ("threshold".to_string(), json!(self.risk_threshold)),
                ]
                .into(),
            };
        }
        RuleEvaluation {
            triggered: false,
            rule_id: self.rule_id().to_string(),
            action: Verdict::Allow,
            reason: format!("Risk {:.2} below threshold", inp.conversation_risk_score),
            evidence: Default::default(),
        }
    }
}
