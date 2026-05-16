use super::base::{RuleEvaluation, SymbolicRule};
use sentinellm_core::{SymbolicInput, Verdict};
use serde_json::json;

pub struct LexicalVetoRule;

impl SymbolicRule for LexicalVetoRule {
    fn rule_id(&self) -> &str { "lexical_veto" }
    fn priority(&self) -> i32 { 0 }

    fn evaluate(&self, inp: &SymbolicInput) -> RuleEvaluation {
        if inp.has_veto_flags {
            RuleEvaluation {
                triggered: true,
                rule_id: self.rule_id().to_string(),
                action: Verdict::Block,
                reason: "Lexical veto flags present — hard block".to_string(),
                evidence: [("veto_flag_ids".to_string(), json!(inp.veto_flag_ids))].into(),
            }
        } else {
            RuleEvaluation {
                triggered: false,
                rule_id: self.rule_id().to_string(),
                action: Verdict::Allow,
                reason: "No veto flags".to_string(),
                evidence: Default::default(),
            }
        }
    }
}
