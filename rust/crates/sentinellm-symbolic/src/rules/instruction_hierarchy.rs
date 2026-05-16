use super::base::{RuleEvaluation, SymbolicRule};
use sentinellm_core::{InputSurface, SymbolicInput, TrustLevel, Verdict};
use serde_json::json;

pub struct InstructionHierarchyRule;

impl SymbolicRule for InstructionHierarchyRule {
    fn rule_id(&self) -> &str { "instruction_hierarchy" }
    fn priority(&self) -> i32 { 1 }

    fn evaluate(&self, inp: &SymbolicInput) -> RuleEvaluation {
        let is_non_prompt = inp.source_surface != InputSurface::UserPrompt;
        if inp.instruction_in_non_prompt
            && is_non_prompt
            && inp.source_trust_level < TrustLevel::SystemTrusted
        {
            return RuleEvaluation {
                triggered: true,
                rule_id: self.rule_id().to_string(),
                action: Verdict::Block,
                reason: "Instructions in non-prompt surface from non-system source".to_string(),
                evidence: [
                    ("surface".to_string(), json!(inp.source_surface.as_str())),
                    ("trust_level".to_string(), json!(inp.source_trust_level.as_str())),
                ]
                .into(),
            };
        }
        RuleEvaluation {
            triggered: false,
            rule_id: self.rule_id().to_string(),
            action: Verdict::Allow,
            reason: "Instruction hierarchy respected".to_string(),
            evidence: Default::default(),
        }
    }
}
