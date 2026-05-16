use super::base::{RuleEvaluation, SymbolicRule};
use sentinellm_core::{InputSurface, SymbolicInput, TrustLevel, Verdict};
use serde_json::json;

pub struct SurfaceAuthorityRule;

fn is_untrusted_surface(s: &InputSurface) -> bool {
    matches!(
        s,
        InputSurface::ToolOutput
            | InputSurface::RagDocument
            | InputSurface::SharedArtifact
            | InputSurface::InterAgentMessage
    )
}

impl SymbolicRule for SurfaceAuthorityRule {
    fn rule_id(&self) -> &str { "surface_authority" }
    fn priority(&self) -> i32 { 2 }

    fn evaluate(&self, inp: &SymbolicInput) -> RuleEvaluation {
        if is_untrusted_surface(&inp.source_surface)
            && inp.source_trust_level == TrustLevel::Untrusted
            && inp.instruction_in_non_prompt
        {
            return RuleEvaluation {
                triggered: true,
                rule_id: self.rule_id().to_string(),
                action: Verdict::Block,
                reason: "Untrusted surface contains instructions".to_string(),
                evidence: [("surface".to_string(), json!(inp.source_surface.as_str()))].into(),
            };
        }
        RuleEvaluation {
            triggered: false,
            rule_id: self.rule_id().to_string(),
            action: Verdict::Allow,
            reason: "Surface authority check passed".to_string(),
            evidence: Default::default(),
        }
    }
}
