use sentinellm_core::{SymbolicInput, Verdict};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuleEvaluation {
    pub triggered: bool,
    pub rule_id: String,
    pub action: Verdict,
    pub reason: String,
    pub evidence: HashMap<String, Value>,
}

pub trait SymbolicRule: Send + Sync {
    fn rule_id(&self) -> &str;
    fn priority(&self) -> i32;
    fn evaluate(&self, inp: &SymbolicInput) -> RuleEvaluation;
}
