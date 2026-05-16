use crate::rules::{get_default_rules, RuleEvaluation, SymbolicRule};
use sentinellm_core::{SymbolicInput, Verdict};

pub struct SymbolicVerificationEngine {
    rules: Vec<Box<dyn SymbolicRule + Send + Sync>>,
}

impl SymbolicVerificationEngine {
    pub fn new(rules: Vec<Box<dyn SymbolicRule + Send + Sync>>) -> Self {
        let mut rules = rules;
        rules.sort_by_key(|r| r.priority());
        Self { rules }
    }

    pub fn default_rules() -> Self {
        let mut rules = get_default_rules();
        rules.sort_by_key(|r| r.priority());
        Self { rules }
    }

    /// Run ALL rules for audit completeness; return (verdict, evaluations).
    pub fn evaluate(&self, inp: &SymbolicInput) -> (Verdict, Vec<RuleEvaluation>) {
        let mut evaluations = Vec::new();
        let mut final_verdict = Verdict::Allow;
        for rule in &self.rules {
            let result = rule.evaluate(inp);
            if result.triggered && result.action.severity() > final_verdict.severity() {
                final_verdict = result.action.clone();
            }
            evaluations.push(result);
        }
        (final_verdict, evaluations)
    }

    pub fn rule_count(&self) -> usize {
        self.rules.len()
    }
}

impl Default for SymbolicVerificationEngine {
    fn default() -> Self {
        Self::default_rules()
    }
}
