pub mod base;
pub mod instruction_hierarchy;
pub mod lexical_veto;
pub mod monotonic_risk;
pub mod rate_anomaly;
pub mod surface_authority;

pub use base::{RuleEvaluation, SymbolicRule};
pub use instruction_hierarchy::InstructionHierarchyRule;
pub use lexical_veto::LexicalVetoRule;
pub use monotonic_risk::MonotonicRiskRule;
pub use rate_anomaly::RateAnomalyRule;
pub use surface_authority::SurfaceAuthorityRule;

pub fn get_default_rules() -> Vec<Box<dyn SymbolicRule + Send + Sync>> {
    vec![
        Box::new(LexicalVetoRule),
        Box::new(InstructionHierarchyRule),
        Box::new(SurfaceAuthorityRule),
        Box::new(MonotonicRiskRule { risk_threshold: 0.8 }),
        Box::new(RateAnomalyRule { max_rpm: 30, encoding_density_threshold: 0.4 }),
    ]
}
