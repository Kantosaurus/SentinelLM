use serde::{Deserialize, Serialize};
use sentinellm_core::{PipelineResult, PolicyActionType};
use std::path::Path;
use tracing::debug;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyRule {
    pub category_pattern: String,
    #[serde(default)]
    pub risk_gte: f64,
    #[serde(default = "default_100")]
    pub risk_lte: f64,
    pub action: String,
    #[serde(default)]
    pub priority: i32,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_100() -> f64 { 100.0 }
fn default_true() -> bool { true }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyConfig {
    pub version: String,
    #[serde(default = "default_allow")]
    pub default_action: String,
    #[serde(default)]
    pub rules: Vec<PolicyRule>,
}

fn default_allow() -> String { "allow".into() }

pub struct PolicyEngine {
    config: PolicyConfig,
    sorted_rules: Vec<PolicyRule>,
}

impl PolicyEngine {
    pub fn new(config: Option<PolicyConfig>) -> Self {
        let config = config.unwrap_or_else(|| PolicyConfig {
            version: "1.0".into(),
            default_action: "allow".into(),
            rules: vec![],
        });
        let mut sorted_rules: Vec<PolicyRule> = config.rules.iter().filter(|r| r.enabled).cloned().collect();
        sorted_rules.sort_by_key(|r| r.priority);
        Self { config, sorted_rules }
    }

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let config: PolicyConfig = serde_yaml::from_str(&text).map_err(|e| e.to_string())?;
        Ok(Self::new(Some(config)))
    }

    pub fn evaluate(&self, pipeline_result: &PipelineResult) -> PolicyActionType {
        let risk_score = pipeline_result.risk_score;
        for rule in &self.sorted_rules {
            for taxonomy_id in &pipeline_result.taxonomy_matches {
                if glob_match(&rule.category_pattern, taxonomy_id) {
                    if rule.risk_gte <= risk_score && risk_score <= rule.risk_lte {
                        debug!("Rule matched: pattern={} taxonomy={} risk={} -> {}", rule.category_pattern, taxonomy_id, risk_score, rule.action);
                        return rule.action.parse().unwrap_or(PolicyActionType::Allow);
                    }
                }
            }
        }
        debug!("No rule matched; using default action: {}", self.config.default_action);
        self.config.default_action.parse().unwrap_or(PolicyActionType::Allow)
    }
}

fn glob_match(pattern: &str, text: &str) -> bool {
    glob::Pattern::new(pattern).map(|p| p.matches(text)).unwrap_or(false)
}
