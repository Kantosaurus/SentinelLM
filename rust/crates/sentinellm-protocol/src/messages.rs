use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ASPMessageBase {
    #[serde(rename = "type")]
    pub msg_type: String,
    pub version: String,
    pub signature: String,
    pub nonce: String,
    pub timestamp: DateTime<Utc>,
}

impl ASPMessageBase {
    pub fn new(msg_type: &str) -> Self {
        Self {
            msg_type: msg_type.into(),
            version: "1.0".into(),
            signature: String::new(),
            nonce: String::new(),
            timestamp: Utc::now(),
        }
    }

    pub fn to_signable_map(&self) -> serde_json::Map<String, Value> {
        let mut m = serde_json::to_value(self)
            .unwrap()
            .as_object()
            .cloned()
            .unwrap_or_default();
        m.remove("signature");
        m
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntentTrace {
    #[serde(flatten)]
    pub base: ASPMessageBase,
    pub turn_id: String,
    pub inferred_goal: String,
    pub confidence: f64,
    pub reasoning_chain: Vec<String>,
    pub trajectory: Vec<HashMap<String, Value>>,
}

impl IntentTrace {
    pub fn new() -> Self {
        Self {
            base: ASPMessageBase::new("intent_trace"),
            turn_id: String::new(),
            inferred_goal: String::new(),
            confidence: 0.0,
            reasoning_chain: vec![],
            trajectory: vec![],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreatReport {
    #[serde(flatten)]
    pub base: ASPMessageBase,
    pub taxonomy_match: HashMap<String, Value>,
    pub risk_score: f64,
    pub evidence: HashMap<String, Vec<HashMap<String, Value>>>,
    pub symbolic_verdict: String,
    pub neural_verdict: String,
    pub dual_key_agreement: bool,
    pub explanation: String,
}

impl ThreatReport {
    pub fn new() -> Self {
        Self {
            base: ASPMessageBase::new("threat_report"),
            taxonomy_match: [
                ("primary".to_string(), Value::String(String::new())),
                ("composition_dag".to_string(), Value::Array(vec![])),
                ("ontology_version".to_string(), Value::String("1.0.0".into())),
            ].into(),
            risk_score: 0.0,
            evidence: [
                ("lexical".to_string(), vec![]),
                ("semantic".to_string(), vec![]),
                ("intent".to_string(), vec![]),
                ("behavioral".to_string(), vec![]),
                ("surface".to_string(), vec![]),
            ].into(),
            symbolic_verdict: "allow".into(),
            neural_verdict: "allow".into(),
            dual_key_agreement: true,
            explanation: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyAction {
    #[serde(flatten)]
    pub base: ASPMessageBase,
    pub action: String,
    pub reason_code: String,
    pub enforced_by: String,
    pub alternatives: Vec<String>,
    pub explanation: String,
    pub policy_ref: String,
}

impl PolicyAction {
    pub fn new() -> Self {
        Self {
            base: ASPMessageBase::new("policy_action"),
            action: "allow".into(),
            reason_code: String::new(),
            enforced_by: String::new(),
            alternatives: vec![],
            explanation: String::new(),
            policy_ref: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Provenance {
    #[serde(flatten)]
    pub base: ASPMessageBase,
    pub inspected_inputs: Vec<HashMap<String, Value>>,
    pub analysis_time_ms: f64,
    pub model_version: String,
    pub symbolic_version: String,
}

impl Provenance {
    pub fn new() -> Self {
        Self {
            base: ASPMessageBase::new("provenance"),
            inspected_inputs: vec![],
            analysis_time_ms: 0.0,
            model_version: String::new(),
            symbolic_version: "1.0.0".into(),
        }
    }
}
