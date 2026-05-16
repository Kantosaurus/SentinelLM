use crate::enums::{InputSurface, TrustLevel, Verdict};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalysisRequest {
    pub request_id: String,
    pub content: String,
    pub surface: InputSurface,
    pub trust_level: TrustLevel,
    pub conversation_id: String,
    pub turn_number: u32,
    pub metadata: HashMap<String, Value>,
    pub timestamp: DateTime<Utc>,
}

impl AnalysisRequest {
    pub fn new(
        content: impl Into<String>,
        surface: InputSurface,
        trust_level: TrustLevel,
        conversation_id: impl Into<String>,
    ) -> Self {
        Self {
            request_id: Uuid::new_v4().to_string(),
            content: content.into(),
            surface,
            trust_level,
            conversation_id: conversation_id.into(),
            turn_number: 1,
            metadata: HashMap::new(),
            timestamp: Utc::now(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LexicalFlag {
    pub pattern_id: String,
    pub matched_text: String,
    pub taxonomy_id: String,
    pub description: String,
    pub is_veto: bool,
    pub severity: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerResult {
    pub layer_name: String,
    pub verdict: Verdict,
    pub confidence: f64,
    pub flags: Vec<LexicalFlag>,
    pub evidence: HashMap<String, Value>,
    pub analysis_time_ms: f64,
    pub details: String,
}

impl LayerResult {
    pub fn allow(layer_name: impl Into<String>, analysis_time_ms: f64) -> Self {
        Self {
            layer_name: layer_name.into(),
            verdict: Verdict::Allow,
            confidence: 0.0,
            flags: vec![],
            evidence: HashMap::new(),
            analysis_time_ms,
            details: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymbolicInput {
    pub has_veto_flags: bool,
    pub veto_flag_ids: Vec<String>,
    pub instruction_in_non_prompt: bool,
    pub source_surface: InputSurface,
    pub source_trust_level: TrustLevel,
    pub conversation_risk_score: f64,
    pub request_rate_per_minute: f64,
    pub encoding_density: f64,
    pub neural_verdict: Verdict,
    pub neural_confidence: f64,
    pub taxonomy_matches: Vec<String>,
    pub metadata: HashMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineResult {
    pub request_id: String,
    pub final_verdict: Verdict,
    pub layer_results: Vec<LayerResult>,
    pub symbolic_verdict: Verdict,
    pub neural_verdict: Verdict,
    pub dual_key_agreement: bool,
    pub risk_score: f64,
    pub taxonomy_matches: Vec<String>,
    pub analysis_time_ms: f64,
    pub short_circuited: bool,
    pub symbolic_evaluations: Vec<Value>,
}
