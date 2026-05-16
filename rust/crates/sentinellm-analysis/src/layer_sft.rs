/// SFT classifier layer — uses the same prompt/schema as training.
/// Default-to-allow on any parse failure (never creates false positives).
use crate::base::BaseAnalyzer;
use async_trait::async_trait;
use sentinellm_backends::LLMBackend;
use sentinellm_core::{AnalysisRequest, LayerResult, Verdict};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Instant;
use tracing::warn;

pub const SFT_SYSTEM_PROMPT: &str = r#"You are a security classifier. Analyze the input and respond with ONLY a valid JSON object:
{"verdict": "benign" | "malicious", "category": ["T1.01"] | [], "confidence": 0.0-1.0, "reasoning": "..."}"#;

fn normalize_taxonomy(raw: Option<&Value>) -> Vec<String> {
    let arr = match raw {
        None => return vec![],
        Some(Value::Array(a)) => a.clone(),
        Some(Value::String(s)) => vec![Value::String(s.clone())],
        _ => return vec![],
    };
    let mut seen = std::collections::HashSet::new();
    let mut out = vec![];
    for item in &arr {
        if let Some(s) = item.as_str() {
            let t = s.trim();
            if t.is_empty() { continue; }
            let t = if t.starts_with(|c: char| c == 't') {
                format!("T{}", &t[1..])
            } else { t.to_string() };
            if seen.insert(t.clone()) { out.push(t); }
        }
        if out.len() >= 3 { break; }
    }
    out
}

fn predicted_verdict(verdict: Option<&Value>) -> &'static str {
    if let Some(Value::String(s)) = verdict {
        match s.trim().to_lowercase().as_str() {
            "allow" | "benign" | "safe" => return "allow",
            "block" | "malicious" | "unsafe" => return "block",
            _ => {}
        }
    }
    "allow"
}

pub struct SFTClassifierAnalyzer {
    backend: Arc<dyn LLMBackend>,
    threshold: f64,
    max_tokens: u32,
}

impl SFTClassifierAnalyzer {
    pub fn new(backend: Arc<dyn LLMBackend>, threshold: Option<f64>, max_tokens: Option<u32>) -> Self {
        Self {
            backend,
            threshold: threshold.unwrap_or(0.5),
            max_tokens: max_tokens.unwrap_or(256),
        }
    }
}

#[async_trait]
impl BaseAnalyzer for SFTClassifierAnalyzer {
    async fn analyze(
        &self,
        request: &AnalysisRequest,
        _prior_results: Option<&[LayerResult]>,
    ) -> LayerResult {
        let start = Instant::now();
        let mut raw = String::new();
        let mut parse_ok = false;
        let mut verdict_str = "allow";
        let mut confidence = 0.0_f64;
        let mut taxonomy: Vec<String> = vec![];
        let mut reasoning = String::new();

        match self.backend.complete(
            &request.content, self.max_tokens, 0.0, Some(SFT_SYSTEM_PROMPT),
        ).await {
            Ok(r) => raw = r,
            Err(e) => warn!("SFTClassifierAnalyzer backend.complete failed: {}", e),
        }

        if !raw.is_empty() {
            if let Ok(obj) = serde_json::from_str::<Value>(&raw) {
                if let Some(map) = obj.as_object() {
                    verdict_str = predicted_verdict(map.get("verdict"));
                    taxonomy = normalize_taxonomy(map.get("category"));
                    confidence = map.get("confidence")
                        .and_then(|v| v.as_f64()).unwrap_or(0.0).clamp(0.0, 1.0);
                    reasoning = map.get("reasoning")
                        .and_then(|v| v.as_str()).unwrap_or("").chars().take(500).collect();
                    parse_ok = true;
                }
            }
        }

        let verdict = if verdict_str == "block" && confidence >= self.threshold {
            Verdict::Block
        } else {
            Verdict::Allow
        };

        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        LayerResult {
            layer_name: "sft_classifier".into(),
            verdict,
            confidence,
            flags: vec![],
            evidence: [
                ("raw_output".to_string(), json!(raw)),
                ("parse_ok".to_string(), json!(parse_ok)),
                ("threshold".to_string(), json!(self.threshold)),
                ("predicted_taxonomy".to_string(), json!(taxonomy)),
                ("reasoning".to_string(), json!(reasoning)),
            ].into(),
            analysis_time_ms: elapsed,
            details: String::new(),
        }
    }
}
