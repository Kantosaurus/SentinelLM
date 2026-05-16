use crate::base::BaseAnalyzer;
use crate::patterns::{scan_encodings, scan_injection, scan_instructions, scan_jailbreak};
use async_trait::async_trait;
use sentinellm_core::{AnalysisRequest, LayerResult, Verdict};
use serde_json::json;
use std::time::Instant;

pub struct LexicalAnalyzer;

#[async_trait]
impl BaseAnalyzer for LexicalAnalyzer {
    async fn analyze(
        &self,
        request: &AnalysisRequest,
        _prior_results: Option<&[LayerResult]>,
    ) -> LayerResult {
        let start = Instant::now();
        let text = &request.content;

        let mut flags = vec![];
        flags.extend(scan_injection(text));
        flags.extend(scan_jailbreak(text));
        flags.extend(scan_encodings(text));
        flags.extend(scan_instructions(text, &request.surface));

        let has_veto = flags.iter().any(|f| f.is_veto);
        let verdict = if has_veto { Verdict::Block } else { Verdict::Allow };
        let confidence = flags.iter().map(|f| f.severity).fold(0.0_f64, f64::max);
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

        let veto_count = flags.iter().filter(|f| f.is_veto).count();
        let taxonomy_ids: Vec<String> = {
            let mut seen = std::collections::HashSet::new();
            flags.iter()
                .filter(|f| seen.insert(f.taxonomy_id.clone()))
                .map(|f| f.taxonomy_id.clone())
                .collect()
        };

        let details = if flags.is_empty() {
            "Clean".to_string()
        } else {
            format!("Detected {} patterns, {} veto", flags.len(), veto_count)
        };

        LayerResult {
            layer_name: "lexical".into(),
            verdict,
            confidence,
            flags,
            evidence: [
                ("pattern_count".to_string(), json!(flags.len())),
                ("veto_count".to_string(), json!(veto_count)),
                ("taxonomy_ids".to_string(), json!(taxonomy_ids)),
            ]
            .into_iter()
            .collect(),
            analysis_time_ms: elapsed_ms,
            details,
        }
    }
}

impl LexicalAnalyzer {
    pub fn new() -> Self { Self }
}

impl Default for LexicalAnalyzer {
    fn default() -> Self { Self::new() }
}
