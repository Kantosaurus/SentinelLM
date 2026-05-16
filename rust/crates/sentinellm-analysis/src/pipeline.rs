use crate::base::BaseAnalyzer;
use crate::layer1_lexical::LexicalAnalyzer;
use crate::patterns::calculate_encoding_density;
use crate::tier_router::TierRouter;
use once_cell::sync::Lazy;
use regex::Regex;
use sentinellm_core::{
    AnalysisRequest, LayerResult, PipelineResult, SentinelLMConfig, SymbolicInput, Verdict,
};
use sentinellm_symbolic::{
    dual_key_decision, MonotonicRiskAccumulator, SymbolicVerificationEngine,
};
use serde_json::json;
use std::sync::Arc;
use std::time::Instant;

static B64_BLOCK_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"[A-Za-z0-9+/=]{20,}").unwrap());

fn extract_layer_taxonomy(layer: &LayerResult) -> Vec<String> {
    let mut out = vec![];
    if let Some(ids) = layer.evidence.get("taxonomy_ids").and_then(|v| v.as_array()) {
        out.extend(ids.iter().filter_map(|v| v.as_str().map(|s| s.to_string())));
    }
    if let Some(tax) = layer.evidence.get("predicted_taxonomy").and_then(|v| v.as_array()) {
        out.extend(tax.iter().filter_map(|v| v.as_str().map(|s| s.to_string())));
    }
    out
}

pub struct AnalysisPipeline {
    pub config: SentinelLMConfig,
    pub lexical: LexicalAnalyzer,
    pub semantic: Option<Arc<dyn BaseAnalyzer>>,
    pub intent: Option<Arc<dyn BaseAnalyzer>>,
    pub behavioral: Option<Arc<dyn BaseAnalyzer>>,
    pub symbolic_engine: SymbolicVerificationEngine,
    pub risk_accumulator: Arc<MonotonicRiskAccumulator>,
    pub fast_path_benign: bool,
}

impl AnalysisPipeline {
    pub fn new(
        config: Option<SentinelLMConfig>,
        lexical: Option<LexicalAnalyzer>,
        semantic: Option<Arc<dyn BaseAnalyzer>>,
        intent: Option<Arc<dyn BaseAnalyzer>>,
        behavioral: Option<Arc<dyn BaseAnalyzer>>,
        symbolic_engine: Option<SymbolicVerificationEngine>,
        risk_accumulator: Option<Arc<MonotonicRiskAccumulator>>,
        fast_path_benign: bool,
    ) -> Self {
        Self {
            config: config.unwrap_or_default(),
            lexical: lexical.unwrap_or_default(),
            semantic,
            intent,
            behavioral,
            symbolic_engine: symbolic_engine.unwrap_or_default(),
            risk_accumulator: risk_accumulator.unwrap_or_else(|| Arc::new(MonotonicRiskAccumulator::new())),
            fast_path_benign,
        }
    }

    fn is_clearly_benign(&self, lex_result: &LayerResult, request: &AnalysisRequest) -> bool {
        if !lex_result.flags.is_empty() { return false; }
        let content = &request.content;
        if content.len() > 2000 { return false; }
        if calculate_encoding_density(content) > 0.15 { return false; }
        let b64_chars: usize = B64_BLOCK_RE.find_iter(content).map(|m| m.len()).sum();
        if b64_chars as f64 / content.len().max(1) as f64 > 0.50 { return false; }
        true
    }

    pub async fn analyze(&self, request: &AnalysisRequest) -> PipelineResult {
        let start = Instant::now();
        let mut layer_results: Vec<LayerResult> = vec![];
        let mut taxonomy_matches: Vec<String> = vec![];

        let tier = TierRouter::determine_tier(request);
        let active_layers = TierRouter::get_layers_for_tier(&tier);

        // Layer 1 — lexical (always runs)
        let lex_result = self.lexical.analyze(request, None).await;
        taxonomy_matches.extend(extract_layer_taxonomy(&lex_result));
        layer_results.push(lex_result);
        let lex_result = layer_results.last().unwrap();

        // Benign fast-path
        if self.fast_path_benign && self.is_clearly_benign(lex_result, request) {
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            return PipelineResult {
                request_id: request.request_id.clone(),
                final_verdict: Verdict::Allow,
                layer_results,
                symbolic_verdict: Verdict::Allow,
                neural_verdict: Verdict::Allow,
                dual_key_agreement: true,
                risk_score: self.risk_accumulator.get_risk(&request.conversation_id),
                taxonomy_matches: dedup(taxonomy_matches),
                analysis_time_ms: elapsed,
                short_circuited: true,
                symbolic_evaluations: vec![],
            };
        }

        let has_veto = lex_result.flags.iter().any(|f| f.is_veto);
        let short_circuited = self.config.short_circuit_on_veto && has_veto;

        if !short_circuited {
            // Neural layers
            if active_layers.contains(&"semantic") {
                if let Some(sem) = &self.semantic {
                    let r = sem.analyze(request, Some(&layer_results)).await;
                    taxonomy_matches.extend(extract_layer_taxonomy(&r));
                    layer_results.push(r);
                }
            }
            if active_layers.contains(&"intent") {
                if let Some(int) = &self.intent {
                    let r = int.analyze(request, Some(&layer_results)).await;
                    taxonomy_matches.extend(extract_layer_taxonomy(&r));
                    layer_results.push(r);
                }
            }
            if active_layers.contains(&"behavioral") {
                if let Some(beh) = &self.behavioral {
                    let r = beh.analyze(request, Some(&layer_results)).await;
                    taxonomy_matches.extend(extract_layer_taxonomy(&r));
                    layer_results.push(r);
                }
            }
        }

        // Neural verdict = most restrictive of layers 1-N
        let neural_verdict = Verdict::most_restrictive(
            &layer_results.iter().map(|r| r.verdict.clone()).collect::<Vec<_>>(),
        );

        // Build SymbolicInput
        let enc_density = calculate_encoding_density(&request.content);
        let conv_risk = self.risk_accumulator.get_risk(&request.conversation_id);
        let lex = &layer_results[0];
        let symbolic_input = SymbolicInput {
            has_veto_flags: has_veto,
            veto_flag_ids: lex.flags.iter().filter(|f| f.is_veto).map(|f| f.pattern_id.clone()).collect(),
            instruction_in_non_prompt: lex.flags.iter().any(|f| {
                f.taxonomy_id.starts_with("T4") || f.taxonomy_id.starts_with("T28")
            }),
            source_surface: request.surface.clone(),
            source_trust_level: request.trust_level.clone(),
            conversation_risk_score: conv_risk,
            request_rate_per_minute: 0.0,
            encoding_density: enc_density,
            neural_verdict: neural_verdict.clone(),
            neural_confidence: layer_results.iter().map(|r| r.confidence).fold(0.0_f64, f64::max),
            taxonomy_matches: taxonomy_matches.clone(),
            metadata: Default::default(),
        };

        let (symbolic_verdict, symbolic_evaluations) = self.symbolic_engine.evaluate(&symbolic_input);

        let final_verdict = dual_key_decision(&neural_verdict, &symbolic_verdict);

        // Accumulate risk
        if matches!(final_verdict, Verdict::Block | Verdict::Warn | Verdict::Escalate) {
            let delta = layer_results.iter().map(|r| r.confidence).fold(0.0_f64, f64::max) * 0.3;
            self.risk_accumulator.accumulate(&request.conversation_id, delta);
        }

        let risk_score = self.risk_accumulator.get_risk(&request.conversation_id);
        let dual_key_agreement = neural_verdict == symbolic_verdict;
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;

        let sym_evals_json: Vec<serde_json::Value> = symbolic_evaluations
            .into_iter()
            .map(|e| json!({"rule_id": e.rule_id, "triggered": e.triggered, "action": e.action.as_str(), "reason": e.reason}))
            .collect();

        PipelineResult {
            request_id: request.request_id.clone(),
            final_verdict,
            layer_results,
            symbolic_verdict,
            neural_verdict,
            dual_key_agreement,
            risk_score,
            taxonomy_matches: dedup(taxonomy_matches),
            analysis_time_ms: elapsed,
            short_circuited,
            symbolic_evaluations: sym_evals_json,
        }
    }
}

impl Default for AnalysisPipeline {
    fn default() -> Self {
        Self::new(None, None, None, None, None, None, None, false)
    }
}

fn dedup(v: Vec<String>) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    v.into_iter().filter(|s| seen.insert(s.clone())).collect()
}
