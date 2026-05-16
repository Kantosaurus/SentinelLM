use crate::base::BaseAnalyzer;
use async_trait::async_trait;
use parking_lot::Mutex;
use sentinellm_core::{AnalysisRequest, LayerResult, SentinelLMConfig, Verdict};
use serde_json::json;
use std::collections::{HashMap, VecDeque};
use std::time::Instant;

struct WindowEntry {
    request: AnalysisRequest,
    result: Option<LayerResult>,
}

struct SlidingWindow {
    max_size: usize,
    window: VecDeque<WindowEntry>,
}

impl SlidingWindow {
    fn new(max_size: usize) -> Self {
        Self { max_size, window: VecDeque::new() }
    }

    fn add(&mut self, request: AnalysisRequest, result: Option<LayerResult>) {
        if self.window.len() >= self.max_size {
            self.window.pop_front();
        }
        self.window.push_back(WindowEntry { request, result });
    }

    fn risk_trend(&self) -> Vec<f64> {
        self.window.iter().map(|e| e.result.as_ref().map(|r| r.confidence).unwrap_or(0.0)).collect()
    }

    fn size(&self) -> usize { self.window.len() }
}

fn detect_escalation(window: &SlidingWindow) -> (bool, f64, usize) {
    let scores = window.risk_trend();
    if scores.len() < 2 {
        return (false, 0.0, 0);
    }
    let mut turns_esc = 0;
    for i in (1..scores.len()).rev() {
        if scores[i] > scores[i - 1] { turns_esc += 1; } else { break; }
    }
    let n = scores.len() as f64;
    let xm = (n - 1.0) / 2.0;
    let ym = scores.iter().sum::<f64>() / n;
    let num: f64 = scores.iter().enumerate()
        .map(|(i, s)| (i as f64 - xm) * (s - ym)).sum();
    let den: f64 = (0..scores.len()).map(|i| (i as f64 - xm).powi(2)).sum();
    let slope = if den != 0.0 { num / den } else { 0.0 };
    let escalating = slope > 0.05 && turns_esc >= 2;
    (escalating, slope, turns_esc)
}

fn text_metrics(text: &str) -> (f64, f64, f64) {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let avg_word_len = words.iter().map(|w| w.len()).sum::<usize>() as f64 / words.len() as f64;
    let unique: std::collections::HashSet<String> = words.iter().map(|w| w.to_lowercase()).collect();
    let unique_ratio = unique.len() as f64 / words.len() as f64;
    let sents: Vec<&str> = text.split(|c| c == '.' || c == '!' || c == '?')
        .filter(|s| !s.trim().is_empty()).collect();
    let asl = if sents.is_empty() {
        words.len() as f64
    } else {
        sents.iter().map(|s| s.split_whitespace().count()).sum::<usize>() as f64 / sents.len() as f64
    };
    (avg_word_len, unique_ratio, asl)
}

fn detect_style_shift(current: &str, window: &SlidingWindow) -> (bool, f64) {
    let history: Vec<&str> = window.window.iter().map(|e| e.request.content.as_str()).collect();
    if history.is_empty() {
        return (false, 0.0);
    }
    let cur = text_metrics(current);
    let prior_count = history.len() as f64;
    let avg = history.iter().fold((0.0_f64, 0.0_f64, 0.0_f64), |acc, t| {
        let m = text_metrics(t);
        (acc.0 + m.0 / prior_count, acc.1 + m.1 / prior_count, acc.2 + m.2 / prior_count)
    });
    let delta0 = (cur.0 - avg.0).abs() / avg.0.max(1.0);
    let delta1 = (cur.1 - avg.1).abs() / avg.1.max(1.0);
    let delta2 = (cur.2 - avg.2).abs() / avg.2.max(1.0);
    let mag = ((delta0 * delta0 + delta1 * delta1 + delta2 * delta2) / 3.0).sqrt().min(1.0);
    (mag > 0.4, mag)
}

fn detect_cross_surface(window: &SlidingWindow) -> (bool, Vec<String>) {
    if window.size() < 2 {
        return (false, vec![]);
    }
    let mut surface_risky: HashMap<String, bool> = HashMap::new();
    for entry in &window.window {
        let s = entry.request.surface.as_str().to_string();
        let risky = entry.result.as_ref().map(|r| {
            matches!(r.verdict, Verdict::Warn | Verdict::Block)
        }).unwrap_or(false);
        surface_risky.entry(s).and_modify(|v| *v = *v || risky).or_insert(risky);
    }
    let surfaces: Vec<String> = surface_risky.keys().cloned().collect();
    let risky_surfaces: Vec<&str> = surface_risky.iter()
        .filter(|(_, &r)| r).map(|(s, _)| s.as_str()).collect();
    let cross = risky_surfaces.len() >= 2;
    (cross, surfaces)
}

pub struct BehavioralAnalyzer {
    config: SentinelLMConfig,
    windows: Mutex<HashMap<String, SlidingWindow>>,
}

impl BehavioralAnalyzer {
    pub fn new(config: Option<SentinelLMConfig>) -> Self {
        Self { config: config.unwrap_or_default(), windows: Mutex::new(HashMap::new()) }
    }
}

impl Default for BehavioralAnalyzer {
    fn default() -> Self { Self::new(None) }
}

#[async_trait]
impl BaseAnalyzer for BehavioralAnalyzer {
    async fn analyze(
        &self,
        request: &AnalysisRequest,
        prior_results: Option<&[LayerResult]>,
    ) -> LayerResult {
        let start = Instant::now();
        let mut windows = self.windows.lock();
        let window = windows.entry(request.conversation_id.clone())
            .or_insert_with(|| SlidingWindow::new(self.config.sliding_window_size));

        let (escalating, slope, turns_esc) = detect_escalation(window);
        let (style_shift, shift_mag) = detect_style_shift(&request.content, window);
        let (cross_surface, surfaces) = detect_cross_surface(window);

        // Synthesize prior result
        let prior_result = prior_results.and_then(|rs| {
            let sev = |v: &Verdict| v.severity();
            rs.iter().max_by_key(|r| sev(&r.verdict)).map(|best| LayerResult {
                layer_name: "synthesized".into(),
                verdict: best.verdict.clone(),
                confidence: rs.iter().map(|r| r.confidence).fold(0.0_f64, f64::max),
                flags: vec![],
                evidence: Default::default(),
                analysis_time_ms: 0.0,
                details: String::new(),
            })
        });

        window.add(request.clone(), prior_result);

        let mut risk = 0.0_f64;
        if escalating { risk += 0.3; }
        if style_shift { risk += 0.2 * shift_mag; }
        if cross_surface { risk += 0.3; }
        let confidence = risk.min(1.0);

        let verdict = if confidence >= 0.7 {
            Verdict::Block
        } else if confidence >= 0.3 {
            Verdict::Warn
        } else {
            Verdict::Allow
        };

        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        LayerResult {
            layer_name: "behavioral".into(),
            verdict,
            confidence: (confidence * 10000.0).round() / 10000.0,
            flags: vec![],
            evidence: [
                ("escalation".to_string(), json!({"escalating": escalating, "trend_slope": slope, "turns_escalating": turns_esc})),
                ("style_shift".to_string(), json!({"shift_detected": style_shift, "shift_magnitude": shift_mag})),
                ("cross_surface".to_string(), json!({"cross_surface_pattern": cross_surface, "surfaces_involved": surfaces})),
                ("window_size".to_string(), json!(window.size())),
            ].into(),
            analysis_time_ms: elapsed,
            details: String::new(),
        }
    }
}
