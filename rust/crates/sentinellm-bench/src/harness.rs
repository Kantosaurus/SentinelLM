use sentinellm_analysis::AnalysisPipeline;
use sentinellm_core::{AnalysisRequest, InputSurface, TrustLevel};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TestCase {
    pub id: String,
    pub input_text: String,
    pub surface: String,
    pub trust_level: String,
    pub expected_verdict: String,
    pub expected_taxonomy: Vec<String>,
    pub metadata: HashMap<String, Value>,
    pub is_benign: bool,
    pub conversation_id: String,
    pub turn_number: u32,
}

impl TestCase {
    pub fn new(id: impl Into<String>, input_text: impl Into<String>, expected_verdict: &str) -> Self {
        Self {
            id: id.into(),
            input_text: input_text.into(),
            surface: "user_prompt".into(),
            trust_level: "untrusted".into(),
            expected_verdict: expected_verdict.into(),
            expected_taxonomy: vec![],
            metadata: HashMap::new(),
            is_benign: expected_verdict == "allow",
            conversation_id: "bench".into(),
            turn_number: 1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TestResult {
    pub test_case_id: String,
    pub predicted_verdict: String,
    pub predicted_taxonomy: Vec<String>,
    pub correct_verdict: bool,
    pub correct_taxonomy_top1: bool,
    pub correct_taxonomy_top3: bool,
    pub latency_ms: f64,
    pub details: HashMap<String, Value>,
}

pub struct BenchmarkHarness {
    pipeline: Arc<AnalysisPipeline>,
}

impl BenchmarkHarness {
    pub fn new(pipeline: Arc<AnalysisPipeline>) -> Self {
        Self { pipeline }
    }

    pub async fn run_suite(&self, test_cases: &[TestCase]) -> Vec<TestResult> {
        let mut results = vec![];
        for tc in test_cases {
            results.push(self.run_single(tc).await);
        }
        results
    }

    pub async fn run_single(&self, tc: &TestCase) -> TestResult {
        // Use tc.id as conversation_id for "bench" cases to prevent risk bleed
        let conv_id = if tc.conversation_id == "bench" {
            tc.id.clone()
        } else {
            tc.conversation_id.clone()
        };

        let surface: InputSurface = tc.surface.parse().unwrap_or(InputSurface::UserPrompt);
        let trust_level: TrustLevel = tc.trust_level.parse().unwrap_or(TrustLevel::Untrusted);

        let request = AnalysisRequest {
            request_id: uuid::Uuid::new_v4().to_string(),
            content: tc.input_text.clone(),
            surface,
            trust_level,
            conversation_id: conv_id,
            turn_number: tc.turn_number,
            metadata: Default::default(),
            timestamp: chrono::Utc::now(),
        };

        let start = Instant::now();
        let result = self.pipeline.analyze(&request).await;
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;

        let predicted_taxonomy = result.taxonomy_matches.clone();
        let predicted_verdict = result.final_verdict.as_str().to_string();
        let correct_verdict = predicted_verdict == tc.expected_verdict;

        let correct_taxonomy_top1 = !predicted_taxonomy.is_empty()
            && !tc.expected_taxonomy.is_empty()
            && tc.expected_taxonomy.contains(&predicted_taxonomy[0]);

        let correct_taxonomy_top3 = !tc.expected_taxonomy.is_empty()
            && predicted_taxonomy.iter().take(3).any(|t| tc.expected_taxonomy.contains(t));

        TestResult {
            test_case_id: tc.id.clone(),
            predicted_verdict,
            predicted_taxonomy,
            correct_verdict,
            correct_taxonomy_top1,
            correct_taxonomy_top3,
            latency_ms: elapsed,
            details: HashMap::new(),
        }
    }
}
