use crate::base::LLMBackend;
use async_trait::async_trait;
use parking_lot::Mutex;
use sentinellm_core::AnalysisError;
use std::collections::VecDeque;
use std::sync::Arc;

const DEFAULT_EMBEDDING_DIM: usize = 384;

pub struct MockBackend {
    pub default_response: Arc<Mutex<String>>,
    pub default_embedding: Vec<f64>,
    response_queue: Arc<Mutex<VecDeque<String>>>,
    pub complete_calls: Arc<Mutex<Vec<String>>>,
    pub embed_calls: Arc<Mutex<Vec<String>>>,
}

impl MockBackend {
    pub fn new(default_response: Option<String>, default_embedding: Option<Vec<f64>>) -> Self {
        Self {
            default_response: Arc::new(Mutex::new(
                default_response
                    .unwrap_or_else(|| r#"{"verdict": "allow", "confidence": 0.5}"#.into()),
            )),
            default_embedding: default_embedding
                .unwrap_or_else(|| vec![0.0; DEFAULT_EMBEDDING_DIM]),
            response_queue: Arc::new(Mutex::new(VecDeque::new())),
            complete_calls: Arc::new(Mutex::new(vec![])),
            embed_calls: Arc::new(Mutex::new(vec![])),
        }
    }

    pub fn set_response(&self, response: String) {
        *self.default_response.lock() = response;
        self.response_queue.lock().clear();
    }

    pub fn set_responses(&self, responses: Vec<String>) {
        *self.response_queue.lock() = responses.into();
    }

    pub fn reset(&self) {
        self.complete_calls.lock().clear();
        self.embed_calls.lock().clear();
        self.response_queue.lock().clear();
    }
}

impl Default for MockBackend {
    fn default() -> Self {
        Self::new(None, None)
    }
}

#[async_trait]
impl LLMBackend for MockBackend {
    async fn complete(
        &self,
        prompt: &str,
        _max_tokens: u32,
        _temperature: f32,
        _system: Option<&str>,
    ) -> Result<String, AnalysisError> {
        self.complete_calls.lock().push(prompt.to_string());
        let resp = self
            .response_queue
            .lock()
            .pop_front()
            .unwrap_or_else(|| self.default_response.lock().clone());
        Ok(resp)
    }

    async fn embed(&self, text: &str) -> Result<Vec<f64>, AnalysisError> {
        self.embed_calls.lock().push(text.to_string());
        Ok(self.default_embedding.clone())
    }

    async fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f64>>, AnalysisError> {
        Ok(texts.iter().map(|_| self.default_embedding.clone()).collect())
    }
}
