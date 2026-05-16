use crate::base::LLMBackend;
use async_trait::async_trait;
use reqwest::Client;
use sentinellm_core::AnalysisError;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tracing::warn;

const PSEUDO_EMBEDDING_DIM: usize = 384;

pub struct AnthropicBackend {
    client: Client,
    api_key: String,
    model: String,
    closed: Arc<AtomicBool>,
}

impl AnthropicBackend {
    pub fn new(api_key: Option<String>, model: Option<String>) -> Result<Self, AnalysisError> {
        let api_key = api_key
            .or_else(|| std::env::var("ANTHROPIC_API_KEY").ok())
            .ok_or_else(|| {
                AnalysisError(
                    "Anthropic API key must be provided via api_key or ANTHROPIC_API_KEY env var"
                        .into(),
                )
            })?;
        Ok(Self {
            client: Client::new(),
            api_key,
            model: model.unwrap_or_else(|| "claude-sonnet-4-6".into()),
            closed: Arc::new(AtomicBool::new(false)),
        })
    }

    fn check_closed(&self) -> Result<(), AnalysisError> {
        if self.closed.load(Ordering::SeqCst) {
            return Err(AnalysisError("AnthropicBackend has been closed".into()));
        }
        Ok(())
    }

    fn hash_to_vector(text: &str) -> Vec<f64> {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut vectors: Vec<f64> = Vec::with_capacity(PSEUDO_EMBEDDING_DIM);
        let mut iteration = 0u64;
        while vectors.len() < PSEUDO_EMBEDDING_DIM {
            let mut h = DefaultHasher::new();
            format!("{}::{}", text, iteration).hash(&mut h);
            let hash = h.finish();
            // Derive 8 floats from this hash
            for i in 0..8 {
                if vectors.len() >= PSEUDO_EMBEDDING_DIM {
                    break;
                }
                let shifted = hash.wrapping_shr(i * 8) & 0xFF;
                vectors.push((shifted as f64 / 127.5) - 1.0);
            }
            iteration += 1;
        }
        let norm = vectors.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm > 0.0 {
            vectors.iter_mut().for_each(|v| *v /= norm);
        }
        vectors
    }
}

#[async_trait]
impl LLMBackend for AnthropicBackend {
    async fn complete(
        &self,
        prompt: &str,
        max_tokens: u32,
        temperature: f32,
        system: Option<&str>,
    ) -> Result<String, AnalysisError> {
        self.check_closed()?;

        let mut body = json!({
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}]
        });

        if let Some(sys) = system {
            body["system"] = json!(sys);
        }

        let resp = self
            .client
            .post("https://api.anthropic.com/v1/messages")
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .header("content-type", "application/json")
            .json(&body)
            .send()
            .await
            .map_err(|e| AnalysisError(format!("Anthropic request failed: {e}")))?;

        let status = resp.status();
        let json: Value = resp
            .json()
            .await
            .map_err(|e| AnalysisError(format!("Anthropic response parse failed: {e}")))?;

        if !status.is_success() {
            return Err(AnalysisError(format!(
                "Anthropic API error {}: {}",
                status, json
            )));
        }

        let text = json["content"]
            .as_array()
            .and_then(|blocks| {
                blocks
                    .iter()
                    .filter_map(|b| b["text"].as_str())
                    .collect::<Vec<_>>()
                    .join("\n")
                    .into()
            })
            .ok_or_else(|| AnalysisError("Anthropic response had no text blocks".into()))?;

        Ok(text)
    }

    async fn embed(&self, text: &str) -> Result<Vec<f64>, AnalysisError> {
        warn!(
            "AnthropicBackend.embed() uses hash-based pseudo-embeddings. \
             For production use a dedicated embedding provider."
        );
        Ok(Self::hash_to_vector(text))
    }

    async fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f64>>, AnalysisError> {
        Ok(texts.iter().map(|t| Self::hash_to_vector(t)).collect())
    }
}
