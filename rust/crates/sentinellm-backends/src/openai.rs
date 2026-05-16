use crate::base::LLMBackend;
use async_trait::async_trait;
use reqwest::Client;
use sentinellm_core::AnalysisError;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub struct OpenAIBackend {
    client: Client,
    api_key: String,
    model: String,
    embedding_model: String,
    base_url: String,
    closed: Arc<AtomicBool>,
}

impl OpenAIBackend {
    pub fn new(
        api_key: Option<String>,
        model: Option<String>,
        base_url: Option<String>,
        embedding_model: Option<String>,
    ) -> Result<Self, AnalysisError> {
        let api_key = api_key
            .or_else(|| std::env::var("OPENAI_API_KEY").ok())
            .ok_or_else(|| {
                AnalysisError(
                    "OpenAI API key must be provided via api_key or OPENAI_API_KEY env var".into(),
                )
            })?;
        Ok(Self {
            client: Client::new(),
            api_key,
            model: model.unwrap_or_else(|| "gpt-4o".into()),
            embedding_model: embedding_model
                .unwrap_or_else(|| "text-embedding-3-small".into()),
            base_url: base_url.unwrap_or_else(|| "https://api.openai.com/v1".into()),
            closed: Arc::new(AtomicBool::new(false)),
        })
    }

    fn check_closed(&self) -> Result<(), AnalysisError> {
        if self.closed.load(Ordering::SeqCst) {
            return Err(AnalysisError("OpenAIBackend has been closed".into()));
        }
        Ok(())
    }
}

#[async_trait]
impl LLMBackend for OpenAIBackend {
    async fn complete(
        &self,
        prompt: &str,
        max_tokens: u32,
        temperature: f32,
        system: Option<&str>,
    ) -> Result<String, AnalysisError> {
        self.check_closed()?;

        let mut messages: Vec<Value> = vec![];
        if let Some(sys) = system {
            messages.push(json!({"role": "system", "content": sys}));
        }
        messages.push(json!({"role": "user", "content": prompt}));

        let body = json!({
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        });

        let resp = self
            .client
            .post(format!("{}/chat/completions", self.base_url))
            .bearer_auth(&self.api_key)
            .json(&body)
            .send()
            .await
            .map_err(|e| AnalysisError(format!("OpenAI request failed: {e}")))?;

        let status = resp.status();
        let json: Value = resp
            .json()
            .await
            .map_err(|e| AnalysisError(format!("OpenAI response parse failed: {e}")))?;

        if !status.is_success() {
            return Err(AnalysisError(format!(
                "OpenAI API error {}: {}",
                status, json
            )));
        }

        json["choices"][0]["message"]["content"]
            .as_str()
            .map(|s| s.to_string())
            .ok_or_else(|| AnalysisError("OpenAI response had no content".into()))
    }

    async fn embed(&self, text: &str) -> Result<Vec<f64>, AnalysisError> {
        self.check_closed()?;

        let body = json!({
            "model": self.embedding_model,
            "input": text,
        });

        let resp = self
            .client
            .post(format!("{}/embeddings", self.base_url))
            .bearer_auth(&self.api_key)
            .json(&body)
            .send()
            .await
            .map_err(|e| AnalysisError(format!("OpenAI embed request failed: {e}")))?;

        let status = resp.status();
        let json: Value = resp
            .json()
            .await
            .map_err(|e| AnalysisError(format!("OpenAI embed response parse failed: {e}")))?;

        if !status.is_success() {
            return Err(AnalysisError(format!(
                "OpenAI embed error {}: {}",
                status, json
            )));
        }

        json["data"][0]["embedding"]
            .as_array()
            .map(|arr| arr.iter().filter_map(|v| v.as_f64()).collect())
            .ok_or_else(|| AnalysisError("OpenAI embed response had no data".into()))
    }

    async fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f64>>, AnalysisError> {
        self.check_closed()?;
        if texts.is_empty() {
            return Ok(vec![]);
        }

        let body = json!({
            "model": self.embedding_model,
            "input": texts,
        });

        let resp = self
            .client
            .post(format!("{}/embeddings", self.base_url))
            .bearer_auth(&self.api_key)
            .json(&body)
            .send()
            .await
            .map_err(|e| AnalysisError(format!("OpenAI embed_batch request failed: {e}")))?;

        let status = resp.status();
        let json: Value = resp
            .json()
            .await
            .map_err(|e| AnalysisError(format!("OpenAI embed_batch response parse: {e}")))?;

        if !status.is_success() {
            return Err(AnalysisError(format!(
                "OpenAI embed_batch error {}: {}",
                status, json
            )));
        }

        let mut items: Vec<(usize, Vec<f64>)> = json["data"]
            .as_array()
            .ok_or_else(|| AnalysisError("No data in embed_batch response".into()))?
            .iter()
            .map(|item| {
                let idx = item["index"].as_u64().unwrap_or(0) as usize;
                let emb = item["embedding"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|v| v.as_f64()).collect())
                    .unwrap_or_default();
                (idx, emb)
            })
            .collect();
        items.sort_by_key(|(idx, _)| *idx);
        Ok(items.into_iter().map(|(_, emb)| emb).collect())
    }
}
