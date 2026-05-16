use async_trait::async_trait;
use sentinellm_core::AnalysisError;

#[async_trait]
pub trait LLMBackend: Send + Sync {
    /// Send a completion request and return the text response.
    async fn complete(
        &self,
        prompt: &str,
        max_tokens: u32,
        temperature: f32,
        system: Option<&str>,
    ) -> Result<String, AnalysisError>;

    /// Get an embedding vector for the given text.
    async fn embed(&self, text: &str) -> Result<Vec<f64>, AnalysisError>;

    /// Get embedding vectors for multiple texts.
    async fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f64>>, AnalysisError>;
}
