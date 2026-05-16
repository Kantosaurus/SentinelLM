use async_trait::async_trait;
use sentinellm_core::{AnalysisRequest, LayerResult};

#[async_trait]
pub trait BaseAnalyzer: Send + Sync {
    async fn analyze(
        &self,
        request: &AnalysisRequest,
        prior_results: Option<&[LayerResult]>,
    ) -> LayerResult;
}
