use sentinellm_core::{AnalysisTier, AnalysisRequest, TrustLevel};

pub struct TierRouter;

impl TierRouter {
    pub fn determine_tier(request: &AnalysisRequest) -> AnalysisTier {
        if request.trust_level >= TrustLevel::CorpusTrusted {
            AnalysisTier::Lightweight
        } else if request.trust_level == TrustLevel::SessionTrusted {
            AnalysisTier::Standard
        } else {
            AnalysisTier::Full
        }
    }

    pub fn get_layers_for_tier(tier: &AnalysisTier) -> Vec<&'static str> {
        match tier {
            AnalysisTier::Full => vec!["lexical", "semantic", "intent", "behavioral", "symbolic"],
            AnalysisTier::Standard => vec!["lexical", "semantic", "symbolic"],
            AnalysisTier::Lightweight => vec!["lexical", "symbolic"],
        }
    }
}
