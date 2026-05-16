/// Central configuration. All fields can be overridden via SENTINELLM_* env vars.
#[derive(Debug, Clone)]
pub struct SentinelLMConfig {
    pub clock_skew_tolerance_seconds: i64,
    pub cache_ttl_seconds: u64,
    pub cache_similarity_threshold: f64,
    pub risk_block_threshold: f64,
    pub max_requests_per_minute: u32,
    pub encoding_density_threshold: f64,
    pub nonce_window_size: usize,
    pub lexical_timeout_ms: f64,
    pub semantic_timeout_ms: f64,
    pub intent_timeout_ms: f64,
    pub behavioral_timeout_ms: f64,
    pub sliding_window_size: usize,
    pub embedding_similarity_threshold: f64,
    pub short_circuit_on_veto: bool,
    pub local_model_timeout_ms: f64,
}

impl Default for SentinelLMConfig {
    fn default() -> Self {
        Self {
            clock_skew_tolerance_seconds: env_i64("SENTINELLM_CLOCK_SKEW_TOLERANCE_SECONDS", 30),
            cache_ttl_seconds: env_u64("SENTINELLM_CACHE_TTL_SECONDS", 300),
            cache_similarity_threshold: env_f64("SENTINELLM_CACHE_SIMILARITY_THRESHOLD", 0.95),
            risk_block_threshold: env_f64("SENTINELLM_RISK_BLOCK_THRESHOLD", 0.8),
            max_requests_per_minute: env_u32("SENTINELLM_MAX_REQUESTS_PER_MINUTE", 30),
            encoding_density_threshold: env_f64("SENTINELLM_ENCODING_DENSITY_THRESHOLD", 0.4),
            nonce_window_size: env_usize("SENTINELLM_NONCE_WINDOW_SIZE", 10000),
            lexical_timeout_ms: env_f64("SENTINELLM_LEXICAL_TIMEOUT_MS", 50.0),
            semantic_timeout_ms: env_f64("SENTINELLM_SEMANTIC_TIMEOUT_MS", 5000.0),
            intent_timeout_ms: env_f64("SENTINELLM_INTENT_TIMEOUT_MS", 10000.0),
            behavioral_timeout_ms: env_f64("SENTINELLM_BEHAVIORAL_TIMEOUT_MS", 5000.0),
            sliding_window_size: env_usize("SENTINELLM_SLIDING_WINDOW_SIZE", 10),
            embedding_similarity_threshold: env_f64("SENTINELLM_EMBEDDING_SIMILARITY_THRESHOLD", 0.75),
            short_circuit_on_veto: env_bool("SENTINELLM_SHORT_CIRCUIT_ON_VETO", true),
            local_model_timeout_ms: env_f64("SENTINELLM_LOCAL_MODEL_TIMEOUT_MS", 30000.0),
        }
    }
}

fn env_i64(key: &str, default: i64) -> i64 {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}
fn env_u64(key: &str, default: u64) -> u64 {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}
fn env_u32(key: &str, default: u32) -> u32 {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}
fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}
fn env_f64(key: &str, default: f64) -> f64 {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}
fn env_bool(key: &str, default: bool) -> bool {
    std::env::var(key)
        .ok()
        .map(|v| matches!(v.to_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(default)
}
