fn env_str(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}
fn env_i64(key: &str, default: i64) -> i64 {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}
fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}
fn env_bool(key: &str, default: bool) -> bool {
    std::env::var(key).ok().map(|v| matches!(v.to_lowercase().as_str(), "1"|"true"|"yes")).unwrap_or(default)
}
fn env_list(key: &str) -> Vec<String> {
    std::env::var(key).unwrap_or_default().split(',').filter(|s| !s.trim().is_empty()).map(|s| s.trim().to_string()).collect()
}

#[derive(Debug, Clone)]
pub struct ProxyConfig {
    pub upstream_url: String,
    pub listen_host: String,
    pub listen_port: u16,
    pub policy_file: Option<String>,
    pub key_store_path: String,
    pub webhook_urls: Vec<String>,
    pub log_format: String,
    pub enable_streaming: bool,
    pub max_request_body_bytes: usize,
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self {
            upstream_url: env_str("SENTINELLM_PROXY_UPSTREAM_URL", "https://api.anthropic.com"),
            listen_host: env_str("SENTINELLM_PROXY_LISTEN_HOST", "0.0.0.0"),
            listen_port: std::env::var("SENTINELLM_PROXY_LISTEN_PORT")
                .ok().and_then(|v| v.parse().ok()).unwrap_or(8080),
            policy_file: std::env::var("SENTINELLM_PROXY_POLICY_FILE").ok(),
            key_store_path: env_str("SENTINELLM_PROXY_KEY_STORE_PATH", "./keys.json"),
            webhook_urls: env_list("SENTINELLM_PROXY_WEBHOOK_URLS"),
            log_format: env_str("SENTINELLM_PROXY_LOG_FORMAT", "json"),
            enable_streaming: env_bool("SENTINELLM_PROXY_ENABLE_STREAMING", true),
            max_request_body_bytes: env_usize("SENTINELLM_PROXY_MAX_REQUEST_BODY_BYTES", 10 * 1024 * 1024),
        }
    }
}
