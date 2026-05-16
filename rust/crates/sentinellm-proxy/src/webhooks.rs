use reqwest::Client;
use serde_json::Value;
use tracing::{info, warn};

const WEBHOOK_TIMEOUT_SECS: u64 = 5;

pub struct WebhookEmitter {
    urls: Vec<String>,
    client: Client,
}

impl WebhookEmitter {
    pub fn new(urls: Vec<String>) -> Self {
        Self {
            urls,
            client: Client::builder()
                .timeout(std::time::Duration::from_secs(WEBHOOK_TIMEOUT_SECS))
                .build()
                .unwrap_or_default(),
        }
    }

    pub async fn emit(&self, message: &Value) {
        for url in &self.urls {
            match self.client.post(url).json(message).send().await {
                Ok(resp) => info!("Webhook POST to {} returned {}", url, resp.status()),
                Err(e) if e.is_timeout() => warn!("Webhook POST to {} timed out", url),
                Err(e) => warn!("Webhook POST to {} failed: {}", url, e),
            }
        }
    }
}
