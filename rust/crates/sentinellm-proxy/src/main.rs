mod config;
mod policy;
mod webhooks;

use config::ProxyConfig;
use policy::PolicyEngine;
use webhooks::WebhookEmitter;

use axum::{
    body::Body,
    extract::State,
    http::{HeaderMap, HeaderName, HeaderValue, Method, Request, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing, Json, Router,
};
use clap::Parser;
use reqwest::Client;
use sentinellm_analysis::pipeline::AnalysisPipeline;
use sentinellm_core::{AnalysisRequest, InputSurface, PolicyActionType, TrustLevel};
use serde_json::json;
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::time::{sleep, Duration};
use tracing::{error, info, warn};
use uuid::Uuid;

const THROTTLE_DELAY_SECS: u64 = 2;

static HOP_BY_HOP: &[&str] = &[
    "connection",
    "keep-alive",
    "transfer-encoding",
    "te",
    "trailer",
    "upgrade",
    "host",
];

#[derive(Clone)]
struct AppState {
    upstream_url: Arc<String>,
    enable_streaming: bool,
    pipeline: Arc<AnalysisPipeline>,
    policy_engine: Arc<PolicyEngine>,
    webhook_emitter: Option<Arc<WebhookEmitter>>,
    http_client: Client,
    max_body_bytes: usize,
}

#[derive(Parser)]
#[command(
    name = "sentinellm-proxy",
    about = "SentinelLM reference proxy -- runtime safety layer for LLM APIs."
)]
struct Cli {
    #[arg(long, help = "Override listen host")]
    host: Option<String>,
    #[arg(long, help = "Override listen port")]
    port: Option<u16>,
    #[arg(long = "upstream-url", help = "Override upstream URL")]
    upstream_url: Option<String>,
    #[arg(long = "policy-file", help = "Path to YAML policy file")]
    policy_file: Option<String>,
    #[arg(long = "key-store", help = "Path to JSON key-store file")]
    key_store: Option<String>,
    #[arg(long = "log-format", help = "Log output format: json or text")]
    log_format: Option<String>,
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();

    let mut cfg = ProxyConfig::default();
    if let Some(h) = cli.host {
        cfg.listen_host = h;
    }
    if let Some(p) = cli.port {
        cfg.listen_port = p;
    }
    if let Some(u) = cli.upstream_url {
        cfg.upstream_url = u;
    }
    if let Some(f) = cli.policy_file {
        cfg.policy_file = Some(f);
    }
    if let Some(k) = cli.key_store {
        cfg.key_store_path = k;
    }
    if let Some(l) = cli.log_format {
        cfg.log_format = l;
    }

    if cfg.log_format == "json" {
        tracing_subscriber::fmt().json().init();
    } else {
        tracing_subscriber::fmt().init();
    }

    let pipeline = Arc::new(AnalysisPipeline::new(
        None, None, None, None, None, None, None, true,
    ));

    let policy_engine = Arc::new(if let Some(ref path) = cfg.policy_file {
        PolicyEngine::load_from_file(std::path::Path::new(path)).unwrap_or_else(|e| {
            warn!(
                "Failed to load policy file {}: {}; using default-allow",
                path, e
            );
            PolicyEngine::new(None)
        })
    } else {
        PolicyEngine::new(None)
    });

    let webhook_emitter: Option<Arc<WebhookEmitter>> = if cfg.webhook_urls.is_empty() {
        None
    } else {
        Some(Arc::new(WebhookEmitter::new(cfg.webhook_urls.clone())))
    };

    let http_client = Client::builder()
        .timeout(std::time::Duration::from_secs(120))
        .build()
        .unwrap_or_default();

    let state = AppState {
        upstream_url: Arc::new(cfg.upstream_url.clone()),
        enable_streaming: cfg.enable_streaming,
        pipeline,
        policy_engine,
        webhook_emitter,
        http_client,
        max_body_bytes: cfg.max_request_body_bytes,
    };

    info!(
        "SentinelLM proxy starting: upstream={} listen={}:{} policy={}",
        cfg.upstream_url,
        cfg.listen_host,
        cfg.listen_port,
        cfg.policy_file.as_deref().unwrap_or("(default-allow)"),
    );

    let app = Router::new()
        .route("/health", routing::get(health_handler))
        .fallback(proxy_handler)
        .layer(middleware::from_fn_with_state(
            state.clone(),
            sentinellm_middleware,
        ))
        .with_state(state);

    let addr = format!("{}:{}", cfg.listen_host, cfg.listen_port);
    let listener = TcpListener::bind(&addr)
        .await
        .expect("Failed to bind listen address");
    info!("Listening on {}", addr);
    axum::serve(listener, app).await.expect("Server error");
}

async fn health_handler() -> impl IntoResponse {
    Json(json!({"status": "ok", "service": "sentinellm-proxy"}))
}

async fn sentinellm_middleware(
    State(state): State<AppState>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let request_id = Uuid::new_v4().to_string();

    if req.method() != Method::POST {
        let mut resp = next.run(req).await;
        set_header(&mut resp, "x-sentinellm-request-id", &request_id);
        return resp;
    }

    let (parts, body) = req.into_parts();
    let body_bytes = match axum::body::to_bytes(body, state.max_body_bytes).await {
        Ok(b) => b,
        Err(_) => {
            let req = Request::from_parts(parts, Body::empty());
            let mut resp = next.run(req).await;
            set_header(&mut resp, "x-sentinellm-request-id", &request_id);
            return resp;
        }
    };

    let prompt_text = extract_prompt(&body_bytes);
    let req = Request::from_parts(parts, Body::from(body_bytes));

    let Some(prompt_text) = prompt_text else {
        let mut resp = next.run(req).await;
        set_header(&mut resp, "x-sentinellm-request-id", &request_id);
        return resp;
    };

    let analysis_request = AnalysisRequest::new(
        prompt_text,
        InputSurface::UserPrompt,
        TrustLevel::Untrusted,
        request_id.clone(),
    );

    let pipeline_result = state.pipeline.analyze(&analysis_request).await;

    let action = state.policy_engine.evaluate(&pipeline_result);
    let final_verdict = pipeline_result.final_verdict.as_str().to_string();
    let taxonomy_matches = pipeline_result.taxonomy_matches.clone();
    let risk_score = pipeline_result.risk_score;

    let mut response = match &action {
        PolicyActionType::Block => {
            let body = json!({
                "error": "blocked_by_policy",
                "message": "Request blocked by SentinelLM security policy.",
                "request_id": request_id,
                "taxonomy_matches": taxonomy_matches,
                "risk_score": risk_score,
            });
            (StatusCode::FORBIDDEN, Json(body)).into_response()
        }
        PolicyActionType::Throttle => {
            sleep(Duration::from_secs(THROTTLE_DELAY_SECS)).await;
            next.run(req).await
        }
        PolicyActionType::Warn => {
            let mut resp = next.run(req).await;
            let warn_val = if taxonomy_matches.is_empty() {
                "low-risk".to_string()
            } else {
                taxonomy_matches.join(",")
            };
            set_header(&mut resp, "x-sentinellm-warning", &warn_val);
            resp
        }
        _ => next.run(req).await,
    };

    set_header(&mut response, "x-sentinellm-request-id", &request_id);
    set_header(&mut response, "x-sentinellm-verdict", &final_verdict);

    if let Some(emitter) = state.webhook_emitter.clone() {
        let report = json!({
            "type": "threat_report",
            "request_id": request_id,
            "verdict": final_verdict,
            "action": action.as_str(),
            "taxonomy_matches": taxonomy_matches,
            "risk_score": risk_score,
        });
        tokio::spawn(async move { emitter.emit(&report).await });
    }

    response
}

async fn proxy_handler(State(state): State<AppState>, req: Request<Body>) -> impl IntoResponse {
    let path = req.uri().path().to_string();
    let query_str = req
        .uri()
        .query()
        .map(|q| format!("?{}", q))
        .unwrap_or_default();
    let target = format!(
        "{}{}{}",
        state.upstream_url.trim_end_matches('/'),
        path,
        query_str
    );

    let method = reqwest::Method::from_bytes(req.method().as_str().as_bytes())
        .unwrap_or(reqwest::Method::GET);

    let mut forward_headers = reqwest::header::HeaderMap::new();
    for (name, value) in req.headers() {
        if HOP_BY_HOP.contains(&name.as_str()) {
            continue;
        }
        if let (Ok(n), Ok(v)) = (
            reqwest::header::HeaderName::from_bytes(name.as_str().as_bytes()),
            reqwest::header::HeaderValue::from_bytes(value.as_bytes()),
        ) {
            forward_headers.insert(n, v);
        }
    }

    let (_, body) = req.into_parts();
    let body_bytes = axum::body::to_bytes(body, state.max_body_bytes)
        .await
        .unwrap_or_default();

    let upstream_resp = state
        .http_client
        .request(method, &target)
        .headers(forward_headers)
        .body(body_bytes)
        .send()
        .await;

    let upstream_resp = match upstream_resp {
        Ok(r) => r,
        Err(e) => {
            error!("Upstream request to {} failed: {}", target, e);
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({
                    "error": "upstream_error",
                    "message": format!("Failed to reach upstream: {}", e),
                })),
            )
                .into_response();
        }
    };

    let status =
        StatusCode::from_u16(upstream_resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);

    let content_type = upstream_resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();

    let mut resp_headers = HeaderMap::new();
    for (name, value) in upstream_resp.headers() {
        let n = name.as_str();
        if n == "content-length" || n == "transfer-encoding" {
            continue;
        }
        if let (Ok(hn), Ok(hv)) = (
            HeaderName::from_bytes(name.as_bytes()),
            HeaderValue::from_bytes(value.as_bytes()),
        ) {
            resp_headers.insert(hn, hv);
        }
    }

    if state.enable_streaming && content_type.contains("text/event-stream") {
        let stream = upstream_resp.bytes_stream();
        let stream_body = Body::from_stream(stream);
        return (status, resp_headers, stream_body).into_response();
    }

    let body_bytes = upstream_resp.bytes().await.unwrap_or_default();
    (status, resp_headers, body_bytes.to_vec()).into_response()
}

fn extract_prompt(body: &[u8]) -> Option<String> {
    let data: serde_json::Value = serde_json::from_slice(body).ok()?;
    let messages = data.get("messages")?.as_array()?;
    if messages.is_empty() {
        return None;
    }
    for msg in messages.iter().rev() {
        let Some(obj) = msg.as_object() else {
            continue;
        };
        if obj.get("role").and_then(|v| v.as_str()) != Some("user") {
            continue;
        }
        let Some(content) = obj.get("content") else {
            continue;
        };
        if let Some(s) = content.as_str() {
            return Some(s.to_string());
        }
        if let Some(parts) = content.as_array() {
            let texts: Vec<String> = parts
                .iter()
                .filter_map(|p| {
                    let o = p.as_object()?;
                    if o.get("type")?.as_str()? == "text" {
                        o.get("text")?.as_str().map(|s| s.to_string())
                    } else {
                        None
                    }
                })
                .collect();
            return if texts.is_empty() { None } else { Some(texts.join("\n")) };
        }
    }
    None
}

fn set_header(resp: &mut Response, name: &str, value: &str) {
    if let (Ok(n), Ok(v)) = (
        HeaderName::from_bytes(name.as_bytes()),
        HeaderValue::from_str(value),
    ) {
        resp.headers_mut().insert(n, v);
    }
}
