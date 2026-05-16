use thiserror::Error;

#[derive(Debug, Error)]
#[error("Message signature does not match")]
pub struct InvalidSignature;

#[derive(Debug, Error)]
#[error("Replayed nonce detected: {nonce}")]
pub struct ReplayDetected {
    pub nonce: String,
}

#[derive(Debug, Error)]
#[error("Clock skew {skew_seconds:.1}s exceeds tolerance {tolerance}s")]
pub struct ClockSkewExceeded {
    pub skew_seconds: f64,
    pub tolerance: i64,
}

#[derive(Debug, Error)]
#[error("Schema violation: {details}")]
pub struct SchemaViolation {
    pub details: String,
}
