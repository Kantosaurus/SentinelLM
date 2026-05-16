use crate::errors::{ClockSkewExceeded, InvalidSignature, ReplayDetected};
use crate::keys::KeyStore;
use crate::messages::ASPMessageBase;
use crate::nonce::NonceValidator;
use crate::signing::verify_message;
use chrono::Utc;

pub struct MessageValidator {
    key_store: Box<dyn KeyStore>,
    nonce_validator: NonceValidator,
    clock_skew_tolerance: i64,
}

impl MessageValidator {
    pub fn new(
        key_store: Box<dyn KeyStore>,
        nonce_validator: Option<NonceValidator>,
        clock_skew_tolerance: i64,
    ) -> Self {
        Self {
            key_store,
            nonce_validator: nonce_validator.unwrap_or_else(|| NonceValidator::new(10000)),
            clock_skew_tolerance,
        }
    }

    pub fn validate(
        &self,
        message: &ASPMessageBase,
    ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
        let (_, key) = self.key_store.get_current_key();

        // Build signable map (all fields except signature)
        let mut map = serde_json::to_value(message)
            .unwrap()
            .as_object()
            .cloned()
            .unwrap_or_default();
        map.remove("signature");

        // 1. Signature
        if !verify_message(&map, &key, &message.signature) {
            return Err(Box::new(InvalidSignature));
        }

        // 2. Nonce replay
        if !message.nonce.is_empty() && !self.nonce_validator.validate(&message.nonce) {
            return Err(Box::new(ReplayDetected { nonce: message.nonce.clone() }));
        }

        // 3. Clock skew
        let now = Utc::now();
        let skew = (now - message.timestamp).num_seconds().unsigned_abs() as f64;
        if skew > self.clock_skew_tolerance as f64 {
            return Err(Box::new(ClockSkewExceeded {
                skew_seconds: skew,
                tolerance: self.clock_skew_tolerance,
            }));
        }

        Ok(true)
    }
}
