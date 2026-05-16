use hmac::{Hmac, Mac};
use sha2::Sha256;
use serde_json::{Map, Value};

type HmacSha256 = Hmac<Sha256>;

/// Produce deterministic JSON bytes: sorted keys, no extra whitespace.
pub fn canonical_json(data: &Map<String, Value>) -> Vec<u8> {
    let sorted: serde_json::Map<String, Value> = {
        let mut keys: Vec<&String> = data.keys().collect();
        keys.sort();
        keys.into_iter().map(|k| (k.clone(), data[k].clone())).collect()
    };
    serde_json::to_vec(&Value::Object(sorted)).unwrap_or_default()
}

/// Compute HMAC-SHA256 hex digest over the signable map.
pub fn sign_message(signable_map: &Map<String, Value>, key: &[u8]) -> String {
    let payload = canonical_json(signable_map);
    let mut mac = HmacSha256::new_from_slice(key).expect("HMAC can take key of any size");
    mac.update(&payload);
    hex::encode(mac.finalize().into_bytes())
}

/// Verify the HMAC signature using constant-time comparison.
pub fn verify_message(signable_map: &Map<String, Value>, key: &[u8], signature: &str) -> bool {
    let expected = sign_message(signable_map, key);
    // constant-time compare
    if expected.len() != signature.len() { return false; }
    expected.bytes().zip(signature.bytes()).fold(0u8, |acc, (a, b)| acc | (a ^ b)) == 0
}
