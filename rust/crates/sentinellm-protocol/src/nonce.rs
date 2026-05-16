use chrono::Utc;
use parking_lot::Mutex;
use std::collections::{HashSet, VecDeque};

pub struct NonceGenerator {
    session_id: String,
    seq: Mutex<u64>,
}

impl NonceGenerator {
    pub fn new(session_id: impl Into<String>) -> Self {
        Self { session_id: session_id.into(), seq: Mutex::new(0) }
    }

    pub fn generate(&self) -> String {
        let mut seq = self.seq.lock();
        let date_str = Utc::now().format("%Y%m%d").to_string();
        let nonce = format!("n-{}-{}-{:06}", date_str, self.session_id, *seq);
        *seq += 1;
        nonce
    }
}

pub struct NonceValidator {
    window_size: usize,
    window: Mutex<VecDeque<String>>,
    seen: Mutex<HashSet<String>>,
}

impl NonceValidator {
    pub fn new(window_size: usize) -> Self {
        Self {
            window_size,
            window: Mutex::new(VecDeque::new()),
            seen: Mutex::new(HashSet::new()),
        }
    }

    pub fn validate(&self, nonce: &str) -> bool {
        let mut window = self.window.lock();
        let mut seen = self.seen.lock();
        if seen.contains(nonce) { return false; }
        if window.len() >= self.window_size {
            if let Some(evicted) = window.pop_front() {
                seen.remove(&evicted);
            }
        }
        window.push_back(nonce.to_string());
        seen.insert(nonce.to_string());
        true
    }

    pub fn parse_nonce(nonce: &str) -> Result<(String, String, u64), String> {
        let parts: Vec<&str> = nonce.split('-').collect();
        if parts.len() != 4 || parts[0] != "n" {
            return Err(format!("Invalid nonce format: {}", nonce));
        }
        Ok((parts[1].to_string(), parts[2].to_string(), parts[3].parse().map_err(|e| format!("{e}"))?))
    }
}
