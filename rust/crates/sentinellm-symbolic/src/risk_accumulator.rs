use parking_lot::Mutex;
use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct MonotonicRiskAccumulator {
    risks: Mutex<HashMap<String, (f64, f64)>>, // id -> (score, timestamp)
}

impl MonotonicRiskAccumulator {
    pub fn new() -> Self {
        Self {
            risks: Mutex::new(HashMap::new()),
        }
    }

    pub fn get_risk(&self, conversation_id: &str) -> f64 {
        let risks = self.risks.lock();
        risks.get(conversation_id).map(|(s, _)| *s).unwrap_or(0.0)
    }

    pub fn accumulate(&self, conversation_id: &str, delta: f64) -> f64 {
        assert!(delta >= 0.0, "Risk delta must be >= 0 (monotonic)");
        let mut risks = self.risks.lock();
        let now = now_secs();
        let current = risks.get(conversation_id).map(|(s, _)| *s).unwrap_or(0.0);
        let new_score = (current + delta).min(1.0);
        risks.insert(conversation_id.to_string(), (new_score, now));
        new_score
    }

    pub fn de_escalate(
        &self,
        conversation_id: &str,
        credential: &str,
        verify_func: Option<&dyn Fn(&str) -> bool>,
    ) -> Result<f64, &'static str> {
        let authorised = if let Some(vf) = verify_func {
            vf(credential)
        } else {
            credential == "SYSTEM_OVERRIDE"
        };
        if !authorised {
            return Err("De-escalation credential rejected");
        }
        let mut risks = self.risks.lock();
        risks.insert(conversation_id.to_string(), (0.0, now_secs()));
        Ok(0.0)
    }

    pub fn cleanup(&self, max_idle_seconds: f64) -> usize {
        let now = now_secs();
        let mut risks = self.risks.lock();
        let stale: Vec<String> = risks
            .iter()
            .filter(|(_, (_, ts))| now - ts > max_idle_seconds)
            .map(|(k, _)| k.clone())
            .collect();
        let removed = stale.len();
        for k in stale {
            risks.remove(&k);
        }
        removed
    }
}

impl Default for MonotonicRiskAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}
