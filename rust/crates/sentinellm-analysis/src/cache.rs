use sentinellm_core::LayerResult;
use std::time::Instant;
use tracing::debug;

struct CacheEntry {
    embedding: Vec<f64>,
    result: LayerResult,
    timestamp: Instant,
    conversation_risk: f64,
    conversation_id: Option<String>,
    last_accessed: Instant,
}

pub struct SemanticCache {
    max_size: usize,
    ttl_seconds: f64,
    similarity_threshold: f64,
    entries: Vec<CacheEntry>,
}

impl SemanticCache {
    pub fn new(max_size: usize, ttl_seconds: f64, similarity_threshold: f64) -> Self {
        Self { max_size, ttl_seconds, similarity_threshold, entries: vec![] }
    }

    pub fn get(&mut self, embedding: &[f64], current_risk: Option<f64>) -> Option<LayerResult> {
        self.cleanup_expired();
        if self.entries.is_empty() { return None; }

        let qn = l2_norm(embedding);
        if qn == 0.0 { return None; }

        let mut best_idx = None;
        let mut best_sim = -1.0_f64;

        for (i, entry) in self.entries.iter().enumerate() {
            let sim = cosine_similarity(embedding, &entry.embedding);
            if sim > best_sim { best_sim = sim; best_idx = Some(i); }
        }

        let idx = best_idx?;
        if best_sim < self.similarity_threshold { return None; }

        if let Some(risk) = current_risk {
            let risk_delta = (risk - self.entries[idx].conversation_risk).abs();
            if risk_delta > 0.2 {
                debug!("Cache hit rejected: risk context changed (delta={:.2})", risk_delta);
                return None;
            }
        }

        self.entries[idx].last_accessed = Instant::now();
        debug!("Cache hit with similarity {:.4}", best_sim);
        Some(self.entries[idx].result.clone())
    }

    pub fn put(
        &mut self,
        embedding: Vec<f64>,
        result: LayerResult,
        conversation_risk: f64,
        conversation_id: Option<String>,
    ) {
        self.cleanup_expired();
        while self.entries.len() >= self.max_size {
            self.evict_lru();
        }
        self.entries.push(CacheEntry {
            embedding,
            result,
            timestamp: Instant::now(),
            conversation_risk,
            conversation_id,
            last_accessed: Instant::now(),
        });
    }

    pub fn invalidate_for_risk_change(&mut self, conversation_id: &str) {
        let before = self.entries.len();
        self.entries.retain(|e| {
            e.conversation_id.as_deref() != Some(conversation_id)
        });
        let removed = before - self.entries.len();
        if removed > 0 {
            debug!("Invalidated {} cache entries for conversation {}", removed, conversation_id);
        }
    }

    pub fn clear(&mut self) { self.entries.clear(); }
    pub fn size(&self) -> usize { self.entries.len(); self.entries.len() }

    fn cleanup_expired(&mut self) {
        let before = self.entries.len();
        self.entries.retain(|e| e.timestamp.elapsed().as_secs_f64() < self.ttl_seconds);
        let removed = before - self.entries.len();
        if removed > 0 { debug!("Expired {} cache entries", removed); }
    }

    fn evict_lru(&mut self) {
        if self.entries.is_empty() { return; }
        let lru = self.entries.iter().enumerate()
            .min_by_key(|(_, e)| e.last_accessed)
            .map(|(i, _)| i)
            .unwrap();
        self.entries.remove(lru);
    }
}

fn l2_norm(v: &[f64]) -> f64 { v.iter().map(|x| x * x).sum::<f64>().sqrt() }

fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    let na = l2_norm(a);
    let nb = l2_norm(b);
    if na == 0.0 || nb == 0.0 { return 0.0; }
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum::<f64>() / (na * nb)
}
