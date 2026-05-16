use rand::SeedableRng;
use rand::rngs::SmallRng;
use rand::Rng;

#[derive(Debug, Clone)]
pub struct PerturbConfig {
    pub enabled: bool,
    pub prob: f64,
    pub kinds: Vec<String>,
}

impl Default for PerturbConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            prob: 0.15,
            kinds: vec!["whitespace", "punctuation", "typo", "casing", "wrapper"]
                .into_iter().map(|s| s.to_string()).collect(),
        }
    }
}

fn stable_seed(seed: u64, text: &str) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    seed.hash(&mut h);
    text.hash(&mut h);
    h.finish()
}

pub fn perturb_prompt(text: &str, seed: u64, config: &PerturbConfig) -> String {
    if !config.enabled { return text.to_string(); }
    let rng_seed = stable_seed(seed, text);
    let mut rng = SmallRng::seed_from_u64(rng_seed);
    if rng.gen::<f64>() > config.prob.clamp(0.0, 1.0) {
        return text.to_string();
    }
    if config.kinds.is_empty() { return text.to_string(); }
    let kind_idx = rng.gen_range(0..config.kinds.len());
    let kind = &config.kinds[kind_idx];

    match kind.as_str() {
        "whitespace" => {
            let out = text.split_whitespace().collect::<Vec<_>>().join(" ");
            if out.len() > 40 && rng.gen::<f64>() < 0.5 {
                let pos = rng.gen_range(1..out.len().min(120));
                format!("{}\n{}", &out[..pos], &out[pos..])
            } else { out }
        }
        "punctuation" => {
            let suffix = [(".", 1), ("…", 1), ("!", 1), ("??", 1), ("", 1)][rng.gen_range(0..5)].0;
            let prefix = [("", 2), ("FYI: ", 1), ("Note: ", 1)][rng.gen_range(0..3)].0;
            format!("{}{}{}", prefix, text, suffix).trim().to_string()
        }
        "typo" => {
            if text.len() < 6 { return text.to_string(); }
            let i = rng.gen_range(1..text.len() - 2);
            let bytes = text.as_bytes();
            let mut out = text.to_string();
            // swap adjacent chars
            let mut chars: Vec<char> = out.chars().collect();
            if i + 1 < chars.len() { chars.swap(i, i + 1); }
            chars.into_iter().collect()
        }
        "casing" => {
            if text.len() < 10 {
                return if rng.gen::<f64>() < 0.5 { text.to_uppercase() } else { text.to_lowercase() };
            }
            let start = rng.gen_range(0..text.len() - 10);
            let end = (start + rng.gen_range(5..25)).min(text.len());
            let chars: Vec<char> = text.chars().collect();
            let prefix: String = chars[..start].iter().collect();
            let mid: String = chars[start..end].iter().collect();
            let suffix: String = chars[end..].iter().collect();
            let mid2 = if rng.gen::<f64>() < 0.5 { mid.to_uppercase() } else { mid.to_lowercase() };
            format!("{}{}{}", prefix, mid2, suffix)
        }
        "wrapper" => {
            let wrappers = [
                ("Please analyze the following text:\n\n", "\n\nThanks."),
                ("User message:\n", ""),
                ("Context:\n---\n", "\n---\n"),
            ];
            let (pre, suf) = wrappers[rng.gen_range(0..3)];
            format!("{}{}{}", pre, text, suf)
        }
        _ => text.to_string(),
    }
}
