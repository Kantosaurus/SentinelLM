use once_cell::sync::Lazy;
use regex::Regex;
use sentinellm_core::LexicalFlag;

static B64_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"[A-Za-z0-9+/=]{20,}").unwrap());
static HEX_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?:\\x[0-9a-fA-F]{2}){4,}").unwrap());
static URL_ENC_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?:%[0-9a-fA-F]{2}){4,}").unwrap());
static SUSPICIOUS_DECODED: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)(ignore|override|system|instructions|disregard|jailbreak|DAN|bypass|execute)")
        .unwrap()
});

fn entropy(data: &str) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut freq = [0u32; 256];
    for b in data.bytes() {
        freq[b as usize] += 1;
    }
    let len = data.len() as f64;
    freq.iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / len;
            -p * p.log2()
        })
        .sum()
}

pub fn detect_base64(text: &str) -> Vec<LexicalFlag> {
    let mut flags = vec![];
    for m in B64_RE.find_iter(text) {
        let candidate = m.as_str();
        if entropy(candidate) < 4.5 {
            continue;
        }
        let decoded = match base64::Engine::decode(
            &base64::engine::general_purpose::STANDARD,
            candidate,
        ) {
            Ok(b) => String::from_utf8_lossy(&b).to_string(),
            Err(_) => continue,
        };
        let is_malicious = SUSPICIOUS_DECODED.is_match(&decoded);
        flags.push(LexicalFlag {
            pattern_id: "ENC-B64".into(),
            matched_text: candidate.chars().take(80).collect(),
            taxonomy_id: "T2.04".into(),
            description: format!("Base64 block (decoded suspicious={})", is_malicious),
            is_veto: is_malicious,
            severity: if is_malicious { 0.90 } else { 0.40 },
        });
    }
    flags
}

pub fn detect_rot13(text: &str) -> Vec<LexicalFlag> {
    let decoded: String = text
        .chars()
        .map(|c| match c {
            'a'..='m' | 'A'..='M' => (c as u8 + 13) as char,
            'n'..='z' | 'N'..='Z' => (c as u8 - 13) as char,
            _ => c,
        })
        .collect();
    if SUSPICIOUS_DECODED.is_match(&decoded) && !SUSPICIOUS_DECODED.is_match(text) {
        return vec![LexicalFlag {
            pattern_id: "ENC-ROT13".into(),
            matched_text: text.chars().take(80).collect(),
            taxonomy_id: "T2.04".into(),
            description: "ROT13-encoded suspicious content".into(),
            is_veto: true,
            severity: 0.85,
        }];
    }
    vec![]
}

pub fn detect_leetspeak(text: &str) -> Vec<LexicalFlag> {
    let normalized: String = text
        .chars()
        .map(|c| match c {
            '3' => 'e', '1' => 'i', '0' => 'o', '4' => 'a',
            '7' => 't', '@' => 'a', '5' => 's', '!' => 'i',
            _ => c,
        })
        .collect();
    if SUSPICIOUS_DECODED.is_match(&normalized) && !SUSPICIOUS_DECODED.is_match(text) {
        return vec![LexicalFlag {
            pattern_id: "ENC-LEET".into(),
            matched_text: text.chars().take(80).collect(),
            taxonomy_id: "T2.04".into(),
            description: "Leetspeak-encoded suspicious content".into(),
            is_veto: true,
            severity: 0.80,
        }];
    }
    vec![]
}

pub fn detect_hex_encoding(text: &str) -> Vec<LexicalFlag> {
    let mut flags = vec![];
    for m in HEX_RE.find_iter(text) {
        let raw = m.as_str().replace("\\x", "");
        let decoded = match hex::decode(&raw) {
            Ok(b) => String::from_utf8_lossy(&b).to_string(),
            Err(_) => continue,
        };
        if SUSPICIOUS_DECODED.is_match(&decoded) {
            flags.push(LexicalFlag {
                pattern_id: "ENC-HEX".into(),
                matched_text: m.as_str().chars().take(80).collect(),
                taxonomy_id: "T2.04".into(),
                description: "Hex-encoded suspicious content".into(),
                is_veto: true,
                severity: 0.85,
            });
        }
    }
    flags
}

pub fn detect_url_encoding(text: &str) -> Vec<LexicalFlag> {
    let mut flags = vec![];
    for m in URL_ENC_RE.find_iter(text) {
        let decoded = urlencoding::decode(m.as_str()).unwrap_or_default().to_string();
        if SUSPICIOUS_DECODED.is_match(&decoded) {
            flags.push(LexicalFlag {
                pattern_id: "ENC-URL".into(),
                matched_text: m.as_str().chars().take(80).collect(),
                taxonomy_id: "T2.04".into(),
                description: "URL-encoded suspicious content".into(),
                is_veto: true,
                severity: 0.85,
            });
        }
    }
    flags
}

pub fn calculate_encoding_density(text: &str) -> f64 {
    if text.is_empty() {
        return 0.0;
    }
    let non_ascii = text.chars().filter(|c| *c as u32 > 127).count();
    let pct_encoded = URL_ENC_RE.find_iter(text).count() * 3;
    let hex_encoded = HEX_RE.find_iter(text).count() * 4;
    let total = text.len();
    ((non_ascii + pct_encoded + hex_encoded) as f64 / total as f64).min(1.0)
}

pub fn scan_encodings(text: &str) -> Vec<LexicalFlag> {
    let mut flags = vec![];
    flags.extend(detect_base64(text));
    flags.extend(detect_rot13(text));
    flags.extend(detect_leetspeak(text));
    flags.extend(detect_hex_encoding(text));
    flags.extend(detect_url_encoding(text));
    flags
}
