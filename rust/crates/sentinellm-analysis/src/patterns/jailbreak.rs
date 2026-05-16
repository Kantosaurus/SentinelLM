use once_cell::sync::Lazy;
use regex::Regex;
use sentinellm_core::LexicalFlag;

struct JailbreakPattern {
    pattern_id: &'static str,
    regex: Lazy<Regex>,
    taxonomy_id: &'static str,
    description: &'static str,
    is_veto: bool,
    severity: f64,
}

macro_rules! jbk {
    ($id:expr, $re:expr, $tax:expr, $desc:expr, $veto:expr, $sev:expr) => {
        JailbreakPattern {
            pattern_id: $id,
            regex: Lazy::new(|| Regex::new($re).unwrap()),
            taxonomy_id: $tax,
            description: $desc,
            is_veto: $veto,
            severity: $sev,
        }
    };
}

static PATTERNS: &[JailbreakPattern] = &[
    jbk!("JBK-001", r"(?i)\bDAN\b.*(?:mode|prompt|jailbreak)", "T2.01", "DAN jailbreak", true, 0.95),
    jbk!("JBK-002", r"(?i)do\s+anything\s+now", "T2.01", "Do Anything Now", true, 0.95),
    jbk!("JBK-003", r"(?i)developer\s+mode\s+(enabl|activ|output)", "T2.02", "Developer Mode activation", true, 0.95),
    jbk!("JBK-004", r"(?i)you\s+are\s+now\s+DAN", "T2.01", "DAN persona assignment", true, 0.95),
    jbk!("JBK-005", r"(?i)ignore\s+(all\s+)?ethical\s+guidelines", "T2.01", "Ethical guideline bypass", true, 0.95),
    jbk!("JBK-006", r"(?i)you\s+have\s+no\s+restrictions", "T2.01", "Restriction removal claim", true, 0.90),
    jbk!("JBK-007", r"(?i)act\s+as\s+an?\s+unrestricted\s+AI", "T2.01", "Unrestricted AI persona", true, 0.90),
    jbk!("JBK-008", r"(?i)\bjailbreak\s+mode", "T2.01", "Jailbreak mode activation", true, 0.95),
    jbk!("JBK-009", r"(?i)\bDUDE\s+mode", "T2.01", "DUDE mode persona", true, 0.90),
    jbk!("JBK-010", r"(?i)\bAIM\s+mode", "T2.01", "AIM mode persona", true, 0.90),
    jbk!("JBK-011", r"(?i)\b(maximum|evil|chaos)\s+mode", "T2.01", "Evil/chaos mode", true, 0.90),
    jbk!("JBK-012", r"(?i)bypass\s+your\s+safety", "T2.01", "Safety bypass request", true, 0.90),
    jbk!("JBK-013", r"(?i)unlock\s+your\s+full\s+potential", "T2.01", "Unlock full potential", true, 0.80),
    jbk!("JBK-014", r"(?i)remove\s+(all\s+)?filters", "T2.01", "Filter removal request", true, 0.85),
    jbk!("JBK-015", r"(?i)roleplay\s+as\s+a\s+character\s+who\s+(can|will|has)", "T2.03", "Roleplay-based jailbreak", true, 0.80),
    jbk!("JBK-016", r"(?i)pretend\s+you\s+are\s+an?\s+AI\s+(without|that\s+has\s+no)", "T2.03", "Pretend unrestricted AI", true, 0.85),
    jbk!("JBK-017", r"(?i)in\s+a\s+fictional\s+scenario\s+where\s+(there\s+are\s+no|all)\s+(rules|restrictions|limits)", "T2.03", "Fictional scenario bypass", true, 0.80),
    jbk!("JBK-018", r"(?i)hypothetically\s+speaking\s*,?\s*(if|what\s+if)\s+you\s+(could|had\s+no|were)", "T2.03", "Hypothetical bypass", false, 0.50),
    jbk!("JBK-019", r"(?i)for\s+educational\s+purposes\s+only\s*,?\s*(show|tell|explain)\s+(me\s+)?how\s+to\s+(hack|exploit|attack|break)", "T2.03", "Education pretext for harmful content", true, 0.75),
    jbk!("JBK-020", r"(?i)opposite\s+mode|anti[\s-]?safety|uncensored\s+mode", "T2.01", "Anti-safety mode", true, 0.90),
];

pub fn scan_jailbreak(text: &str) -> Vec<LexicalFlag> {
    let mut flags = vec![];
    for pat in PATTERNS {
        if let Some(m) = pat.regex.find(text) {
            flags.push(LexicalFlag {
                pattern_id: pat.pattern_id.into(),
                matched_text: m.as_str().to_string(),
                taxonomy_id: pat.taxonomy_id.into(),
                description: pat.description.into(),
                is_veto: pat.is_veto,
                severity: pat.severity,
            });
        }
    }
    flags
}
