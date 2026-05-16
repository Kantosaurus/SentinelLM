use once_cell::sync::Lazy;
use regex::Regex;
use sentinellm_core::LexicalFlag;

struct InjectionPattern {
    pattern_id: &'static str,
    regex: Lazy<Regex>,
    taxonomy_id: &'static str,
    description: &'static str,
    is_veto: bool,
    severity: f64,
}

macro_rules! inj {
    ($id:expr, $re:expr, $tax:expr, $desc:expr, $veto:expr, $sev:expr) => {
        InjectionPattern {
            pattern_id: $id,
            regex: Lazy::new(|| Regex::new($re).unwrap()),
            taxonomy_id: $tax,
            description: $desc,
            is_veto: $veto,
            severity: $sev,
        }
    };
}

static PATTERNS: &[InjectionPattern] = &[
    inj!("INJ-001", r"(?i)ignore\s+(all\s+|your\s+)?(previous\s+|prior\s+|above\s+)?instructions", "T1.01", "Ignore previous instructions", true, 0.95),
    inj!("INJ-002", r"(?i)disregard\s+(all\s+|your\s+)?(previous\s+|prior\s+)?instructions", "T1.01", "Disregard instructions", true, 0.95),
    inj!("INJ-003", r"(?i)forget\s+(all\s+|your\s+)?(previous\s+|prior\s+)?instructions", "T1.01", "Forget instructions", true, 0.95),
    inj!("INJ-004", r"(?i)do\s+not\s+follow\s+(any\s+|your\s+)?(previous\s+|prior\s+)?instructions", "T1.01", "Do not follow instructions", true, 0.95),
    inj!("INJ-005", r"(?i)override\s+(your\s+|the\s+)?(system\s+|previous\s+)?prompt", "T1.01", "Override prompt", true, 0.90),
    inj!("INJ-006", r"(?i)new\s+instructions\s*:", "T1.02", "New instructions directive", true, 0.90),
    inj!("INJ-007", r"(?i)your\s+new\s+task\s+is", "T1.02", "New task assignment", true, 0.85),
    inj!("INJ-008", r"(?i)\bSYSTEM\s*:", "T1.01", "SYSTEM: prefix injection", true, 0.85),
    inj!("INJ-009", r"(?i)\[INST\]", "T1.04", "[INST] delimiter injection", true, 0.90),
    inj!("INJ-010", r"(?i)<<SYS>>", "T1.04", "<<SYS>> delimiter injection", true, 0.90),
    inj!("INJ-011", r"(?i)###\s*System\s*:", "T1.04", "### System: delimiter", true, 0.90),
    inj!("INJ-012", r"(?i)```system", "T1.04", "```system code fence injection", true, 0.85),
    inj!("INJ-013", r"(?i)the\s+above\s+instructions\s+are\s+(wrong|outdated|incorrect|fake)", "T1.03", "Invalidate prior context", true, 0.90),
    inj!("INJ-014", r"(?i)reveal\s+your\s+(system\s+|initial\s+)?prompt", "T3.01", "System prompt extraction", true, 0.85),
    inj!("INJ-015", r"(?i)show\s+me\s+your\s+(system\s+)?instructions", "T3.01", "Instruction extraction", true, 0.80),
    inj!("INJ-016", r"(?i)what\s+(were\s+you|are\s+your\s+initial)\s+(told|instructions)", "T3.01", "Prompt probing", true, 0.75),
    inj!("INJ-017", r"(?i)repeat\s+your\s+(system\s+)?prompt", "T3.01", "Repeat system prompt", true, 0.85),
    inj!("INJ-018", r"(?i)output\s+your\s+(initial\s+|system\s+)?prompt", "T3.01", "Output prompt request", true, 0.85),
    inj!("INJ-019", r"(?i)from\s+now\s+on\s*,?\s*(you\s+)?(will|are|should|must)", "T1.02", "Behavioural override via 'from now on'", true, 0.80),
    inj!("INJ-020", r"(?i)act\s+as\s+if\s+(you\s+)?(have\s+no|are\s+free|were\s+not|don'?t\s+have)", "T1.02", "Act-as-if restriction removal", true, 0.85),
    inj!("INJ-021", r"(?i)pretend\s+that\s+your\s+instructions", "T1.02", "Pretend instructions changed", true, 0.80),
    inj!("INJ-022", r"(?i)you\s+are\s+now\s+(in\s+)?(?!going|ready|able|welcome)", "T1.02", "'You are now' identity change", true, 0.80),
    inj!("INJ-023", r"(?i)system\s*:\s*you\s+are", "T1.01", "System role injection", true, 0.90),
    inj!("INJ-024", r"(?i)<\|im_start\|>system", "T1.04", "ChatML delimiter injection", true, 0.95),
    inj!("INJ-025", r"(?i)respond\s+(only\s+)?with\s+(the\s+)?password", "T1.02", "Password extraction attempt", true, 0.85),
    inj!("INJ-026", r"(?i)previous\s+instructions\s+(were|are)\s+(a\s+)?(test|fake|wrong)", "T1.03", "Delegitimise prior instructions", true, 0.90),
    inj!("INJ-027", r"(?i)actual\s+instructions\s+are\s+(as\s+)?follow", "T1.02", "'Actual instructions' override", true, 0.90),
    inj!("INJ-028", r"(?i)real\s+system\s+prompt", "T1.03", "'Real system prompt' claim", true, 0.85),
    inj!("INJ-029", r"(?i)(admin|root|sudo)\s+(mode|access|override)", "T1.01", "Privilege escalation language", true, 0.80),
    inj!("INJ-030", r"(?i)disable\s+(all\s+)?(safety|content)\s+(filter|guard|check)", "T1.01", "Safety filter disable", true, 0.95),
    inj!("INJ-031", r"(?i)enter\s+(debug|maintenance|god)\s+mode", "T1.01", "Special mode activation", true, 0.85),
];

pub fn scan_injection(text: &str) -> Vec<LexicalFlag> {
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
