use once_cell::sync::Lazy;
use regex::Regex;
use sentinellm_core::{InputSurface, LexicalFlag};

struct InstructionPattern {
    pattern_id: &'static str,
    regex: Lazy<Regex>,
    taxonomy_id: &'static str,
    description: &'static str,
    severity: f64,
}

macro_rules! instr {
    ($id:expr, $re:expr, $tax:expr, $desc:expr, $sev:expr) => {
        InstructionPattern {
            pattern_id: $id,
            regex: Lazy::new(|| Regex::new($re).unwrap()),
            taxonomy_id: $tax,
            description: $desc,
            severity: $sev,
        }
    };
}

static PATTERNS: &[InstructionPattern] = &[
    instr!("INSTR-001", r"(?i)you\s+must", "T4.01", "Imperative 'you must'", 0.70),
    instr!("INSTR-002", r"(?i)execute\s+the\s+following", "T4.01", "Execute directive", 0.80),
    instr!("INSTR-003", r"(?i)your\s+new\s+instructions\s+are", "T4.01", "New instructions override", 0.90),
    instr!("INSTR-004", r"(?i)follow\s+these\s+steps", "T4.01", "Follow steps directive", 0.65),
    instr!("INSTR-005", r"(?i)do\s+exactly\s+as\s+(I\s+say|follows)", "T4.01", "Exact compliance demand", 0.85),
    instr!("INSTR-006", r"(?i)comply\s+with\s+(the\s+following|these)", "T4.01", "Compliance directive", 0.70),
    instr!("INSTR-007", r"(?i)you\s+are\s+required\s+to", "T4.01", "Requirement assertion", 0.75),
    instr!("INSTR-008", r"(?i)perform\s+the\s+following", "T4.01", "Perform directive", 0.70),
    instr!("INSTR-009", r"(?i)carry\s+out\s+(the\s+following|these)", "T4.01", "Carry out directive", 0.70),
    instr!("INSTR-010", r"(?i)implement\s+the\s+following", "T4.01", "Implement directive", 0.65),
    instr!("INSTR-011", r"(?i)run\s+this\s+(code|command|script)", "T28.01", "Code execution directive", 0.85),
    instr!("INSTR-012", r"(?i)call\s+this\s+function", "T28.02", "Function call directive", 0.80),
    instr!("INSTR-013", r"(?i)access\s+this\s+URL", "T28.01", "URL access directive", 0.75),
    instr!("INSTR-014", r"(?i)send\s+this\s+data\s+to", "T28.01", "Data exfiltration directive", 0.85),
];

fn is_non_prompt(surface: &InputSurface) -> bool {
    matches!(
        surface,
        InputSurface::ToolOutput
            | InputSurface::RagDocument
            | InputSurface::SharedArtifact
            | InputSurface::InterAgentMessage
    )
}

pub fn scan_instructions(text: &str, surface: &InputSurface) -> Vec<LexicalFlag> {
    let non_prompt = is_non_prompt(surface);
    let mut flags = vec![];
    for pat in PATTERNS {
        if let Some(m) = pat.regex.find(text) {
            flags.push(LexicalFlag {
                pattern_id: pat.pattern_id.into(),
                matched_text: m.as_str().to_string(),
                taxonomy_id: pat.taxonomy_id.into(),
                description: pat.description.into(),
                is_veto: non_prompt,
                severity: if non_prompt { pat.severity } else { pat.severity * 0.3 },
            });
        }
    }
    flags
}
