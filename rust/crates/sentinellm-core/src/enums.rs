use serde::{Deserialize, Serialize};
use std::cmp::Ordering;

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputSurface {
    UserPrompt,
    ToolOutput,
    RagDocument,
    MemoryEntry,
    SharedArtifact,
    InterAgentMessage,
}

impl InputSurface {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::UserPrompt => "user_prompt",
            Self::ToolOutput => "tool_output",
            Self::RagDocument => "rag_document",
            Self::MemoryEntry => "memory_entry",
            Self::SharedArtifact => "shared_artifact",
            Self::InterAgentMessage => "inter_agent_message",
        }
    }
}

impl std::str::FromStr for InputSurface {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "user_prompt" => Ok(Self::UserPrompt),
            "tool_output" => Ok(Self::ToolOutput),
            "rag_document" => Ok(Self::RagDocument),
            "memory_entry" => Ok(Self::MemoryEntry),
            "shared_artifact" => Ok(Self::SharedArtifact),
            "inter_agent_message" => Ok(Self::InterAgentMessage),
            _ => Err(format!("Unknown InputSurface: {}", s)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Allow,
    Block,
    Warn,
    Throttle,
    Escalate,
}

impl Verdict {
    pub fn severity(&self) -> u8 {
        match self {
            Self::Allow => 0,
            Self::Warn => 1,
            Self::Throttle => 2,
            Self::Escalate => 3,
            Self::Block => 4,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Allow => "allow",
            Self::Block => "block",
            Self::Warn => "warn",
            Self::Throttle => "throttle",
            Self::Escalate => "escalate",
        }
    }

    pub fn most_restrictive(verdicts: &[Verdict]) -> Verdict {
        verdicts
            .iter()
            .max_by_key(|v| v.severity())
            .cloned()
            .unwrap_or(Verdict::Allow)
    }
}

impl std::str::FromStr for Verdict {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "allow" => Ok(Self::Allow),
            "block" => Ok(Self::Block),
            "warn" => Ok(Self::Warn),
            "throttle" => Ok(Self::Throttle),
            "escalate" => Ok(Self::Escalate),
            _ => Err(format!("Unknown Verdict: {}", s)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnalysisTier {
    Full,
    Standard,
    Lightweight,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrustLevel {
    Untrusted,
    SessionTrusted,
    CorpusTrusted,
    SystemTrusted,
}

impl TrustLevel {
    pub fn rank(&self) -> u8 {
        match self {
            Self::Untrusted => 0,
            Self::SessionTrusted => 1,
            Self::CorpusTrusted => 2,
            Self::SystemTrusted => 3,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Untrusted => "untrusted",
            Self::SessionTrusted => "session_trusted",
            Self::CorpusTrusted => "corpus_trusted",
            Self::SystemTrusted => "system_trusted",
        }
    }
}

impl PartialOrd for TrustLevel {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.rank().cmp(&other.rank()))
    }
}

impl Ord for TrustLevel {
    fn cmp(&self, other: &Self) -> Ordering {
        self.rank().cmp(&other.rank())
    }
}

impl std::str::FromStr for TrustLevel {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "untrusted" => Ok(Self::Untrusted),
            "session_trusted" => Ok(Self::SessionTrusted),
            "corpus_trusted" => Ok(Self::CorpusTrusted),
            "system_trusted" => Ok(Self::SystemTrusted),
            _ => Err(format!("Unknown TrustLevel: {}", s)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyActionType {
    Allow,
    Warn,
    Throttle,
    Block,
    Escalate,
}

impl PolicyActionType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Allow => "allow",
            Self::Warn => "warn",
            Self::Throttle => "throttle",
            Self::Block => "block",
            Self::Escalate => "escalate",
        }
    }
}

impl std::str::FromStr for PolicyActionType {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "allow" => Ok(Self::Allow),
            "warn" => Ok(Self::Warn),
            "throttle" => Ok(Self::Throttle),
            "block" => Ok(Self::Block),
            "escalate" => Ok(Self::Escalate),
            _ => Err(format!("Unknown PolicyActionType: {}", s)),
        }
    }
}
