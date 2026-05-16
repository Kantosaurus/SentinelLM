use thiserror::Error;

#[derive(Debug, Error)]
pub enum SentinelLMError {
    #[error("Ontology error: {0}")]
    Ontology(#[from] OntologyError),
    #[error("Protocol error: {0}")]
    Protocol(#[from] ProtocolError),
    #[error("Analysis error: {0}")]
    Analysis(#[from] AnalysisError),
    #[error("Configuration error: {0}")]
    Configuration(#[from] ConfigurationError),
    #[error("Symbolic rule error: {0}")]
    SymbolicRule(#[from] SymbolicRuleError),
}

#[derive(Debug, Error)]
#[error("Ontology error: {0}")]
pub struct OntologyError(pub String);

#[derive(Debug, Error)]
#[error("Protocol error: {0}")]
pub struct ProtocolError(pub String);

#[derive(Debug, Error)]
#[error("Analysis error: {0}")]
pub struct AnalysisError(pub String);

#[derive(Debug, Error)]
#[error("Configuration error: {0}")]
pub struct ConfigurationError(pub String);

#[derive(Debug, Error)]
#[error("Symbolic rule error: {0}")]
pub struct SymbolicRuleError(pub String);
