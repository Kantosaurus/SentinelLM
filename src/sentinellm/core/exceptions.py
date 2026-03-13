"""Exception hierarchy for SentinelLM."""


class SentinelLMError(Exception):
    """Base exception for all SentinelLM errors."""


class OntologyError(SentinelLMError):
    """Error loading or querying the attack ontology."""


class ProtocolError(SentinelLMError):
    """Error in the ASP wire protocol."""


class AnalysisError(SentinelLMError):
    """Error during analysis pipeline execution."""


class ConfigurationError(SentinelLMError):
    """Invalid configuration."""


class SymbolicRuleError(SentinelLMError):
    """Error evaluating a symbolic rule."""
