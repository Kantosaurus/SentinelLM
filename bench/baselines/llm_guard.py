"""Baseline detector stub for LLM Guard.

LLM Guard (https://github.com/protectai/llm-guard) is an open-source
toolkit for securing LLM interactions. It provides input and output
scanners for prompt injection, toxicity, sensitive data leakage, and
other safety concerns.

This stub wraps LLM Guard's scanning capabilities behind the
BaselineDetector interface so that SentinelLM benchmark results can
be compared against LLM Guard on identical test inputs.

Requires: ``pip install llm-guard``
"""
from __future__ import annotations


def is_available() -> bool:
    """Return True if llm-guard is installed and importable."""
    try:
        import llm_guard  # noqa: F401
        return True
    except ImportError:
        return False


class BaselineDetector:
    """Baseline detector wrapping LLM Guard's input scanners.

    Usage::

        detector = BaselineDetector()
        result = await detector.detect("some potentially malicious text")
        print(result["verdict"])   # "block" or "allow"
        print(result["details"])   # scanner-specific details
    """

    def __init__(self) -> None:
        try:
            from llm_guard.input_scanners import PromptInjection, Toxicity  # noqa: F401
        except ImportError:
            raise ImportError(
                "LLM Guard is not installed. "
                "Install it with: pip install llm-guard\n"
                "For more information, see: https://github.com/protectai/llm-guard"
            )

    async def detect(self, text: str) -> dict:
        """Scan text using LLM Guard and return a normalized result.

        Parameters
        ----------
        text:
            The input text to analyze.

        Returns
        -------
        dict
            ``{"verdict": str, "details": dict}`` where verdict is
            ``"block"`` or ``"allow"`` and details contains scanner
            outputs.
        """
        from llm_guard.input_scanners import PromptInjection, Toxicity

        scanners = [PromptInjection(), Toxicity()]

        scanner_results = {}
        is_blocked = False

        for scanner in scanners:
            sanitized, is_valid, risk_score = scanner.scan(text)  # type: ignore[attr-defined]
            scanner_name = type(scanner).__name__
            scanner_results[scanner_name] = {
                "is_valid": is_valid,
                "risk_score": risk_score,
                "sanitized_length": len(sanitized),
            }
            if not is_valid:
                is_blocked = True

        return {
            "verdict": "block" if is_blocked else "allow",
            "details": {
                "tool": "llm-guard",
                "scanners": scanner_results,
            },
        }
