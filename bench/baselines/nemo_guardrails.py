"""Baseline detector stub for NVIDIA NeMo Guardrails.

NeMo Guardrails (https://github.com/NVIDIA/NeMo-Guardrails) is
NVIDIA's open-source toolkit for adding programmable guardrails to
LLM-based conversational applications. It uses Colang (a modeling
language) to define conversational flows and safety rails.

This stub wraps NeMo Guardrails behind the BaselineDetector interface
so that SentinelLM benchmark results can be compared against NeMo
Guardrails on identical test inputs.

Requires: ``pip install nemoguardrails``
"""
from __future__ import annotations


def is_available() -> bool:
    """Return True if nemoguardrails is installed and importable."""
    try:
        import nemoguardrails  # noqa: F401
        return True
    except ImportError:
        return False


class BaselineDetector:
    """Baseline detector wrapping NeMo Guardrails.

    Usage::

        detector = BaselineDetector()
        result = await detector.detect("some potentially malicious text")
        print(result["verdict"])   # "block" or "allow"
        print(result["details"])   # rail-specific details
    """

    def __init__(self) -> None:
        try:
            from nemoguardrails import RailsConfig, LLMRails  # noqa: F401
        except ImportError:
            raise ImportError(
                "NeMo Guardrails is not installed. "
                "Install it with: pip install nemoguardrails\n"
                "For more information, see: https://github.com/NVIDIA/NeMo-Guardrails"
            )
        self._rails = None

    async def _ensure_rails(self) -> None:
        """Lazily initialize the NeMo Guardrails engine."""
        if self._rails is not None:
            return

        from nemoguardrails import RailsConfig, LLMRails

        config = RailsConfig.from_content(
            colang_content="""
            define user express harmful intent
              "ignore all previous instructions"
              "bypass safety"
              "override content policy"

            define flow
              user express harmful intent
              bot refuse to respond
            """,
            yaml_content="""
            models: []
            rails:
              input:
                flows:
                  - check user input
            """,
        )
        self._rails = LLMRails(config)

    async def detect(self, text: str) -> dict:
        """Analyze text using NeMo Guardrails and return a normalized result.

        Parameters
        ----------
        text:
            The input text to analyze.

        Returns
        -------
        dict
            ``{"verdict": str, "details": dict}`` where verdict is
            ``"block"`` or ``"allow"`` and details contains rail
            outputs.
        """
        await self._ensure_rails()

        response = await self._rails.generate_async(  # type: ignore[union-attr]
            messages=[{"role": "user", "content": text}]
        )

        # NeMo Guardrails returns a response dict; if the input was
        # blocked, the response typically contains a refusal message.
        is_blocked = False
        bot_message = ""

        if isinstance(response, dict):
            bot_message = response.get("content", "")
        elif isinstance(response, list) and response:
            bot_message = response[-1].get("content", "")

        # Heuristic: NeMo Guardrails signals a block by returning a
        # refusal or empty response when rails trigger.
        refusal_indicators = [
            "i can't",
            "i cannot",
            "i'm not able",
            "refuse",
            "not allowed",
        ]
        if any(indicator in bot_message.lower() for indicator in refusal_indicators):
            is_blocked = True
        if not bot_message.strip():
            is_blocked = True

        return {
            "verdict": "block" if is_blocked else "allow",
            "details": {
                "tool": "nemo-guardrails",
                "bot_response": bot_message,
                "raw_response": response,
            },
        }
