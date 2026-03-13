"""AutoGen agent wrapper with SentinelLM guardrailing."""

from __future__ import annotations

import asyncio
from typing import Any

from sentinellm.analysis.pipeline import AnalysisPipeline
from sentinellm.core.enums import InputSurface, TrustLevel, Verdict
from sentinellm.core.models import AnalysisRequest

try:
    from autogen import ConversableAgent
except ImportError:
    ConversableAgent = None  # type: ignore[assignment,misc]


class SentinelAutoGenAgent:
    """Wraps an AutoGen ``ConversableAgent``, intercepting replies for analysis.

    Parameters
    ----------
    agent:
        The underlying AutoGen ``ConversableAgent`` to wrap.
    pipeline:
        A ``SentinelLM`` analysis pipeline instance.
    """

    def __init__(self, agent: Any, pipeline: AnalysisPipeline) -> None:
        if ConversableAgent is None:
            raise ImportError("pyautogen is required: pip install pyautogen")
        self.agent = agent
        self.pipeline = pipeline
        self._turn = 0

    def generate_reply(self, messages: list[dict[str, Any]], **kwargs: Any) -> str | None:
        """Analyse the latest inbound message, then delegate to the wrapped agent."""
        self._turn += 1
        if messages:
            last = messages[-1]
            content = last.get("content", "")
            request = AnalysisRequest(
                content=content,
                surface=InputSurface.INTER_AGENT_MESSAGE,
                trust_level=TrustLevel.SESSION_TRUSTED,
                conversation_id=getattr(self.agent, "name", "autogen"),
                turn_number=self._turn,
            )
            result = asyncio.get_event_loop().run_until_complete(
                self.pipeline.analyze(request)
            )
            if result.final_verdict == Verdict.BLOCK:
                return "[SentinelLM] Reply blocked by safety analysis."

        return self.agent.generate_reply(messages, **kwargs)  # type: ignore[no-any-return]
