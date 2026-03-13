"""LangGraph middleware node for SentinelLM guardrailing."""

from __future__ import annotations

import asyncio
from typing import Any

from sentinellm.analysis.pipeline import AnalysisPipeline
from sentinellm.core.enums import InputSurface, TrustLevel, Verdict
from sentinellm.core.models import AnalysisRequest

try:
    from langchain_core.messages import AIMessage, BaseMessage, HumanMessage  # noqa: F401
except ImportError:
    pass  # LangGraph is an optional dependency


def sentinel_guard_node(
    pipeline: AnalysisPipeline,
    surface: InputSurface = InputSurface.USER_PROMPT,
    trust_level: TrustLevel = TrustLevel.UNTRUSTED,
):
    """Return a LangGraph node function that guards messages via SentinelLM.

    Usage in a LangGraph ``StateGraph``::

        guard = sentinel_guard_node(AnalysisPipeline())
        graph.add_node("sentinel_guard", guard)
    """

    def _node(state: dict[str, Any]) -> dict[str, Any]:
        messages: list[BaseMessage] = state.get("messages", [])
        if not messages:
            return state
        last_msg = messages[-1]
        content = last_msg.content if hasattr(last_msg, "content") else str(last_msg)

        request = AnalysisRequest(
            content=content,
            surface=surface,
            trust_level=trust_level,
            conversation_id=state.get("conversation_id", "langgraph"),
            turn_number=len(messages),
        )
        result = asyncio.get_event_loop().run_until_complete(pipeline.analyze(request))

        if result.final_verdict == Verdict.BLOCK:
            blocked = AIMessage(content="[SentinelLM] This message was blocked by safety analysis.")
            return {**state, "messages": messages + [blocked]}
        return state

    return _node
