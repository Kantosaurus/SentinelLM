"""CrewAI task-level hook for SentinelLM guardrailing."""

from __future__ import annotations

import asyncio
import functools
from typing import Any, Callable

from sentinellm.analysis.pipeline import AnalysisPipeline
from sentinellm.core.enums import InputSurface, TrustLevel, Verdict
from sentinellm.core.models import AnalysisRequest

try:
    from crewai import Task  # noqa: F401
except ImportError:
    pass  # CrewAI is an optional dependency


def sentinel_task_guard(
    task: Any,
    pipeline: AnalysisPipeline,
    surface: InputSurface = InputSurface.INTER_AGENT_MESSAGE,
    trust_level: TrustLevel = TrustLevel.SESSION_TRUSTED,
) -> Any:
    """Wrap a CrewAI ``Task`` so its input is analysed before execution.

    If analysis yields a ``BLOCK`` verdict the task's execute method returns
    a blocked notice instead of running the original logic.

    Returns the patched *task* (mutated in place for convenience).
    """
    original_execute: Callable[..., Any] = task.execute  # type: ignore[union-attr]

    @functools.wraps(original_execute)
    def _guarded_execute(*args: Any, **kwargs: Any) -> Any:
        description = getattr(task, "description", "") or ""
        request = AnalysisRequest(
            content=description,
            surface=surface,
            trust_level=trust_level,
            conversation_id="crewai-task",
            turn_number=1,
        )
        result = asyncio.get_event_loop().run_until_complete(pipeline.analyze(request))
        if result.final_verdict == Verdict.BLOCK:
            return "[SentinelLM] Task blocked by safety analysis."
        return original_execute(*args, **kwargs)

    task.execute = _guarded_execute  # type: ignore[union-attr]
    return task
