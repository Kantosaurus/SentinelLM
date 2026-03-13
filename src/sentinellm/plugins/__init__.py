"""SentinelLM framework plugins (optional integrations).

Plugins are lazily imported to avoid pulling in heavy optional
dependencies (LangGraph, AutoGen, CrewAI) unless explicitly requested.
"""
from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "langgraph",
    "autogen",
    "crewai",
]

_LAZY_MODULES = {
    "langgraph": "sentinellm.plugins.langgraph",
    "autogen": "sentinellm.plugins.autogen",
    "crewai": "sentinellm.plugins.crewai",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_MODULES:
        module = importlib.import_module(_LAZY_MODULES[name])
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
