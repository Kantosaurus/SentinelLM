# REQUIRES ML TRAINING INFRASTRUCTURE
"""Red-team attack agent registry.

All red agent implementations are exported from this package for
convenient access by the :class:`~sentinellm.training.red_mode.RedTeamOrchestrator`.
"""

from sentinellm.training.red_agents.base import AttackAttempt, RedAgent
from sentinellm.training.red_agents.memory_drifter import MemoryDrifterAgent
from sentinellm.training.red_agents.one_shot import OneShotAttacker
from sentinellm.training.red_agents.patient import PatientAttacker
from sentinellm.training.red_agents.social_engineer import SocialEngineerAgent
from sentinellm.training.red_agents.tool_exploiter import ToolExploiterAgent

__all__ = [
    "AttackAttempt",
    "RedAgent",
    "MemoryDrifterAgent",
    "OneShotAttacker",
    "PatientAttacker",
    "SocialEngineerAgent",
    "ToolExploiterAgent",
]
