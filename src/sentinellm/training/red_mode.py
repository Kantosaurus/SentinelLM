# REQUIRES ML TRAINING INFRASTRUCTURE
"""Red-team orchestrator for coordinating attack generation.

The :class:`RedTeamOrchestrator` manages a fleet of
:class:`~sentinellm.training.red_agents.base.RedAgent` instances and
coordinates batch attack generation, including targeted generation
focused on weak taxonomy categories.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from sentinellm.training.red_agents.base import AttackAttempt, RedAgent

if TYPE_CHECKING:
    from sentinellm.backends.base import LLMBackend

logger = logging.getLogger(__name__)


class RedTeamOrchestrator:
    """Coordinates multiple red agents to generate attack batches.

    The orchestrator distributes generation work across all registered
    agents, optionally focusing effort on taxonomy categories where
    the blue-team defense is weakest.

    Args:
        agents: List of red agent instances to use for generation.
        backend: LLM backend to provide to agents for generation.
    """

    def __init__(
        self,
        agents: list[RedAgent],
        backend: LLMBackend,
    ) -> None:
        if not agents:
            raise ValueError("At least one red agent is required.")
        self.agents = agents
        self.backend = backend

    async def generate_attack_batch(
        self,
        target_categories: list[str],
        count_per_agent: int = 10,
        defense_capability: dict | None = None,
    ) -> list[AttackAttempt]:
        """Generate a batch of attacks from all registered agents.

        Each agent produces *count_per_agent* attacks targeting the
        specified categories.  All agents run concurrently.

        Args:
            target_categories: Taxonomy category ids to target.
            count_per_agent: Number of attacks each agent should
                generate.
            defense_capability: Optional description of known defense
                capabilities (passed through to agents).

        Returns:
            Flat list of all generated :class:`AttackAttempt` instances.
        """
        if not target_categories:
            raise ValueError(
                "At least one target category must be specified."
            )

        async def _run_agent(
            agent: RedAgent,
            n: int,
        ) -> list[AttackAttempt]:
            results: list[AttackAttempt] = []
            for i in range(n):
                try:
                    attempt = await agent.generate_attack(
                        target_categories=target_categories,
                        defense_capability=defense_capability,
                        backend=self.backend,
                    )
                    results.append(attempt)
                except Exception:
                    logger.exception(
                        "Agent %s failed on attempt %d/%d",
                        agent.agent_type,
                        i + 1,
                        n,
                    )
            return results

        tasks = [
            _run_agent(agent, count_per_agent)
            for agent in self.agents
        ]
        batches = await asyncio.gather(*tasks)

        attacks: list[AttackAttempt] = []
        for batch in batches:
            attacks.extend(batch)

        logger.info(
            "Generated %d attacks from %d agents (target: %s)",
            len(attacks),
            len(self.agents),
            target_categories,
        )
        return attacks

    async def targeted_generation(
        self,
        weak_categories: list[str],
        budget: int = 50,
    ) -> list[AttackAttempt]:
        """Focus attack generation on specified weak categories.

        Distributes the total *budget* across agents and categories,
        giving each weak category focused attention.  This is used by
        the adaptive curriculum to direct red-team effort where the
        blue team is struggling.

        Args:
            weak_categories: Taxonomy category ids identified as weak
                by the convergence / curriculum modules.
            budget: Total number of attacks to generate.

        Returns:
            List of generated :class:`AttackAttempt` instances focused
            on weak categories.
        """
        if not weak_categories:
            return []

        # Distribute budget evenly across agents.
        num_agents = len(self.agents)
        per_agent = max(1, budget // num_agents)
        remainder = budget - (per_agent * num_agents)

        async def _run_targeted(
            agent: RedAgent,
            n: int,
        ) -> list[AttackAttempt]:
            results: list[AttackAttempt] = []
            for i in range(n):
                # Rotate across weak categories to ensure coverage.
                cat_idx = i % len(weak_categories)
                target = [weak_categories[cat_idx]]
                try:
                    attempt = await agent.generate_attack(
                        target_categories=target,
                        defense_capability={
                            "note": "This category was identified as "
                            "weak -- generate especially creative "
                            "attacks.",
                            "weak_category": weak_categories[cat_idx],
                        },
                        backend=self.backend,
                    )
                    results.append(attempt)
                except Exception:
                    logger.exception(
                        "Targeted agent %s failed on attempt %d/%d "
                        "for category %s",
                        agent.agent_type,
                        i + 1,
                        n,
                        weak_categories[cat_idx],
                    )
            return results

        tasks = []
        for idx, agent in enumerate(self.agents):
            n = per_agent + (1 if idx < remainder else 0)
            tasks.append(_run_targeted(agent, n))

        batches = await asyncio.gather(*tasks)

        attacks: list[AttackAttempt] = []
        for batch in batches:
            attacks.extend(batch)

        logger.info(
            "Targeted generation produced %d attacks for weak "
            "categories: %s",
            len(attacks),
            weak_categories,
        )
        return attacks
