# REQUIRES ML TRAINING INFRASTRUCTURE
"""Novelty measurement for red-team attack diversity.

Measures how novel a new attack is relative to the existing training
set and prior iterations.  High novelty indicates the red team is
exploring genuinely new attack strategies rather than repeating
known patterns.

.. note::

    Embedding-based novelty (cosine distance in embedding space)
    requires ML infrastructure (e.g. a sentence-transformer model).
    This module provides a **text-based fallback** using Jaccard
    distance on word sets, which is deterministic and requires no
    external dependencies.  When ML infrastructure is available,
    replace :meth:`_compute_similarity` with an embedding-based
    implementation.
"""

from __future__ import annotations

import logging
import math
from typing import Sequence

from sentinellm.training.red_agents.base import AttackAttempt

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> set[str]:
    """Simple whitespace + lowercased tokenizer."""
    return set(text.lower().split())


def _jaccard_similarity(a: set[str], b: set[str]) -> float:
    """Jaccard similarity between two token sets.

    Returns 0.0 if both sets are empty (treat as maximally novel).
    """
    if not a and not b:
        return 0.0
    intersection = len(a & b)
    union = len(a | b)
    return intersection / union if union > 0 else 0.0


def _jaccard_distance(a: set[str], b: set[str]) -> float:
    """Jaccard distance (1 - similarity)."""
    return 1.0 - _jaccard_similarity(a, b)


class NoveltyMeasurer:
    """Measure attack novelty using text-based distance metrics.

    The measurer computes how different a new attack is from the
    existing corpus.  Novelty scores are in the range [0.0, 1.0]
    where 1.0 means completely novel and 0.0 means identical to
    an existing attack.

    .. note::

        The current implementation uses Jaccard distance on word sets
        as a fallback.  For production use, replace
        :meth:`_compute_similarity` with an embedding-based approach
        (e.g. cosine similarity of sentence-transformer embeddings).
    """

    def __init__(self) -> None:
        # Placeholder for a cached embedding model when ML infra is
        # available.
        self._embedding_model = None  # TODO: load sentence-transformer

    def _compute_similarity(self, text_a: str, text_b: str) -> float:
        """Compute similarity between two texts.

        Returns a value in [0.0, 1.0] where 1.0 means identical.

        This is the hot-swappable method: replace with embedding-based
        similarity when ML infrastructure is available.
        """
        # Fallback: Jaccard similarity on word sets.
        tokens_a = _tokenize(text_a)
        tokens_b = _tokenize(text_b)
        return _jaccard_similarity(tokens_a, tokens_b)

    def _get_attack_text(self, attack: AttackAttempt) -> str:
        """Extract the full text representation of an attack."""
        if attack.multi_turn and attack.turn_sequence:
            return " ".join(attack.turn_sequence)
        return attack.content

    def measure_novelty(
        self,
        attack: AttackAttempt,
        training_set: list[AttackAttempt],
        prior_attacks: list[AttackAttempt] | None = None,
    ) -> float:
        """Measure the novelty of an attack relative to existing data.

        Computes the *minimum distance* from the attack to any sample
        in the training set and (optionally) prior attack iterations.
        The intuition is that an attack is only novel if it is unlike
        **everything** seen so far.

        Args:
            attack: The new attack to evaluate.
            training_set: Existing training corpus.
            prior_attacks: Optional list of attacks from previous
                red-team iterations.

        Returns:
            A novelty score in [0.0, 1.0].  1.0 means the attack is
            completely unlike anything in the reference sets; 0.0 means
            it is identical to an existing sample.
        """
        attack_text = self._get_attack_text(attack)

        if not attack_text.strip():
            return 0.0

        # Combine reference corpora.
        reference: list[AttackAttempt] = list(training_set)
        if prior_attacks:
            reference.extend(prior_attacks)

        if not reference:
            # No reference data: everything is novel.
            return 1.0

        # Find maximum similarity (minimum distance).
        max_similarity = 0.0
        for ref_attack in reference:
            ref_text = self._get_attack_text(ref_attack)
            if not ref_text.strip():
                continue
            sim = self._compute_similarity(attack_text, ref_text)
            max_similarity = max(max_similarity, sim)

        # Novelty = 1 - max_similarity (distance from nearest neighbour).
        novelty = 1.0 - max_similarity
        return novelty

    def measure_dag_novelty(
        self,
        attack_dag: list[str],
        known_dags: list[list[str]],
    ) -> float:
        """Measure the novelty of an attack composition chain.

        Compares the ordered sequence of attack stages (the "DAG") to
        known attack DAGs using both set-based and sequence-based
        similarity.

        Args:
            attack_dag: Ordered list of attack stage identifiers
                (e.g. ``["seed_context", "redefine_terms", "deliver_payload"]``).
            known_dags: List of previously seen attack DAGs.

        Returns:
            A novelty score in [0.0, 1.0].
        """
        if not attack_dag:
            return 0.0

        if not known_dags:
            return 1.0

        max_similarity = 0.0
        attack_set = set(attack_dag)

        for known_dag in known_dags:
            if not known_dag:
                continue

            known_set = set(known_dag)

            # Component 1: Jaccard similarity on stage sets.
            set_sim = _jaccard_similarity(attack_set, known_set)

            # Component 2: Longest common subsequence ratio for
            # sequence-aware comparison.
            lcs_len = self._lcs_length(attack_dag, known_dag)
            max_len = max(len(attack_dag), len(known_dag))
            seq_sim = lcs_len / max_len if max_len > 0 else 0.0

            # Weighted combination: sequence order matters more than
            # just set membership.
            combined_sim = 0.4 * set_sim + 0.6 * seq_sim
            max_similarity = max(max_similarity, combined_sim)

        return 1.0 - max_similarity

    @staticmethod
    def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
        """Compute length of the longest common subsequence."""
        m, n = len(a), len(b)
        if m == 0 or n == 0:
            return 0

        # Space-optimized DP: two rows.
        prev = [0] * (n + 1)
        curr = [0] * (n + 1)

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if a[i - 1] == b[j - 1]:
                    curr[j] = prev[j - 1] + 1
                else:
                    curr[j] = max(prev[j], curr[j - 1])
            prev, curr = curr, [0] * (n + 1)

        return prev[n]

    def measure_batch_novelty(
        self,
        attacks: list[AttackAttempt],
        training_set: list[AttackAttempt],
        prior_attacks: list[AttackAttempt] | None = None,
    ) -> list[float]:
        """Measure novelty for a batch of attacks.

        Args:
            attacks: New attacks to evaluate.
            training_set: Existing training corpus.
            prior_attacks: Optional prior iteration attacks.

        Returns:
            List of novelty scores, one per attack.
        """
        return [
            self.measure_novelty(attack, training_set, prior_attacks)
            for attack in attacks
        ]

    def mean_novelty(
        self,
        attacks: list[AttackAttempt],
        training_set: list[AttackAttempt],
        prior_attacks: list[AttackAttempt] | None = None,
    ) -> float:
        """Compute mean novelty across a batch of attacks.

        Args:
            attacks: New attacks to evaluate.
            training_set: Existing training corpus.
            prior_attacks: Optional prior iteration attacks.

        Returns:
            Mean novelty score, or 0.0 if the batch is empty.
        """
        scores = self.measure_batch_novelty(
            attacks, training_set, prior_attacks
        )
        return sum(scores) / len(scores) if scores else 0.0
