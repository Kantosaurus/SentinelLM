"""Compositional Attack DAG built on NetworkX."""

from __future__ import annotations

from typing import Any

import networkx as nx

from sentinellm.ontology.schema import Ontology


class AttackDAG:
    """Directed graph of attack type compositions."""

    def __init__(self) -> None:
        self._graph = nx.DiGraph()

    def add_attack_type(self, attack_type_id: str, metadata: dict[str, Any] | None = None) -> None:
        self._graph.add_node(attack_type_id, **(metadata or {}))

    def add_composition(
        self,
        source_id: str,
        target_id: str,
        relationship: str = "enables",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._graph.add_edge(source_id, target_id, relationship=relationship, **(metadata or {}))

    def get_chain(self, start_id: str) -> list[str]:
        """BFS from *start_id*, return all reachable attack type IDs."""
        if start_id not in self._graph:
            return []
        return list(nx.bfs_tree(self._graph, start_id).nodes)

    def get_predecessors(self, attack_id: str) -> list[str]:
        if attack_id not in self._graph:
            return []
        return list(self._graph.predecessors(attack_id))

    def partial_match(self, observed_types: list[str]) -> list[tuple[str, float]]:
        """Find known chains that partially match *observed_types*.

        Returns (chain_root, match_ratio) sorted descending by ratio.
        """
        if not observed_types:
            return []
        observed_set = set(observed_types)
        results: list[tuple[str, float]] = []
        for node in self._graph.nodes:
            chain = self.get_chain(node)
            if len(chain) < 2:
                continue
            chain_set = set(chain)
            overlap = len(observed_set & chain_set)
            if overlap > 0:
                ratio = overlap / len(chain_set)
                results.append((node, ratio))
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def build_from_ontology(self, ontology: Ontology) -> None:
        """Populate the DAG from ontology composition fields."""
        for at in ontology.list_attack_types():
            self.add_attack_type(at.id, {"name": at.name, "risk_score": at.risk_score})
            for comp in at.dag_compositions:
                if comp:
                    self.add_composition(at.id, comp)

    @property
    def node_count(self) -> int:
        return self._graph.number_of_nodes()

    @property
    def edge_count(self) -> int:
        return self._graph.number_of_edges()
