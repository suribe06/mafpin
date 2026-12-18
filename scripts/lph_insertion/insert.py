"""Insertion methods with a shared edge budget."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd

from networks.communities.lph import compute_local_pluralistic_homophily_hv
from networks.network_io import directed_to_undirected, load_as_networkx

# Insertion LPH-CS uses Eq. 2 h_v (column lph_hv), not boundary h̃v.
LPH_COLUMN = "lph_hv"


@dataclass
class NetworkView:
    directed: nx.DiGraph
    undirected: nx.Graph
    membership: dict[int, set[int]]
    hv: dict[int, float]
    members: dict[int, list[int]]
    budget: int
    hv_median: float

    # Back-compat aliases used by older tests / callers.
    @property
    def htilde(self) -> dict[int, float]:
        return self.hv

    @property
    def htilde_median(self) -> float:
        return self.hv_median


def load_view(network_file, communities_file) -> NetworkView:
    directed, _ = load_as_networkx(network_file)
    undirected = directed_to_undirected(directed, method="union")
    frame = pd.read_csv(communities_file).set_index("UserId")
    membership: dict[int, set[int]] = {}
    hv: dict[int, float] = {}
    for user, row in frame.iterrows():
        user = int(user)
        raw = str(row["community_ids"]) if pd.notna(row["community_ids"]) else ""
        membership[user] = {int(p) for p in raw.split(";") if p not in {"", "nan", "None"}}
        if LPH_COLUMN in row.index and pd.notna(row[LPH_COLUMN]):
            hv[user] = float(row[LPH_COLUMN])
    if not hv:
        hv = compute_local_pluralistic_homophily_hv(undirected, membership)
    members: dict[int, list[int]] = {}
    for user, owned in membership.items():
        for community in owned:
            members.setdefault(community, []).append(user)
    degrees = [d for _, d in undirected.degree() if d > 0]
    budget = max(1, int(round(float(np.mean(degrees))))) if degrees else 1
    values = list(hv.values())
    return NetworkView(
        directed=directed,
        undirected=undirected,
        membership=membership,
        hv=hv,
        members=members,
        budget=budget,
        hv_median=float(np.median(values)) if values else 0.0,
    )


def community_affinity(
    seed: dict[int, float],
    ratings: dict[int, dict[int, float]],
    view: NetworkView,
) -> dict[int, float]:
    """q_u(c) ∝ mean centered-cosine of the seed against community members (size prior if empty seed)."""
    if not view.members:
        return {}
    if not seed:
        sizes = {c: len(users) for c, users in view.members.items()}
        total = sum(sizes.values()) or 1
        return {c: n / total for c, n in sizes.items()}

    seed_mean = float(np.mean(list(seed.values())))
    scores: dict[int, float] = {}
    for community, users in view.members.items():
        sims = []
        for other in users:
            items = ratings.get(other, {})
            shared = [i for i in seed if i in items]
            if len(shared) < 1:
                continue
            a = np.array([seed[i] - seed_mean for i in shared])
            other_mean = float(np.mean(list(items.values())))
            b = np.array([items[i] - other_mean for i in shared])
            denom = np.linalg.norm(a) * np.linalg.norm(b)
            if denom == 0:
                continue
            sims.append(float(np.dot(a, b) / denom))
        scores[community] = float(np.mean(sims)) if sims else 0.0
    # Shift to non-negative and normalize.
    floor = min(scores.values()) if scores else 0.0
    shifted = {c: max(0.0, s - floor) + 1e-6 for c, s in scores.items()}
    total = sum(shifted.values())
    return {c: s / total for c, s in shifted.items()}


def _candidates(affinity: dict[int, float], view: NetworkView, user: int, cap: int = 200) -> list[int]:
    ranked = sorted(affinity, key=affinity.get, reverse=True)
    picked: list[int] = []
    seen: set[int] = set()
    for community in ranked:
        for node in view.members.get(community, []):
            if node == user or node in seen:
                continue
            seen.add(node)
            picked.append(node)
            if len(picked) >= cap:
                return picked
    # Fill with remaining graph nodes if needed.
    for node in view.undirected.nodes():
        node = int(node)
        if node == user or node in seen:
            continue
        picked.append(node)
        if len(picked) >= cap:
            break
    return picked


def _taste_score(seed: dict[int, float], ratings: dict[int, dict[int, float]], other: int) -> float:
    if not seed:
        return 0.0
    items = ratings.get(other, {})
    shared = [i for i in seed if i in items]
    if not shared:
        return 0.0
    seed_mean = float(np.mean(list(seed.values())))
    other_mean = float(np.mean(list(items.values())))
    a = np.array([seed[i] - seed_mean for i in shared])
    b = np.array([items[i] - other_mean for i in shared])
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _community_score(affinity: dict[int, float], membership: dict[int, set[int]], other: int) -> float:
    owned = membership.get(other, set())
    if not owned or not affinity:
        return 0.0
    return float(sum(affinity.get(c, 0.0) for c in owned) / len(owned))


def _lph_score(view: NetworkView, user: int, neighbors: list[int]) -> float:
    """How close provisional h_v (Eq. 2) is to the network median after attaching neighbors."""
    if not neighbors:
        return 0.0
    graph = view.undirected.copy()
    graph.add_node(user)
    graph.add_edges_from((user, v) for v in neighbors)
    membership = {n: set(owned) for n, owned in view.membership.items()}
    # Assign user the union of neighbors' communities (provisional membership).
    membership[user] = set().union(*(view.membership.get(v, set()) for v in neighbors))
    hv = compute_local_pluralistic_homophily_hv(graph, membership)
    return -abs(hv.get(user, 0.0) - view.hv_median)


def select_neighbors(
    method: str,
    *,
    user: int,
    seed: dict[int, float],
    ratings: dict[int, dict[int, float]],
    view: NetworkView,
    rng: np.random.Generator,
) -> list[int]:
    budget = view.budget
    affinity = community_affinity(seed, ratings, view)
    candidates = _candidates(affinity, view, user)
    if not candidates:
        return []

    if method == "none":
        return []

    if method == "random":
        take = min(budget, len(candidates))
        return [int(x) for x in rng.choice(candidates, size=take, replace=False)]

    if method == "community":
        scored = sorted(
            candidates,
            key=lambda v: (_community_score(affinity, view.membership, v), _taste_score(seed, ratings, v)),
            reverse=True,
        )
        return scored[:budget]

    if method == "placebo":
        # Same ranking scores as community, then permute identities among the top pool.
        scored = sorted(
            candidates,
            key=lambda v: (_community_score(affinity, view.membership, v), _taste_score(seed, ratings, v)),
            reverse=True,
        )
        pool = scored[: max(budget * 5, budget)]
        if len(pool) <= budget:
            return pool
        return [int(x) for x in rng.choice(pool, size=budget, replace=False)]

    if method == "lph_cs":
        # Greedy mixed objective; LPH term uses the current partial neighborhood.
        chosen: list[int] = []
        remaining = list(candidates)
        for _ in range(min(budget, len(remaining))):
            best_v, best_j = None, -np.inf
            for v in remaining:
                trial = chosen + [v]
                j = (
                    _community_score(affinity, view.membership, v)
                    + _lph_score(view, user, trial)
                    + _taste_score(seed, ratings, v)
                )
                if j > best_j:
                    best_j, best_v = j, v
            if best_v is None:
                break
            chosen.append(best_v)
            remaining.remove(best_v)
        return chosen

    raise ValueError(f"unknown insertion method: {method}")


def apply_edges(view: NetworkView, user: int, neighbors: list[int]) -> nx.Graph:
    graph = view.undirected.copy()
    graph.add_node(user)
    graph.add_edges_from((user, int(v)) for v in neighbors)
    return graph


METHODS = ("none", "random", "community", "lph_cs", "placebo")
