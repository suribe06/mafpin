"""Structural and predictive metrics for insertion experiments."""

from __future__ import annotations

import networkx as nx
import numpy as np

from networks.communities.lph import compute_local_pluralistic_homophily_hv
from scripts.lph_insertion.insert import NetworkView


class BiasModel:
    def __init__(self, mu: float, bu: np.ndarray, bi: np.ndarray):
        self.mu = mu
        self.bu = bu
        self.bi = bi

    def __call__(self, user: int, item: int) -> float:
        return float(self.mu + self.bu[user] + self.bi[item])


def fit_bias(
    ratings: dict[int, dict[int, float]],
    n_users: int,
    n_items: int,
    lam: float = 2.0,
    iters: int = 20,
) -> BiasModel:
    users, items, vals = [], [], []
    for u, d in ratings.items():
        for i, r in d.items():
            users.append(u)
            items.append(i)
            vals.append(r)
    users_a = np.asarray(users, dtype=int)
    items_a = np.asarray(items, dtype=int)
    ratings_a = np.asarray(vals, dtype=float)
    mu = float(ratings_a.mean()) if len(ratings_a) else 0.0
    centered = ratings_a - mu
    n_u = np.bincount(users_a, minlength=n_users)
    n_i = np.bincount(items_a, minlength=n_items)
    bu = np.zeros(n_users)
    bi = np.zeros(n_items)
    for _ in range(iters):
        bi = np.bincount(items_a, centered - bu[users_a], minlength=n_items) / (n_i + lam)
        bu = np.bincount(users_a, centered - bi[items_a], minlength=n_users) / (n_u + lam)
    return BiasModel(mu, bu, bi)


def structural_metrics(
    view: NetworkView,
    user: int,
    neighbors: list[int],
    graph: nx.Graph,
) -> dict[str, float | int]:
    membership = {n: set(owned) for n, owned in view.membership.items()}
    membership[user] = set().union(*(view.membership.get(v, set()) for v in neighbors)) if neighbors else set()
    hv = compute_local_pluralistic_homophily_hv(graph, membership)
    h_u = float(hv.get(user, 0.0))
    neighbor_comms = [view.membership.get(v, set()) for v in neighbors]
    overlap = 0.0
    if neighbors:
        pairs = 0
        for i in range(len(neighbors)):
            for j in range(i + 1, len(neighbors)):
                a, b = neighbor_comms[i], neighbor_comms[j]
                union = a | b
                overlap += (len(a & b) / len(union)) if union else 0.0
                pairs += 1
        overlap = overlap / pairs if pairs else 0.0
    return {
        "n_edges": len(neighbors),
        "degree": int(graph.degree(user)),
        "n_communities_assigned": len(membership[user]),
        "hv_user": h_u,
        "hv_abs_dev_from_median": abs(h_u - view.hv_median),
        "neighbor_community_jaccard": overlap,
        "mean_neighbor_hv": float(np.mean([view.hv[v] for v in neighbors if v in view.hv]))
        if neighbors
        else float("nan"),
    }


def predict_scores(
    holdout: list[tuple[int, float]],
    *,
    user: int,
    neighbors: list[int],
    ratings: dict[int, dict[int, float]],
    base: BiasModel,
    item_means: dict[int, float],
) -> dict[str, float]:
    if not holdout:
        return {"n_holdout": 0, "rmse_item": float("nan"), "rmse_neighbors": float("nan"), "rmse_baseline": float("nan")}
    err_item, err_nb, err_base = [], [], []
    for item, truth in holdout:
        err_item.append((item_means.get(item, base.mu) - truth) ** 2)
        err_base.append((base(user, item) - truth) ** 2)
        vals = [ratings[v][item] for v in neighbors if item in ratings.get(v, {})]
        if vals:
            pred = float(np.mean(vals))
        else:
            pred = item_means.get(item, base.mu)
        err_nb.append((pred - truth) ** 2)
    return {
        "n_holdout": len(holdout),
        "rmse_item": float(np.sqrt(np.mean(err_item))),
        "rmse_baseline": float(np.sqrt(np.mean(err_base))),
        "rmse_neighbors": float(np.sqrt(np.mean(err_nb))),
    }


def item_means(ratings: dict[int, dict[int, float]]) -> dict[int, float]:
    total: dict[int, float] = {}
    count: dict[int, int] = {}
    for items in ratings.values():
        for item, rating in items.items():
            total[item] = total.get(item, 0.0) + rating
            count[item] = count.get(item, 0) + 1
    return {item: total[item] / count[item] for item in total}
