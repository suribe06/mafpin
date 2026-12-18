#!/usr/bin/env python3
"""Follow-up tests E1–E5 for the community-consensus hypothesis.

Protocol: docs/experiments/lph_cold_start/proximos_experimentos.md
Test ratings are only read as targets. Biases, residuals, communities and
shrinkage constants come from train (k and λ from an inner train split).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from networks.communities.detection import (
    compute_node_community_membership,
    detect_overlapping_communities,
)
from networks.network_io import directed_to_undirected, load_as_networkx
from scripts.lph_taste_similarity import (
    _centered_cosine,
    _community_sets,
    _lph_scores,
    _quartile_difference,
    _ratings_by_user,
)

MODELS = {"exponential": "expo", "powerlaw": "power", "rayleigh": "ray"}
PRIMARY = 68
DATA = ROOT / "data" / "movielens"
LAMBDA_GRID = [1.0, 2.0, 5.0, 10.0, 25.0, 50.0]
K_GRID = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 1e9]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


class Baseline:
    """μ + b_u + b_i with L2 shrinkage, fitted by alternating updates."""

    def __init__(self, frame: pd.DataFrame, lam: float, n_users: int, n_items: int, iters: int = 20):
        users = frame["UserId"].to_numpy(int)
        items = frame["ItemId"].to_numpy(int)
        ratings = frame["Rating"].to_numpy(float)
        self.mu = float(ratings.mean())
        centered = ratings - self.mu
        n_u = np.bincount(users, minlength=n_users)
        n_i = np.bincount(items, minlength=n_items)
        self.bu = np.zeros(n_users)
        self.bi = np.zeros(n_items)
        for _ in range(iters):
            self.bi = np.bincount(items, centered - self.bu[users], minlength=n_items) / (n_i + lam)
            self.bu = np.bincount(users, centered - self.bi[items], minlength=n_users) / (n_u + lam)

    def __call__(self, user: int, item: int) -> float:
        return self.mu + self.bu[user] + self.bi[item]


def residuals(ratings: dict[int, dict[int, float]], base: Baseline) -> dict[int, dict[int, float]]:
    return {u: {i: r - base(u, i) for i, r in items.items()} for u, items in ratings.items()}


def inner_split(train: pd.DataFrame, fraction: float = 0.1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Last *fraction* of each user's train ratings, by time, as validation."""
    ordered = train.sort_values(["UserId", "timestamp"], kind="mergesort")
    position = ordered.groupby("UserId").cumcount()
    size = ordered.groupby("UserId")["Rating"].transform("size")
    is_val = position >= size - np.floor(size * fraction).astype(int)
    return ordered[~is_val], ordered[is_val]


def rows(frame: pd.DataFrame) -> list[tuple[int, int, float]]:
    return [
        (int(u), int(i), float(r))
        for u, i, r in frame[["UserId", "ItemId", "Rating"]].itertuples(index=False)
    ]


class Context:
    def __init__(self) -> None:
        from recommender.data import load_and_split_dataset

        _, self.train, self.test = load_and_split_dataset("movielens")
        overlap = self.train.merge(self.test, on=["UserId", "ItemId"])
        # Community raters of a test item never include the test user only if pairs are unique.
        assert overlap.empty, "train/test share user-item pairs"
        self.n_users = int(max(self.train.UserId.max(), self.test.UserId.max())) + 1
        self.n_items = int(max(self.train.ItemId.max(), self.test.ItemId.max())) + 1
        self.ratings = _ratings_by_user(self.train)
        self.test_rows = rows(self.test)
        self.ntrain = self.train.groupby("UserId").size()
        self.ustd = self.train.groupby("UserId")["Rating"].std().fillna(0.0)
        item = self.train.groupby("ItemId")["Rating"].agg(["sum", "count"])
        self.item_mean = (item["sum"] / item["count"]).to_dict()
        self.lam = select_lambda(self)
        self.base = Baseline(self.train, self.lam, self.n_users, self.n_items)
        self.res = residuals(self.ratings, self.base)
        self.pool = item_pool(self.res)


def select_lambda(ctx: Context) -> float:
    inner, val = inner_split(ctx.train)
    target = val["Rating"].to_numpy(float)
    best, best_rmse = LAMBDA_GRID[0], np.inf
    for lam in LAMBDA_GRID:
        base = Baseline(inner, lam, ctx.n_users, ctx.n_items)
        pred = base.mu + base.bu[val.UserId.to_numpy(int)] + base.bi[val.ItemId.to_numpy(int)]
        rmse = float(np.sqrt(np.mean((pred - target) ** 2)))
        if rmse < best_rmse:
            best, best_rmse = lam, rmse
    return best


def item_pool(res: dict[int, dict[int, float]]) -> dict[int, np.ndarray]:
    pool: dict[int, list[float]] = {}
    for items in res.values():
        for item, value in items.items():
            pool.setdefault(item, []).append(value)
    return {item: np.array(values) for item, values in pool.items()}


def net_paths(model: str, index: int) -> tuple[Path, Path]:
    net = DATA / "inferred_networks" / model / f"inferred-network-{MODELS[model]}-{index:03d}.txt"
    com = DATA / "communities" / model / f"communities_{model}_{index:03d}.csv"
    return net, com


_LPH_COLUMN = "lph_hv"


def load_net(model: str, index: int, lph_column: str | None = None) -> dict:
    column = lph_column or _LPH_COLUMN
    net, com = net_paths(model, index)
    graph = directed_to_undirected(load_as_networkx(net)[0], method="union")
    return {
        "model": model,
        "index": index,
        "lph_column": column,
        "C": _community_sets(com),
        "L": _lph_scores(com, column=column),
        "df": pd.read_csv(com).set_index("UserId"),
        "G": graph,
    }


def distinct_indices(model: str) -> list[int]:
    """First index of each distinct inferred network (same edges ⇒ same DEMON partition)."""
    seen: set[str] = set()
    keep = []
    for index in range(100):
        digest = hashlib.sha1(net_paths(model, index)[0].read_bytes()).hexdigest()
        if digest not in seen:
            seen.add(digest)
            keep.append(index)
    return keep


# ---------------------------------------------------------------------------
# Consensus records
# ---------------------------------------------------------------------------


def community_index(C, ratings, res):
    """Per community: item → [raters, raw sum, residual sum]; plus community sizes."""
    members: dict[int, list[int]] = {}
    for user, owned in C.items():
        for community in owned:
            members.setdefault(community, []).append(user)
    index: dict[int, dict[int, list[float]]] = {}
    for community, users in members.items():
        acc: dict[int, list[float]] = {}
        for user in users:
            for item, rating in ratings.get(user, {}).items():
                slot = acc.setdefault(item, [0, 0.0, 0.0])
                slot[0] += 1
                slot[1] += rating
                slot[2] += res[user][item]
        index[community] = acc
    return index, {c: len(users) for c, users in members.items()}


def consensus_records(test_rows, C, index, sizes):
    """Test ratings of users with communities where at least one community rated the item."""
    out = []
    for user, item, rating in test_rows:
        owned = C.get(user)
        if not owned:
            continue
        parts = [
            (index[c][item][0], index[c][item][1], index[c][item][2], sizes[c])
            for c in owned
            if item in index.get(c, {})
        ]
        if parts:
            out.append((user, item, rating, len(owned), sum(sizes[c] for c in owned), parts))
    return out


def per_user_raw_gain(records, item_mean, keep):
    """Per user: MAE of item mean, MAE of equal-weight community mean, count."""
    acc: dict[int, list[float]] = {}
    for user, item, rating, _, _, parts in records:
        if user not in keep:
            continue
        community = float(np.mean([raw / n for n, raw, _, _ in parts]))
        slot = acc.setdefault(user, [0.0, 0.0, 0.0])
        slot[0] += abs(item_mean[item] - rating)
        slot[1] += abs(community - rating)
        slot[2] += 1.0
    users = np.array(sorted(acc), dtype=int)
    stats = np.array([acc[u] for u in users]).reshape(-1, 3)
    n = stats[:, 2]
    return users, stats[:, 0] / n - stats[:, 1] / n, n


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def rank_corr(x, y) -> float:
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def partial_rank_corr(x, y, controls) -> float:
    Z = np.column_stack([np.ones(len(x))] + [rankdata(c) for c in controls])
    rx, ry = rankdata(x), rankdata(y)
    fit = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    return float(np.corrcoef(fit(rx), fit(ry))[0, 1])


def wls(X, y, w):
    sw = np.sqrt(w)
    beta = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    fitted = X @ beta
    ybar = np.average(y, weights=w)
    r2 = 1.0 - np.sum(w * (y - fitted) ** 2) / np.sum(w * (y - ybar) ** 2)
    return beta, float(r2)


def zscore(x):
    x = np.asarray(x, dtype=float)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else x * 0.0


def ci(values) -> list[float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return [float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975))]


def user_boot_weights(n_users: int, samples: int, seed: int):
    rng = np.random.default_rng(seed)
    for _ in range(samples):
        yield np.bincount(rng.integers(0, n_users, n_users), minlength=n_users).astype(float)


def holm(pvalues) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def node_boot_index(ia, ib, n_nodes, rng):
    """Edge indices of one node-level bootstrap draw: edge weight = product of node counts."""
    counts = np.bincount(rng.integers(0, n_nodes, n_nodes), minlength=n_nodes)
    return np.repeat(np.arange(len(ia)), counts[ia] * counts[ib])


def covariates(ctx, net, users):
    df, G = net["df"], net["G"]
    return np.column_stack(
        [
            np.log([ctx.ntrain.get(u, 1) for u in users]),
            [G.degree(u) if u in G else 0 for u in users],
            df.loc[users, "num_communities"].to_numpy(float),
            [ctx.ustd.get(u, 0.0) for u in users],
        ]
    )


COVARIATE_NAMES = ["log_ntrain", "degree", "num_communities", "rating_std"]


# ---------------------------------------------------------------------------
# E1
# ---------------------------------------------------------------------------


def gain_table(ctx, net):
    index, sizes = community_index(net["C"], ctx.ratings, ctx.res)
    records = consensus_records(ctx.test_rows, net["C"], index, sizes)
    users, gain, n = per_user_raw_gain(records, ctx.item_mean, net["L"])
    h = np.array([net["L"][u] for u in users])
    return users, gain, n, h


def e1_network(ctx, net, samples, seed):
    users, gain, n, h = gain_table(ctx, net)
    low_cut, high_cut = np.quantile(h, [0.25, 0.75])
    high, low = h >= high_cut, h <= low_cut
    X = np.column_stack([np.ones(len(users)), zscore(h)] + [zscore(c) for c in covariates(ctx, net, users).T])
    contrast = float(gain[high].mean() - gain[low].mean())
    beta = float(wls(X, gain, n)[0][1])
    boot_c, boot_b = [], []
    for w in user_boot_weights(len(users), samples, seed):
        wh, wl = w[high].sum(), w[low].sum()
        boot_c.append(np.dot(w[high], gain[high]) / wh - np.dot(w[low], gain[low]) / wl if wh and wl else np.nan)
        keep = w > 0
        boot_b.append(wls(X[keep], gain[keep], (n * w)[keep])[0][1])
    c_ci, b_ci = ci(boot_c), ci(boot_b)
    return {
        "model": net["model"],
        "index": net["index"],
        "n_users": int(len(users)),
        "n_high": int(high.sum()),
        "n_low": int(low.sum()),
        "gain_mean": float(np.average(gain, weights=n)),
        "gain_high": float(gain[high].mean()),
        "gain_low": float(gain[low].mean()),
        "contrast": contrast,
        "contrast_ci": c_ci,
        "contrast_ci_above_0": bool(c_ci[0] > 0),
        "contrast_ci_below_0": bool(c_ci[1] < 0),
        "beta_htilde_std": beta,
        "beta_ci": b_ci,
        "beta_ci_above_0": bool(b_ci[0] > 0),
        "beta_ci_below_0": bool(b_ci[1] < 0),
    }


def run_e1(ctx, samples, seed):
    primary = [e1_network(ctx, load_net(m, PRIMARY), samples, seed) for m in MODELS]
    sensitivity = {}
    for model in MODELS:
        indices = distinct_indices(model)
        table = [e1_network(ctx, load_net(model, i), samples, seed) for i in indices]
        sensitivity[model] = {
            "n_distinct": len(indices),
            "contrast_mean": float(np.mean([r["contrast"] for r in table])),
            "contrast_ci_above_0": int(sum(r["contrast_ci_above_0"] for r in table)),
            "contrast_ci_below_0": int(sum(r["contrast_ci_below_0"] for r in table)),
            "beta_mean": float(np.mean([r["beta_htilde_std"] for r in table])),
            "beta_ci_above_0": int(sum(r["beta_ci_above_0"] for r in table)),
            "beta_ci_below_0": int(sum(r["beta_ci_below_0"] for r in table)),
            "networks": table,
        }
        print("E1", model, {k: v for k, v in sensitivity[model].items() if k != "networks"}, flush=True)
    return {"primary": primary, "sensitivity": sensitivity}


# ---------------------------------------------------------------------------
# E4
# ---------------------------------------------------------------------------


def run_e4(ctx, samples, seed):
    out = []
    for model in MODELS:
        net = load_net(model, PRIMARY)
        users, gain, n, h = gain_table(ctx, net)
        df = net["df"].loc[users]
        cov = covariates(ctx, net, users)
        rng = np.random.default_rng(seed)
        measure_name = "hv" if net.get("lph_column", _LPH_COLUMN) == "lph_hv" else "htilde"
        measures = {
            measure_name: h,
            "s_fraction": df["s_v"].to_numpy(float) / df["num_communities"].to_numpy(float),
            "jaccard_lph": df["local_pluralistic_hom"].to_numpy(float),
            "random": rng.random(len(users)),
            "log_ntrain": cov[:, 0],
            "degree": cov[:, 1],
            "num_communities": cov[:, 2],
        }
        Zcov = [zscore(c) for c in cov.T]
        ones = np.ones(len(users))

        def delta_r2(name, keep):
            w = n[keep]
            y = gain[keep]
            if name in COVARIATE_NAMES:
                j = COVARIATE_NAMES.index(name)
                full = np.column_stack([ones] + Zcov)[keep]
                reduced = np.column_stack([ones] + [z for k, z in enumerate(Zcov) if k != j])[keep]
                return wls(full, y, w)[1] - wls(reduced, y, w)[1]
            base = np.column_stack([ones] + Zcov)[keep]
            full = np.column_stack([base, zscore(measures[name])[keep]])
            return wls(full, y, w)[1] - wls(base, y, w)[1]

        everyone = np.ones(len(users), dtype=bool)
        result = {"model": model, "index": PRIMARY, "n_users": int(len(users)), "measures": {}}
        draws = list(user_boot_weights(len(users), samples, seed))
        for name, values in measures.items():
            if np.ptp(values) == 0:
                result["measures"][name] = {"constant": True, "value": float(values[0])}
                continue
            boot_rho, boot_r2 = [], []
            for w in draws:
                idx = np.repeat(np.arange(len(users)), w.astype(int))
                boot_rho.append(rank_corr(values[idx], gain[idx]))
                boot_r2.append(delta_r2(name, idx))
            result["measures"][name] = {
                "spearman": rank_corr(values, gain),
                "spearman_ci": ci(boot_rho),
                "delta_r2": float(delta_r2(name, everyone)),
                "delta_r2_ci": ci(boot_r2),
            }
        print("E4", model, {k: round(v.get("spearman", np.nan), 3) for k, v in result["measures"].items()}, flush=True)
        out.append(result)
    return out


# ---------------------------------------------------------------------------
# E2
# ---------------------------------------------------------------------------


def residual_distances(ctx, records, rng, draws):
    """Per record: user, |community residual mean − test residual|, same for random groups."""
    users, real, null = [], [], []
    for user, item, rating, _, _, parts in records:
        target = rating - ctx.base(user, item)
        prediction = np.mean([res / n for n, _, res, _ in parts])
        pool = ctx.pool[item]
        random_means = np.zeros(draws)
        for n, _, _, _ in parts:
            n = int(n)
            if n >= len(pool):
                random_means += pool.mean()
            else:
                picks = rng.random((draws, len(pool))).argpartition(n - 1, axis=1)[:, :n]
                random_means += pool[picks].mean(axis=1)
        random_means /= len(parts)
        users.append(user)
        real.append(abs(prediction - target))
        null.append(float(np.mean(np.abs(random_means - target))))
    return np.array(users), np.array(real), np.array(null)


def per_user_mean(users, values):
    order = np.unique(users)
    pos = np.searchsorted(order, users)
    sums = np.bincount(pos, values, minlength=len(order))
    counts = np.bincount(pos, minlength=len(order))
    return order, sums / counts


def boot_mean_ci(values, samples, seed):
    boot = [np.dot(w, values) / w.sum() for w in user_boot_weights(len(values), samples, seed)]
    return ci(boot)


def rewired_partition(G, seed):
    rewired = G.copy()
    edges = rewired.number_of_edges()
    nx.double_edge_swap(rewired, nswap=10 * edges, max_tries=1000 * edges, seed=seed)
    communities = detect_overlapping_communities(rewired)
    return compute_node_community_membership(list(rewired.nodes()), communities)


def e2_network(ctx, net, samples, seed, draws, rewirings):
    rng = np.random.default_rng(seed)
    index, sizes = community_index(net["C"], ctx.ratings, ctx.res)
    records = consensus_records(ctx.test_rows, net["C"], index, sizes)
    users, real, null = residual_distances(ctx, records, rng, draws)
    order, gap_a = per_user_mean(users, null - real)
    real_by_key = {(r[0], r[1]): d for r, d in zip(records, real)}

    sums: dict[int, float] = {}
    counts: dict[int, int] = {}
    coverage = []
    for rewiring in range(rewirings):
        C_b = rewired_partition(net["G"], seed + rewiring)
        index_b, sizes_b = community_index(C_b, ctx.ratings, ctx.res)
        records_b = consensus_records(ctx.test_rows, C_b, index_b, sizes_b)
        covered = 0
        for user, item, rating, _, _, parts in records_b:
            key = (user, item)
            if key not in real_by_key:
                continue
            covered += 1
            target = rating - ctx.base(user, item)
            d_b = abs(np.mean([res / n for n, _, res, _ in parts]) - target)
            sums[user] = sums.get(user, 0.0) + d_b - real_by_key[key]
            counts[user] = counts.get(user, 0) + 1
        coverage.append(covered / len(records))
    users_b = np.array(sorted(sums), dtype=int)
    gap_b = np.array([sums[u] / counts[u] for u in users_b])
    a_ci = boot_mean_ci(gap_a, samples, seed)
    b_ci = boot_mean_ci(gap_b, samples, seed)
    result = {
        "model": net["model"],
        "index": net["index"],
        "lambda": ctx.lam,
        "n_ratings": int(len(records)),
        "n_users": int(len(order)),
        "mean_distance_community": float(real.mean()),
        "mean_distance_random_group": float(null.mean()),
        "null_a_gap": float(gap_a.mean()),
        "null_a_ci": a_ci,
        "null_a_ci_above_0": bool(a_ci[0] > 0),
        "null_b_rewirings": rewirings,
        "null_b_coverage_mean": float(np.mean(coverage)),
        "null_b_users": int(len(users_b)),
        "null_b_gap": float(gap_b.mean()),
        "null_b_ci": b_ci,
        "null_b_ci_above_0": bool(b_ci[0] > 0),
    }
    print("E2", {k: v for k, v in result.items()}, flush=True)
    return result


def run_e2(ctx, samples, seed, draws, rewirings):
    return [e2_network(ctx, load_net(m, PRIMARY), samples, seed, draws, rewirings) for m in MODELS]


# ---------------------------------------------------------------------------
# E3
# ---------------------------------------------------------------------------


def shrunk(parts, n_communities, total_size, k, by_size=False, means=None):
    """Community correction: equal weight over all the user's communities (empty ones add 0)."""
    values = means if means is not None else [res / n for n, _, res, _ in parts]
    shrink = [n / (n + k) * v for (n, _, _, _), v in zip(parts, values)]
    if by_size:
        return sum(s * size for s, (_, _, _, size) in zip(shrink, parts)) / total_size
    return sum(shrink) / n_communities


def select_k(errors_for_k) -> float:
    return min(K_GRID, key=errors_for_k)


def e3_network(ctx, net, samples, seed, draws):
    inner, val = inner_split(ctx.train)
    inner_base = Baseline(inner, ctx.lam, ctx.n_users, ctx.n_items)
    inner_ratings = _ratings_by_user(inner)
    inner_res = residuals(inner_ratings, inner_base)
    index_v, sizes_v = community_index(net["C"], inner_ratings, inner_res)
    records_v = consensus_records(rows(val), net["C"], index_v, sizes_v)

    def val_rmse(k):
        err = [
            (inner_base(u, i) + shrunk(p, nc, ts, k) - r) ** 2 for u, i, r, nc, ts, p in records_v
        ]
        return float(np.sqrt(np.mean(err)))

    k = select_k(val_rmse)

    index, sizes = community_index(net["C"], ctx.ratings, ctx.res)
    records = consensus_records(ctx.test_rows, net["C"], index, sizes)
    rng = np.random.default_rng(seed)
    acc: dict[int, np.ndarray] = {}
    for user, item, rating, nc, ts, parts in records:
        base = ctx.base(user, item)
        pool = ctx.pool[item]
        null_sq = 0.0
        for _ in range(draws):
            means = [
                pool.mean() if int(n) >= len(pool) else rng.choice(pool, int(n), replace=False).mean()
                for n, _, _, _ in parts
            ]
            null_sq += (base + shrunk(parts, nc, ts, k, means=means) - rating) ** 2
        slot = acc.setdefault(user, np.zeros(5))
        slot += [
            (base - rating) ** 2,
            (base + shrunk(parts, nc, ts, k) - rating) ** 2,
            (base + shrunk(parts, nc, ts, k, by_size=True) - rating) ** 2,
            null_sq / draws,
            1.0,
        ]
    sse = np.array([acc[u] for u in sorted(acc)])
    names = ["baseline", "community", "community_by_size", "random_group"]
    rmse = {name: float(np.sqrt(sse[:, j].sum() / sse[:, 4].sum())) for j, name in enumerate(names)}
    pairs = {
        "community_minus_baseline": (1, 0),
        "community_minus_random_group": (1, 3),
        "community_minus_by_size": (1, 2),
    }
    diffs = {}
    for label, (a, b) in pairs.items():
        boot = []
        for w in user_boot_weights(len(sse), samples, seed):
            denom = np.dot(w, sse[:, 4])
            boot.append(np.sqrt(np.dot(w, sse[:, a]) / denom) - np.sqrt(np.dot(w, sse[:, b]) / denom))
        interval = ci(boot)
        diffs[label] = {
            "diff": rmse[names[a]] - rmse[names[b]],
            "ci": interval,
            "ci_below_0": bool(interval[1] < 0),
            "ci_above_0": bool(interval[0] > 0),
        }
    result = {
        "model": net["model"],
        "index": net["index"],
        "lambda": ctx.lam,
        "k": k,
        "n_ratings": int(sse[:, 4].sum()),
        "n_users": int(len(sse)),
        "rmse": rmse,
        "differences": diffs,
    }
    print("E3", result, flush=True)
    return result


# --- corrected few-ratings profile (replaces lph_profile_prediction.py design) ---


def probe_neighbors(train: pd.DataFrame, probe_size: int, k: int, seed: int):
    """Top-*k* users by user-mean-centered cosine on each user's earliest ratings; random ties."""
    ordered = train.sort_values(["UserId", "timestamp"], kind="mergesort")
    ratings = _ratings_by_user(train)
    means = {u: float(np.mean(list(items.values()))) for u, items in ratings.items()}
    rng = np.random.default_rng(seed)
    neighbors: dict[int, list[int]] = {}
    for user, group in ordered.groupby("UserId", sort=True):
        head = group.head(probe_size)
        if len(head) < probe_size:
            continue
        probe = dict(zip(head["ItemId"].astype(int), head["Rating"].astype(float)))
        probe_mean = float(np.mean(list(probe.values())))
        scored = []
        for other, items in ratings.items():
            if other == user:
                continue
            shared = [i for i in probe if i in items]
            if len(shared) < 2:
                continue
            a = np.array([probe[i] - probe_mean for i in shared])
            b = np.array([items[i] - means[other] for i in shared])
            denom = np.linalg.norm(a) * np.linalg.norm(b)
            if denom == 0.0:
                continue
            scored.append((-float(np.dot(a, b) / denom), rng.random(), other))
        scored.sort()
        neighbors[int(user)] = [other for _, _, other in scored[:k]]
    return neighbors


def profile_errors(test_rows, neighbors, res, base, C, L, k, shuffles, rng=None):
    """Per user SSE: baseline, all neighbors, community neighbors, h̃-weighted, shuffled weights.

    The control shuffles the same h̃ weights among the same neighbors, so weight
    dispersion is kept and only the pairing with h̃ is broken.
    """
    acc: dict[int, np.ndarray] = {}
    for user, item, rating in test_rows:
        mine = C.get(user)
        if not mine or user not in L or user not in neighbors:
            continue
        rated = [v for v in neighbors[user] if item in res.get(v, {})]
        same = [v for v in rated if v in L and not mine.isdisjoint(C.get(v, set()))]
        if not same:
            continue
        b = base(user, item)

        def corr(group, weights=None):
            values = np.array([res[v][item] for v in group])
            w = np.ones(len(group)) if weights is None else weights
            return len(group) / (len(group) + k) * float(np.dot(w, values) / w.sum())

        weights = np.exp(-np.array([abs(L[user] - L[v]) for v in same]))
        perm_sq = 0.0
        for _ in range(shuffles):
            perm_sq += (b + corr(same, rng.permutation(weights)) - rating) ** 2
        slot = acc.setdefault(user, np.zeros(6))
        slot += [
            (b - rating) ** 2,
            (b + corr(rated) - rating) ** 2,
            (b + corr(same) - rating) ** 2,
            (b + corr(same, weights) - rating) ** 2,
            perm_sq / max(shuffles, 1),
            1.0,
        ]
    return np.array([acc[u] for u in sorted(acc)]).reshape(-1, 6)


def run_e3_profile(ctx, samples, seed, perms_n):
    inner, val = inner_split(ctx.train)
    inner_base = Baseline(inner, ctx.lam, ctx.n_users, ctx.n_items)
    inner_res = residuals(_ratings_by_user(inner), inner_base)
    neighbors_v = probe_neighbors(inner, 5, 30, seed)
    neighbors = probe_neighbors(ctx.train, 5, 30, seed)
    lph_label = "hv_weighted" if _LPH_COLUMN == "lph_hv" else "htilde_weighted"
    lph_diff = "hv" if _LPH_COLUMN == "lph_hv" else "htilde"
    names = ["baseline", "all_neighbors", "community_neighbors", lph_label, "shuffled_weights"]
    out = {"primary": [], "sensitivity": {}}

    def evaluate(net, k, with_ci):
        rng = np.random.default_rng(seed)
        sse = profile_errors(ctx.test_rows, neighbors, ctx.res, ctx.base, net["C"], net["L"], k, perms_n, rng)
        rmse = {n: float(np.sqrt(sse[:, j].sum() / sse[:, 5].sum())) for j, n in enumerate(names)}
        result = {"model": net["model"], "index": net["index"], "k": k,
                  "n_ratings": int(sse[:, 5].sum()), "n_users": int(len(sse)), "rmse": rmse}
        if with_ci:
            pairs = {
                f"{lph_diff}_minus_community": (3, 2),
                f"{lph_diff}_minus_shuffled": (3, 4),
                "community_minus_all": (2, 1),
                "community_minus_baseline": (2, 0),
            }
            result["differences"] = {}
            for label, (a, b) in pairs.items():
                boot = []
                for w in user_boot_weights(len(sse), samples, seed):
                    denom = np.dot(w, sse[:, 5])
                    boot.append(np.sqrt(np.dot(w, sse[:, a]) / denom) - np.sqrt(np.dot(w, sse[:, b]) / denom))
                interval = ci(boot)
                result["differences"][label] = {
                    "diff": rmse[names[a]] - rmse[names[b]],
                    "ci": interval,
                    "ci_below_0": bool(interval[1] < 0),
                    "ci_above_0": bool(interval[0] > 0),
                }
        return result

    def pick_k(net):
        def val_rmse(k):
            sse = profile_errors(rows(val), neighbors_v, inner_res, inner_base, net["C"], net["L"], k, 0)
            return float(np.sqrt(sse[:, 2].sum() / sse[:, 5].sum()))
        return select_k(val_rmse)

    k_by_model = {}
    for model in MODELS:
        net = load_net(model, PRIMARY)
        k_by_model[model] = pick_k(net)
        result = evaluate(net, k_by_model[model], True)
        print("E3-profile", result, flush=True)
        out["primary"].append(result)
    table = [evaluate(load_net("powerlaw", i), k_by_model["powerlaw"], False) for i in distinct_indices("powerlaw")]
    out["sensitivity"]["powerlaw"] = {
        "n_distinct": len(table),
        f"{lph_label}_better_than_community": int(
            sum(r["rmse"][lph_label] < r["rmse"]["community_neighbors"] for r in table)
        ),
        f"{lph_label}_better_than_shuffled": int(
            sum(r["rmse"][lph_label] < r["rmse"]["shuffled_weights"] for r in table)
        ),
        "community_better_than_baseline": int(
            sum(r["rmse"]["community_neighbors"] < r["rmse"]["baseline"] for r in table)
        ),
        "rmse_mean": {n: float(np.mean([r["rmse"][n] for r in table])) for n in names},
        "networks": table,
    }
    out["users_without_neighbors_note"] = int(ctx.train.UserId.nunique() - len(neighbors))
    return out


# ---------------------------------------------------------------------------
# E5
# ---------------------------------------------------------------------------


def edge_table(ctx, net, min_ratings=5):
    L = net["L"]
    a, b, dist, taste, shared, activity = [], [], [], [], [], []
    for u, v in net["G"].edges():
        u, v = int(u), int(v)
        if u not in L or v not in L:
            continue
        ru, rv = ctx.ratings.get(u, {}), ctx.ratings.get(v, {})
        if len(ru) < min_ratings or len(rv) < min_ratings:
            continue
        similarity = _centered_cosine(ru, rv)
        if similarity is None:
            continue
        a.append(u)
        b.append(v)
        dist.append(abs(L[u] - L[v]))
        taste.append(similarity)
        shared.append(len(ru.keys() & rv.keys()))
        activity.append(len(ru) + len(rv))
    return tuple(np.array(x) for x in (a, b, dist, taste, shared, activity))


def e5_network(ctx, net, samples, seed, perms, with_ci):
    a, b, dist, taste, shared, activity = edge_table(ctx, net)
    nodes, inv = np.unique(np.concatenate([a, b]), return_inverse=True)
    ia, ib = inv[: len(a)], inv[len(a):]
    h = np.array([net["L"][int(u)] for u in nodes])
    rho = rank_corr(dist, taste)
    rng = np.random.default_rng(seed)
    perm_rho = np.empty(perms)
    for p in range(perms):
        hp = rng.permutation(h)
        perm_rho[p] = rank_corr(np.abs(hp[ia] - hp[ib]), taste)
    p_two = float((np.sum(np.abs(perm_rho) >= abs(rho)) + 1) / (perms + 1))
    p_less = float((np.sum(perm_rho <= rho) + 1) / (perms + 1))
    partial = partial_rank_corr(dist, taste, [shared, activity])
    result = {
        "model": net["model"],
        "index": net["index"],
        "n_edges": int(len(a)),
        "n_nodes": int(len(nodes)),
        "spearman": rho,
        "perm_p_two_sided": p_two,
        "perm_p_negative": p_less,
        "partial_spearman": partial,
    }
    if with_ci:
        low_cut, high_cut = np.quantile(dist, [0.25, 0.75])
        quart = _quartile_difference(dist, taste, float(low_cut), float(high_cut))
        boot_q, boot_p, boot_edge_q = [], [], []
        boot_rng = np.random.default_rng(seed)
        edge_rng = np.random.default_rng(seed)
        for _ in range(samples):
            idx = node_boot_index(ia, ib, len(nodes), boot_rng)
            boot_q.append(_quartile_difference(dist[idx], taste[idx], float(low_cut), float(high_cut)))
            boot_p.append(partial_rank_corr(dist[idx], taste[idx], [shared[idx], activity[idx]]))
            eidx = edge_rng.integers(0, len(a), len(a))
            boot_edge_q.append(_quartile_difference(dist[eidx], taste[eidx], float(low_cut), float(high_cut)))
        result.update(
            {
                "quartile_difference": quart,
                "quartile_ci_node_bootstrap": ci(boot_q),
                "quartile_ci_edge_bootstrap": ci(boot_edge_q),
                "partial_spearman_ci_node_bootstrap": ci(boot_p),
                "median_shared_similar": float(np.median(shared[dist <= low_cut])),
                "median_shared_different": float(np.median(shared[dist >= high_cut])),
            }
        )
    return result


def run_e5(ctx, samples, seed, perms):
    primary = []
    for model in MODELS:
        result = e5_network(ctx, load_net(model, PRIMARY), samples, seed, perms, True)
        print("E5", result, flush=True)
        primary.append(result)
    sensitivity = {}
    for model in MODELS:
        table = [e5_network(ctx, load_net(model, i), samples, seed, perms, False) for i in distinct_indices(model)]
        adjusted = holm([r["perm_p_two_sided"] for r in table])
        for r, p in zip(table, adjusted):
            r["perm_p_two_sided_holm"] = float(p)
        sensitivity[model] = {
            "n_distinct": len(table),
            "spearman_mean": float(np.mean([r["spearman"] for r in table])),
            "partial_spearman_mean": float(np.mean([r["partial_spearman"] for r in table])),
            "perm_p_below_0_05": int(sum(r["perm_p_two_sided"] < 0.05 for r in table)),
            "perm_p_holm_below_0_05": int(sum(r["perm_p_two_sided_holm"] < 0.05 for r in table)),
            "partial_negative": int(sum(r["partial_spearman"] < 0 for r in table)),
            "networks": table,
        }
        print("E5", model, {k: v for k, v in sensitivity[model].items() if k != "networks"}, flush=True)
    return {"primary": primary, "sensitivity": sensitivity}


# ---------------------------------------------------------------------------


def main() -> None:
    global _LPH_COLUMN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", default=["e1", "e4", "e2", "e3", "e5"])
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--null-draws", type=int, default=200)
    parser.add_argument("--e3-draws", type=int, default=20)
    parser.add_argument("--rewirings", type=int, default=20)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--lph-column", default="lph_hv")
    parser.add_argument("--out-dir", type=Path, default=DATA / "validation" / "lph_hv")
    args = parser.parse_args()

    _LPH_COLUMN = args.lph_column
    ctx = Context()
    print("lambda", ctx.lam, "lph_column", _LPH_COLUMN, flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    runners = {
        "e1": lambda: run_e1(ctx, args.bootstrap_samples, args.seed),
        "e4": lambda: run_e4(ctx, args.bootstrap_samples, args.seed),
        "e2": lambda: run_e2(ctx, args.bootstrap_samples, args.seed, args.null_draws, args.rewirings),
        "e3": lambda: {
            "consensus": [e3_network(ctx, load_net(m, PRIMARY), args.bootstrap_samples, args.seed, args.e3_draws) for m in MODELS],
            "profile": run_e3_profile(ctx, args.bootstrap_samples, args.seed, args.e3_draws),
        },
        "e5": lambda: run_e5(ctx, args.bootstrap_samples, args.seed, args.permutations),
    }
    for name in args.only:
        result = runners[name]()
        if isinstance(result, dict):
            result = {"lph_column": _LPH_COLUMN, **result}
        (args.out_dir / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("saved", args.out_dir / f"{name}.json", flush=True)


if __name__ == "__main__":
    main()
