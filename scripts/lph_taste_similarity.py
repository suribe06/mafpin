#!/usr/bin/env python3
"""Train-only check: do neighbors who share communities rate more alike?

Protocol: docs/experiments/lph_cold_start/protocol.md
Uses the frozen M3 network. Test ratings are not read.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from networks.network_io import directed_to_undirected, load_as_networkx
from recommender.data import load_and_split_dataset


def _lph_scores(path: Path, column: str = "lph_hv") -> dict[int, float]:
    frame = pd.read_csv(path)
    if column not in frame.columns:
        raise ValueError(f"{path} has no {column} column")
    return {
        int(user): float(score)
        for user, score in frame.set_index("UserId")[column].items()
        if pd.notna(score)
    }


def _community_sets(path: Path) -> dict[int, set[int]]:
    frame = pd.read_csv(path)
    parsed: dict[int, set[int]] = {}
    for user, raw in frame.set_index("UserId")["community_ids"].fillna("").items():
        parsed[int(user)] = {
            int(part)
            for part in str(raw).split(";")
            if part not in {"", "nan", "None"}
        }
    return parsed


def _jaccard(left: set[int], right: set[int]) -> float:
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def _cosine_on_shared(left: dict[int, float], right: dict[int, float]) -> float | None:
    shared = left.keys() & right.keys()
    if len(shared) < 2:
        return None
    a = np.array([left[item] for item in shared], dtype=float)
    b = np.array([right[item] for item in shared], dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0.0:
        return None
    return float(np.dot(a, b) / denom)


def _ratings_by_user(train: pd.DataFrame) -> dict[int, dict[int, float]]:
    grouped: dict[int, dict[int, float]] = {}
    for user, item, rating in train[["UserId", "ItemId", "Rating"]].itertuples(
        index=False
    ):
        grouped.setdefault(int(user), {})[int(item)] = float(rating)
    return grouped


def _eligible_edges(
    graph,
    communities: dict[int, set[int]],
    ratings: dict[int, dict[int, float]],
    min_ratings: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    jaccard: list[float] = []
    cosine: list[float] = []
    dropped = 0
    for source, target in graph.edges():
        left_id, right_id = int(source), int(target)
        left_com = communities.get(left_id, set())
        right_com = communities.get(right_id, set())
        if not left_com or not right_com:
            continue
        if len(ratings.get(left_id, {})) < min_ratings:
            continue
        if len(ratings.get(right_id, {})) < min_ratings:
            continue
        similarity = _cosine_on_shared(
            ratings.get(left_id, {}), ratings.get(right_id, {})
        )
        if similarity is None:
            dropped += 1
            continue
        jaccard.append(_jaccard(left_com, right_com))
        cosine.append(similarity)
    return np.array(jaccard), np.array(cosine), dropped


def _centered_cosine(left: dict[int, float], right: dict[int, float]) -> float | None:
    shared = left.keys() & right.keys()
    if len(shared) < 2:
        return None
    a = np.array([left[item] for item in shared], dtype=float)
    b = np.array([right[item] for item in shared], dtype=float)
    a -= a.mean()
    b -= b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0.0:
        return None
    return float(np.dot(a, b) / denom)


def _spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    from scipy.stats import spearmanr

    if x.size < 3:
        return float("nan"), float("nan")
    result = spearmanr(x, y)
    return float(result.statistic), float(result.pvalue)


def _lph_distance_and_taste(
    graph,
    lph: dict[int, float],
    ratings: dict[int, dict[int, float]],
    min_ratings: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Absolute difference of h̃v and centered rating cosine on each edge."""
    distance: list[float] = []
    taste: list[float] = []
    dropped = 0
    for source, target in graph.edges():
        left_id, right_id = int(source), int(target)
        if left_id not in lph or right_id not in lph:
            continue
        if len(ratings.get(left_id, {})) < min_ratings:
            continue
        if len(ratings.get(right_id, {})) < min_ratings:
            continue
        similarity = _centered_cosine(
            ratings.get(left_id, {}), ratings.get(right_id, {})
        )
        if similarity is None:
            dropped += 1
            continue
        distance.append(abs(lph[left_id] - lph[right_id]))
        taste.append(similarity)
    return np.array(distance), np.array(taste), dropped


def _quartile_difference(
    distance: np.ndarray, taste: np.ndarray, low_cut: float, high_cut: float
) -> float:
    similar = taste[distance <= low_cut]
    different = taste[distance >= high_cut]
    if similar.size == 0 or different.size == 0:
        return float("nan")
    return float(similar.mean() - different.mean())


def lph_quartile_effect(
    distance: np.ndarray,
    taste: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> dict[str, float | int | bool]:
    """Mean taste of the closest h̃ quartile minus the farthest, with a fixed-cut CI."""
    low_cut, high_cut = np.quantile(distance, [0.25, 0.75])
    effect = _quartile_difference(distance, taste, float(low_cut), float(high_cut))
    boot = np.empty(samples, dtype=float)
    rng = np.random.default_rng(seed)
    for i in range(samples):
        pick = rng.integers(0, distance.size, size=distance.size)
        boot[i] = _quartile_difference(
            distance[pick], taste[pick], float(low_cut), float(high_cut)
        )
    finite = boot[np.isfinite(boot)]
    ci_low = float(np.quantile(finite, 0.025)) if finite.size else float("nan")
    ci_high = float(np.quantile(finite, 0.975)) if finite.size else float("nan")
    rho, p_value = _spearman(distance, taste)
    return {
        "n_edges": int(distance.size),
        "n_similar": int((distance <= low_cut).sum()),
        "n_different": int((distance >= high_cut).sum()),
        "difference": effect,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_above_0": bool(ci_low > 0.0),
        "spearman": rho,
        "spearman_p": p_value,
    }


def _difference(jaccard: np.ndarray, cosine: np.ndarray) -> float:
    high = cosine[jaccard > 0.5]
    low = cosine[jaccard == 0.0]
    if high.size == 0 or low.size == 0:
        return float("nan")
    return float(high.mean() - low.mean())


def _bootstrap(
    jaccard: np.ndarray, cosine: np.ndarray, *, samples: int, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = np.empty(samples, dtype=float)
    n = jaccard.size
    for i in range(samples):
        pick = rng.integers(0, n, size=n)
        values[i] = _difference(jaccard[pick], cosine[pick])
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan"), float("nan")
    return float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="movielens")
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("--communities", type=Path, required=True)
    parser.add_argument("--min-ratings", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--lph-column",
        default="lph_hv",
        help="Community CSV column for local LPH (default: lph_hv Eq. 2; use lph_score for h̃v)",
    )
    args = parser.parse_args()

    _, train, _ = load_and_split_dataset(dataset=args.dataset)
    graph, _ = load_as_networkx(args.network)
    graph = directed_to_undirected(graph, method="union")
    communities = _community_sets(args.communities)
    lph = _lph_scores(args.communities, column=args.lph_column)
    ratings = _ratings_by_user(train)
    lph_distance, lph_taste, lph_dropped = _lph_distance_and_taste(
        graph, lph, ratings, args.min_ratings
    )
    lph_low_cut, lph_high_cut = np.quantile(lph_distance, [0.25, 0.75])
    lph_effect = _quartile_difference(
        lph_distance, lph_taste, float(lph_low_cut), float(lph_high_cut)
    )
    lph_boot = np.empty(args.bootstrap_samples, dtype=float)
    lph_rng = np.random.default_rng(args.seed)
    for i in range(args.bootstrap_samples):
        pick = lph_rng.integers(0, lph_distance.size, size=lph_distance.size)
        lph_boot[i] = _quartile_difference(
            lph_distance[pick],
            lph_taste[pick],
            float(lph_low_cut),
            float(lph_high_cut),
        )
    lph_finite = lph_boot[np.isfinite(lph_boot)]
    lph_ci_low = float(np.quantile(lph_finite, 0.025)) if lph_finite.size else float("nan")
    lph_ci_high = float(np.quantile(lph_finite, 0.975)) if lph_finite.size else float("nan")
    lph_rho, lph_p = _spearman(lph_distance, lph_taste)
    jaccard, cosine, dropped = _eligible_edges(
        graph, communities, ratings, args.min_ratings
    )
    centered: list[float] = []
    centered_jaccard: list[float] = []
    for source, target in graph.edges():
        left_id, right_id = int(source), int(target)
        left_com = communities.get(left_id, set())
        right_com = communities.get(right_id, set())
        if not left_com or not right_com:
            continue
        if len(ratings.get(left_id, {})) < args.min_ratings:
            continue
        if len(ratings.get(right_id, {})) < args.min_ratings:
            continue
        similarity = _centered_cosine(
            ratings.get(left_id, {}), ratings.get(right_id, {})
        )
        if similarity is None:
            continue
        centered_jaccard.append(_jaccard(left_com, right_com))
        centered.append(similarity)
    observed = _difference(jaccard, cosine)
    low, high = _bootstrap(
        jaccard, cosine, samples=args.bootstrap_samples, seed=args.seed
    )
    rng = np.random.default_rng(args.seed)
    random_cosine = cosine.copy()
    rng.shuffle(random_cosine)
    random_difference = _difference(jaccard, random_cosine)
    result = {
        "dataset": args.dataset,
        "lph_column": args.lph_column,
        "network": str(args.network),
        "n_edges": int(jaccard.size),
        "n_dropped_few_shared_items": dropped,
        "n_jaccard_gt_0_5": int((jaccard > 0.5).sum()),
        "n_jaccard_eq_0": int((jaccard == 0.0).sum()),
        "mean_cosine_high_jaccard": float(cosine[jaccard > 0.5].mean())
        if (jaccard > 0.5).any()
        else None,
        "mean_cosine_zero_jaccard": float(cosine[jaccard == 0.0].mean())
        if (jaccard == 0.0).any()
        else None,
        "difference": observed,
        "ci_low": low,
        "ci_high": high,
        "ci_excludes_0": bool(low > 0.0 or high < 0.0),
        "shuffled_ratings_difference": random_difference,
        "spearman_raw_cosine": _spearman(jaccard, cosine)[0],
        "spearman_raw_cosine_p": _spearman(jaccard, cosine)[1],
        "spearman_centered_cosine": _spearman(
            np.array(centered_jaccard), np.array(centered)
        )[0],
        "spearman_centered_cosine_p": _spearman(
            np.array(centered_jaccard), np.array(centered)
        )[1],
        "lph_n_edges": int(lph_distance.size),
        "lph_n_dropped": lph_dropped,
        "lph_distance_p25": float(lph_low_cut),
        "lph_distance_p75": float(lph_high_cut),
        "lph_n_similar": int((lph_distance <= lph_low_cut).sum()),
        "lph_n_different": int((lph_distance >= lph_high_cut).sum()),
        "lph_mean_taste_similar": float(lph_taste[lph_distance <= lph_low_cut].mean()),
        "lph_mean_taste_different": float(
            lph_taste[lph_distance >= lph_high_cut].mean()
        ),
        "lph_difference": lph_effect,
        "lph_ci_low": lph_ci_low,
        "lph_ci_high": lph_ci_high,
        "lph_ci_excludes_0": bool(lph_ci_low > 0.0 or lph_ci_high < 0.0),
        "lph_spearman_distance_vs_taste": lph_rho,
        "lph_spearman_p": lph_p,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
