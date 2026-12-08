#!/usr/bin/env python3
"""Train-only check: do neighbors who share communities rate more alike?

Protocol: docs/experiments/lph_guided_cold_start_protocol.md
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
    args = parser.parse_args()

    _, train, _ = load_and_split_dataset(dataset=args.dataset)
    graph, _ = load_as_networkx(args.network)
    graph = directed_to_undirected(graph, method="union")
    communities = _community_sets(args.communities)
    ratings = _ratings_by_user(train)
    jaccard, cosine, dropped = _eligible_edges(
        graph, communities, ratings, args.min_ratings
    )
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
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
