#!/usr/bin/env python3
"""Predict held-out ratings from neighbors chosen with a few train ratings.

The neighbor list is fixed from those ratings. A network only decides which of
those neighbors share a community and how close their h̃ is. Test ratings are
never used to choose neighbors or to build the profile.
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

from scripts.lph_taste_similarity import _community_sets, _lph_scores, _ratings_by_user


def first_probe(train: pd.DataFrame, n: int) -> dict[int, dict[int, float]]:
    """Earliest *n* train ratings of each user, in timestamp order."""
    ordered = train.sort_values(["UserId", "timestamp"], kind="mergesort")
    probes: dict[int, dict[int, float]] = {}
    for user, group in ordered.groupby("UserId", sort=False):
        head = group.head(n)
        if len(head) < n:
            continue
        probes[int(user)] = {
            int(item): float(rating)
            for item, rating in zip(head["ItemId"], head["Rating"])
        }
    return probes


def _cosine(left: dict[int, float], right: dict[int, float]) -> float | None:
    shared = left.keys() & right.keys()
    if len(shared) < 2:
        return None
    a = np.array([left[item] for item in shared], dtype=float)
    b = np.array([right[item] for item in shared], dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0.0:
        return None
    return float(np.dot(a, b) / denom)


def top_neighbors(
    probes: dict[int, dict[int, float]],
    ratings: dict[int, dict[int, float]],
    k: int,
) -> dict[int, list[int]]:
    """Up to *k* other users most similar on the probe items."""
    chosen: dict[int, list[int]] = {}
    users = list(probes)
    for user in users:
        scored: list[tuple[float, int]] = []
        probe = probes[user]
        for other in users:
            if other == user:
                continue
            similarity = _cosine(probe, ratings.get(other, {}))
            if similarity is None:
                continue
            scored.append((similarity, other))
        scored.sort(reverse=True)
        chosen[user] = [other for _, other in scored[:k]]
    return chosen


def item_means(ratings: dict[int, dict[int, float]]) -> dict[int, float]:
    total: dict[int, float] = {}
    count: dict[int, int] = {}
    for items in ratings.values():
        for item, rating in items.items():
            total[item] = total.get(item, 0.0) + rating
            count[item] = count.get(item, 0) + 1
    return {item: total[item] / count[item] for item in total}


def predict_network(
    test: pd.DataFrame,
    ratings: dict[int, dict[int, float]],
    neighbors: dict[int, list[int]],
    communities: dict[int, set[int]],
    lph: dict[int, float],
    means: dict[int, float],
) -> dict[str, float]:
    """RMSE of item mean, community profile and h̃-weighted profile on one network."""
    err_item: list[float] = []
    err_com: list[float] = []
    err_lph: list[float] = []
    for user, item, truth in test[["UserId", "ItemId", "Rating"]].itertuples(index=False):
        user, item = int(user), int(item)
        if user not in lph or user not in neighbors:
            continue
        mine = communities.get(user, set())
        if not mine:
            continue
        values: list[tuple[float, float]] = []
        for other in neighbors[user]:
            if other not in lph or mine.isdisjoint(communities.get(other, set())):
                continue
            rating = ratings.get(other, {}).get(item)
            if rating is None:
                continue
            values.append((rating, abs(lph[user] - lph[other])))
        if not values:
            continue
        community = float(np.mean([rating for rating, _ in values]))
        weights = np.exp(-np.array([gap for _, gap in values]))
        weighted = float(np.dot(weights, [rating for rating, _ in values]) / weights.sum())
        observed = float(truth)
        err_item.append((means[item] - observed) ** 2)
        err_com.append((community - observed) ** 2)
        err_lph.append((weighted - observed) ** 2)
    if not err_lph:
        return {"n": 0, "rmse_item": float("nan"), "rmse_community": float("nan"), "rmse_lph": float("nan")}
    return {
        "n": len(err_lph),
        "rmse_item": float(np.sqrt(np.mean(err_item))),
        "rmse_community": float(np.sqrt(np.mean(err_com))),
        "rmse_lph": float(np.sqrt(np.mean(err_lph))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="movielens")
    parser.add_argument("--probe-size", type=int, default=5)
    parser.add_argument("--neighbors", type=int, default=30)
    parser.add_argument("--models", nargs="+", default=["powerlaw", "exponential", "rayleigh"])
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lph-column", default="lph_hv")
    args = parser.parse_args()

    from recommender.data import load_and_split_dataset

    _, train, test = load_and_split_dataset(args.dataset)
    ratings = _ratings_by_user(train)
    probes = first_probe(train, args.probe_size)
    neighbors = top_neighbors(probes, ratings, args.neighbors)
    means = item_means(ratings)
    grid = json.loads(args.grid.read_text())
    zone = {
        (row["model"], int(row["index"]))
        for row in grid
        if row.get("ci_above_0") and row["model"] != "powerlaw"
    }
    root = Path("data") / args.dataset
    shorts = {"exponential": "expo", "powerlaw": "power", "rayleigh": "ray"}
    rows = []
    for model in args.models:
        short = shorts[model]
        for index in range(100):
            if model != "powerlaw" and (model, index) not in zone:
                continue
            com = root / "communities" / model / f"communities_{model}_{index:03d}.csv"
            effect = predict_network(
                test,
                ratings,
                neighbors,
                _community_sets(com),
                _lph_scores(com, column=args.lph_column),
                means,
            )
            effect.update({"model": model, "index": index, "lph_column": args.lph_column})
            rows.append(effect)
            print(model, index, round(effect["rmse_lph"], 4), effect["n"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    frame = pd.DataFrame(rows)
    for model, group in frame.groupby("model"):
        print(
            model,
            "n", len(group),
            "item", round(group["rmse_item"].mean(), 4),
            "community", round(group["rmse_community"].mean(), 4),
            "lph", round(group["rmse_lph"].mean(), 4),
            "lph<both", int(((group["rmse_lph"] < group["rmse_item"]) & (group["rmse_lph"] < group["rmse_community"])).sum()),
        )


if __name__ == "__main__":
    main()
