#!/usr/bin/env python3
"""Does a community's mean rating of a product beat the item mean?

Each community the user belongs to contributes its train mean of that item,
with equal weight per community. h̃ is not part of the prediction. Afterwards,
users in the top and bottom quarters of h̃ are compared on their absolute
error against that community prediction. Test ratings are not used to build
communities or means.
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


def community_mean(
    member_of: set[int] | list[int],
    sums: dict[int, dict[int, tuple[float, int]]],
    item: int,
    own: float | None,
) -> tuple[float, float] | None:
    """Equal-weight mean of per-community train means. Also returns mean rater count."""
    values: list[float] = []
    raters: list[int] = []
    for community in member_of:
        pair = sums.get(community, {}).get(item)
        if pair is None:
            continue
        total, count = pair
        if own is not None:
            total -= own
            count -= 1
        if count <= 0:
            continue
        values.append(total / count)
        raters.append(count)
    if not values:
        return None
    return float(sum(values) / len(values)), float(sum(raters) / len(raters))


def _community_sums(
    members: dict[int, list[int]],
    ratings: dict[int, dict[int, float]],
) -> dict[int, dict[int, tuple[float, int]]]:
    sums: dict[int, dict[int, tuple[float, int]]] = {}
    for community, users in members.items():
        totals: dict[int, float] = {}
        counts: dict[int, int] = {}
        for user in users:
            for item, rating in ratings.get(user, {}).items():
                totals[item] = totals.get(item, 0.0) + rating
                counts[item] = counts.get(item, 0) + 1
        sums[community] = {item: (totals[item], counts[item]) for item in totals}
    return sums


def _item_sums(
    ratings: dict[int, dict[int, float]],
) -> dict[int, tuple[float, int]]:
    totals: dict[int, float] = {}
    counts: dict[int, int] = {}
    for items in ratings.values():
        for item, rating in items.items():
            totals[item] = totals.get(item, 0.0) + rating
            counts[item] = counts.get(item, 0) + 1
    return {item: (totals[item], counts[item]) for item in totals}


def score_network(
    test: pd.DataFrame,
    ratings: dict[int, dict[int, float]],
    communities: dict[int, set[int]],
    lph: dict[int, float],
    *,
    samples: int,
    seed: int,
) -> dict[str, float | int | bool]:
    """RMSE gap and h̃-quartile gap for one network, with user-level bootstrap CIs."""
    members: dict[int, list[int]] = {}
    for user, owned in communities.items():
        for community in owned:
            members.setdefault(community, []).append(user)
    sums = _community_sums(members, ratings)
    items = _item_sums(ratings)

    per_user: dict[int, list[float]] = {}
    rater_sum = 0.0
    rater_n = 0
    for user, item, truth in test[["UserId", "ItemId", "Rating"]].itertuples(index=False):
        user, item = int(user), int(item)
        owned = communities.get(user)
        if not owned or user not in lph:
            continue
        own = ratings.get(user, {}).get(item)
        predicted = community_mean(owned, sums, item, own)
        if predicted is None or item not in items:
            continue
        total, count = items[item]
        if own is not None:
            total -= own
            count -= 1
        if count <= 0:
            continue
        community_pred, mean_raters = predicted
        observed = float(truth)
        bucket = per_user.setdefault(user, [0.0, 0.0, 0.0, 0.0])
        bucket[0] += (total / count - observed) ** 2
        bucket[1] += (community_pred - observed) ** 2
        bucket[2] += 1.0
        bucket[3] += abs(community_pred - observed)
        rater_sum += mean_raters
        rater_n += 1

    users = np.array(list(per_user), dtype=int)
    sse_item = np.array([per_user[int(user)][0] for user in users])
    sse_community = np.array([per_user[int(user)][1] for user in users])
    counts = np.array([per_user[int(user)][2] for user in users])
    abs_error = np.array([per_user[int(user)][3] for user in users])
    mae = abs_error / counts
    scores = np.array([lph[int(user)] for user in users])
    n_ratings = int(counts.sum())
    rmse_item = float(np.sqrt(sse_item.sum() / n_ratings))
    rmse_community = float(np.sqrt(sse_community.sum() / n_ratings))

    low_cut, high_cut = np.quantile(scores, [0.25, 0.75])
    low = scores <= low_cut
    high = scores >= high_cut
    mae_low = float(mae[low].mean())
    mae_high = float(mae[high].mean())

    rng = np.random.default_rng(seed)
    n_users = len(users)
    boot_rmse = np.empty(samples)
    boot_lph = np.empty(samples)
    for draw_index in range(samples):
        picked = rng.integers(0, n_users, size=n_users)
        weight = np.bincount(picked, minlength=n_users).astype(float)
        denom = float(np.dot(weight, counts))
        boot_rmse[draw_index] = np.sqrt(np.dot(weight, sse_community) / denom) - np.sqrt(
            np.dot(weight, sse_item) / denom
        )
        high_weight = float(weight[high].sum())
        low_weight = float(weight[low].sum())
        if high_weight == 0.0 or low_weight == 0.0:
            boot_lph[draw_index] = np.nan
            continue
        boot_lph[draw_index] = (
            np.dot(weight[high], mae[high]) / high_weight
            - np.dot(weight[low], mae[low]) / low_weight
        )
    rmse_lo, rmse_hi = np.quantile(boot_rmse, [0.025, 0.975])
    finite = boot_lph[np.isfinite(boot_lph)]
    lph_lo, lph_hi = np.quantile(finite, [0.025, 0.975])
    return {
        "n_ratings": n_ratings,
        "n_users": int(n_users),
        "n_test": int(len(test)),
        "rmse_item": rmse_item,
        "rmse_community": rmse_community,
        "rmse_diff": rmse_community - rmse_item,
        "rmse_ci_low": float(rmse_lo),
        "rmse_ci_high": float(rmse_hi),
        "rmse_ci_below_0": bool(rmse_hi < 0.0),
        "mean_raters": rater_sum / rater_n,
        "lph_low_cut": float(low_cut),
        "lph_high_cut": float(high_cut),
        "n_low": int(low.sum()),
        "n_high": int(high.sum()),
        "mae_low": mae_low,
        "mae_high": mae_high,
        "lph_diff": mae_high - mae_low,
        "lph_ci_low": float(lph_lo),
        "lph_ci_high": float(lph_hi),
        "lph_ci_below_0": bool(lph_hi < 0.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="movielens")
    parser.add_argument("--model", default="powerlaw")
    parser.add_argument("--n-networks", type=int, default=100)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lph-column", default="lph_hv")
    args = parser.parse_args()

    from recommender.data import load_and_split_dataset

    _, train, test = load_and_split_dataset(args.dataset)
    ratings = _ratings_by_user(train)
    root = Path("data") / args.dataset / "communities" / args.model
    rows = []
    for index in range(args.n_networks):
        path = root / f"communities_{args.model}_{index:03d}.csv"
        effect = score_network(
            test,
            ratings,
            _community_sets(path),
            _lph_scores(path, column=args.lph_column),
            samples=args.bootstrap_samples,
            seed=args.seed,
        )
        effect.update({"model": args.model, "index": index, "lph_column": args.lph_column})
        rows.append(effect)
        print(
            index,
            round(effect["rmse_diff"], 4),
            effect["rmse_ci_below_0"],
            round(effect["lph_diff"], 4),
            effect["lph_ci_below_0"],
            flush=True,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    frame = pd.DataFrame(rows)
    print(
        "networks", len(frame),
        "item", round(frame["rmse_item"].mean(), 4),
        "community", round(frame["rmse_community"].mean(), 4),
        "community_better", int(frame["rmse_ci_below_0"].sum()),
        "lph_closer", int(frame["lph_ci_below_0"].sum()),
        "mae_high", round(frame["mae_high"].mean(), 4),
        "mae_low", round(frame["mae_low"].mean(), 4),
    )


if __name__ == "__main__":
    main()
