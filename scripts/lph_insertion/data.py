"""Train/test ratings and seed/held-out split for insertion experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from recommender.data import load_and_split_dataset
from scripts.lph_taste_similarity import _ratings_by_user


@dataclass
class RatingBundle:
    train: pd.DataFrame
    test: pd.DataFrame
    ratings: dict[int, dict[int, float]]
    n_users: int
    n_items: int


def load_bundle(dataset: str = "movielens") -> RatingBundle:
    _, train, test = load_and_split_dataset(dataset)
    overlap = train.merge(test, on=["UserId", "ItemId"])
    if not overlap.empty:
        raise RuntimeError("train/test share user-item pairs")
    n_users = int(max(train.UserId.max(), test.UserId.max())) + 1
    n_items = int(max(train.ItemId.max(), test.ItemId.max())) + 1
    return RatingBundle(train, test, _ratings_by_user(train), n_users, n_items)


def seed_and_holdout(
    train: pd.DataFrame,
    test: pd.DataFrame,
    user: int,
    seed_size: int,
) -> tuple[dict[int, float], list[tuple[int, float]]]:
    """Earliest *seed_size* train ratings as probe; remaining train + all test as holdout."""
    user_train = train[train.UserId == user].sort_values("timestamp", kind="mergesort")
    if seed_size > 0 and len(user_train) < seed_size:
        return {}, []
    seed_rows = user_train.head(seed_size) if seed_size > 0 else user_train.iloc[0:0]
    rest = user_train.iloc[seed_size:]
    seed = {int(i): float(r) for i, r in zip(seed_rows.ItemId, seed_rows.Rating)}
    holdout = [(int(i), float(r)) for i, r in zip(rest.ItemId, rest.Rating)]
    user_test = test[test.UserId == user]
    holdout.extend((int(i), float(r)) for i, r in zip(user_test.ItemId, user_test.Rating))
    return seed, holdout


def candidate_users(bundle: RatingBundle, seed_size: int, limit: int | None, seed: int) -> list[int]:
    """Users with enough train ratings for the seed split (or any train rating if seed_size=0)."""
    counts = bundle.train.groupby("UserId").size()
    need = max(seed_size, 1)
    users = [int(u) for u, n in counts.items() if n >= need]
    users.sort()
    if limit is not None and limit < len(users):
        rng = np.random.default_rng(seed)
        users = sorted(int(u) for u in rng.choice(users, size=limit, replace=False))
    return users
