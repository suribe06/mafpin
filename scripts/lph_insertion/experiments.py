"""Experiment 1 (structural) and Experiment 2 (predictive)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.lph_insertion.data import RatingBundle, seed_and_holdout
from scripts.lph_insertion.insert import METHODS, apply_edges, load_view, select_neighbors
from scripts.lph_insertion.metrics import fit_bias, item_means, predict_scores, structural_metrics
from scripts.lph_insertion.paths import InsertionPaths


def _ratings_without_holdout(
    ratings: dict[int, dict[int, float]],
    user: int,
    seed: dict[int, float],
) -> dict[int, dict[int, float]]:
    """Train ratings for bias fitting: drop the cold user's non-seed train ratings."""
    out = {u: dict(items) for u, items in ratings.items() if u != user}
    if seed:
        out[user] = dict(seed)
    return out


def run_user_methods(
    user: int,
    *,
    paths: InsertionPaths,
    bundle: RatingBundle,
    seed_size: int,
    rng: np.random.Generator,
    base_global,
    means_global,
) -> list[dict]:
    net = paths.network_file(user)
    com = paths.communities_file(user)
    if not net.exists() or not com.exists():
        raise FileNotFoundError(f"missing leave-out artefacts for user {user}; run prepare first")
    view = load_view(net, com)
    seed, holdout = seed_and_holdout(bundle.train, bundle.test, user, seed_size)
    if seed_size > 0 and not seed:
        return []
    if not holdout:
        return []

    # Refit baseline excluding this user's non-seed ratings (no leakage of holdout).
    local_ratings = _ratings_without_holdout(bundle.ratings, user, seed)
    base = fit_bias(local_ratings, bundle.n_users, bundle.n_items)
    means = item_means(local_ratings)

    rows = []
    for method in METHODS:
        neighbors = select_neighbors(
            method, user=user, seed=seed, ratings=bundle.ratings, view=view, rng=rng
        )
        graph = apply_edges(view, user, neighbors)
        structural = structural_metrics(view, user, neighbors, graph)
        predictive = predict_scores(
            holdout, user=user, neighbors=neighbors, ratings=bundle.ratings, base=base, item_means=means
        )
        rows.append(
            {
                "user": user,
                "seed_size": seed_size,
                "method": method,
                "budget": view.budget,
                "n_seed": len(seed),
                **structural,
                **predictive,
                "rmse_item_global": predict_scores(
                    holdout,
                    user=user,
                    neighbors=[],
                    ratings=bundle.ratings,
                    base=base_global,
                    item_means=means_global,
                )["rmse_item"],
            }
        )
    return rows


def run_experiments(
    users: list[int],
    *,
    paths: InsertionPaths,
    bundle: RatingBundle,
    seed_sizes: list[int],
    seed: int,
    out_stem: str,
) -> pd.DataFrame:
    paths.ensure()
    base_global = fit_bias(bundle.ratings, bundle.n_users, bundle.n_items)
    means_global = item_means(bundle.ratings)
    rows: list[dict] = []
    for seed_size in seed_sizes:
        rng = np.random.default_rng(seed + seed_size)
        for user in users:
            try:
                part = run_user_methods(
                    user,
                    paths=paths,
                    bundle=bundle,
                    seed_size=seed_size,
                    rng=rng,
                    base_global=base_global,
                    means_global=means_global,
                )
            except Exception as exc:  # noqa: BLE001 — keep batch running; log per user
                part = [{"user": user, "seed_size": seed_size, "method": "ERROR", "error": str(exc)}]
            rows.extend(part)
            print("user", user, "seed", seed_size, "rows", len(part), flush=True)
    frame = pd.DataFrame(rows)
    out = paths.results / f"{out_stem}.csv"
    frame.to_csv(out, index=False)
    summary = summarize(frame)
    (paths.results / f"{out_stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("wrote", out, flush=True)
    return frame


def summarize(frame: pd.DataFrame) -> dict:
    ok = frame[frame["method"] != "ERROR"].copy()
    if ok.empty:
        return {"n": 0}
    out: dict = {"n_rows": int(len(ok)), "by_method": {}}
    for (seed_size, method), group in ok.groupby(["seed_size", "method"]):
        out["by_method"][f"seed{seed_size}/{method}"] = {
            "n_users": int(group["user"].nunique()),
            "mean_hv_abs_dev": float(group["hv_abs_dev_from_median"].mean()),
            "mean_neighbor_jaccard": float(group["neighbor_community_jaccard"].mean()),
            "mean_rmse_neighbors": float(group["rmse_neighbors"].mean()),
            "mean_rmse_item": float(group["rmse_item"].mean()),
            "mean_rmse_baseline": float(group["rmse_baseline"].mean()),
            "frac_neighbors_beats_item": float((group["rmse_neighbors"] < group["rmse_item"]).mean()),
        }
    return out


def write_exp3_placeholder(paths: InsertionPaths) -> Path:
    path = paths.results / "exp3_factorial_insertion_x_neighbors.TODO.md"
    path.write_text(
        "# Exp 3 — no implementado aún\n\n"
        "Diseño factorial inserción × uso de vecinos (especificacion.md §11).\n"
        "Cableado en `run_lph_insertion.sh`; falta el adaptador B0/B1 sobre MAFPIN.\n",
        encoding="utf-8",
    )
    return path


def write_exp4_placeholder(paths: InsertionPaths) -> Path:
    path = paths.results / "exp4_factorial_insertion_x_init.TODO.md"
    path.write_text(
        "# Exp 4 — no implementado aún\n\n"
        "Diseño factorial inserción × inicialización de ratings (especificacion.md §12).\n",
        encoding="utf-8",
    )
    return path


def write_exp5_placeholder(paths: InsertionPaths) -> Path:
    path = paths.results / "exp5_seed_sensitivity.TODO.md"
    path.write_text(
        "# Exp 5 — no implementado aún\n\n"
        "Sensibilidad a la cantidad de información inicial (especificacion.md §13).\n"
        "La ablación seed_size∈{0,5} de Exp 1–2 es un primer corte, no el experimento completo.\n",
        encoding="utf-8",
    )
    return path
