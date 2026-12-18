#!/usr/bin/env python3
"""CLI for LPH insertion experiments (Exp 1–2). See scripts/run_lph_insertion.sh."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.lph_insertion.data import candidate_users, load_bundle
from scripts.lph_insertion.experiments import (
    run_experiments,
    write_exp3_placeholder,
    write_exp4_placeholder,
    write_exp5_placeholder,
)
from scripts.lph_insertion.leave_out import artefact_state, prepare_all
from scripts.lph_insertion.paths import InsertionPaths, powerlaw_alpha


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=[
        "prepare", "evaluate", "exp1", "exp2", "exp3", "exp4", "exp5", "status",
    ])
    p.add_argument("--dataset", default="movielens")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None, help="Max users (random subsample with --seed)")
    p.add_argument("--users", type=str, default=None, help="Comma-separated UserIds")
    p.add_argument("--seed-size", type=int, default=5)
    p.add_argument("--also-zero-seed", action="store_true", help="Also run seed_size=0 ablation")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--force", action="store_true", help="Recompute leave-out networks")
    return p


def resolve_users(args, bundle) -> list[int]:
    if args.users:
        return [int(x) for x in args.users.split(",") if x.strip() != ""]
    # prepare: any train rating. evaluate with --also-zero-seed: allow seed_size=0 users too.
    if args.command == "prepare":
        need = 0
    elif getattr(args, "also_zero_seed", False):
        need = 0
    else:
        need = args.seed_size
    return candidate_users(bundle, need, args.limit, args.seed)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    paths = InsertionPaths(args.dataset)
    paths.ensure()
    paths.assert_not_overwriting_pipeline()
    bundle = load_bundle(args.dataset)
    users = resolve_users(args, bundle)

    if args.command == "status":
        states = [artefact_state(paths, u) for u in users]
        ready = sum(s == "ready" for s in states)
        need_com = sum(s == "needs_communities" for s in states)
        need_net = sum(s == "needs_netinf" for s in states)
        results = paths.results / "exp1_exp2.csv"
        print(json.dumps({
            "dataset": args.dataset,
            "phase": "prepare" if ready < len(users) else ("evaluate_pending" if not results.exists() else "done_or_results_present"),
            "users_requested": len(users),
            "leave_out_ready": ready,
            "resume_communities_only": need_com,
            "need_netinf": need_net,
            "evaluate_csv_exists": results.exists(),
            "alpha": powerlaw_alpha(),
            "root": str(paths.root),
            "pipeline_networks": str(paths.dp.NETWORKS),
            "note": "leave_out writes only under lph_insertion/; re-run prepare to resume",
        }, indent=2))
        return

    if args.command == "prepare":
        print(f"[cli] prepare dataset={args.dataset} users={len(users)} workers={args.workers} force={args.force}", flush=True)
        rows = prepare_all(users, paths=paths, force=args.force, workers=args.workers)
        paths.manifest.write_text(
            json.dumps({
                "dataset": args.dataset,
                "n_users": len(rows),
                "alpha": powerlaw_alpha(),
                "seed": args.seed,
                "users": [r["user"] for r in rows],
            }, indent=2),
            encoding="utf-8",
        )
        print(f"[cli] prepared {len(rows)} users under {paths.leave_out}", flush=True)
        return

    if args.command in {"evaluate", "exp1", "exp2"}:
        # One pass writes structural (Exp1) and predictive (Exp2) columns together.
        seed_sizes = [args.seed_size] + ([0] if args.also_zero_seed else [])
        stem = {
            "evaluate": "exp1_exp2_hv",
            "exp1": "exp1_structural_hv",
            "exp2": "exp2_predictive_hv",
        }[args.command]
        print(
            f"[cli] {args.command} users={len(users)} seed_sizes={seed_sizes} out={stem}.csv",
            flush=True,
        )
        run_experiments(
            users, paths=paths, bundle=bundle, seed_sizes=seed_sizes, seed=args.seed, out_stem=stem
        )
        return

    if args.command == "exp3":
        print("NOT IMPLEMENTED:", write_exp3_placeholder(paths))
        return
    if args.command == "exp4":
        print("NOT IMPLEMENTED:", write_exp4_placeholder(paths))
        return
    if args.command == "exp5":
        print("NOT IMPLEMENTED:", write_exp5_placeholder(paths))
        return


if __name__ == "__main__":
    main()
