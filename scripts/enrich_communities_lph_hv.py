#!/usr/bin/env python3
"""Add lph_hv (Eq. 2) to existing community CSVs without recomputing DEMON.

In-place: only writes the column when missing (or with --force).
Also enriches leave-out communities under data/<ds>/lph_insertion/leave_out/.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DatasetPaths, Models
from networks.communities.lph import compute_local_pluralistic_homophily_hv
from networks.network_io import directed_to_undirected, load_as_networkx

COM_RE = re.compile(r"communities_(?P<model>[a-z]+)_(?P<idx>\d+)\.csv$")


def _membership_from_frame(frame: pd.DataFrame) -> dict[int, set[int]]:
    parsed: dict[int, set[int]] = {}
    for user, raw in frame.set_index("UserId")["community_ids"].fillna("").items():
        parsed[int(user)] = {
            int(part)
            for part in str(raw).split(";")
            if part not in {"", "nan", "None"}
        }
    return parsed


def _network_for_communities(dp: DatasetPaths, model: str, idx: str) -> Path:
    short = Models.SHORT[model]
    return dp.NETWORKS / model / f"inferred-network-{short}-{idx}.txt"


def enrich_frame(frame: pd.DataFrame, network: Path, force: bool = False) -> pd.DataFrame | None:
    if "lph_hv" in frame.columns and not force:
        return None
    directed, _ = load_as_networkx(network)
    graph = directed_to_undirected(directed, method="union")
    membership = _membership_from_frame(frame)
    for node in graph.nodes():
        membership.setdefault(int(node), set())
    hv = compute_local_pluralistic_homophily_hv(graph, membership)
    out = frame.copy()
    out["lph_hv"] = out["UserId"].map(lambda u: float(hv.get(int(u), 0.0)))
    # Keep a stable column order: insert after lph_score when present.
    cols = list(out.columns)
    cols = [c for c in cols if c != "lph_hv"]
    if "lph_score" in cols:
        i = cols.index("lph_score") + 1
        cols = cols[:i] + ["lph_hv"] + cols[i:]
    else:
        cols.append("lph_hv")
    return out[cols]


def enrich_pipeline(dp: DatasetPaths, force: bool = False) -> tuple[int, int]:
    updated = skipped = 0
    for model in Models.ALL:
        com_dir = dp.COMMUNITIES / model
        if not com_dir.exists():
            continue
        for path in sorted(com_dir.glob("communities_*.csv")):
            match = COM_RE.match(path.name)
            if not match:
                continue
            network = _network_for_communities(dp, match.group("model"), match.group("idx"))
            if not network.exists():
                print(f"skip missing network: {path.name}")
                skipped += 1
                continue
            frame = pd.read_csv(path)
            enriched = enrich_frame(frame, network, force=force)
            if enriched is None:
                skipped += 1
                continue
            enriched.to_csv(path, index=False)
            updated += 1
            print(f"enriched {path}")
    return updated, skipped


def enrich_leave_out(dp: DatasetPaths, force: bool = False) -> tuple[int, int]:
    leave = dp.BASE / "lph_insertion" / "leave_out"
    if not leave.exists():
        return 0, 0
    updated = skipped = 0
    for user_dir in sorted(leave.glob("user_*")):
        com = user_dir / "communities.csv"
        nets = list(user_dir.glob("inferred-network-*.txt"))
        if not com.exists() or not nets:
            skipped += 1
            continue
        frame = pd.read_csv(com)
        enriched = enrich_frame(frame, nets[0], force=force)
        if enriched is None:
            skipped += 1
            continue
        enriched.to_csv(com, index=False)
        updated += 1
    return updated, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="movielens")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-leave-out", action="store_true")
    args = parser.parse_args()
    dp = DatasetPaths(args.dataset)
    u, s = enrich_pipeline(dp, force=args.force)
    print(f"pipeline updated={u} skipped={s}")
    if not args.skip_leave_out:
        u2, s2 = enrich_leave_out(dp, force=args.force)
        print(f"leave_out updated={u2} skipped={s2}")


if __name__ == "__main__":
    main()
