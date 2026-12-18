"""Leave-user-out NetInf + DEMON/LPH. Writes only under lph_insertion/leave_out/."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import networkx as nx
import pandas as pd

from config import Defaults, Paths
from networks.communities.detection import (
    compute_node_community_membership,
    detect_overlapping_communities,
)
from networks.communities.lph import (
    compute_local_pluralistic_homophily,
    compute_local_pluralistic_homophily_hv,
    compute_lph_paper,
)
from networks.delta import compute_k_from_nodes, count_cascade_nodes
from networks.network_io import directed_to_undirected, load_as_networkx
from scripts.lph_insertion.paths import (
    PRIMARY_INDEX,
    PRIMARY_MODEL,
    USER_ID_OFFSET,
    InsertionPaths,
    powerlaw_alpha,
)


def read_cascades(path: Path) -> tuple[list[str], list[list[tuple[str, str]]]]:
    header: list[str] = []
    records: list[list[tuple[str, str]]] = []
    in_records = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            in_records = True
            continue
        if in_records:
            parts = line.split(",")
            records.append(list(zip(parts[0::2], parts[1::2])))
        else:
            header.append(line)
    return header, records


def write_cascades_without_user(
    header: list[str],
    records: list[list[tuple[str, str]]],
    user: int,
    out: Path,
) -> None:
    """Keep the user in the node header (isolated) but drop them from all cascades."""
    node = str(USER_ID_OFFSET + user)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(header) + "\n\n")
        for record in records:
            kept = [pair for pair in record if pair[0] != node]
            if len(kept) >= 2:
                fh.write(",".join(x for pair in kept for x in pair) + "\n")


def run_netinf(cascades: Path, alpha: float, k: int, stem: str, dest: Path) -> Path:
    netinf_dir = Paths.NETINF_BIN.parent
    subprocess.run(
        [
            str(Paths.NETINF_BIN),
            f"-i:{cascades.resolve()}",
            f"-o:{stem}",
            "-m:1",
            f"-e:{k}",
            f"-a:{alpha}",
        ],
        cwd=str(netinf_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    produced = netinf_dir / f"{stem}.txt"
    if not produced.exists():
        raise FileNotFoundError(f"NetInf did not write {produced}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(produced), dest)
    (netinf_dir / f"{stem}-edge.info").unlink(missing_ok=True)
    return dest


def save_communities(graph: nx.Graph, out: Path) -> dict:
    # DEMON/cdlib uses tqdm; disable bars so a killed worker does not spam __del__ noise.
    os.environ.setdefault("TQDM_DISABLE", "1")
    communities = detect_overlapping_communities(graph)
    membership = compute_node_community_membership(list(graph.nodes()), communities)
    jaccard = compute_local_pluralistic_homophily(graph, membership)
    htilde, s_values, delta = compute_lph_paper(graph, membership)
    hv = compute_local_pluralistic_homophily_hv(graph, membership)
    rows = []
    for node in sorted(graph.nodes()):
        owned = sorted(membership.get(node, set()))
        rows.append(
            {
                "UserId": int(node),
                "num_communities": len(owned),
                "community_ids": ";".join(map(str, owned)),
                "local_pluralistic_hom": jaccard.get(node, 0.0),
                "s_v": s_values.get(node, 0),
                "delta_v": delta.get(node, 0.0),
                "lph_score": htilde.get(node, 0.0),
                "lph_hv": hv.get(node, 0.0),
            }
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return {
        "membership": membership,
        "htilde": htilde,
        "hv": hv,
        "n_communities": len(communities),
        "n_edges_undirected": graph.number_of_edges(),
    }


def artefact_state(paths: InsertionPaths, user: int) -> str:
    """ready | needs_communities | needs_netinf."""
    net = paths.network_file(user).exists()
    com = paths.communities_file(user).exists()
    meta = (paths.user_dir(user) / "meta.json").exists()
    if net and com and meta:
        return "ready"
    if net:
        return "needs_communities"
    return "needs_netinf"


def _write_meta(paths: InsertionPaths, user: int, info: dict, alpha: float, k: int) -> dict:
    net_path = paths.network_file(user)
    com_path = paths.communities_file(user)
    meta = {
        "user": user,
        "model": PRIMARY_MODEL,
        "index": PRIMARY_INDEX,
        "alpha": alpha,
        "edge_budget_netinf": k,
        "network": str(net_path.relative_to(paths.dp.BASE)),
        "communities": str(com_path.relative_to(paths.dp.BASE)),
        "n_communities": info["n_communities"],
        "n_edges_undirected": info["n_edges_undirected"],
        "degree_held_out": 0,
    }
    (paths.user_dir(user) / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def prepare_user(
    user: int,
    *,
    paths: InsertionPaths,
    header: list[str],
    records: list[list[tuple[str, str]]],
    alpha: float,
    k: int,
    force: bool = False,
) -> dict:
    paths.assert_not_overwriting_pipeline()
    udir = paths.user_dir(user)
    net_path = paths.network_file(user)
    com_path = paths.communities_file(user)
    meta_path = udir / "meta.json"
    state = artefact_state(paths, user)
    if state == "ready" and not force:
        return json.loads(meta_path.read_text(encoding="utf-8"))

    udir.mkdir(parents=True, exist_ok=True)
    cascades = udir / "cascades_without_user.txt"

    if force or state == "needs_netinf":
        write_cascades_without_user(header, records, user, cascades)
        stem = f"lph_ins_u{user:04d}_{PRIMARY_MODEL}_{PRIMARY_INDEX:03d}"
        run_netinf(cascades, alpha, k, stem, net_path)

    directed, _ = load_as_networkx(net_path)
    undirected = directed_to_undirected(directed, method="union")
    if user not in undirected:
        undirected.add_node(user)
        directed.add_node(user)
    if undirected.degree(user) != 0:
        raise RuntimeError(f"held-out user {user} still has edges after leave-out")

    info = save_communities(undirected, com_path)
    meta = _write_meta(paths, user, info, alpha, k)
    cascades.unlink(missing_ok=True)
    return meta


def prepare_all(
    users: list[int],
    *,
    paths: InsertionPaths,
    force: bool = False,
    workers: int = 1,
) -> list[dict]:
    paths.ensure()
    paths.assert_not_overwriting_pipeline()
    header, records = read_cascades(paths.dp.CASCADES)
    alpha = powerlaw_alpha()
    n_nodes = count_cascade_nodes(paths.dp.CASCADES)
    k = compute_k_from_nodes(n_nodes, avg_degree=Defaults.K_AVG_DEGREE)

    n = len(users)
    already = sum(1 for u in users if artefact_state(paths, u) == "ready") if not force else 0
    need_com = sum(1 for u in users if artefact_state(paths, u) == "needs_communities") if not force else 0
    need_net = n - already - need_com if not force else n
    print(
        f"[prepare] users={n} workers={workers} force={force} "
        f"ready={already} resume_communities={need_com} need_netinf={need_net}",
        flush=True,
    )

    rows: list[dict] = []
    lock = threading.Lock()
    done = 0
    t0 = time.time()

    def _one(user: int) -> dict:
        nonlocal done
        before = artefact_state(paths, user) if not force else "needs_netinf"
        phase = "skip" if before == "ready" and not force else (
            "communities" if before == "needs_communities" else "netinf+communities"
        )
        meta = prepare_user(
            user, paths=paths, header=header, records=records, alpha=alpha, k=k, force=force
        )
        with lock:
            done += 1
            i = done
            elapsed = time.time() - t0
            rate = i / elapsed if elapsed > 0 else 0.0
            eta = (n - i) / rate if rate > 0 else float("nan")
            print(
                f"[prepare] {i}/{n} user={user} phase={phase} "
                f"communities={meta.get('n_communities')} "
                f"elapsed_s={elapsed:.0f} eta_s={eta:.0f}",
                flush=True,
            )
        return meta

    if workers <= 1:
        for user in users:
            rows.append(_one(user))
        return rows

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_one, user): user for user in users}
        for fut in as_completed(futures):
            rows.append(fut.result())
    rows.sort(key=lambda r: r["user"])
    print(f"[prepare] finished {len(rows)}/{n} in {time.time() - t0:.0f}s", flush=True)
    return rows
