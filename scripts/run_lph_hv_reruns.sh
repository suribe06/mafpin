#!/usr/bin/env bash
# Re-run LPH rating/insertion experiments using lph_hv (Eq. 2).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
OUT="$ROOT/data/movielens/validation/lph_hv"
mkdir -p "$OUT" "$OUT/logs"
export TQDM_DISABLE=1
export PYTHONUNBUFFERED=1

echo "[hv] taste grid 3×100"
"$PY" - <<'PY'
import json
from pathlib import Path
import numpy as np
from config import Models, DatasetPaths
import scripts.lph_taste_similarity as taste
from recommender.data import load_and_split_dataset
from networks.network_io import directed_to_undirected, load_as_networkx

out_dir = Path("data/movielens/validation/lph_hv")
_, train, _ = load_and_split_dataset(dataset="movielens")
ratings = taste._ratings_by_user(train)
dp = DatasetPaths("movielens")
# alpha grids (same as pipeline)
alphas = {
    "exponential": list(np.geomspace(1e-4, 1.0, 100)),  # placeholder overwritten below
}
# Prefer reading alpha from previous grid if present
prev = Path("data/movielens/validation/lph_taste_grid100.json")
alpha_by = {}
if prev.exists():
    for row in json.loads(prev.read_text()):
        alpha_by[(row["model"], int(row["index"]))] = row["alpha"]

grid = []
shorts = Models.SHORT
for model in Models.ALL:
    short = shorts[model]
    for index in range(100):
        net = dp.NETWORKS / model / f"inferred-network-{short}-{index:03d}.txt"
        com = dp.COMMUNITIES / model / f"communities_{model}_{index:03d}.csv"
        graph = directed_to_undirected(load_as_networkx(net)[0], method="union")
        communities = taste._community_sets(com)
        lph = taste._lph_scores(com, column="lph_hv")
        lph_distance, lph_taste, _ = taste._lph_distance_and_taste(graph, lph, ratings, 5)
        low_cut, high_cut = np.quantile(lph_distance, [0.25, 0.75])
        effect = taste._quartile_difference(lph_distance, lph_taste, float(low_cut), float(high_cut))
        boot = np.empty(1000)
        rng = np.random.default_rng(42)
        for i in range(1000):
            pick = rng.integers(0, lph_distance.size, size=lph_distance.size)
            boot[i] = taste._quartile_difference(
                lph_distance[pick], lph_taste[pick], float(low_cut), float(high_cut)
            )
        finite = boot[np.isfinite(boot)]
        ci_low = float(np.quantile(finite, 0.025))
        ci_high = float(np.quantile(finite, 0.975))
        rho, p = taste._spearman(lph_distance, lph_taste)
        row = {
            "n_edges": int(lph_distance.size),
            "n_similar": int((lph_distance <= low_cut).sum()),
            "n_different": int((lph_distance >= high_cut).sum()),
            "difference": float(effect),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "ci_above_0": bool(ci_low > 0.0),
            "spearman": float(rho),
            "spearman_p": float(p),
            "model": model,
            "index": index,
            "alpha": alpha_by.get((model, index)),
            "lph_column": "lph_hv",
        }
        grid.append(row)
        print(model, index, round(effect, 4), row["ci_above_0"], flush=True)
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "taste_grid100.json").write_text(json.dumps(grid, indent=2), encoding="utf-8")
print("wrote", out_dir / "taste_grid100.json", "above0", sum(r["ci_above_0"] for r in grid))
PY

echo "[hv] primary taste 068 ×3"
for model_short in "powerlaw:power" "exponential:expo" "rayleigh:ray"; do
  model="${model_short%%:*}"
  short="${model_short##*:}"
  "$PY" -u scripts/lph_taste_similarity.py \
    --dataset movielens \
    --network "data/movielens/inferred_networks/${model}/inferred-network-${short}-068.txt" \
    --communities "data/movielens/communities/${model}/communities_${model}_068.csv" \
    --lph-column lph_hv \
    --out "$OUT/taste_${model}_068.json" \
    > "$OUT/logs/taste_${model}_068.log" 2>&1
done

echo "[hv] community consensus ×3"
for model in exponential powerlaw rayleigh; do
  "$PY" -u scripts/lph_community_consensus.py \
    --dataset movielens --model "$model" --lph-column lph_hv \
    --out "$OUT/consensus_${model}.json" \
    > "$OUT/logs/consensus_${model}.log" 2>&1
done

echo "[hv] profile prediction"
"$PY" -u scripts/lph_profile_prediction.py \
  --dataset movielens \
  --grid "$OUT/taste_grid100.json" \
  --lph-column lph_hv \
  --out "$OUT/profile_prediction.json" \
  > "$OUT/logs/profile.log" 2>&1

echo "[hv] followups E1–E5"
"$PY" -u scripts/lph_consensus_followups.py \
  --only e1 e4 e2 e3 e5 \
  --lph-column lph_hv \
  --out-dir "$OUT/followups" \
  > "$OUT/logs/followups.log" 2>&1

echo "[hv] insertion prepare resume + evaluate"
./scripts/run_lph_insertion.sh prepare --workers 4
./scripts/run_lph_insertion.sh evaluate --also-zero-seed

echo "[hv] done"
