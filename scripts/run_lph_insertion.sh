#!/usr/bin/env bash
# LPH-guided cold-start insertion experiments (especificacion.md).
# Decisions: docs/experiments/lph_cold_start/decisions_implementacion.md
#
# IMPORTANT: leave-user-out networks are written under
#   data/<dataset>/lph_insertion/leave_out/
# They do NOT overwrite data/<dataset>/inferred_networks/ or communities/.
#
# Usage examples:
#   ./scripts/run_lph_insertion.sh status
#   ./scripts/run_lph_insertion.sh prepare --limit 5 --workers 4
#   ./scripts/run_lph_insertion.sh evaluate --limit 5 --also-zero-seed
#   ./scripts/run_lph_insertion.sh all --limit 5 --also-zero-seed
#   ./scripts/run_lph_insertion.sh all --also-zero-seed          # full user set; long-running
#   ./scripts/run_lph_insertion.sh exp3                          # placeholder only

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

DATASET="${DATASET:-movielens}"
PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PYTHON="$ROOT/.venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

CMD="${1:-}"
shift || true

LOG_DIR="${ROOT}/data/${DATASET}/lph_insertion/logs"
mkdir -p "$LOG_DIR"

run_py() {
  local stage="$1"; shift
  local stamp
  stamp="$(date +%Y%m%d_%H%M%S)"
  local log="${LOG_DIR}/${stamp}_${stage}.log"
  echo "[lph_insertion] stage=${stage} dataset=${DATASET} args=$*"
  echo "[lph_insertion] log=${log}"
  # Line-buffer python so progress shows live when tee'd.
  if command -v stdbuf >/dev/null 2>&1; then
    stdbuf -oL -eL "$PYTHON" -u -m scripts.lph_insertion "$stage" --dataset "$DATASET" "$@" 2>&1 | tee -a "$log"
  else
    "$PYTHON" -u -m scripts.lph_insertion "$stage" --dataset "$DATASET" "$@" 2>&1 | tee -a "$log"
  fi
}

case "$CMD" in
  status|prepare|evaluate|exp1|exp2|exp3|exp4|exp5)
    run_py "$CMD" "$@"
    ;;
  all)
    # End-to-end for Exp 1–2 (single evaluate pass). Exp 3–5 only write TODO markers.
    run_py prepare "$@"
    run_py evaluate "$@"
    run_py exp3 "$@"
    run_py exp4 "$@"
    run_py exp5 "$@"
    echo "[lph_insertion] done. Results under data/${DATASET}/lph_insertion/results/"
    ;;
  *)
    cat <<EOF
Usage: $0 {status|prepare|evaluate|exp1|exp2|exp3|exp4|exp5|all} [options]

Options (passed through to the Python CLI):
  --limit N           subsample N users (recommended smoke test)
  --users 1,2,3       explicit UserIds
  --seed 42
  --seed-size 5       probe ratings (default 5)
  --also-zero-seed    also run the 0-rating ablation
  --workers 4         parallel NetInf leave-out jobs
  --force             recompute leave-out networks

Environment:
  DATASET=movielens   dataset name
  PYTHON=...          python binary (default: .venv/bin/python)

Stages:
  prepare   leave-user-out NetInf + DEMON/LPH  [SLOW; writes lph_insertion/leave_out only]
  evaluate  Exp1 structural + Exp2 predictive in one CSV
  exp1/exp2 aliases of evaluate with different output names
  exp3-5    NOT IMPLEMENTED YET (write TODO stubs)
  all       prepare + evaluate + exp3-5 stubs
EOF
    exit 1
    ;;
esac
