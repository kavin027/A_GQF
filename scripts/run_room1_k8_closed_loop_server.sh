#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3 || echo /root/miniconda3/bin/python)}"
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
RUN_DIR="outputs/gqf/full_budget_sweep_with_uniform/room1_K8_full_s16"
METHODS=(initial coverage nbv_info_gain static_gqf agqf pop_gs_proxy agqf_oed)

for RUN_ID in 0 1 2; do
  "$PYTHON_BIN" scripts/run_3dgs_closed_loop_experiment.py \
    --data-root data/AriaMultiagent \
    --scene-name room1 \
    --run-dir "$RUN_DIR" \
    --output-root "outputs/gs_closed_loop/room1_K8_seed${RUN_ID}_server" \
    --methods "${METHODS[@]}" \
    --iterations 1000 \
    --device cuda \
    --seed "$RUN_ID" \
    --image-scale 0.5 \
    --max-test-views 24 \
    --max-init-points 120000 \
    --overwrite-export
done

mkdir -p outputs/gs_closed_loop/room1_K8_3seed_server
"$PYTHON_BIN" scripts/aggregate_closed_loop_summaries.py \
  --input-dirs \
    outputs/gs_closed_loop/room1_K8_seed0_server \
    outputs/gs_closed_loop/room1_K8_seed1_server \
    outputs/gs_closed_loop/room1_K8_seed2_server \
  --output-csv outputs/gs_closed_loop/room1_K8_3seed_server/closed_loop_summary_mean_std.csv
