#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3 || echo /root/miniconda3/bin/python)}"
export PATH="$(dirname "$PYTHON_BIN"):$PATH"

DATA_ROOT="${DATA_ROOT:-data/AriaMultiagent}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/gs_closed_loop/room1_repairaware_3dgs}"
ITERATIONS="${ITERATIONS:-1000}"
RUNS="${RUNS:-1}"
IMAGE_SCALE="${IMAGE_SCALE:-0.5}"
MAX_TEST_VIEWS="${MAX_TEST_VIEWS:-24}"
MAX_INIT_POINTS="${MAX_INIT_POINTS:-120000}"
FORCE="${FORCE:-0}"

DEFAULT_METHODS=(
  coverage
  nbv_info_gain
  static_gqf
  agqf
  soft_repairable_agqf
  cause_aware_agqf
)

REPAIR_METHODS=(
  agqf
  soft_repairable_agqf
  cause_aware_agqf
)

run_setting() {
  local label="$1"
  local run_dir="$2"
  shift 2
  local methods=("$@")
  local summary_dir="${OUTPUT_ROOT}/${label}_${RUNS}run"
  local input_dirs=()

  if [[ ! -d "$run_dir" ]]; then
    echo "Missing selection directory: $run_dir" >&2
    exit 1
  fi

  for run_id in $(seq 0 $((RUNS - 1))); do
    local out_dir="${OUTPUT_ROOT}/${label}_run${run_id}"
    input_dirs+=("$out_dir")

    if [[ "$FORCE" != "1" && -f "${out_dir}/closed_loop_summary.csv" ]]; then
      echo "Skipping existing ${out_dir}/closed_loop_summary.csv"
      continue
    fi

    "$PYTHON_BIN" scripts/run_3dgs_closed_loop_experiment.py \
      --data-root "$DATA_ROOT" \
      --scene-name room1 \
      --run-dir "$run_dir" \
      --output-root "$out_dir" \
      --methods "${methods[@]}" \
      --iterations "$ITERATIONS" \
      --device cuda \
      --seed "$run_id" \
      --image-scale "$IMAGE_SCALE" \
      --max-test-views "$MAX_TEST_VIEWS" \
      --max-init-points "$MAX_INIT_POINTS" \
      --overwrite-export
  done

  mkdir -p "$summary_dir"
  "$PYTHON_BIN" scripts/aggregate_closed_loop_summaries.py \
    --input-dirs "${input_dirs[@]}" \
    --output-csv "${summary_dir}/closed_loop_summary_mean_std.csv"
}

run_setting \
  "default_K16" \
  "outputs/gqf/room1_soft_repairability_default/room1_K16_full_s16" \
  "${DEFAULT_METHODS[@]}"

run_setting \
  "default_K32" \
  "outputs/gqf/room1_soft_repairability_default/room1_K32_full_s16" \
  "${DEFAULT_METHODS[@]}"

run_setting \
  "stronger_K16" \
  "outputs/gqf/room1_soft_repairability_stronger/room1_K16_full_s16" \
  "${REPAIR_METHODS[@]}"
