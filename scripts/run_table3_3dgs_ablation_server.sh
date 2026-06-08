#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3 || echo /root/miniconda3/bin/python)}"
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
DATA_ROOT="${DATA_ROOT:-data/AriaMultiagent}"
ABLATION_SELECTION_ROOT="${ABLATION_SELECTION_ROOT:-outputs/gqf/server_ablation/ablation_sweep}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/gs_closed_loop/table3_ablation}"
ITERATIONS="${ITERATIONS:-1000}"
RUNS="${RUNS:-3}"
IMAGE_SCALE="${IMAGE_SCALE:-0.5}"
MAX_TEST_VIEWS="${MAX_TEST_VIEWS:-24}"
MAX_INIT_POINTS="${MAX_INIT_POINTS:-120000}"
FORCE="${FORCE:-0}"

if [[ ! -d "$ABLATION_SELECTION_ROOT" && -d outputs/gqf/ablation_sweep ]]; then
  ABLATION_SELECTION_ROOT="outputs/gqf/ablation_sweep"
fi

if [[ -n "${TABLE3_ABLATION_SETTINGS:-}" ]]; then
  read -r -a SETTINGS <<< "$TABLE3_ABLATION_SETTINGS"
else
  SETTINGS=(
    "room0:8"
    "room0:16"
    "room1:8"
    "room1:16"
  )
fi

if [[ -n "${TABLE3_ABLATION_CONFIGS:-}" ]]; then
  read -r -a CONFIGS <<< "$TABLE3_ABLATION_CONFIGS"
else
  CONFIGS=(
    full
    no_adaptive
    no_angle
    no_boundary
    no_low_quality
    no_redundancy
  )
fi

for SETTING in "${SETTINGS[@]}"; do
  IFS=":" read -r SCENE K <<< "$SETTING"
  K_DIR="$(printf "k%02d" "$K")"

  for CONFIG in "${CONFIGS[@]}"; do
    RUN_DIR="${ABLATION_SELECTION_ROOT}/${SCENE}/${K_DIR}/${CONFIG}"
    SUMMARY_DIR="${OUTPUT_ROOT}/${SCENE}_K${K}_${CONFIG}_3run"

    if [[ ! -d "$RUN_DIR" ]]; then
      echo "Missing ablation selection directory: $RUN_DIR" >&2
      exit 1
    fi

    INPUT_DIRS=()
    for RUN_ID in $(seq 0 $((RUNS - 1))); do
      OUT_DIR="${OUTPUT_ROOT}/${SCENE}_K${K}_${CONFIG}_run${RUN_ID}"
      INPUT_DIRS+=("$OUT_DIR")

      if [[ "$FORCE" != "1" && -f "${OUT_DIR}/closed_loop_summary.csv" ]]; then
        echo "Skipping existing ${OUT_DIR}/closed_loop_summary.csv"
        continue
      fi

      "$PYTHON_BIN" scripts/run_3dgs_closed_loop_experiment.py \
        --data-root "$DATA_ROOT" \
        --scene-name "$SCENE" \
        --run-dir "$RUN_DIR" \
        --output-root "$OUT_DIR" \
        --methods agqf \
        --iterations "$ITERATIONS" \
        --device cuda \
        --seed "$RUN_ID" \
        --image-scale "$IMAGE_SCALE" \
        --max-test-views "$MAX_TEST_VIEWS" \
        --max-init-points "$MAX_INIT_POINTS" \
        --overwrite-export
    done

    mkdir -p "$SUMMARY_DIR"
    "$PYTHON_BIN" scripts/aggregate_closed_loop_summaries.py \
      --input-dirs "${INPUT_DIRS[@]}" \
      --output-csv "${SUMMARY_DIR}/closed_loop_summary_mean_std.csv"
  done
done

"$PYTHON_BIN" scripts/summarize_3dgs_ablation.py \
  --input-root "$OUTPUT_ROOT" \
  --output-csv "${OUTPUT_ROOT}/table3_ablation_summary.csv" \
  --output-md "${OUTPUT_ROOT}/table3_ablation_summary.md"
