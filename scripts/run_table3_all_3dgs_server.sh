#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

bash scripts/run_table3_closed_loop_server.sh
bash scripts/run_table3_3dgs_ablation_server.sh
bash scripts/run_table5_3dgs_quality_weights_server.sh
