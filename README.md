# Adaptive Gaussian Quality Fields Code

This is the code-only release folder for:

**Adaptive Gaussian Quality Fields for Quality-Guided Digital Twin Capture**

The code reproduces the planning experiments, closed-loop 3D Gaussian
Splatting reconstruction tables, qualitative result figure, and lightweight
reproducibility metadata used by the paper.

This folder intentionally excludes raw datasets, generated outputs, trained
3DGS checkpoints, paper PDFs, and LaTeX build files.

## Layout

```text
configs/
  public_dataset_experiments.yaml

scripts/
  run_gqf_full_budget_sweep.py              Main view-selection sweep
  run_3dgs_closed_loop_experiment.py        One closed-loop 3DGS experiment
  run_table3_closed_loop_server.sh          Main 3DGS table sweep
  run_table3_3dgs_ablation_server.sh        3DGS ablation sweep
  run_table5_3dgs_quality_weights_server.sh Quality-weight sweep
  make_closed_loop_qualitative.py           Qualitative 3DGS figure
  export_reproducibility_artifacts.py       Metadata export helper
  ...                                       Supporting aggregation utilities

requirements-planning.txt                   Lightweight planning dependencies
requirements.txt                            Full planning + 3DGS dependencies
.gitignore                                  Ignores data, outputs, checkpoints
README.md                                   This file
```

Large local folders are expected but not committed:

```text
data/              Downloaded public RGB-D datasets
outputs/           Generated tables, figures, exports, and checkpoints
repro_artifacts/   Compact reproducibility metadata export
third_party/       Optional external code
```

## Environment

For planning, table aggregation, and figure assembly:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-planning.txt
```

For closed-loop 3DGS reconstruction, use a CUDA machine and install:

```bash
pip install -r requirements.txt
```

`gsplat` must match the installed PyTorch/CUDA version. If the CUDA extension
does not load, the planning scripts still run, but 3DGS reconstruction must be
run on a CUDA server.

## Dataset Layout

Place the public multi-agent RGB-D subset under:

```text
data/AriaMultiagent/
  room0/
    agent_0/
      traj.txt
      results/frame000000.jpg
      results/depth000000.png
      ...
    agent_1/
    agent_2/
  room1/
    agent_0/
    agent_1/
    agent_2/
```

Check the local layout:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/check_public_dataset_layout.ps1 `
  -DataRoot data/AriaMultiagent
```

The reported protocol uses:

```text
initial agent        agent_0
candidate agents     agent_1 agent_2
frames per agent     500
initial stride       20
candidate stride     10
budgets              K=8, K=16
voxel size           0.08 m
max depth            5.0 m
sample step          16
RGB-D intrinsics     H=W=512, fx=fy=280, cx=cy=255.5
3DGS export scale    0.5, yielding 128x128 images
final test views     24 held-out views
3DGS iterations      1000
```

## Table 1: Closed-loop 3DGS Reconstruction

First run the view-selection sweep:

```bash
python scripts/run_gqf_full_budget_sweep.py \
  --data-root data/AriaMultiagent \
  --output-root outputs/gqf/full_budget_sweep_with_uniform \
  --scenes room0 room1 \
  --budgets 8 16 \
  --methods random uniform_trajectory coverage nbv_info_gain pop_gs_proxy \
    agqf_oed distance_spread boundary quality_field adaptive_quality_field \
  --overwrite
```

This creates one run directory per scene and budget, for example:

```text
outputs/gqf/full_budget_sweep_with_uniform/room0_K8_full_s16/
  metrics.json
  selected_views.csv
```

Then build the fixed A-GQF-OED portfolio for each setting. Example for
`room1, K=16`:

```bash
SCENE=room1
K=16
SRC=outputs/gqf/full_budget_sweep_with_uniform/${SCENE}_K${K}_full_s16
VAR=outputs/gqf/renderer_rerank_table3/${SCENE}_K${K}
PORT=outputs/gqf/unified_agqf_portfolio_table3/${SCENE}_K${K}

python scripts/make_renderer_rerank_candidates.py \
  --source-run-dir "$SRC" \
  --output-run-dir "$VAR" \
  --budget "$K" \
  --scene-name "$SCENE"

python scripts/build_unified_agqf_portfolio.py \
  --source-run-dir "$SRC" \
  --variant-run-dir "$VAR" \
  --output-run-dir "$PORT" \
  --budget "$K"
```

After short held-out 3DGS validation over the portfolio candidates, select the
final A-GQF-OED view set:

```bash
SEL=outputs/gqf/unified_agqf_selected_table3/${SCENE}_K${K}

python scripts/select_unified_agqf_candidate.py \
  --portfolio-run-dir "$PORT" \
  --calibration-summary path/to/validation_closed_loop_summary.csv \
  --output-run-dir "$SEL" \
  --output-method agqf_oed \
  --fallback-method adaptive_quality_field \
  --budget "$K"
```

The selector writes:

```text
selected_views.csv
methods.txt
selection_report.json
```

The validation score is:

```text
J_val = LPIPS_val + 0.20 * (1 - SSIM_val) - 0.002 * PSNR_val
```

The default gate requires:

```text
LPIPS gain >= 0.006
J_val gain >= 0.004
PSNR drop <= 0.25 dB
SSIM drop <= 0.003
```

Run one closed-loop 3DGS setting:

```bash
python scripts/run_3dgs_closed_loop_experiment.py \
  --data-root data/AriaMultiagent \
  --scene-name room0 \
  --run-dir outputs/gqf/full_budget_sweep_with_uniform/room0_K8_full_s16 \
  --output-root outputs/gs_closed_loop/room0_K8_seed0_server \
  --methods initial coverage nbv_info_gain pop_gs_proxy agqf_oed \
  --iterations 1000 \
  --device cuda \
  --seed 0 \
  --image-scale 0.5 \
  --max-test-views 24 \
  --max-init-points 120000 \
  --overwrite-export
```

Run the full Table 1 sweep on a CUDA server:

```bash
bash scripts/run_table3_closed_loop_server.sh
```

Useful environment variables:

```bash
ITERATIONS=1000
RUNS=3
DATA_ROOT=data/AriaMultiagent
SELECTION_ROOT=outputs/gqf/full_budget_sweep_with_uniform
OUTPUT_ROOT=outputs/gs_closed_loop
TABLE3_SETTINGS="room0:8 room0:16 room1:8 room1:16"
```

The main aggregate files are:

```text
outputs/gs_closed_loop/table3_room0_K8_3run_server/closed_loop_summary_mean_std.csv
outputs/gs_closed_loop/table3_room0_K16_3run_server/closed_loop_summary_mean_std.csv
outputs/gs_closed_loop/table3_room1_K8_3run_server/closed_loop_summary_mean_std.csv
outputs/gs_closed_loop/table3_room1_K16_3run_server/closed_loop_summary_mean_std.csv
```

## Table 2: 3DGS Ablation

Run:

```bash
bash scripts/run_table3_3dgs_ablation_server.sh
```

Outputs:

```text
outputs/gs_closed_loop/table3_ablation/table3_ablation_summary.csv
outputs/gs_closed_loop/table3_ablation/table3_ablation_summary.md
```

## Table 3: Quality-weight Sensitivity

Run:

```bash
bash scripts/run_table5_3dgs_quality_weights_server.sh
```

Outputs:

```text
outputs/gs_closed_loop/table5_quality_weights/table5_quality_weights_summary.csv
outputs/gs_closed_loop/table5_quality_weights/table5_quality_weights_summary.md
```

## Figure 2: Qualitative 3DGS Result

After Table 1 has produced render panels, regenerate the qualitative figure:

```bash
python scripts/make_closed_loop_qualitative.py \
  --input-root outputs/gs_closed_loop/room0_K16_server \
  --output outputs/figures/closed_loop_3dgs_qualitative.png \
  --views 0 \
  --methods initial coverage nbv_info_gain pop_gs_proxy agqf \
  --method-root nbv_info_gain=outputs/gs_closed_loop/room0_K16_nbv_seed0_server/nbv_info_gain \
  --method-root pop_gs_proxy=outputs/gs_closed_loop/room0_K16_mainfig_pop_seed0/pop_gs_proxy \
  --panel-size 168
```

The script also writes:

```text
outputs/figures/closed_loop_3dgs_qualitative.pdf
```

## Planning-only Figures and Summaries

Aggregate planning metrics:

```bash
python scripts/aggregate_gqf_results.py \
  --input-root outputs/gqf/full_budget_sweep_with_uniform \
  --output-csv outputs/gqf/full_budget_sweep_with_uniform/summary.csv \
  --output-md outputs/gqf/full_budget_sweep_with_uniform/summary.md
```

Plot planning curves:

```bash
python scripts/plot_gqf_results.py \
  --input-csv outputs/gqf/full_budget_sweep_with_uniform/summary.csv \
  --output-png outputs/figures/planning_summary.png
```

## Reproducibility Metadata Package

Export the lightweight metadata package:

```bash
python scripts/export_reproducibility_artifacts.py --output repro_artifacts
```

The export contains available:

```text
selected_views.csv
selection_report.json
manifest.json
transforms_train.json
transforms_test.json
metrics.json
closed_loop_summary*.csv
```

It does not copy raw RGB-D images, exported training images, 3DGS checkpoints,
or other large generated files.

## Reviewer-facing Protocol Notes

The final-test split is separate from the validation views used by A-GQF-OED.
The validation gate chooses only among a fixed portfolio and never observes the
final-test metrics reported in the paper.
