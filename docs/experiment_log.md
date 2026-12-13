# Experiment log

## Official RDD2022 (active)

Data: official RDD2022 (`configs/rdd2022.yaml`), split `grouped_70_15_15_seed6845`,
`dataset_hash a9bad058971ade44` (train 25,355 · val 5,163 · test 5,018). Outputs:
`results/official_rdd2022/`.

| ID | Date | What | Status | Output |
|---|---|---|---|---|
| OFF-DATA-1 | 2026-11-26 | Download, audit, VOC→YOLO conversion, validation | done, validation passed | `results/official_rdd2022/{audit,conversion_manifest.json,validation_report.json}` |
| OFF-SPLIT-1 | 2026-11-26 | Grouped 70/15/15 split + near-duplicate purge (pHash ≤ 4, 448 images) | done, leakage check passed | `data/splits/`, `results/official_rdd2022/split_leakage_report.json` |
| OFF-SMOKE-1 | 2026-11-26 | YOLOv8n, 300 train / 100 val images, 2 epochs, imgsz 320, CPU | `completed_smoke` — **pipeline verification only, not performance** | `results/official_rdd2022/smoke_test/` |
| OFF-W3 | 2026-12-10 | YOLOv8n baseline, Kaggle T4, 50 epochs / imgsz 640 / batch 32 / patience 20 / seed 0 (deviates from protocol 100/16/30) | **done, validation only** — val mAP50 0.516, mAP50-95 0.265, P 0.592, R 0.492 | `results/official_rdd2022/week3/yolov8n_baseline/` (on Kaggle; archive into repo) |
| OFF-W4 | 2026-12-11 | YOLO11n strong baseline, Kaggle T4, matched settings (50 / 640 / batch 32 / patience 20 / seed 0) | **done, validation only** — val mAP50 0.524, mAP50-95 0.268, P 0.601, R 0.493; 2.62M params; 9.31 ms T4 latency | `results/yolo11n_week4_outputs/` (canonical `results/official_rdd2022/week4/` gitignored) |
| OFF-W5-P2 | 2026-12-11 | YOLO11n + P2 head @ 640, Kaggle T4, 50 epochs / batch 16 / seed 0 | **done, validation only** — val mAP50 0.503, mAP50-95 0.258, P 0.565, R 0.484; 2.67M params; 10.46 GFLOPs; 14.18 ms T4 latency. Does **not** beat YOLO11n control (0.524). D40 AP50 0.395 | `results/week5_official_outputs/yolo11n_p2_640/seed_0/` |
| OFF-W5-ATTN | 2026-12-11 | YOLO11n + C2PSA@P3 @ 640, Kaggle T4, 50 epochs / batch 16 / seed 0 | **running** (v3 after OOM@batch32 then download retry) | `results/official_rdd2022/week5/yolo11n_attention_640/` |
| OFF-W5-800 | 2026-12-11 | YOLO11n @ 800 px, Kaggle T4, 50 epochs / batch 16 / seed 0 | **running** | `results/official_rdd2022/week5/yolo11n_800/` |
| OFF-W5-COMB | — | Combined P2+attention@800, batch 8 / seed 0 | **queued** (launch when GPU slot free) | `results/official_rdd2022/week5/combined_800/` |
| OFF-W5-ATTN | 2026-12-12 | YOLO11n + C2PSA@P3 @ 640, 50 ep / batch 16 / seed 0 | **done, val only** — mAP50 0.501 | `results/week5_official_outputs/yolo11n_attention_640/` |
| OFF-W5-800 | 2026-12-12 | YOLO11n @ 800, 50 ep / batch 16 / seed 0 | **SELECTED** — val mAP50 **0.534** (+0.010 vs control) | `results/week5_official_outputs/yolo11n_800/` |
| OFF-W5-COMB | 2026-12-12 | Combined P2+attn@800 | **cancelled** on Kaggle — empty outputs; not re-run | — |
| OFF-W5-SELECT | 2026-12-12 | Val-only selection → `yolo11n_800` | **locked** | `docs/week5_model_selection_decision.md` |
| OFF-W6 | — | Frozen test evaluation + error analysis | **Pending** (model selected; test not run) | `results/official_rdd2022/week6/` |

Two official-data baselines exist (OFF-W3 YOLOv8n, OFF-W4 YOLO11n), both validation-only (same
split used for checkpoint selection, so values are optimistic). No official-data **test** metric
exists. Nothing from the legacy section below may be cited as an official-data result.

## LEGACY — synthetic fixture (Weeks 3–7)

Every row in this section was produced on the synthetic fixture (`data/fixture/RDD2022/`).
Canonical machine-readable table: `results/week7/experiment_manifest.csv`.

## Rules

- Model selection / early stopping: **validation only**  
- Test metrics appear only for Week 6 frozen evaluation rows (`W6-EVAL-*`)  
- Smoke runs keep `status=completed_smoke` — do not treat as full-budget SOTA claims  

## Highlights

| ID | Role |
|---|---|
| W3-YOLOv8n | Reference baseline |
| W4-YOLO11n | Strong baseline |
| W5-yolo11n_640-s0 | Week 5 control → **final selected** |
| W5-*-s0 | P2 / attention / 800 / combined ablations |
| W6-EVAL-final_selected | Frozen held-out test evaluation |

Seeds 1/2 for Week 5: **Pending** unless later trained under new IDs.
