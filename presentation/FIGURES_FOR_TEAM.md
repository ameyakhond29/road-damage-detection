# Presentation & report assets (for teammates)

**Date:** 2026-12-12  
**Selected model (validation only):** YOLO11n @ 800 — val mAP@0.5 **0.534**  
**Decision doc:** `docs/week5_model_selection_decision.md`  
**Demo script:** `docs/DEMO_RECORDING.md`  
**Slide outline:** `presentation/week7_slide_outline.md`

## Copy this folder into slides

All ready-to-drop images live under:

```text
presentation/figures_official/
├── week4_yolo11n/          # control baseline plots
├── week5_p2/
├── week5_attention/
├── week5_800_selected/     # USE THESE for the final-model slides
├── dataset/                # if present
└── tables/
    ├── week5_selection_comparison.csv
    └── split_summary.json
```

## Must-send / must-use screenshots

| Priority | File | Use in |
|---|---|---|
| **P0** | `week5_800_selected/pr_curve.png` | Final model PR |
| **P0** | `week5_800_selected/confusion_matrix_normalized.png` | Final confusion |
| **P0** | `week5_800_selected/training_curves.png` | Learning curves |
| **P0** | `week5_800_selected/val_pred_example.jpg` (+ `val_gt_example.jpg`) | Qualitative detections |
| **P0** | `tables/week5_selection_comparison.csv` | Ablation comparison table |
| **P1** | `week4_yolo11n/pr_curve.png` + confusion + training_curves | Baseline slides |
| **P1** | `week5_p2/*` and `week5_attention/*` | Show ablations that did **not** help |
| **P2** | Streamlit screenshots (record live): Overview, Dataset, Results, Inference | Demo / appendix appendix |

## Numbers to put on slides (validation only — say so)

| Model | mAP@0.5 | mAP@0.5:0.95 | Notes |
|---|---:|---:|---|
| YOLOv8n @640 | 0.516 | 0.265 | Week 3 |
| YOLO11n @640 | 0.524 | 0.268 | Week 4 control |
| P2 @640 | 0.503 | 0.258 | worse |
| Attention @640 | 0.501 | 0.254 | worse |
| **YOLO11n @800** | **0.534** | **0.273** | **SELECTED** |
| Combined @800 | — | — | Kaggle cancelled; no result |

## Do not use

- Anything under `results/week3`–`results/week7` or `figures/final/` / `tables/final/` as **official** RDD2022 performance (legacy synthetic fixture).
- Any fabricated combined-model score.
- Test-set numbers (none exist yet).

## Full metric dumps (if needed)

- `results/week5_official_outputs/*/seed_0/metrics.json`
- `results/yolo11n_week4_outputs/metrics.json`
- `docs/official_progress_report.md`

## Final test numbers (2026-12-13)

| Split | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|
| Validation | 0.534 | 0.273 |
| **Test** | **0.530** | **0.269** |

Conf locked on val: **0.05**. Tables: `figures_official/tables/final_comparison_table.csv`, `country_results.csv`. Report: `docs/final_official_results.md`.
