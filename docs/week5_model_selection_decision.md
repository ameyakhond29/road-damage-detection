# Week 5 model selection decision (official RDD2022)

**Status:** LOCKED for demo / reporting (2026-12-12)  
**Selection rule:** highest **validation** mAP@0.5 among completed official Week 5
seed-0 runs. Accuracy-per-cost also considered. Test split was **not** used.

**Control:** YOLO11n Week 4 @ 640 (val mAP@0.5 = 0.524).

## Candidates (validation only)

| Experiment | Val mAP@0.5 | Val mAP@0.5:0.95 | Params | GFLOPs | T4 latency (ms) | D40 AP@0.5 | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| YOLO11n control (Week 4) | 0.524 | 0.268 | 2.62M | ~6.6 | 9.31 | not logged | strong baseline |
| `yolo11n_p2_640` | 0.503 | 0.258 | 2.67M | 10.46 | 14.18 | 0.395 | worse + costlier |
| `yolo11n_attention_640` | 0.501 | 0.254 | 2.62M | 10.72 | 12.03 | 0.393 | worse + costlier |
| **`yolo11n_800`** | **0.534** | **0.273** | **2.62M** | **6.67** | **10.57** | **0.430** | **SELECTED** |
| `combined_800` | — | — | — | — | — | — | Kaggle run cancelled; no artifacts |

Artifacts: `results/week5_official_outputs/`.

## Final decision

- **Selected experiment:** `yolo11n_800` (YOLO11n @ 800 px input)
- **Checkpoint:** `results/week5_official_outputs/yolo11n_800/seed_0/train/weights/best.pt`
- **Selection metric:** val mAP@0.5 = **0.534** (+0.010 vs YOLO11n@640 control)
- **Rationale:** Only completed single-factor change that beats the control on validation
  mAP@0.5. Also best D40 AP@0.5 (0.430). Params unchanged vs control; GFLOPs similar;
  T4 latency ~10.6 ms. P2 and attention both hurt accuracy and increase compute.
- **Combined model:** Not available — Kaggle job cancelled with empty outputs; no time to
  re-run. Documented as incomplete; research question still answered for single-factor changes.
- **Test used for selection:** false

## Caveats (say in demo)

- Metrics are **validation-only** (optimistic; same split used for checkpoint selection).
- Official held-out **test** mAP@0.5 = **0.530** (see `docs/final_official_results.md`).
- Training budget shortened vs original protocol (50 epochs / matched to Week 3–4).
- Single seed (0).

## Freeze checklist (Week 6 — when compute allows)

- [x] Seed-0 Week 5 single-factor metrics archived
- [x] Final model experiment name written
- [x] `configs/final_evaluation_official.yaml` updated with final model
- [x] `protocol_frozen: true` + one-shot test eval **COMPLETE** (test mAP@0.5 = 0.530)
- [x] Confidence threshold locked on validation only (**0.05**)
