# Project context: road damage detection (official RDD2022)

**Last updated:** 2026-12-12  
**Current checkpoint:** Official Weeks 1–5 complete. **Selected model locked:** YOLO11n @ 800 (val mAP@0.5 = **0.534**). Final-evaluation protocol **frozen**; one-shot held-out **test eval running on Kaggle**.

Use this file to resume work. Numbers source of truth: `docs/official_progress_report.md`, `docs/week5_model_selection_decision.md`, and (after completion) `results/official_rdd2022/week6/`. Do not invent metrics. Do not cite synthetic-fixture results as RDD2022 performance.

---

## 1. Project goal

Detect four road-damage classes with a lightweight YOLO detector:

| Class id | Label | Meaning |
|---:|---|---|
| 0 | D00 | Longitudinal crack |
| 1 | D10 | Transverse crack |
| 2 | D20 | Alligator crack |
| 3 | D40 | Pothole |

**Active data:** official RDD2022 (CRDDC2022).  
**Repo:** https://github.com/ameyakhond29/road-damage-detection  
**Team:** Ameya (data), Prathmesh (training/baselines), Tejas (architectures/ablations), Vrishin (eval/efficiency).

---

## 2. Status (no week gate — what’s done vs left)

| Area | Status | Notes |
|---|---|---|
| Dataset pipeline | **Done** | VOC→YOLO, grouped 70/15/15 seed6845, pHash purge, leakage PASSED, `dataset_hash a9bad058971ade44` |
| YOLOv8n @640 | **Done** | val mAP@0.5 = 0.516 |
| YOLO11n @640 | **Done** | val mAP@0.5 = 0.524 (stronger baseline) |
| Ablations P2 / attention / 800 | **Done** | P2 0.503 · Attn 0.501 · **800 0.534 SELECTED** |
| Combined @800 | **Cancelled** | No artifacts; not required for single-factor RQ |
| Model selection | **Locked** | `docs/week5_model_selection_decision.md` |
| Final protocol freeze | **Done** | `configs/final_evaluation_official.yaml` → `protocol_frozen: true` |
| Held-out test eval | **In progress** | Kaggle: `tejassawant291201/rdd2022-final-frozen-eval` |
| Error / country analysis | **In progress** | Produced by final-eval script |
| Demo UI | **Ready** | `./run_demo.sh` / Streamlit |
| Presentation | **Done** | `presentation/DATA255_Week7_Road_Damage_Detection.pptx` |
| Docs refresh after test | **Pending** | Fill test metrics when Kaggle completes |

**One-line:** Training/selection complete; frozen test is the remaining compute job.

---

## 3. Locked selection (validation only)

| Model | Val mAP@0.5 | Val mAP@0.5:0.95 | Params | T4 lat | Notes |
|---|---:|---:|---:|---:|---|
| YOLOv8n @640 | 0.516 | 0.265 | ~3.0M | — | Week 3 |
| YOLO11n @640 | 0.524 | 0.268 | 2.62M | 9.31 ms | Week 4 control |
| P2 @640 | 0.503 | 0.258 | 2.67M | 14.18 ms | worse |
| Attention @640 | 0.501 | 0.254 | 2.62M | 12.03 ms | worse |
| **YOLO11n @800** | **0.534** | **0.273** | **2.62M** | **10.57 ms** | **SELECTED** |

Checkpoint: `results/week5_official_outputs/yolo11n_800/seed_0/train/weights/best.pt`

---

## 4. Split sizes

| Split | Images | Role |
|---|---:|---|
| Train | 25,355 | training |
| Val | 5,163 | selection + conf lock |
| Test | 5,018 | frozen one-shot only |

---

## 5. How to resume after test finishes

1. Confirm Kaggle kernel `COMPLETE`.
2. Download `week6_official.zip` → `results/official_rdd2022/week6/`.
3. Set `test_evaluation_completed: true` in the protocol YAML.
4. Update progress report, CONTEXT, HANDOFF, presentation tables with **Test** vs **Validation** labels.
5. Push to GitHub.

Monitor helper: `/tmp/kaggle_final_monitor.py`  
Kernel: https://www.kaggle.com/code/tejassawant291201/rdd2022-final-frozen-eval
