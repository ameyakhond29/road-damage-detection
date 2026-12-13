# Official RDD2022 — frozen final evaluation results

**Protocol:** `off_week6_final_v1` (`configs/final_evaluation_official.yaml`)  
**Freeze:** 2026-12-13 · `protocol_frozen: true` · `test_evaluation_completed: true`  
**Dataset hash:** `a9bad058971ade44` · split `grouped_70_15_15_seed6845`  
**Selected model:** YOLO11n @ 800 (`yolo11n_800`)  
**Conf locked on validation only:** **0.05** (max F1 among candidates)  
**Hardware:** Kaggle Tesla T4 · Ultralytics 8.4.236 · torch 2.11.0+cu130  
**Artifacts:** `results/official_rdd2022/week6/`

## Headline numbers

| Split | mAP@0.5 | mAP@0.5:0.95 | P | R | F1 | Small-obj AP50 |
|---|---:|---:|---:|---:|---:|---:|
| **Validation** | **0.534** | 0.273 | 0.595 | 0.499 | 0.543 | 0.287 |
| **Test (one-shot)** | **0.530** | 0.269 | 0.585 | 0.503 | 0.541 | 0.290 |

Test is **0.004** below validation mAP@0.5 — no large generalization gap.

### Per-class AP@0.5 (selected model)

| Class | Val | Test |
|---|---:|---:|
| D00 | 0.546 | 0.533 |
| D10 | 0.506 | 0.527 |
| D20 | 0.655 | 0.645 |
| D40 | 0.430 | 0.415 |

D40 remains the weakest class on both splits.

### Efficiency (T4)

| Metric | Value |
|---|---|
| Params | 2.61M |
| GFLOPs @800 | 6.57 |
| Latency | 9.91 ± 0.12 ms |
| Throughput | ~101 img/s |

## Country / error sample (2,000 images per split)

Proxy TP/FP/FN matching at IoU 0.5, conf=0.05. Not a full-split census (Norway / United_States not reached in the head sample).

See `results/official_rdd2022/week6/country_results.csv` and `evaluation/final_selected/evaluation.json` → `error_counts`.

## Prior validation baselines (not re-tested here)

Checkpoints for YOLOv8n / YOLO11n@640 were not available on the eval machine (`checkpoint_missing`). Use archived val metrics:

| Model | Val mAP@0.5 |
|---|---:|
| YOLOv8n @640 | 0.516 |
| YOLO11n @640 | 0.524 |
| YOLO11n @800 (selected) | 0.534 |
| YOLO11n @800 **Test** | **0.530** |

## Rules honored

- Selection and conf lock on validation only  
- Held-out test evaluated once (`TEST_EVALUATION_COMPLETED.json`)  
- No retuning after test  
