# Project context: road damage detection (official RDD2022)

**Last updated:** 2026-12-12  
**Current checkpoint:** **COMPLETE for deliverables.** Selected model YOLO11n @ 800. Official held-out **test mAP@0.5 = 0.530** (val 0.534). Protocol frozen and test evaluation completed.

Numbers: `docs/final_official_results.md`, `results/official_rdd2022/week6/`. Do not invent metrics. Do not cite fixture results as RDD2022 performance.

---

## Goal

Detect D00 / D10 / D20 / D40 with a lightweight YOLO detector on official RDD2022.  
**Repo:** https://github.com/ameyakhond29/road-damage-detection

---

## Status

| Area | Status |
|---|---|
| Dataset pipeline | Done (`dataset_hash a9bad058971ade44`) |
| Baselines + ablations | Done — **YOLO11n@800 selected** |
| Protocol freeze + conf lock | Done — conf **0.05** on val |
| Held-out test | **Done** — test mAP@0.5 **0.530** |
| Country/error sample | Done (2k images/split) |
| Demo UI | Ready (`./run_demo.sh`) |
| Presentation | `presentation/DATA255_Week7_Road_Damage_Detection.pptx` |

### Optional leftovers (not blockers)

- Re-run test for YOLOv8n / YOLO11n@640 if those `best.pt` files are recovered  
- Full-split country census (current country table is a 2k-image sample)  
- Multi-seed confirm / combined@800 re-run  

---

## Headline metrics (selected YOLO11n @ 800)

| Split | mAP@0.5 | mAP@0.5:0.95 | P | R |
|---|---:|---:|---:|---:|
| Validation | 0.534 | 0.273 | 0.595 | 0.499 |
| **Test** | **0.530** | **0.269** | **0.585** | **0.503** |

T4 latency ~9.9 ms · 2.61M params · D40 still weakest (test AP50 0.415).

---

## Key paths

- Results: `results/official_rdd2022/week6/`
- Report: `docs/final_official_results.md`
- Selection: `docs/week5_model_selection_decision.md`
- Protocol: `configs/final_evaluation_official.yaml`
- Slides: `presentation/DATA255_Week7_Road_Damage_Detection.pptx`
