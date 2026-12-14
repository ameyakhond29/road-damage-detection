# Project context: road damage detection (official RDD2022)

**Last updated:** 2026-12-13  
**Phase:** Modeling/eval **complete** → team is on **presentation + report**  
**Selected model:** YOLO11n @ 800 (`yolo11n_800`)  
**Headline:** val mAP@0.5 **0.534** · test mAP@0.5 **0.530** · conf lock **0.05** (val only)

**Repo:** https://github.com/ameyakhond29/road-damage-detection  
**Course:** DATA-255  

Authoritative numbers: `docs/final_official_results.md`, `docs/official_progress_report.md`, `results/official_rdd2022/week6/`.  
Do **not** invent metrics. Do **not** cite synthetic-fixture `figures/final/` / `tables/final/` as RDD2022 performance. Always label **Validation** vs **Test**.

---

## 1. Goal

Detect four road-damage classes in multi-country roadway images with a **lightweight** YOLO detector that fits modest GPUs (Kaggle T4):

| Class id | Label | Meaning |
|---:|---|---|
| 0 | D00 | Longitudinal crack |
| 1 | D10 | Transverse crack |
| 2 | D20 | Alligator crack |
| 3 | D40 | Pothole (rarest / safety-relevant; weakest class) |

**Active data:** official RDD2022 (CRDDC2022), not the synthetic fixture.  
**Research question (answered for single-factor changes):** From YOLO11n, which change best improves accuracy per cost — P2 head, lightweight neck attention, or 800 px input? → **800 px won**; P2 and attention hurt.

**Team**

| Person | Focus |
|---|---|
| Ameya | Data / pipeline |
| Prathmesh | Training / baselines |
| Tejas | Architectures / ablations |
| Vrishin | Eval / efficiency |

---

## 2. Status (deliverables)

| Area | Status | Notes |
|---|---|---|
| Official dataset pipeline | **Done** | VOC→YOLO, grouped split, pHash purge, leakage PASSED |
| YOLOv8n @640 baseline | **Done** | val mAP@0.5 = 0.516 |
| YOLO11n @640 baseline | **Done** | val mAP@0.5 = 0.524 (control) |
| Ablations (P2 / attn / 800) | **Done** | **800 selected**; P2/attn worse |
| Combined @800 | **Cancelled** | No artifacts; optional re-run only |
| Model selection lock | **Done** | `docs/week5_model_selection_decision.md` |
| Protocol freeze + conf lock | **Done** | conf **0.05** on validation |
| Held-out test (one-shot) | **Done** | test mAP@0.5 **0.530** |
| Country / error sample | **Done** | 2k images/split (not full census) |
| Demo UI | **Ready** | `./run_demo.sh` → Streamlit |
| Presentation deck | **Ready** | `presentation/DATA255_Week7_Road_Damage_Detection.pptx` |
| Report / slide polish | **In progress** | Team owns narrative + final slides |

### Optional (not blockers)

- Recover YOLOv8n / YOLO11n@640 `best.pt` for baseline *test* comparison (val numbers already exist)  
- Full-split country census beyond the 2k sample  
- Multi-seed confirm (seeds 1/2) or combined@800 re-run  

---

## 3. Dataset snapshot

| Item | Value |
|---|---|
| Modeling images | 35,984 (China_Drone excluded) |
| Boxes | 51,938 · negatives ~39% |
| Countries | 6 (China_MotorBike, Czech, India, Japan, Norway, United_States) |
| Split | `grouped_70_15_15_seed6845` |
| Train / Val / Test | 25,355 / 5,163 / **5,018** |
| Leakage | PASSED |
| `dataset_hash` | `a9bad058971ade44` |

Class box share (approx.): D00 47% · D10 20% · D20 20% · D40 12%.

---

## 4. Training recipe (matched for fair comparison)

- Ultralytics YOLO, AMP, Kaggle **Tesla T4**
- **50 epochs** · patience **20** · seed **0**
- Batch **32** (ablations often **16** for VRAM)
- imgsz **640** (baselines / P2 / attention) or **800** (selected)
- Checkpoint = best **validation** mAP@0.5  
- Deviation vs original protocol (100 ep / batch 16 / patience 30) is intentional and logged

---

## 5. Results to put on slides

### Selection (validation only)

| Model | Val mAP@0.5 | Val mAP@0.5:0.95 | Params | T4 lat | Verdict |
|---|---:|---:|---:|---:|---|
| YOLOv8n @640 | 0.516 | 0.265 | ~3.0M | — | Week 3 baseline |
| YOLO11n @640 | 0.524 | 0.268 | 2.62M | 9.31 ms | Week 4 control |
| P2 @640 | 0.503 | 0.258 | 2.67M | 14.18 ms | worse + costlier |
| Attention @640 | 0.501 | 0.254 | 2.62M | 12.03 ms | worse + costlier |
| **YOLO11n @800** | **0.534** | **0.273** | **2.62M** | **10.57 ms** | **SELECTED** |
| Combined @800 | — | — | — | — | cancelled |

### Frozen final eval (selected model)

| Split | mAP@0.5 | mAP@0.5:0.95 | P | R | D40 AP50 |
|---|---:|---:|---:|---:|---:|
| Validation | 0.534 | 0.273 | 0.595 | 0.499 | 0.430 |
| **Test** | **0.530** | **0.269** | **0.585** | **0.503** | **0.415** |

- Conf locked on val: **0.05** (max F1)  
- Val→test gap: **−0.004** (no large generalization drop)  
- Efficiency @800: **2.61M** params · **6.57** GFLOPs · **~9.9 ms** T4  

### Per-class AP@0.5 (selected)

| Class | Val | Test |
|---|---:|---:|
| D00 | 0.546 | 0.533 |
| D10 | 0.506 | 0.527 |
| D20 | 0.655 | 0.645 |
| D40 | 0.430 | 0.415 |

---

## 6. Presentation & report kit

| Asset | Path |
|---|---|
| PowerPoint deck | `presentation/DATA255_Week7_Road_Damage_Detection.pptx` |
| Slide outline | `presentation/week7_slide_outline.md` |
| Figure pack + guide | `presentation/figures_official/` · `presentation/FIGURES_FOR_TEAM.md` |
| Final results write-up | `docs/final_official_results.md` |
| Selection rationale | `docs/week5_model_selection_decision.md` |
| Demo script | `docs/DEMO_RECORDING.md` · `./run_demo.sh` |
| Week6 tables | `results/official_rdd2022/week6/` |

**Must-use figures for selected model:**  
`presentation/figures_official/week5_800_selected/` (PR, confusion, curves, GT vs pred).

---

## 7. Hard rules (keep forever)

1. Official RDD2022 only for claimed performance — never fixture metrics.  
2. Selection and confidence locking happen on **validation only**.  
3. Held-out **test** was evaluated **once**; never retune after seeing test.  
4. Say “validation” or “test” on every number.  
5. Do not invent Pending / cancelled results (especially combined@800).  
6. D40 weakness and shortened training budget belong in limitations.

---

## 8. What to do next (team)

1. `git pull` on `main`  
2. Open the deck + outline; assign slide owners  
3. Pull figures from `presentation/figures_official/`  
4. Keep story: **higher resolution beat architecture tricks**; test confirms val  
5. Optional live demo via `./run_demo.sh`  

Resume twin for LLMs: `docs/LLM_HANDOFF.md` (repo) / `LLM_HANDOFF.md` (project root).
