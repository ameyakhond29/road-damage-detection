# Week 7 presentation outline (10–12 slides) — official RDD2022

Suggested length: ~10–12 minutes. Prefer **official** artifacts under
`docs/official_progress_report.md`, `results/yolo11n_week4_outputs/`, and
`results/week5_official_outputs/`. Do **not** cite legacy `figures/final/` /
`tables/final/` fixture metrics as RDD2022 performance.

**Last numbers refresh:** 2026-12-11 (Week 3–4 + P2; attention/800/combined Pending).

---

## Slide 1 — Title and team

- **Title:** Road Damage Detection Using Lightweight Object Detectors  
- **Content:** DATA-255 · official RDD2022 · Classes D00/D10/D20/D40  
- **Team:** Ameya (data), Prathmesh (training/baselines), Tejas (architectures/ablations), Vrishin (eval/efficiency)  
- **Suggested visual:** Sample road image with ground-truth boxes  
- **Speaker notes:** Introduce roles; state that test stays frozen until Week 6.  
- **Owner:** All (Ameya opens)

## Slide 2 — Motivation and problem

- **Content:** Manual inspection is costly; need detectors that run on modest GPUs (T4) for multi-country roadway imagery. Thin cracks and potholes are small and easy to miss.  
- **Suggested figure:** Class-count chart from `data/splits/split_summary.json` / Streamlit Dataset explorer  
- **Speaker notes:** Safety/maintenance context; no production-readiness claim.  
- **Owner:** Ameya

## Slide 3 — Research question and hypotheses

- **Content:** From a small detector (`YOLO11n`), which single change best improves accuracy per added cost: P2 head, lightweight neck attention (`C2PSA@P3`), or 800 px input? Combined as upper bound.  
- **Suggested visual:** Hypothesis bullets from `docs/research_question.md`  
- **Speaker notes:** Fair matched settings; validation-only selection.  
- **Owner:** Tejas

## Slide 4 — Official RDD2022 and classes

- **Content:** 35,984 modeling images · 51,938 boxes · 6 countries · China_Drone excluded · negatives kept (39.3%)  
- **Suggested table:** Class box counts (D00 47.3% · D10 20.3% · D20 19.9% · D40 12.4%)  
- **Speaker notes:** Imbalance + dropped unsupported labels (D44/D50/…).  
- **Owner:** Ameya

## Slide 5 — Preprocessing and leakage-safe split

- **Content:** VOC→YOLO; `grouped_70_15_15_seed6845`; pHash≤4 purge (448); leakage PASSED; `dataset_hash a9bad058971ade44`  
- **Suggested figure:** Train 25,355 / Val 5,163 / Test 5,018  
- **Speaker notes:** Test untouched until frozen Week 6.  
- **Owner:** Ameya

## Slide 6 — Detection pipeline

- **Content:** Ultralytics YOLO; AMP on T4; checkpoint = best val mAP@0.5; matched recipe for fair comparison  
- **Suggested diagram:** Raw → YOLO labels → train → val select → frozen test  
- **Speaker notes:** Deviations logged (50 epochs / batch 32 / patience 20 vs protocol 100/16/30).  
- **Owner:** Prathmesh

## Slide 7 — YOLOv8n and YOLO11n baselines (official, validation only)

- **Content:** Matched Kaggle T4 runs (50 / 640 / batch 32 / patience 20 / seed 0)  
- **Suggested table (validation only):**

| Model | mAP@0.5 | mAP@0.5:0.95 | P | R | Params | T4 lat |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8n (W3) | 0.516 | 0.265 | 0.592 | 0.492 | ~3.0M | not logged |
| **YOLO11n (W4)** | **0.524** | **0.268** | **0.601** | **0.493** | **2.62M** | **9.31 ms** |

- **Speaker notes:** YOLO11n is the stronger baseline (~13% fewer params). Values are optimistic (same split for selection).  
- **Owner:** Prathmesh  
- **Artifacts:** `results/yolo11n_week4_outputs/`, `docs/official_progress_report.md`

## Slide 8 — Week 5 ablations (official, validation only)

- **Content:** P2 / attention / 800 / combined vs YOLO11n@640 control  
- **Current completed row:**

| Experiment | Val mAP@0.5 | Params | GFLOPs | T4 lat | D40 AP@0.5 | Verdict so far |
|---|---:|---:|---:|---:|---:|---|
| YOLO11n control | **0.524** | 2.62M | ~6.6 | 9.31 | not logged | current best |
| P2 @640 | 0.503 | 2.67M | 10.46 | 14.18 | 0.395 | does not beat control |
| Attention @640 | 0.501 | 2.62M | 10.72 | 12.03 | 0.393 | worse than control |
| **imgsz 800 (SELECTED)** | **0.534** | 2.62M | 6.67 | 10.57 | **0.430** | **best single-factor** |
| Combined @800 | — | — | — | — | — | cancelled — no artifacts |

- **Speaker notes:** Do not invent Pending numbers. Update from `results/week5_official_outputs/` and `docs/week5_model_selection_decision.md`.  
- **Owner:** Tejas

## Slide 9 — Final test results (Week 6)

- **Content:** Status = **not executed yet** on official data. Protocol: lock conf on val → one-shot test (5,018).  
- **Suggested table:** Leave Val vs Test columns blank / “Pending”; after freeze use `results/official_rdd2022/week6/final_comparison_table.csv`  
- **Speaker notes:** Script ready: `scripts/run_final_evaluation_official.py`. Never retune after test.  
- **Owner:** Vrishin

## Slide 10 — Error analysis and efficiency

- **Content (when ready):** FP/FN / D40 misses / country breakdown / params·GFLOPs·latency  
- **Available now:** YOLO11n 9.31 ms; P2 14.18 ms / 10.46 GFLOPs; Week 4 PR + confusion plots in `results/yolo11n_week4_outputs/`  
- **Speaker notes:** D40 remains the safety-relevant weak class (YOLOv8n val recall 0.364; P2 D40 AP50 0.395).  
- **Owner:** Vrishin

## Slide 11 — Limitations and future work

- **Content:** Shortened training budget vs protocol; single seed so far; no official test metric yet; not a country-held-out protocol; optional seeds 1/2  
- **Suggested visual:** Bullet list only  
- **Speaker notes:** No unsupported SOTA claims; separate validation vs test clearly.  
- **Owner:** Tejas + Vrishin

## Slide 12 — Conclusion and contributions

- **Content:** Provisional selected model = YOLO11n@640 (pending remaining Week 5); reproducible pipeline; role summary; AI disclosure one-liner  
- **Suggested visual:** Contribution grid from `docs/team_contributions.md` + live Streamlit demo (`streamlit run dashboard/app.py`)  
- **Speaker notes:** Point to README “How to demo”; thank instructors.  
- **Owner:** All (Vrishin closes)

---

## Backup slides (optional)

- YOLO11n learning curves / PR / normalized confusion (`results/yolo11n_week4_outputs/`)  
- Dataset explorer screenshots from the Streamlit app  
- Official Week 6 country CSV (after freeze)
