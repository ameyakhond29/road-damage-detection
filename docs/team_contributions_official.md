# Team contributions

Each member should confirm or correct their own section before final submission.
**Last review pass:** 2026-12-13 (post Week 6 frozen test; members still need to sign off).

## Ameya — data pipeline, conversion, splits, validation

- RDD2022 VOC→YOLO conversion and unsupported-label handling  
- Dataset audit / statistics scripts  
- Grouped leakage-safe 70/15/15 split + duplicate pHash enforcement  
- Week 3 split materialization and dataset validation  
- Data README / dataset card inputs  
- Official RDD2022 pipeline replacement and progress reporting  

## Prathmesh — training pipeline and baselines

- Shared training helpers (`src/training/baseline.py`)  
- YOLOv8n Week 3 baseline training & run cards (official Kaggle T4)  
- YOLO11n Week 4 strong baseline training (official; val mAP@0.5 0.524)  
- Baseline comparison tooling and Week 3/4 shell runners  
- Week 4 results packaging (`results/yolo11n_week4_outputs/`)  

## Tejas — architecture ablations, selection lock, frozen test run, demo & deck

- YOLO11n P2 / attention / 800 model YAMLs and Week 5 ablation configs  
- `train_week5_ablation.py` and model registry / resolve helpers  
- Official Week 5 Kaggle ablation campaign (**seed 0 only**: P2, attention, and 800 completed; combined run cancelled — no artifacts)  
- Week 5 validation-only model selection documentation (`docs/week5_model_selection_decision.md`)  
- Week 6 official evaluation: `scripts/run_final_evaluation_official.py` port, Kaggle kernel for **one-shot frozen test** (test mAP@0.5 = 0.530), checkpoint/config wiring  
- Streamlit demo polish (`run_demo.sh` path), presentation deck build and rubric-aligned figures on `main`; internal demo script on `team-kit` branch  
- Repository integration pushes and `team-kit` vs `main` split for submission vs team prep  

**Tejas did not (do not claim in personal report wording):** build the primary dataset pipeline alone; train Week 3/4 baselines; author all Week 4–6 evaluation tooling from scratch; run multi-seed or OOD-country experiments.

## Vrishin — evaluation tooling, error analysis, packaging

- Week 4–6 evaluation scripts (val/test labeling, metrics tables)  
- Confidence-threshold sweep and lock workflow (locked **0.05** on validation before test)  
- Error analysis galleries, FP/FN exports, efficiency hooks in evaluation pipeline  
- Country **sample** breakdown (diagnostic subset — not a held-out OOD protocol)  
- Week 6/7 results packaging and reproduction notes  

**Note for sign-off:** Frozen test **execution** on Kaggle was driven by Tejas after selection lock; Vrishin should confirm which analysis tables/galleries they produced vs reused from the automated Week 6 run.

## Collaboration

- Shared GitHub: https://github.com/ameyakhond29/road-damage-detection  
- Kaggle T4 used for official training and frozen evaluation (settings in `docs/experiment_log.md` and `configs/final_evaluation_official.yaml`)  
- AI assistance disclosed in `docs/AI_use.md`  

**Sign-off:** Each member must confirm or correct their own bullets before submission.