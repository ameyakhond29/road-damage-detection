# Team contributions

Each member should confirm or correct their own section before final submission.
**Last review pass:** 2026-12-11 (draft refreshed for official-data status; members still need to sign off).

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

## Tejas — architecture changes and ablations

- YOLO11n P2 / attention / combined model YAMLs  
- Week 5 ablation configs and `train_week5_ablation.py`  
- Model registry / resolve helpers  
- Unit tests for custom model components  
- Official Week 5 Kaggle ablation campaign (P2 complete; attention/800 running; combined queued)  
- Official Week 6 evaluation port (`scripts/run_final_evaluation_official.py`) + Streamlit demo polish  

## Vrishin — evaluation, benchmarking, error analysis

- Week 4–6 evaluation scripts (val/test labeling)  
- Confidence lock, final held-out evaluation, country analysis  
- Error analysis galleries and FP/FN CSV  
- Efficiency benchmarking and Week 6/7 packaging / reproduction  
- Will own official Week 6 frozen test eval once Week 5 selection is finalized  

## Collaboration

- Shared GitHub: https://github.com/ameyakhond29/road-damage-detection  
- Kaggle T4 used for official training (matched settings logged in `docs/experiment_log.md`)  
- AI assistance disclosed in `docs/AI_use.md`  

**Sign-off:** this section was refreshed from repository structure and official progress
docs. Each member must confirm or correct their own bullets before submission.
