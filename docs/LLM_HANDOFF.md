# LLM / Claude handoff — Road Damage Detection (DATA 255)

**Date:** 2026-12-12  
**Repo:** https://github.com/ameyakhond29/road-damage-detection  
**Human twin:** `CONTEXT.md`  
**Do not invent metrics. Do not cite fixture `figures/final/` / `tables/final/` as RDD2022 performance.**

---

## STATE

```
project: road damage detection, lightweight YOLO, official RDD2022
selected_model: yolo11n_800
selection_metric: val_mAP50 = 0.534
protocol_frozen: true
test_evaluation: RUNNING on Kaggle (tejassawant291201/rdd2022-final-frozen-eval)
baselines_val: yolov8n=0.516, yolo11n_640=0.524
ablations_val: p2=0.503, attention=0.501, combined=cancelled
demo: ready (./run_demo.sh)
presentation: presentation/DATA255_Week7_Road_Damage_Detection.pptx
next: wait for Kaggle COMPLETE → archive week6 outputs → refresh docs/slides with Test metrics
```

**Classes:** D00=0, D10=1, D20=2, D40=3. Exclude China_Drone. Drop unsupported labels.

---

## DONE

- Official pipeline: `dataset_hash a9bad058971ade44`, split `grouped_70_15_15_seed6845`
- Matched T4 training (50 ep / batch 32 or 16 / patience 20 / seed 0)
- Week 5 single-factor ablations + selection lock
- Streamlit demo polish + DEMO_RECORDING.md
- Week 7 PowerPoint + `presentation/figures_official/`
- Protocol freeze commit on `main`

## IN PROGRESS

- Frozen conf sweep on val + one-shot test + country/error tables via  
  `scripts/run_final_evaluation_official.py` on Kaggle GPU

## NOT DONE (until Kaggle finishes)

- Official **Test** mAP numbers
- `results/official_rdd2022/week6/final_comparison_table.csv` in repo
- Docs/slides updated with Test column
- Optional: multi-seed confirm / combined re-run (not required)

## KEY PATHS

- Protocol: `configs/final_evaluation_official.yaml`
- Selection: `docs/week5_model_selection_decision.md`
- Eval script: `scripts/run_final_evaluation_official.py`
- Selected ckpt: `results/week5_official_outputs/yolo11n_800/seed_0/train/weights/best.pt`
- Monitor: `/tmp/kaggle_final_monitor.py`

## RULES

- Validation vs Test must be labeled explicitly
- Never retune after viewing test
- Never fabricate Pending numbers
