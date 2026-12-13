# LLM / Claude handoff — Road Damage Detection (DATA 255)

**Date:** 2026-12-12  
**Repo:** https://github.com/ameyakhond29/road-damage-detection  
**Do not invent metrics. Do not cite fixture results as official RDD2022 performance.**

---

## STATE

```
status: DELIVERABLES_COMPLETE
selected_model: yolo11n_800
val_mAP50: 0.534
test_mAP50: 0.530
conf_locked: 0.05 (validation only)
protocol_frozen: true
test_evaluation_completed: true
dataset_hash: a9bad058971ade44
artifacts: results/official_rdd2022/week6/
report: docs/final_official_results.md
presentation: presentation/DATA255_Week7_Road_Damage_Detection.pptx
optional: recover baseline ckpts for test comparison; full country census; multi-seed
```

## Headline

| Split | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|
| Val | 0.534 | 0.273 |
| Test | 0.530 | 0.269 |

## Rules

- Label Validation vs Test explicitly  
- Never retune after test  
- Never fabricate Pending numbers  
