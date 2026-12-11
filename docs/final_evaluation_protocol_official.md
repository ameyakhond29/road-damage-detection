# Final evaluation protocol — official RDD2022 (Week 6)

**Status:** FROZEN RULES, NOT YET EXECUTED. No official test metric exists.
**Prerequisite:** OFF-W4 (YOLO11n) and OFF-W5 ablations complete; final model selected on
validation only.

This is the official-data port of `docs/final_evaluation_protocol.md` (which was written in
the fixture era). **Fixture Week 6 experiment IDs (`W6-EVAL-*`) must not be reused as official
results.** Official evaluation rows use the `OFF-W6-*` prefix.

---

## Experiment IDs (official)

| ID | Model | Checkpoint (official) | Role |
|---|---|---|---|
| OFF-W6-EVAL-yolov8n | YOLOv8n Week 3 | `results/official_rdd2022/week3/yolov8n_baseline/train/weights/best.pt` | reference baseline |
| OFF-W6-EVAL-yolo11n | YOLO11n Week 4 | `results/official_rdd2022/week4/yolo11n_baseline/train/weights/best.pt` | strong baseline |
| OFF-W6-EVAL-final | Week 5 selected model | (set after OFF-W5 selection) | final selected |

The final model is whichever Week 5 experiment has the highest **validation** mean mAP@0.5.
Record the selection in `results/official_rdd2022/week5/model_selection_decision.md` before
touching the test split.

## Frozen rules (do not break)

1. Select checkpoint and confidence threshold on **validation only**.
2. Run held-out **test** evaluation exactly **once per model**, after freeze.
3. Do not retune after viewing any test result.
4. Label every metric Validation / Test explicitly.
5. Mark unfinished values Pending; never fabricate.

## Procedure

1. **Lock confidence on validation.** Sweep conf ∈ {0.05, 0.1, 0.25, 0.4, 0.5, 0.65} on the
   val split; pick max-F1 then precision. Record `selected_conf` and the val F1 curve.
   (Starting point from `configs/final_evaluation.yaml`: conf 0.25, iou 0.7, max_det 300,
   conf_for_map 0.001.)
2. **Freeze.** Write the locked conf + checkpoints into a run manifest; set
   `protocol_frozen: true` and the freeze date.
3. **One-shot test eval** on the internal test split (5,018 images) for each model: report
   mAP@0.5, mAP@0.5:0.95, precision, recall, F1, per-class AP/P/R, small-object AP
   (area ≤ 0.02), FP/FN counts, latency, GFLOPs, parameters.
4. **Error analysis.** Per-class failures (especially D40 pothole — val recall was 0.364),
   localization errors (IoU < 0.5), confident false positives, confusion between crack
   classes. Per-country note: the internal test split is 100% United_States by construction,
   so report per-country metrics on validation (China_MotorBike, Norway) separately; do not
   present the test split as a designed country-held-out protocol.
5. **Efficiency (optional, T4).** Latency / throughput at the locked conf on the T4.

## Output locations

- `results/official_rdd2022/week6/evaluation/<model>/evaluation.json`
- `results/official_rdd2022/week6/CONFIDENCE_THRESHOLD_LOCKED.json`
- `results/official_rdd2022/week6/final_comparison_table.{json,csv}`
- `results/official_rdd2022/week6/error_analysis_summary.json`

The porting script to reuse is `scripts/run_final_evaluation.py` with `--config` pointing at an
official-data copy of `configs/final_evaluation.yaml` whose checkpoints resolve under
`results/official_rdd2022/`.
