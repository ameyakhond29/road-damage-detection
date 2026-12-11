# Week 4 — YOLO11n baseline runbook (official RDD2022)

**Status:** NOT RUN. Script ready: `scripts/train_yolo11_baseline.py`.
**Goal:** strong baseline with the **same settings** as YOLOv8n for a fair Experiment 1
comparison. The script default is `--batch 16`; you **must** pass `--batch 32` to match.

## Kaggle (fresh T4 session, ≥ ~8 h remaining)

```bash
# 1) Setup
!git clone https://github.com/ameyakhond29/road-damage-detection.git /kaggle/working/road-damage-detection
%cd /kaggle/working/road-damage-detection
!pip install -q -r requirements.txt

# 2) Data + pipeline (skip smoke, skip retraining YOLOv8)
!python scripts/download_rdd2022.py --output-dir /tmp/rdd_zip --extract-dir /tmp/RDD2022 --train-only && rm -f /tmp/rdd_zip/*.zip
!RDD2022_ROOT=/tmp/RDD2022 SKIP_SMOKE=1 bash scripts/run_official_dataset_pipeline.sh

# 3) Rename any interrupted partial run (safe no-op if absent)
!mv results/official_rdd2022/week4/yolo11n_baseline results/official_rdd2022/week4/yolo11n_baseline_interrupted 2>/dev/null || true

# 4) Train — MATCHED settings (must equal YOLOv8n)
!python scripts/train_yolo11_baseline.py --epochs 50 --imgsz 640 --batch 32 --seed 0 --patience 20 --workers 2 --device 0
```

Expected runtime ~5.5–7 h on T4 (YOLOv8n was 5.70 h). Output:
`results/official_rdd2022/week4/yolo11n_baseline/`.

## After the run

Archive off Kaggle: `metrics.json`, `train/results.csv`, `train/weights/best.pt`, plots.
Then update `docs/official_progress_report.md`, `docs/experiment_log.md` (OFF-W4 row),
`docs/CONTEXT.md`, `docs/LLM_HANDOFF.md`, and fill the comparison table below.

## Experiment 1 comparison (YOLOv8n vs YOLO11n) — validation only

Matched settings: 50 epochs / imgsz 640 / batch 32 / patience 20 / seed 0 / workers 2 / AMP / T4.

| Metric | YOLOv8n (done) | YOLO11n (pending) |
|---|---:|---:|
| Params (M) | pending-from-run | pending |
| GFLOPs | pending-from-run | pending |
| mAP@0.5 | 0.516 | pending |
| mAP@0.5:0.95 | 0.265 | pending |
| Precision | 0.592 | pending |
| Recall | 0.492 | pending |
| D00 mAP@0.5 | 0.514 | pending |
| D10 mAP@0.5 | 0.486 | pending |
| D20 mAP@0.5 | 0.648 | pending |
| D40 mAP@0.5 | 0.416 | pending |
| D40 recall | 0.364 | pending |
| Train time (h) | 5.70 | pending |
| Latency ms / throughput img/s (T4) | pending | pending |

Fill the YOLO11n column from `metrics.json` only. Do not report test metrics here; test is
frozen until Week 6. Keep every value labeled validation-only.
