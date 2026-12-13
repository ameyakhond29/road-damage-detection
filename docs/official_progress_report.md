# Official RDD2022 progress report (living source of truth)

**Last updated:** 2026-12-11
**Status:** Official data pipeline complete + YOLOv8n (Week 3) and YOLO11n (Week 4) baselines +
Week 5 complete for single-factor ablations; selected YOLO11n@800 (val mAP@0.5 0.534). Combined cancelled.
**Not done:** Week 6 frozen test evaluation on official data. Combined ablation incomplete.

Numbers here are transcribed from the submitted progress report PDF and the Kaggle run that
produced them. Do not invent metrics. Validation-only values are optimistic (same split used
for checkpoint selection). No official-data **test** metric exists yet.

---

## 1. Dataset (official RDD2022, CRDDC2022)

| Item | Count |
|---|---:|
| Labeled training images, all countries | 38,385 |
| China_Drone excluded (aerial viewpoint) | 2,401 |
| Modeling images | 35,984 |
| Images with no supported damage (negatives) | 14,136 (39.3%) |
| Boxes after conversion | 51,938 |
| Official unlabeled test images | 9,035 (never used) |

**Classes:** D00 longitudinal (24,590 / 47.3%), D10 transverse (10,567 / 20.3%),
D20 alligator (10,323 / 19.9%), D40 pothole (6,458 / 12.4%).
**Dropped unsupported labels:** D44 (5,057), D50 (3,581), D43 (793), Repair (277),
D01 (179), D11 (45), one D0w0 (probable typo).

### Split (`grouped_70_15_15_seed6845`, block 50, pHash purge ≤ 4)

| Split | Images | Boxes | Negatives | D00 | D10 | D20 | D40 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 25,355 | 36,545 | 9,969 | 17,328 | 7,448 | 7,222 | 4,547 |
| Validation | 5,163 | 7,540 | 1,985 | 3,493 | 1,541 | 1,563 | 943 |
| Test (internal, unused) | 5,018 | 7,300 | 1,947 | 3,414 | 1,506 | 1,467 | 913 |
| Purged | 448 | 553 | 235 | — | — | — | — |

Leakage check PASSED (0 IDs/groups/duplicate clusters/MD5 cross splits; 0 within-country
pHash≤4 pairs cross splits after purge). Split fingerprint `dataset_hash a9bad058971ade44`.

---

## 2. YOLOv8n baseline — Week 3 (validation only)

| Setting | Planned protocol | Kaggle YOLOv8n run |
|---|---|---|
| Model | YOLOv8n, COCO-pretrained | same |
| Image size | 640 | 640 |
| Epochs | 100 | 50 (deviation) |
| Batch | 16 | 32 (deviation) |
| Patience | 30 | 20 (deviation) |
| Seed | 0 | 0 |
| Hardware | — | Kaggle Tesla T4, 14.9 GB; AMP enabled |
| Training time | — | 20,620.74 s (5.701 h) |
| Software | — | Python 3.13.16, torch 2.11.0+cu130, Ultralytics 8.4.220 |

**Validation metrics (best checkpoint by val mAP@0.5; not test):**

| Class | Images | Instances | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|
| All | 5,163 | 7,540 | 0.592 | 0.492 | 0.516 | 0.265 |
| D00 longitudinal | 1,786 | 3,493 | 0.589 | 0.501 | 0.514 | 0.285 |
| D10 transverse | 975 | 1,541 | 0.544 | 0.487 | 0.486 | 0.235 |
| D20 alligator | 1,223 | 1,563 | 0.672 | 0.615 | 0.648 | 0.352 |
| D40 pothole | 540 | 943 | 0.564 | 0.364 | 0.416 | 0.188 |

D20 strongest (mAP@0.5 0.648). D40 weakest and safety-relevant (recall 0.364). D10 second
weakest (0.486). Val mAP@0.5 rose from 0.169 (epoch 1) to 0.516 (epoch 50); curve still rising
at the 50-epoch cutoff, so 100 epochs is not ruled out but was not run.

**Kaggle command:**
```bash
python scripts/train_yolov8_baseline.py --epochs 50 --imgsz 640 --batch 32 --seed 0 --patience 20 --workers 2 --device 0
```

**Deviations and caveats (must carry into any citation):** 50 epochs not 100, batch 32 not 16,
patience 20 not 30; single seed (0); same split used for selection and reporting (optimistic);
`results.csv` not yet archived off Kaggle — curves were reconstructed from printed epoch logs.

---

## 2b. YOLO11n baseline — Week 4 (validation only)

Matched to YOLOv8n: Kaggle Tesla T4, 50 epochs / imgsz 640 / batch 32 / patience 20 / seed 0 /
workers 2 / AMP. Ultralytics 8.4.233, torch 2.11.0+cu130, Python 3.13.16. All 50 epochs
completed (no early stop). Training time 19,633.79 s (5.45 h). `dataset_hash a9bad058971ade44`;
split hashes match `split_summary.json`. `test_used_during_training: false`.

**Validation metrics (best checkpoint by val mAP@0.5; not test):**

| Metric | YOLOv8n (Week 3) | YOLO11n (Week 4) |
|---|---:|---:|
| mAP@0.5 | 0.516 | **0.524** |
| mAP@0.5:0.95 | 0.265 | **0.268** |
| Precision | 0.592 | 0.601 |
| Recall | 0.492 | 0.493 |
| Parameters | ~3.0 M | 2.62 M |
| Train time | 5.70 h | 5.45 h |
| Latency (T4) | not logged | 9.31 ms (107.4 img/s) |
| Peak GPU mem | not logged | 4310.2 MB |

YOLO11n is the stronger baseline: it matches or beats YOLOv8n on every overall metric with ~13%
fewer parameters, and it logs a T4 latency of 9.31 ms / 107.4 img/s. Per-class YOLO11n metrics
were **not** saved by this run (`metrics.json` holds overall values only); re-run validation if a
per-class breakdown is needed. Same split used for selection and reporting → optimistic.

**Kaggle command:**
```bash
python scripts/train_yolo11_baseline.py --epochs 50 --imgsz 640 --batch 32 --seed 0 --patience 20 --workers 2 --device 0
```

Run artifacts: `results/yolo11n_week4_outputs/` (downloaded from Kaggle;
`results/official_rdd2022/week4/` is the canonical path and is gitignored).

---

## 2c. Week 5 ablations (official data, validation only) — LOCKED

Control = YOLO11n Week 4 (val mAP@0.5 **0.524**). Seed 0, 50 epochs, T4.

| Experiment | Status | Val mAP@0.5 | Val mAP@0.5:0.95 | D40 AP@0.5 | Notes |
|---|---|---:|---:|---:|---|
| YOLO11n control (W4) | done | 0.524 | 0.268 | not logged | control |
| `yolo11n_p2_640` | done | 0.503 | 0.258 | 0.395 | worse |
| `yolo11n_attention_640` | done | 0.501 | 0.254 | 0.393 | worse |
| **`yolo11n_800`** | **SELECTED** | **0.534** | **0.273** | **0.430** | only single-factor win |
| `combined_800` | cancelled | — | — | — | empty Kaggle outputs |

**Selection:** `yolo11n_800` (docs/week5_model_selection_decision.md). Combined not re-run (time).  
Artifacts: `results/week5_official_outputs/` · slides pack: `presentation/figures_official/`.


## 3. Pending on official data

| Item | Status | Owner artifact |
|---|---|---|
| Archive YOLOv8n `metrics.json` / `results.csv` / `best.pt` from Kaggle into repo | pending | `results/official_rdd2022/week3/` |
| YOLO11n baseline (Week 4), matched settings | **done (val only)** — mAP@0.5 0.524 | `results/yolo11n_week4_outputs/` |
| Week 5 ablations (P2, attention, 800, combined), seed 0 | **in progress** — P2 done; attn+800 running; combined queued | `results/week5_official_outputs/` |
| Week 6 frozen test eval + error analysis | not run (script ready: `scripts/run_final_evaluation_official.py`) | `docs/final_evaluation_protocol_official.md` |
| Week 7 refresh with official figures/slides | partial | reports + `presentation/` |
| Additional seeds (1, 2) | pending | compute permitting |

See `docs/CONTEXT.md` / `docs/LLM_HANDOFF.md` for the full resume plan and hard rules.
