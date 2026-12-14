# Demo recording guide (≈5–7 minutes)

**Selected model (validation only):** YOLO11n @ 800 — val mAP@0.5 **0.534**  
**Checkpoint (local):** `results/week5_official_outputs/yolo11n_800/seed_0/train/weights/best.pt`  
**App:** `streamlit run dashboard/app.py` (from repo root)

## Before you hit record

```bash
cd "/Users/sawanttej/Desktop/DL proj/road-damage-detection"
# Prefer a venv with streamlit + ultralytics already installed
pip install -q -r requirements.txt
streamlit run dashboard/app.py
```

- Have 1–2 sample road images ready to upload (JPG/PNG), preferably with cracks/potholes.
- Browser zoom ~100–110%; full-width Streamlit window.
- Say clearly: numbers are **validation-only**; held-out test is still frozen/Pending.

## Suggested script

### 1. Overview (45–60 s)
- Problem: detect D00 / D10 / D20 / D40 on multi-country RDD2022.
- Research question: P2 vs attention vs 800 px — which helps accuracy per cost?
- Point at the 4 class metrics and split snapshot (train/val/test).

### 2. Dataset explorer (60–90 s)
- Show split sizes and class/country charts.
- Mention leakage-safe split + near-duplicate purge; test never used for tuning.
- If processed images aren’t local, the label-count table is fine — don’t apologize long.

### 3. Results (2–3 min) — the core
- **Baselines:** YOLOv8n 0.516 → YOLO11n 0.524 (stronger, fewer params).
- **Week 5 table:**
  - P2 0.503 — worse
  - Attention 0.501 — worse
  - **800 px 0.534 — selected** (+0.010 vs control; best D40 AP)
  - Combined: cancelled on Kaggle — incomplete, not claimed
- Optional: flash Week 4 PR / confusion plots.
- Emphasize: selection on **validation only**.

### 4. Inference demo (60–90 s)
- Checkpoint should default to Week 5 `yolo11n_800`.
- Set imgsz **800**, conf ~0.25.
- Upload a road image → show boxes + confidences + latency.
- If no detection: raise conf down slightly or try another image — don’t panic.

### 5. Pipeline status + close (30–45 s)
- Weeks 1–5 done on official data (combined incomplete).
- Week 6 test eval Pending; Week 7 packaging in progress.
- Closing line: “Larger input (800) was the only single-factor win; we select YOLO11n@800.”

## Talking points (do / don’t)

**Do**
- Label every number Validation.
- Credit team roles briefly (Ameya data, Prathmesh baselines, Tejas ablations, Vrishin eval).
- Mention matched settings for fair v8/v11 comparison.

**Don’t**
- Quote fixture `results/week3`–`week7` metrics as real.
- Claim a test-set score (none exists yet).
- Invent a combined-model result.

## If something breaks live

| Issue | Fix |
|---|---|
| Streamlit import error | `pip install -r requirements.txt` |
| No checkpoint | Path above; or browse to `best.pt` in Inference page |
| Ultralytics missing | `pip install ultralytics` |
| Slow first predict | Cold start; second image is faster |
