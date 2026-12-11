"""Road Damage Detection — demo UI (Streamlit).

Run from the repo root:
    streamlit run dashboard/app.py

Data source: official RDD2022. Everything shown here is driven by committed artifacts
(`data/splits/`, `data/splits/split_summary.json`) and the authoritative validation metrics
in `docs/official_progress_report.md`. The inference tab activates only when a YOLO `best.pt`
checkpoint is available locally.

Hard rules honored by this UI:
- Validation metrics are labeled validation-only (optimistic; same split used for selection).
- The test split is shown for counts only; it is NOT exposed as a tuning surface.
- No synthetic-fixture metric is presented as real RDD2022 performance.
- No raw dataset or API token is bundled.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = REPO_ROOT / "data" / "splits"
SPLIT_SUMMARY = SPLITS_DIR / "split_summary.json"
PROCESSED_IMAGES = REPO_ROOT / "data" / "processed" / "images"

CLASS_NAMES = ["D00", "D10", "D20", "D40"]
CLASS_DESCRIPTIONS = {
    "D00": "Longitudinal crack",
    "D10": "Transverse crack",
    "D20": "Alligator crack",
    "D40": "Pothole",
}
CLASS_COLORS = {
    "D00": (255, 99, 71),    # tomato
    "D10": (65, 105, 225),   # royal blue
    "D20": (60, 179, 113),   # medium sea green
    "D40": (255, 165, 0),    # orange
}

# Authoritative YOLOv8n validation metrics, transcribed from
# docs/official_progress_report.md (Kaggle T4 run, 50 ep / 640 / batch 32 / seed 0).
YOLOV8N_VAL = {
    "overall": {"mAP@0.5": 0.516, "mAP@0.5:0.95": 0.265, "Precision": 0.592, "Recall": 0.492},
    "per_class": [
        {"class": "D00", "P": 0.589, "R": 0.501, "mAP@0.5": 0.514, "mAP@0.5:0.95": 0.285},
        {"class": "D10", "P": 0.544, "R": 0.487, "mAP@0.5": 0.486, "mAP@0.5:0.95": 0.235},
        {"class": "D20", "P": 0.672, "R": 0.615, "mAP@0.5": 0.648, "mAP@0.5:0.95": 0.352},
        {"class": "D40", "P": 0.564, "R": 0.364, "mAP@0.5": 0.416, "mAP@0.5:0.95": 0.188},
    ],
}

# Candidate checkpoint locations (official data only). None of these are committed; the
# inference tab stays disabled until one exists locally.
CHECKPOINT_CANDIDATES = [
    REPO_ROOT / "results/yolo11n_week4_outputs/train/weights/best.pt",
    REPO_ROOT / "results/official_rdd2022/week4/yolo11n_baseline/train/weights/best.pt",
    REPO_ROOT / "results/official_rdd2022/week3/yolov8n_baseline/train/weights/best.pt",
]


# --------------------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_split_summary() -> dict | None:
    if not SPLIT_SUMMARY.exists():
        return None
    return json.loads(SPLIT_SUMMARY.read_text())


@st.cache_data(show_spinner=False)
def load_split_csv(split: str) -> pd.DataFrame | None:
    path = SPLITS_DIR / f"{split}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def find_checkpoint() -> Path | None:
    for cand in CHECKPOINT_CANDIDATES:
        if cand.exists():
            return cand
    return None


def resolve_image(image_path_rel: str) -> Path | None:
    """Resolve a split-CSV image path against the processed-images dir."""
    candidate = REPO_ROOT / "data" / "processed" / image_path_rel
    if candidate.exists():
        return candidate
    # image_path column is like "images/<Country>/<id>.jpg"
    candidate = REPO_ROOT / "data" / "processed" / image_path_rel
    return candidate if candidate.exists() else None


# --------------------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------------------
def page_overview() -> None:
    st.title("Road Damage Detection — RDD2022")
    st.caption("Lightweight YOLO detectors · official RDD2022 (CRDDC2022) · DATA-255 Group 3")

    st.markdown(
        """
Detect four road-damage classes in roadway imagery with a small YOLO detector, using a
**validation-only** selection protocol and a **frozen** held-out test split.

**Research question.** Starting from a small detector, which single change best improves
accuracy per added compute on RDD2022: a P2 stride-4 head, a lightweight attention block, or a
larger 800 px input, and does a combined model justify its cost?
        """
    )

    cols = st.columns(4)
    for col, cls in zip(cols, CLASS_NAMES):
        col.metric(cls, CLASS_DESCRIPTIONS[cls])

    st.info(
        "Active data = official RDD2022. Legacy synthetic-fixture results "
        "(`results/week3`–`week7`) are kept for traceability only and are never shown here as "
        "real performance.",
        icon="ℹ️",
    )


def page_dataset_explorer() -> None:
    st.title("Dataset explorer")
    summary = load_split_summary()
    if summary is None:
        st.warning("`data/splits/split_summary.json` not found. Run the official pipeline first.")
        return

    st.subheader("Split sizes")
    rows = []
    for split in ("train", "val", "test"):
        s = summary["splits"][split]
        rows.append(
            {
                "split": split,
                "images": s["n_images"],
                "objects": s["n_objects"],
                "negatives": s["n_negatives"],
                **{c: s["class_counts"][c] for c in CLASS_NAMES},
            }
        )
    df = pd.DataFrame(rows).set_index("split")
    st.dataframe(df, use_container_width=True)
    st.caption(
        f"Split id `{summary['split_id']}` · leakage check "
        f"{'PASSED' if summary.get('leakage_passed') else 'NOT PASSED'} · "
        f"{summary.get('n_purged_near_duplicates', 0)} near-duplicates purged."
    )

    st.subheader("Class counts by split")
    class_df = pd.DataFrame(
        {split: summary["splits"][split]["class_counts"] for split in ("train", "val", "test")}
    ).reindex(CLASS_NAMES)
    st.bar_chart(class_df)

    st.subheader("Images by country and split")
    country_df = pd.DataFrame(
        {split: summary["splits"][split]["countries"] for split in ("train", "val", "test")}
    ).fillna(0).astype(int)
    st.bar_chart(country_df)

    st.subheader("Browse validation images")
    st.caption("Validation only — the test split is never browsed for tuning.")
    val = load_split_csv("val")
    if val is None:
        st.info("`data/splits/val.csv` not found.")
        return
    country = st.selectbox("Country", sorted(val["country"].unique()))
    subset = val[val["country"] == country].head(200)
    st.caption(f"{len(subset)} validation images shown (first 200).")
    show_only_damaged = st.checkbox("Only images with damage", value=True)
    if show_only_damaged:
        subset = subset[subset["is_negative"] == 0]

    if PROCESSED_IMAGES.exists() and len(subset):
        st.success("Processed images found — showing thumbnails with ground-truth boxes.")
        _render_image_grid(subset.head(6))
    else:
        st.info(
            "Processed images are gitignored and not present locally. Showing per-image label "
            "counts instead.",
            icon="🗂️",
        )
        st.dataframe(
            subset[["image_id", "n_objects", "n_D00", "n_D10", "n_D20", "n_D40"]].head(30),
            use_container_width=True,
        )


def _render_image_grid(subset: pd.DataFrame) -> None:
    from PIL import Image, ImageDraw

    cols = st.columns(3)
    for i, (_, row) in enumerate(subset.iterrows()):
        img_path = resolve_image(row["image_path"])
        if img_path is None:
            continue
        img = Image.open(img_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        label_path = REPO_ROOT / "data" / "processed" / row["label_path"]
        if label_path.exists():
            w, h = img.size
            for line in label_path.read_text().splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                cid, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
                x0, y0 = (cx - bw / 2) * w, (cy - bh / 2) * h
                x1, y1 = (cx + bw / 2) * w, (cy + bh / 2) * h
                cls = CLASS_NAMES[cid] if 0 <= cid < len(CLASS_NAMES) else "?"
                color = CLASS_COLORS.get(cls, (255, 255, 255))
                draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
                draw.text((x0, max(0, y0 - 12)), cls, fill=color)
        cols[i % 3].image(img, caption=row["image_id"], use_container_width=True)


def page_inference() -> None:
    st.title("Inference demo")
    ckpt = find_checkpoint()
    if ckpt is None:
        st.warning(
            "No trained checkpoint found locally. The official `best.pt` lives on Kaggle and is "
            "gitignored. Place a checkpoint at one of:\n\n"
            + "\n".join(f"- `{c.relative_to(REPO_ROOT)}`" for c in CHECKPOINT_CANDIDATES)
            + "\n\nThen reload this page to enable live inference.",
            icon="⚠️",
        )
        return

    try:
        from ultralytics import YOLO
    except ImportError:
        st.error("`ultralytics` is not installed. Run `pip install -r requirements.txt`.")
        return

    st.success(f"Using checkpoint: `{ckpt.relative_to(REPO_ROOT)}`")
    conf = st.slider("Confidence threshold", 0.05, 0.9, 0.25, 0.05)
    uploaded = st.file_uploader("Upload a road image", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("Upload an image to run detection.")
        return

    from PIL import Image

    image = Image.open(uploaded).convert("RGB")
    model = YOLO(str(ckpt))
    results = model.predict(image, conf=conf, verbose=False)
    annotated = results[0].plot()[:, :, ::-1]  # BGR -> RGB
    st.image(annotated, caption="Predictions", use_container_width=True)

    boxes = results[0].boxes
    if boxes is not None and len(boxes):
        rows = [
            {
                "class": CLASS_NAMES[int(c)] if int(c) < len(CLASS_NAMES) else str(int(c)),
                "confidence": round(float(p), 3),
            }
            for c, p in zip(boxes.cls.tolist(), boxes.conf.tolist())
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.info("No detections above the threshold.")


def page_results() -> None:
    st.title("Results")
    st.warning(
        "All metrics below are **validation-only** (optimistic — the same split was used for "
        "checkpoint selection). No official test-set result exists yet.",
        icon="⚠️",
    )

    st.subheader("YOLOv8n baseline (Week 3)")
    st.caption("Kaggle Tesla T4 · 50 epochs / imgsz 640 / batch 32 / patience 20 / seed 0 "
               "(deviates from the 100/16/30 protocol).")
    o = YOLOV8N_VAL["overall"]
    cols = st.columns(4)
    cols[0].metric("mAP@0.5", f"{o['mAP@0.5']:.3f}")
    cols[1].metric("mAP@0.5:0.95", f"{o['mAP@0.5:0.95']:.3f}")
    cols[2].metric("Precision", f"{o['Precision']:.3f}")
    cols[3].metric("Recall", f"{o['Recall']:.3f}")
    st.dataframe(pd.DataFrame(YOLOV8N_VAL["per_class"]).set_index("class"),
                 use_container_width=True)
    st.caption("D20 strongest (mAP@0.5 0.648). D40 weakest and safety-relevant (recall 0.364).")

    st.subheader("YOLO11n baseline (Week 4)")
    st.caption("Kaggle Tesla T4 · 50 epochs / imgsz 640 / batch 32 / patience 20 / seed 0 "
               "(matched to YOLOv8n). 2.62M params · 9.31 ms T4 latency (107 img/s).")
    cols = st.columns(4)
    cols[0].metric("mAP@0.5", "0.524", "+0.008 vs v8n")
    cols[1].metric("mAP@0.5:0.95", "0.268", "+0.003 vs v8n")
    cols[2].metric("Precision", "0.601")
    cols[3].metric("Recall", "0.493")
    st.caption("YOLO11n is the stronger baseline: matches/beats YOLOv8n on every overall metric "
               "with ~13% fewer parameters. Per-class breakdown was not saved by the run.")

    st.subheader("Week 5 ablations / final test evaluation")
    st.info("Pending — run after YOLO11n. Test evaluation is frozen until Week 6.")


def page_status() -> None:
    st.title("Pipeline status (official data)")
    status = [
        ("Week 1 — pipeline (audit, convert, split, leakage)", "Done"),
        ("Week 2 — protocol, configs, manifest", "Done"),
        ("Week 3 — YOLOv8n baseline (validation only)", "Done"),
        ("Week 4 — YOLO11n baseline + comparison", "Done (val mAP@0.5 0.524)"),
        ("Week 5 — ablations (P2 / attention / 800 / combined)", "Pending (needs GPU)"),
        ("Week 6 — frozen test eval + error analysis", "Pending"),
        ("Week 7 — refresh reports/slides with official numbers", "Partial"),
        ("UI — demo app", "This app"),
    ]
    st.dataframe(pd.DataFrame(status, columns=["Item", "Status"]), use_container_width=True)
    st.caption("Source of truth: `docs/official_progress_report.md`, `docs/experiment_log.md`.")


PAGES = {
    "Overview": page_overview,
    "Dataset explorer": page_dataset_explorer,
    "Inference demo": page_inference,
    "Results": page_results,
    "Pipeline status": page_status,
}


def main() -> None:
    st.set_page_config(page_title="Road Damage Detection", layout="wide")
    choice = st.sidebar.radio("Navigate", list(PAGES.keys()))
    st.sidebar.markdown("---")
    st.sidebar.caption("Official RDD2022 · validation-only · test split frozen")
    PAGES[choice]()


if __name__ == "__main__":
    main()
