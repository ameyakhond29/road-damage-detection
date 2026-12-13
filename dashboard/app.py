"""Road Damage Detection — Demo UI (Streamlit).

Run from the repo root:
    streamlit run dashboard/app.py

Data source: official RDD2022. Driven by committed artifacts (`data/splits/`,
`results/yolo11n_week4_outputs/`, and any completed official Week 5/6 runs under
`results/official_rdd2022/` or `results/week5_official_outputs/`).

Hard rules honored by this UI:
- Validation metrics are labeled validation-only (optimistic; same split used for selection).
- The test split is shown for counts only (and locked Week 6 test metrics once frozen); it is
  NOT exposed as a tuning surface.
- No synthetic-fixture metric is presented as real RDD2022 performance.
- No raw dataset or API token is bundled.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = REPO_ROOT / "data" / "splits"
SPLIT_SUMMARY = SPLITS_DIR / "split_summary.json"
PROCESSED_IMAGES = REPO_ROOT / "data" / "processed" / "images"
WEEK4_OUT = REPO_ROOT / "results" / "yolo11n_week4_outputs"
OFFICIAL_RESULTS = REPO_ROOT / "results" / "official_rdd2022"
WEEK5_TRACKED = REPO_ROOT / "results" / "week5_official_outputs"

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

# Authoritative YOLOv8n validation metrics from docs/official_progress_report.md
# (Kaggle T4, 50 ep / 640 / batch 32 / patience 20 / seed 0).
YOLOV8N_VAL = {
    "overall": {
        "mAP@0.5": 0.516,
        "mAP@0.5:0.95": 0.265,
        "Precision": 0.592,
        "Recall": 0.492,
        "Params (M)": 3.01,
        "Train time (h)": 5.70,
    },
    "per_class": [
        {"class": "D00", "description": "Longitudinal crack", "P": 0.589, "R": 0.501, "mAP@0.5": 0.514, "mAP@0.5:0.95": 0.285},
        {"class": "D10", "description": "Transverse crack", "P": 0.544, "R": 0.487, "mAP@0.5": 0.486, "mAP@0.5:0.95": 0.235},
        {"class": "D20", "description": "Alligator crack", "P": 0.672, "R": 0.615, "mAP@0.5": 0.648, "mAP@0.5:0.95": 0.352},
        {"class": "D40", "description": "Pothole", "P": 0.564, "R": 0.364, "mAP@0.5": 0.416, "mAP@0.5:0.95": 0.188},
    ],
}


# --------------------------------------------------------------------------------------
# Data & artifact loading
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_split_summary() -> dict | None:
    if not SPLIT_SUMMARY.exists():
        return None
    return json.loads(SPLIT_SUMMARY.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_split_csv(split: str) -> pd.DataFrame | None:
    path = SPLITS_DIR / f"{split}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_week4_metrics() -> dict | None:
    for p in [
        WEEK4_OUT / "metrics.json",
        OFFICIAL_RESULTS / "week4" / "yolo11n_baseline" / "metrics.json",
    ]:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


@st.cache_data(show_spinner=False)
def load_week4_curves() -> pd.DataFrame | None:
    for p in [
        WEEK4_OUT / "results.csv",
        OFFICIAL_RESULTS / "week4" / "yolo11n_baseline" / "train" / "results.csv",
    ]:
        if p.exists():
            df = pd.read_csv(p)
            df.columns = [c.strip() for c in df.columns]
            return df
    return None


@st.cache_data(show_spinner=False)
def load_week5_runs() -> list[dict]:
    """Discover completed official Week 5 ablation runs."""
    found: dict[str, dict] = {}
    search_roots = [
        OFFICIAL_RESULTS / "week5",
        WEEK5_TRACKED,
    ]
    for root in search_roots:
        if not root.exists():
            continue
        for mf in sorted(root.rglob("metrics.json")):
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            if data.get("dataset") == "fixture" or data.get("smoke"):
                continue
            exp = data.get("experiment") or mf.parent.parent.name
            seed = data.get("seed", 0)
            key = f"{exp}_s{seed}"
            if key not in found:
                data["_metrics_path"] = str(mf)
                found[key] = data
    return list(found.values())


@st.cache_data(show_spinner=False)
def load_week6_table() -> pd.DataFrame | None:
    p = OFFICIAL_RESULTS / "week6" / "final_comparison_table.csv"
    if p.exists():
        return pd.read_csv(p)
    return None


def discover_checkpoints() -> list[tuple[str, Path]]:
    """Return available official-data YOLO checkpoints (never fixture).

    Selected model (yolo11n_800) is listed first when present.
    """
    candidates: list[tuple[str, Path]] = []
    preferred = [
        (
            "SELECTED — Week 5 YOLO11n @ 800",
            WEEK5_TRACKED / "yolo11n_800/seed_0/train/weights/best.pt",
        ),
        (
            "SELECTED — Week 5 YOLO11n @ 800 (official path)",
            OFFICIAL_RESULTS / "week5/yolo11n_800/seed_0/train/weights/best.pt",
        ),
        ("Week 4 — YOLO11n baseline", WEEK4_OUT / "train/weights/best.pt"),
        ("Week 4 — YOLO11n baseline (official)", OFFICIAL_RESULTS / "week4/yolo11n_baseline/train/weights/best.pt"),
        ("Week 3 — YOLOv8n baseline", OFFICIAL_RESULTS / "week3/yolov8n_baseline/train/weights/best.pt"),
    ]
    seen: set[Path] = set()
    for label, p in preferred:
        if p.is_file() and p.resolve() not in seen:
            seen.add(p.resolve())
            candidates.append((label, p))
    for root in (OFFICIAL_RESULTS / "week5", WEEK5_TRACKED):
        if not root.exists():
            continue
        for pt in sorted(root.rglob("best.pt")):
            if pt.resolve() not in seen:
                seen.add(pt.resolve())
                rel = pt.relative_to(REPO_ROOT)
                candidates.append((f"Week 5 — {rel.parts[2]}", pt))
    return candidates


def resolve_image(image_path_rel: str) -> Path | None:
    candidate = REPO_ROOT / "data" / "processed" / image_path_rel
    return candidate if candidate.exists() else None


# --------------------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------------------
def page_overview() -> None:
    st.title("Road Damage Detection — RDD2022")
    st.caption("Lightweight YOLO detectors · official RDD2022 (CRDDC2022) · DATA-255")

    st.markdown(
        """
Detect four road-damage classes in multi-country roadway imagery with lightweight YOLO
detectors, using a **validation-only** selection protocol and a **frozen** held-out test split.

**Research question.** Starting from a small detector (`YOLO11n`), which single modification
best improves **accuracy per added computational cost** on RDD2022:
1. a **P2 stride-4 detection head** (high-resolution small-object scale),
2. a **lightweight neck-attention block** (`C2PSA` on P3), or
3. a **larger input resolution (800 px)** — and does a **combined** model justify its cost?
        """
    )

    cols = st.columns(4)
    for col, cls in zip(cols, CLASS_NAMES):
        col.metric(cls, CLASS_DESCRIPTIONS[cls])

    summary = load_split_summary()
    if summary:
        st.subheader("Official dataset snapshot")
        s = summary["splits"]
        mcols = st.columns(4)
        mcols[0].metric("Train images", f"{s['train']['n_images']:,}")
        mcols[1].metric("Validation images", f"{s['val']['n_images']:,}")
        mcols[2].metric("Held-out Test (frozen)", f"{s['test']['n_images']:,}")
        mcols[3].metric("Purged near-dups", f"{summary.get('n_purged_near_duplicates', 0):,}")

    st.success(
        "**Selected model (validation only):** YOLO11n @ 800 px — val mAP@0.5 **0.534** "
        "(+0.010 vs YOLO11n@640 control). Only completed single-factor change that beat the control. "
        "See `docs/week5_model_selection_decision.md`.",
        icon="✅",
    )
    st.info(
        "Active data = official RDD2022 (`dataset_hash a9bad058971ade44`). Legacy synthetic-fixture "
        "results (`results/week3`–`week7`) are kept for traceability only and are never shown here. "
        "Held-out test evaluation is still Pending.",
        icon="ℹ️",
    )


def page_dataset_explorer() -> None:
    st.title("Dataset explorer")
    summary = load_split_summary()
    if summary is None:
        st.warning("`data/splits/split_summary.json` not found. Run the official pipeline first.")
        return

    st.subheader("Split sizes (post-purge)")
    rows = []
    for split in ("train", "val", "test"):
        s = summary["splits"][split]
        rows.append(
            {
                "split": split,
                "images": s["n_images"],
                "objects": s["n_objects"],
                "negatives": s["n_negatives"],
                "neg_rate_%": round(100.0 * s["n_negatives"] / max(1, s["n_images"]), 1),
                **{c: s["class_counts"][c] for c in CLASS_NAMES},
            }
        )
    st.dataframe(pd.DataFrame(rows).set_index("split"), use_container_width=True)
    st.caption(
        f"Split id `{summary['split_id']}` · leakage check "
        f"{'PASSED' if summary.get('leakage_passed') else 'NOT PASSED'} · "
        f"{summary.get('n_purged_near_duplicates', 0)} near-duplicates purged (pHash ≤ 4)."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Class counts by split")
        class_df = pd.DataFrame(
            {split: summary["splits"][split]["class_counts"] for split in ("train", "val", "test")}
        ).reindex(CLASS_NAMES)
        st.bar_chart(class_df)
    with c2:
        st.subheader("Images by country and split")
        country_df = pd.DataFrame(
            {split: summary["splits"][split]["countries"] for split in ("train", "val", "test")}
        ).fillna(0).astype(int)
        st.bar_chart(country_df)

    st.subheader("Browse validation images")
    st.caption("Validation split only — the held-out test split is never browsed for tuning.")
    val = load_split_csv("val")
    if val is None:
        st.info("`data/splits/val.csv` not found.")
        return

    f1, f2 = st.columns([2, 1])
    with f1:
        country = st.selectbox("Country", sorted(val["country"].unique()))
    with f2:
        show_only_damaged = st.checkbox("Only images with damage", value=True)

    subset = val[val["country"] == country]
    if show_only_damaged:
        subset = subset[subset["is_negative"] == 0]
    subset = subset.head(200)
    st.caption(f"Showing up to {len(subset)} validation images for {country}.")

    if PROCESSED_IMAGES.exists() and len(subset):
        st.success("Processed images found locally — showing thumbnails with ground-truth boxes.")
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
            for line in label_path.read_text(encoding="utf-8").splitlines():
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
    ckpts = discover_checkpoints()

    ckpt_path: Path | None = None
    if ckpts:
        labels = [c[0] for c in ckpts]
        idx = st.selectbox("Select local official checkpoint", range(len(labels)), format_func=lambda i: labels[i])
        ckpt_path = ckpts[idx][1]
    else:
        st.warning(
            "No trained official `best.pt` found locally (checkpoints are gitignored). "
            "Place a downloaded Kaggle `best.pt` under `results/official_rdd2022/week4/yolo11n_baseline/train/weights/best.pt` "
            "or `results/official_rdd2022/week5/<exp>/seed_0/train/weights/best.pt`, or provide a local path below.",
            icon="⚠️",
        )

    custom = st.text_input("Or enter local path to a `best.pt` checkpoint", value="")
    if custom.strip():
        cand = Path(custom.strip()).expanduser()
        if cand.is_file():
            ckpt_path = cand
        else:
            st.error(f"File not found: `{cand}`")
            return

    if ckpt_path is None:
        return

    try:
        from ultralytics import YOLO
    except ImportError:
        st.error("`ultralytics` is not installed. Run `pip install -r requirements.txt`.")
        return

    st.success(f"Loaded checkpoint: `{ckpt_path}`")
    # Prefer imgsz 800 for the selected Week 5 checkpoint
    default_imgsz_idx = 1 if "800" in str(ckpt_path) else 0
    c1, c2 = st.columns(2)
    with c1:
        conf = st.slider("Confidence threshold", 0.05, 0.90, 0.25, 0.05)
    with c2:
        imgsz = st.selectbox("Inference size (px)", [640, 800], index=default_imgsz_idx)

    uploaded = st.file_uploader("Upload a road image (JPG / PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("Upload an image to run live road-damage detection.")
        return

    from PIL import Image

    image = Image.open(uploaded).convert("RGB")
    model = YOLO(str(ckpt_path))
    t0 = time.perf_counter()
    results = model.predict(image, imgsz=imgsz, conf=conf, verbose=False)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    annotated = results[0].plot()[:, :, ::-1]  # BGR -> RGB

    boxes = results[0].boxes
    n_det = len(boxes) if boxes is not None else 0
    mcols = st.columns(3)
    mcols[0].metric("Detections", n_det)
    mcols[1].metric("Inference time", f"{dt_ms:.1f} ms")
    mcols[2].metric("Conf threshold", f"{conf:.2f}")

    st.image(annotated, caption="Model predictions", use_container_width=True)

    if boxes is not None and len(boxes):
        rows = [
            {
                "class": CLASS_NAMES[int(c)] if int(c) < len(CLASS_NAMES) else str(int(c)),
                "description": CLASS_DESCRIPTIONS.get(
                    CLASS_NAMES[int(c)] if int(c) < len(CLASS_NAMES) else "", ""
                ),
                "confidence": round(float(p), 3),
            }
            for c, p in zip(boxes.cls.tolist(), boxes.conf.tolist())
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.info("No detections above the confidence threshold.")


def page_results() -> None:
    st.title("Results (official RDD2022)")
    st.warning(
        "Validation metrics below are **validation-only** (optimistic — same split used for "
        "checkpoint selection). Held-out test metrics appear only after Week 6 freeze.",
        icon="⚠️",
    )

    # 1. Baseline comparison table (Week 3 vs Week 4)
    w4 = load_week4_metrics()
    v11_m = (w4 or {}).get("metrics", {})
    v11_map50 = v11_m.get("metrics/mAP50(B)", 0.524)
    v11_map95 = v11_m.get("metrics/mAP50-95(B)", 0.268)
    v11_p = v11_m.get("metrics/precision(B)", 0.601)
    v11_r = v11_m.get("metrics/recall(B)", 0.493)
    v11_params = round((w4 or {}).get("n_parameters", 2624080) / 1e6, 2)
    v11_lat = ((w4 or {}).get("latency") or {}).get("latency_ms_mean", 9.31)
    v11_time = round((w4 or {}).get("training_time_sec", 19633.79) / 3600.0, 2)

    st.subheader("Baselines — Week 3 (YOLOv8n) vs Week 4 (YOLO11n) [Validation only]")
    base_df = pd.DataFrame(
        [
            {
                "Model": "YOLOv8n (Week 3)",
                "Split": "Validation",
                "imgsz": 640,
                "mAP@0.5": round(YOLOV8N_VAL["overall"]["mAP@0.5"], 4),
                "mAP@0.5:0.95": round(YOLOV8N_VAL["overall"]["mAP@0.5:0.95"], 4),
                "Precision": round(YOLOV8N_VAL["overall"]["Precision"], 4),
                "Recall": round(YOLOV8N_VAL["overall"]["Recall"], 4),
                "Params (M)": YOLOV8N_VAL["overall"]["Params (M)"],
                "T4 Latency (ms)": "not logged",
                "Train time (h)": YOLOV8N_VAL["overall"]["Train time (h)"],
            },
            {
                "Model": "YOLO11n (Week 4)",
                "Split": "Validation",
                "imgsz": 640,
                "mAP@0.5": round(float(v11_map50), 4),
                "mAP@0.5:0.95": round(float(v11_map95), 4),
                "Precision": round(float(v11_p), 4),
                "Recall": round(float(v11_r), 4),
                "Params (M)": v11_params,
                "T4 Latency (ms)": round(float(v11_lat), 2),
                "Train time (h)": v11_time,
            },
        ]
    )
    st.dataframe(base_df, use_container_width=True, hide_index=True)

    # YOLO11n training curves + diagnostic plots from committed artifacts
    curves = load_week4_curves()
    if curves is not None and "epoch" in curves.columns:
        st.subheader("YOLO11n (Week 4) — Validation learning curve")
        plot_cols = [c for c in ("metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(B)", "metrics/recall(B)") if c in curves.columns]
        if plot_cols:
            st.line_chart(curves.set_index("epoch")[plot_cols])

    img_tabs = [
        ("PR Curve", WEEK4_OUT / "curves_precision_recall.png"),
        ("F1 Curve", WEEK4_OUT / "curves_f1.png"),
        ("Confusion Matrix (Norm)", WEEK4_OUT / "confusion_matrix_normalized.png"),
        ("Training Summary", WEEK4_OUT / "curves_results.png"),
    ]
    avail_imgs = [(t, p) for t, p in img_tabs if p.is_file()]
    if avail_imgs:
        tabs = st.tabs([t for t, _ in avail_imgs])
        for tab, (title, path) in zip(tabs, avail_imgs):
            with tab:
                st.image(str(path), caption=f"YOLO11n Week 4 — {title} (Validation)", use_container_width=True)

    with st.expander("YOLOv8n (Week 3) per-class validation breakdown"):
        st.dataframe(pd.DataFrame(YOLOV8N_VAL["per_class"]).set_index("class"), use_container_width=True)
        st.caption("D20 strongest (mAP@0.5 0.648). D40 pothole weakest and safety-relevant (recall 0.364).")

    # 2. Week 5 ablations (auto-populated as Kaggle runs complete)
    st.subheader("Week 5 ablations [Validation only]")
    w5_runs = load_week5_runs()
    if not w5_runs:
        st.info("Week 5 ablation runs are currently in progress on Kaggle GPU. Completed runs will appear here automatically.")
    else:
        w5_rows = []
        for r in w5_runs:
            lat = r.get("inference_latency")
            lat_ms = round(float(lat["latency_ms_mean"]), 2) if isinstance(lat, dict) and "latency_ms_mean" in lat else "Pending"
            params = r.get("parameter_count")
            params_m = round(float(params) / 1e6, 2) if isinstance(params, (int, float)) else "Pending"
            dur = r.get("training_duration_sec")
            dur_h = round(float(dur) / 3600.0, 2) if isinstance(dur, (int, float)) else "Pending"
            per = r.get("per_class_ap") if isinstance(r.get("per_class_ap"), dict) else {}
            w5_rows.append(
                {
                    "Experiment": r.get("experiment"),
                    "Variant": r.get("model_variant"),
                    "Split": "Validation",
                    "imgsz": r.get("input_resolution"),
                    "mAP@0.5": r.get("map50"),
                    "mAP@0.5:0.95": r.get("map50_95"),
                    "Precision": r.get("precision"),
                    "Recall": r.get("recall"),
                    "D40 AP@0.5": per.get("D40", "Pending"),
                    "Params (M)": params_m,
                    "GFLOPs": r.get("gflops", "Pending"),
                    "Latency (ms)": lat_ms,
                    "Train (h)": dur_h,
                }
            )
        w5_df = pd.DataFrame(w5_rows)
        if "mAP@0.5" in w5_df.columns and len(w5_df):
            try:
                w5_df = w5_df.sort_values("mAP@0.5", ascending=False)
            except Exception:  # noqa: BLE001
                pass
        st.dataframe(w5_df, use_container_width=True, hide_index=True)
        st.success(
            "Selection: **yolo11n_800** (val mAP@0.5 0.534). "
            "P2 and attention did not beat the YOLO11n@640 control. "
            "Combined run was cancelled on Kaggle (no metrics)."
        )

    # 3. Week 6 frozen test evaluation
    st.subheader("Week 6 — Frozen held-out test evaluation")
    w6_df = load_week6_table()
    if w6_df is not None and len(w6_df):
        st.dataframe(w6_df, use_container_width=True, hide_index=True)
    else:
        st.info(
            "Frozen test evaluation has not been executed yet. "
            "Final model is selected (`yolo11n_800`); test split (5,018 images) remains untouched."
        )


def page_status() -> None:
    st.title("Pipeline status (official RDD2022)")
    w5_runs = load_week5_runs()
    w6_df = load_week6_table()
    n = len(w5_runs)
    w5_status = (
        f"{n}/3 single-factor ablations done; selected yolo11n_800 (0.534). Combined cancelled."
        if n
        else "Pending"
    )
    w6_status = (
        "Completed"
        if (w6_df is not None and len(w6_df))
        else "Model selected; test eval Pending (no long retrain needed)"
    )

    status = [
        ("Week 1 — pipeline (audit, convert, split, leakage)", "Done"),
        ("Week 2 — protocol, configs, manifest", "Done"),
        ("Week 3 — YOLOv8n baseline (validation only)", "Done (val mAP@0.5 0.516)"),
        ("Week 4 — YOLO11n baseline + comparison", "Done (val mAP@0.5 0.524)"),
        ("Week 5 — ablations + selection", w5_status),
        ("Week 6 — frozen test eval + error analysis", w6_status),
        ("Week 7 — packaging / slides / demo", "Demo-ready (see docs/DEMO_RECORDING.md)"),
        ("UI — Streamlit demo app", "Ready for recording"),
    ]
    st.dataframe(pd.DataFrame(status, columns=["Item", "Status"]), use_container_width=True, hide_index=True)
    st.caption("Source of truth: `docs/official_progress_report.md`, `docs/week5_model_selection_decision.md`.")


PAGES = {
    "Overview": page_overview,
    "Dataset explorer": page_dataset_explorer,
    "Inference demo": page_inference,
    "Results": page_results,
    "Pipeline status": page_status,
}


def main() -> None:
    st.set_page_config(page_title="Road Damage Detection — RDD2022", layout="wide")
    choice = st.sidebar.radio("Navigate", list(PAGES.keys()))
    st.sidebar.markdown("---")
    st.sidebar.caption("Official RDD2022 · validation-only · test split frozen")
    PAGES[choice]()


if __name__ == "__main__":
    main()
