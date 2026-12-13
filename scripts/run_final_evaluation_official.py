#!/usr/bin/env python3
"""Week 6 — Official RDD2022 frozen evaluation protocol.

Order (enforced):
  1. Load official protocol YAML (configs/final_evaluation_official.yaml)
  2. Resolve official RDD2022 Ultralytics YAML & verify split hashes
  3. Sweep confidence threshold on VALIDATION ONLY (max F1, tie-break precision)
     and write CONFIDENCE_THRESHOLD_LOCKED.json
  4. Record Validation metrics for each available model (overall, per-class,
     small-object AP, FP/FN, per-country recall, latency/params/GFLOPs)
  5. Unless --skip-test: verify protocol_frozen == true and run ONE-SHOT held-out
     TEST evaluation (5,018 images) once per model, writing TEST_EVALUATION_COMPLETED.json
     (refuses silent overwrite unless --force-rerun)

Never tunes on test. All outputs go under results/official_rdd2022/week6/.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.constants import CLASS_NAMES
from src.dataset.official import resolve_training_data
from src.evaluation.week6_utils import (
    extract_val_metrics,
    f1_score,
    iou_xywh,
    load_protocol,
    match_predictions,
    model_registry,
    parse_yolo_label,
    pending,
    resolve_ckpt,
    write_csv,
    write_json,
)
from src.training.baseline import (
    count_parameters,
    gpu_name,
    pick_device,
    profile_latency,
    software_versions,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Official RDD2022 Week 6 final evaluation.")
    p.add_argument(
        "--protocol",
        type=str,
        default=str(ROOT / "configs" / "final_evaluation_official.yaml"),
    )
    p.add_argument("--data-root", type=str, default="")
    p.add_argument("--device", type=str, default="")
    p.add_argument("--output-dir", type=str, default="")
    p.add_argument("--skip-test", action="store_true", help="Validation + conf lock only (no test)")
    p.add_argument("--skip-small-object", action="store_true")
    p.add_argument("--skip-error-scan", action="store_true")
    p.add_argument("--max-error-images", type=int, default=0, help="Cap images for error scan (0=all)")
    p.add_argument("--force-rerun", action="store_true", help="Allow overwriting completed test results")
    return p.parse_args()


def file_sha16(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def gflops_of(model, imgsz: int) -> float | str:
    try:
        info = model.info(detailed=False, verbose=True)
        if isinstance(info, (tuple, list)) and len(info) >= 4:
            return round(float(info[3]), 4)
    except Exception:  # noqa: BLE001
        pass
    return "Pending"


def select_confidence_on_val(model, data_yaml: Path, protocol: dict, device: str, imgsz: int) -> dict:
    """Sweep confidence on validation only; choose max F1 then precision."""
    candidates = list(protocol.get("conf_selection", {}).get("candidates", [0.25]))
    rows = []
    for conf in candidates:
        res = model.val(
            data=str(data_yaml.resolve()),
            split="val",
            imgsz=imgsz,
            device=device,
            conf=float(conf),
            iou=float(protocol.get("iou_threshold", 0.7)),
            max_det=int(protocol.get("max_det", 300)),
            plots=False,
            verbose=False,
        )
        m = extract_val_metrics(res)
        p, r = m["precision"], m["recall"]
        f1 = f1_score(p, r)
        rows.append(
            {
                "split_label": "Validation",
                "conf": float(conf),
                "map50": m["map50"],
                "map50_95": m["map50_95"],
                "precision": p,
                "recall": r,
                "f1": f1 if not pending(f1) else 0.0,
            }
        )

    def _key(row: dict):
        f1 = float(row["f1"]) if not pending(row["f1"]) else -1.0
        pr = float(row["precision"]) if not pending(row["precision"]) else -1.0
        prefer = 1.0 if abs(float(row["conf"]) - 0.25) < 1e-9 else 0.0
        return (f1, pr, prefer)

    best = max(rows, key=_key)
    return {"rows": rows, "selected_conf": float(best["conf"]), "selected_row": best}


def small_object_ap_official(
    model,
    split_csv: Path,
    processed_root: Path,
    imgsz: int,
    device: str,
    area_thr: float,
) -> float | str:
    """Compute mAP@0.5 restricted to ground-truth boxes with normalized area <= area_thr."""
    if not split_csv.is_file():
        return "Pending"
    df = pd.read_csv(split_csv)
    tmp = Path(tempfile.mkdtemp(prefix="off_w6_small_"))
    try:
        timg = tmp / "images" / "eval"
        tlbl = tmp / "labels" / "eval"
        timg.mkdir(parents=True)
        tlbl.mkdir(parents=True)
        n_kept = 0
        for row in df.itertuples(index=False):
            img_path = processed_root / row.image_path
            lbl_path = processed_root / row.label_path
            if not img_path.is_file() or not lbl_path.is_file():
                continue
            lines_out = []
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                if float(parts[3]) * float(parts[4]) <= area_thr:
                    lines_out.append(line.strip())
                    n_kept += 1
            if not lines_out:
                continue
            stem = f"{row.country}__{img_path.stem}"
            (tlbl / f"{stem}.txt").write_text("\n".join(lines_out) + "\n", encoding="utf-8")
            dest = timg / f"{stem}{img_path.suffix}"
            try:
                dest.symlink_to(img_path.resolve())
            except OSError:
                shutil.copy2(img_path, dest)
        if n_kept == 0:
            return "Pending"
        dy = tmp / "data.yaml"
        dy.write_text(
            yaml.safe_dump(
                {
                    "path": str(tmp),
                    "train": "images/eval",
                    "val": "images/eval",
                    "nc": 4,
                    "names": {i: n for i, n in enumerate(CLASS_NAMES)},
                }
            ),
            encoding="utf-8",
        )
        res = model.val(data=str(dy), split="val", imgsz=imgsz, device=device, plots=False, verbose=False)
        return extract_val_metrics(res)["map50"]
    except Exception as exc:  # noqa: BLE001
        print(f"  warning: small-object AP failed: {exc}", file=sys.stderr)
        return "Pending"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def scan_errors_and_countries(
    model,
    split_csv: Path,
    processed_root: Path,
    split_name: str,
    split_label: str,
    imgsz: int,
    device: str,
    conf: float,
    iou_thr: float = 0.5,
    max_images: int = 0,
) -> tuple[dict, list[dict]]:
    """Compute FP/FN/TP, localization-poor, small-object FN, and per-country recall."""
    df = pd.read_csv(split_csv)
    if max_images > 0:
        df = df.head(max_images)

    totals = {
        "n_images": 0,
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "localization_poor": 0,
        "fn_small": 0,
        "n_detections": 0,
        "n_gt": 0,
    }
    country_acc: dict[str, dict] = {}

    for row in df.itertuples(index=False):
        img_path = processed_root / row.image_path
        lbl_path = processed_root / row.label_path
        if not img_path.is_file():
            continue
        gt = parse_yolo_label(lbl_path)
        preds = model.predict(source=str(img_path), imgsz=imgsz, conf=conf, device=device, verbose=False)
        pred_cls, pred_xywh, pred_conf = [], [], []
        if preds and preds[0].boxes is not None and len(preds[0].boxes):
            pred_cls = [int(c) for c in preds[0].boxes.cls.cpu().tolist()]
            pred_xywh = preds[0].boxes.xywhn.cpu().tolist()
            pred_conf = [float(c) for c in preds[0].boxes.conf.cpu().tolist()]

        stats = match_predictions(gt, pred_cls, pred_xywh, pred_conf, iou_thr=iou_thr)
        totals["n_images"] += 1
        for k in ("tp", "fp", "fn", "localization_poor", "fn_small", "n_detections", "n_gt"):
            totals[k] += stats[k]

        c = str(row.country)
        acc = country_acc.setdefault(
            c,
            {
                "split_label": split_label,
                "split": split_name,
                "country": c,
                "n_images": 0,
                "n_gt": 0,
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "fn_small": 0,
            },
        )
        acc["n_images"] += 1
        acc["n_gt"] += stats["n_gt"]
        acc["tp"] += stats["tp"]
        acc["fp"] += stats["fp"]
        acc["fn"] += stats["fn"]
        acc["fn_small"] += stats["fn_small"]

    country_rows = []
    for c in sorted(country_acc):
        r = country_acc[c]
        p = r["tp"] / (r["tp"] + r["fp"]) if (r["tp"] + r["fp"]) > 0 else 0.0
        rec = r["tp"] / r["n_gt"] if r["n_gt"] > 0 else 0.0
        r["precision_proxy"] = round(p, 4)
        r["recall_proxy"] = round(rec, 4)
        r["f1_proxy"] = f1_score(p, rec)
        country_rows.append(r)

    return totals, country_rows


def evaluate_split(
    model,
    data_yaml: Path,
    split: str,
    split_label: str,
    split_csv: Path,
    processed_root: Path,
    imgsz: int,
    device: str,
    conf_locked: float,
    protocol: dict,
    skip_small: bool,
    skip_error_scan: bool,
    max_error_images: int,
) -> tuple[dict, list[dict]]:
    res = model.val(
        data=str(data_yaml.resolve()),
        split=split,
        imgsz=imgsz,
        device=device,
        conf=float(protocol.get("conf_for_map", 0.001)),
        iou=float(protocol.get("iou_threshold", 0.7)),
        max_det=int(protocol.get("max_det", 300)),
        plots=False,
        verbose=False,
    )
    m = extract_val_metrics(res)

    small_ap: float | str = "Pending"
    if not skip_small:
        small_ap = small_object_ap_official(
            model,
            split_csv,
            processed_root,
            imgsz=imgsz,
            device=device,
            area_thr=float(protocol.get("small_object_area_threshold", 0.02)),
        )

    err_totals: dict | str = "Pending"
    country_rows: list[dict] = []
    if not skip_error_scan and split_csv.is_file():
        err_totals, country_rows = scan_errors_and_countries(
            model,
            split_csv,
            processed_root,
            split_name=split,
            split_label=split_label,
            imgsz=imgsz,
            device=device,
            conf=conf_locked,
            iou_thr=float(protocol.get("localization_iou_poor", 0.5)),
            max_images=max_error_images,
        )

    payload = {
        "split_label": split_label,
        "split": split,
        "conf_for_map": float(protocol.get("conf_for_map", 0.001)),
        "conf_locked": conf_locked,
        "map50": m["map50"],
        "map50_95": m["map50_95"],
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1"],
        "per_class_ap50": m["per_class_ap50"],
        "per_class_precision": m["per_class_precision"],
        "per_class_recall": m["per_class_recall"],
        "small_object_ap50": small_ap,
        "error_counts": err_totals,
    }
    return payload, country_rows


def main() -> int:
    args = parse_args()
    proto_path = Path(args.protocol)
    protocol = load_protocol(proto_path)

    out_dir = Path(args.output_dir) if args.output_dir else ROOT / protocol.get("output_dir", "results/official_rdd2022/week6")
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_file = out_dir / "CONFIDENCE_THRESHOLD_LOCKED.json"
    test_done_file = out_dir / "TEST_EVALUATION_COMPLETED.json"

    if not args.skip_test:
        if not protocol.get("protocol_frozen", False):
            print(
                "Refusing to run test evaluation: protocol_frozen is false in "
                f"{proto_path}. Finalize Week 5 selection and freeze the protocol first, "
                "or pass --skip-test for validation-only checks.",
                file=sys.stderr,
            )
            return 2
        if test_done_file.is_file() and not args.force_rerun:
            print(
                f"Refusing to overwrite completed test evaluation ({test_done_file}). "
                "Pass --force-rerun only to document an intentional protocol exception.",
                file=sys.stderr,
            )
            return 2

    data_info = resolve_training_data(
        "official",
        config=protocol.get("data", "configs/rdd2022.yaml"),
        data_root=args.data_root or None,
    )
    data_yaml = Path(data_info["ultralytics_yaml"])
    processed_root = ROOT / "data" / "processed"
    val_csv = ROOT / protocol["split_files"]["val"]
    test_csv = ROOT / protocol["split_files"]["test"]

    device = pick_device(args.device)
    gname = gpu_name(device)
    print(f"[Official Week 6] device={device} gpu={gname} data_yaml={data_yaml}")

    from ultralytics import YOLO

    models = model_registry(protocol)
    # Deduplicate identical_to_final
    eval_models = [m for m in models if not m.get("identical_to_final")]

    # Step 1: Lock confidence on VALIDATION ONLY using final_selected (or first available)
    selected_conf = protocol.get("conf_selection", {}).get("selected_conf")
    if selected_conf is None:
        primary = next((m for m in eval_models if resolve_ckpt(m["checkpoint"]) is not None), None)
        if primary is None:
            print("No available checkpoints found to run validation confidence sweep.", file=sys.stderr)
            return 1
        ckpt = resolve_ckpt(primary["checkpoint"])
        print(f"Sweeping confidence on VALIDATION with {primary['display_name']} ({ckpt})...")
        sweep = select_confidence_on_val(
            YOLO(str(ckpt)), data_yaml, protocol, device=device, imgsz=primary["imgsz"]
        )
        selected_conf = sweep["selected_conf"]
        write_csv(out_dir / "confidence_threshold_val.csv", sweep["rows"])
        write_json(
            lock_file,
            {
                "protocol_id": protocol.get("protocol_id"),
                "locked_at_utc": datetime.now(timezone.utc).isoformat(),
                "split": "val",
                "model_id": primary["model_id"],
                "checkpoint": str(ckpt),
                "selected_conf": selected_conf,
                "selected_row": sweep["selected_row"],
                "candidates": sweep["rows"],
            },
        )
        print(f"Locked validation confidence threshold: {selected_conf}")
    else:
        selected_conf = float(selected_conf)
        print(f"Using pre-locked validation confidence threshold: {selected_conf}")

    comparison_rows: list[dict] = []
    all_country_rows: list[dict] = []

    for m in eval_models:
        ckpt = resolve_ckpt(m["checkpoint"])
        if ckpt is None:
            print(f"  [SKIP] {m['model_id']}: checkpoint missing ({m['checkpoint']})")
            comparison_rows.append(
                {
                    "model_id": m["model_id"],
                    "display_name": m["display_name"],
                    "split_label": "Pending",
                    "status": "checkpoint_missing",
                    "checkpoint": m["checkpoint"],
                }
            )
            continue

        print(f"\n=== Evaluating {m['display_name']} ({ckpt}) ===")
        model = YOLO(str(ckpt))
        n_params = count_parameters(model)
        gflops = gflops_of(model, m["imgsz"])
        latency = profile_latency(model, imgsz=m["imgsz"], device=device, warmup=10, iters=50)

        val_res, val_countries = evaluate_split(
            model,
            data_yaml,
            split="val",
            split_label="Validation",
            split_csv=val_csv,
            processed_root=processed_root,
            imgsz=m["imgsz"],
            device=device,
            conf_locked=selected_conf,
            protocol=protocol,
            skip_small=args.skip_small_object,
            skip_error_scan=args.skip_error_scan,
            max_error_images=args.max_error_images,
        )
        for r in val_countries:
            r["model_id"] = m["model_id"]
        all_country_rows.extend(val_countries)

        test_res = None
        if not args.skip_test:
            test_res, test_countries = evaluate_split(
                model,
                data_yaml,
                split="test",
                split_label="Test",
                split_csv=test_csv,
                processed_root=processed_root,
                imgsz=m["imgsz"],
                device=device,
                conf_locked=selected_conf,
                protocol=protocol,
                skip_small=args.skip_small_object,
                skip_error_scan=args.skip_error_scan,
                max_error_images=args.max_error_images,
            )
            for r in test_countries:
                r["model_id"] = m["model_id"]
            all_country_rows.extend(test_countries)

        eval_payload = {
            "protocol_id": protocol.get("protocol_id"),
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "model_id": m["model_id"],
            "display_name": m["display_name"],
            "role": m["role"],
            "checkpoint": str(ckpt),
            "checkpoint_sha16": file_sha16(ckpt),
            "imgsz": m["imgsz"],
            "device": device,
            "gpu": gname,
            "software": software_versions(),
            "dataset_hash": data_info.get("dataset_hash"),
            "split_hashes": data_info.get("split_hashes"),
            "parameters": n_params,
            "gflops": gflops,
            "latency": latency,
            "validation": val_res,
            "test": test_res if test_res is not None else "Pending",
        }
        write_json(out_dir / "evaluation" / m["model_id"] / "evaluation.json", eval_payload)

        for split_tag, block in [("Validation", val_res), ("Test", test_res)]:
            if block is None:
                continue
            comparison_rows.append(
                {
                    "model_id": m["model_id"],
                    "display_name": m["display_name"],
                    "role": m["role"],
                    "split_label": split_tag,
                    "imgsz": m["imgsz"],
                    "conf_locked": selected_conf,
                    "map50": block["map50"],
                    "map50_95": block["map50_95"],
                    "precision": block["precision"],
                    "recall": block["recall"],
                    "f1": block["f1"],
                    "small_object_ap50": block["small_object_ap50"],
                    "D00_ap50": block["per_class_ap50"].get("D00", "Pending"),
                    "D10_ap50": block["per_class_ap50"].get("D10", "Pending"),
                    "D20_ap50": block["per_class_ap50"].get("D20", "Pending"),
                    "D40_ap50": block["per_class_ap50"].get("D40", "Pending"),
                    "parameters": n_params,
                    "gflops": gflops,
                    "latency_ms_mean": latency.get("latency_ms_mean", "Pending") if isinstance(latency, dict) else "Pending",
                    "throughput_img_s": latency.get("throughput_img_s", "Pending") if isinstance(latency, dict) else "Pending",
                }
            )

    write_csv(out_dir / "final_comparison_table.csv", comparison_rows)
    write_json(out_dir / "final_comparison_table.json", comparison_rows)
    if all_country_rows:
        write_csv(out_dir / "country_results.csv", all_country_rows)
        write_json(out_dir / "country_results.json", all_country_rows)

    if not args.skip_test:
        write_json(
            test_done_file,
            {
                "protocol_id": protocol.get("protocol_id"),
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "dataset_hash": data_info.get("dataset_hash"),
                "conf_locked": selected_conf,
                "force_rerun": bool(args.force_rerun),
                "models_evaluated": [m["model_id"] for m in eval_models if resolve_ckpt(m["checkpoint"]) is not None],
            },
        )
        print(f"\nWrote frozen test lock → {test_done_file}")

    print(f"Saved comparison table → {out_dir / 'final_comparison_table.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
