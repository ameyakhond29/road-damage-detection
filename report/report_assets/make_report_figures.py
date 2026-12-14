from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})


def comparison():
    models = ["YOLOv8n\n640", "YOLO11n\n640", "P2\n640", "Attention\n640", "YOLO11n\n800"]
    vals = [0.516, 0.524, 0.503, 0.501, 0.534]
    colors = ["#6b7280", "#2563eb", "#9ca3af", "#9ca3af", "#0f766e"]
    fig, ax = plt.subplots(figsize=(6.3, 3.1), dpi=220)
    x = np.arange(len(models))
    bars = ax.bar(x, vals, color=colors, width=0.65)
    ax.set_ylim(0.45, 0.56)
    ax.set_ylabel("Validation mAP@0.5")
    ax.set_title("Official-data validation comparison")
    ax.set_xticks(x, models)
    ax.grid(axis="y", alpha=0.25)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    # Put the test result in a high-contrast annotation box above the bars.
    # This remains readable when the figure is reduced to column width in LaTeX.
    ax.text(
        0.98,
        0.04,
        "Frozen test mAP@0.5 = 0.530",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#0f766e", linewidth=0.9),
    )
    fig.tight_layout()
    fig.savefig(OUT / "official_comparison.png", bbox_inches="tight")
    plt.close(fig)


def per_class():
    labels = ["D00", "D10", "D20", "D40"]
    val = np.array([0.5455, 0.5058, 0.6553, 0.4303])
    test = np.array([0.5326, 0.5272, 0.6450, 0.4146])
    fig, ax = plt.subplots(figsize=(6.3, 3.1), dpi=220)
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, val, width=w, label="Validation", color="#2563eb")
    ax.bar(x + w / 2, test, width=w, label="Test", color="#0f766e")
    ax.set_ylim(0, 0.75)
    ax.set_ylabel("AP@0.5")
    ax.set_title("Selected YOLO11n@800 per-class AP@0.5")
    ax.set_xticks(x, labels)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    for xx, yy in zip(x - w / 2, val):
        ax.text(xx, yy + 0.018, f"{yy:.3f}", ha="center", fontsize=7)
    for xx, yy in zip(x + w / 2, test):
        ax.text(xx, yy + 0.018, f"{yy:.3f}", ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "per_class_ap.png", bbox_inches="tight")
    plt.close(fig)


def errors():
    labels = ["FP", "FN", "Poor\nlocalization", "Small-object\nFN"]
    vals = [2371, 370, 305, 250]
    fig, ax = plt.subplots(figsize=(6.3, 2.75), dpi=220)
    bars = ax.bar(labels, vals, color=["#b91c1c", "#ea580c", "#ca8a04", "#7c3aed"], width=0.6)
    ax.set_ylabel("Count")
    ax.set_title("Frozen-test error audit (2,000-image sample)")
    ax.grid(axis="y", alpha=0.25)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 35, str(v), ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "error_summary.png", bbox_inches="tight")
    plt.close(fig)


def pipeline():
    fig, ax = plt.subplots(figsize=(6.3, 1.85), dpi=220)
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    boxes = [
        ("RDD2022\nVOC + JPG", 0.105),
        ("Audit +\nVOC to YOLO", 0.305),
        ("Grouped split +\npHash purge", 0.505),
        ("YOLO11n\nP3/P4/P5", 0.705),
        ("Val selection\nFrozen test", 0.905),
    ]
    box_width = 0.155
    for i, (label, x) in enumerate(boxes):
        face = "#dbeafe" if i < 3 else "#ccfbf1"
        ax.text(
            x,
            0.5,
            label,
            ha="center",
            va="center",
            fontsize=9,
            transform=ax.transAxes,
            bbox=dict(
                boxstyle="round,pad=0.48",
                facecolor=face,
                edgecolor="#334155",
                linewidth=0.9,
            ),
        )
        if i < len(boxes) - 1:
            # Use explicit box edges, leaving a gap so arrowheads cannot be
            # hidden underneath either rounded rectangle.
            start = x + box_width / 2 + 0.012
            end = boxes[i + 1][1] - box_width / 2 - 0.012
            ax.annotate(
                "",
                xy=(end, 0.5),
                xytext=(start, 0.5),
                xycoords=ax.transAxes,
                textcoords=ax.transAxes,
                arrowprops=dict(
                    arrowstyle="-|>",
                    mutation_scale=13,
                    lw=1.5,
                    color="#334155",
                    shrinkA=0,
                    shrinkB=0,
                ),
            )
    fig.tight_layout()
    fig.savefig(OUT / "pipeline.png", bbox_inches="tight", transparent=False)
    plt.close(fig)


if __name__ == "__main__":
    comparison()
    per_class()
    errors()
    pipeline()
