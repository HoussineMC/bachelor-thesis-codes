import matplotlib.pyplot as plt
import numpy as np

runs = ["Run 1 (300 imgs)", "Run 2 (600 imgs)", "Run 3 (845 imgs)"]

mtcnn_data = {
    "precision": [1.0000, 0.9883, 0.9867],
    "recall":    [1.0000, 1.0000, 0.9990],
    "f1":        [1.0000, 0.9941, 0.9928],
    "mean_iou":  [1.0000, 1.0000, 1.0000],
    "mAP":       [1.0000, 0.9883, 0.9857],
    "fps":       [5.05,   4.97,   4.92],
}

yolo_data = {
    "precision": [0.0059, 0.0029, 0.0081],
    "recall":    [0.0060, 0.0030, 0.0083],
    "f1":        [0.0059, 0.0029, 0.0082],
    "mean_iou":  [0.5518, 0.5518, 0.6055],
    "mAP":       [0.0000, 0.0000, 0.0001],
    "fps":       [67.38,  110.68, 108.37],
}

metric_keys   = ["precision", "recall", "f1", "mean_iou", "mAP"]
metric_labels = ["Precision", "Recall", "F1-Score", "Mean IoU", "mAP"]

MTCNN_COLORS = ["#C0392B", "#E74C3C", "#F1948A"]
YOLO_COLORS  = ["#E67E00", "#F39C12", "#F8C471"]

n_metrics = len(metric_keys)
n_runs    = len(runs)
n_algos   = 2
bar_width = 0.13
x         = np.arange(n_metrics)

fig, ax = plt.subplots(figsize=(14, 6))
fig.patch.set_facecolor("#F8F9FA")
ax.set_facecolor("#F8F9FA")

for r in range(n_runs):
    offset_mtcnn = (r - (n_runs * n_algos - 1) / 2) * bar_width
    offset_yolo  = offset_mtcnn + n_runs * bar_width

    bars_mtcnn = ax.bar(
        x + offset_mtcnn,
        [mtcnn_data[k][r] for k in metric_keys],
        width=bar_width,
        color=MTCNN_COLORS[r],
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
        label=f"MTCNN — {runs[r]}"
    )

    bars_yolo = ax.bar(
        x + offset_yolo,
        [yolo_data[k][r] for k in metric_keys],
        width=bar_width,
        color=YOLO_COLORS[r],
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
        label=f"YOLOv8 — {runs[r]}"
    )

    for bar in bars_mtcnn:
        h = bar.get_height()
        if h > 0.001:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                    f"{h:.4f}", ha="center", va="bottom",
                    fontsize=6, color="#1a1a2e", rotation=90)

    for bar in bars_yolo:
        h = bar.get_height()
        if h > 0.001:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                    f"{h:.4f}", ha="center", va="bottom",
                    fontsize=6, color="#1a1a2e", rotation=90)

ax.set_xticks(x)
ax.set_xticklabels(metric_labels, fontsize=12)
ax.set_ylim(0, 1.25)
ax.set_ylabel("Score", fontsize=12, color="#333")
ax.set_title(
    "Deep Learning Algorithms Comparison — MTCNN vs YOLOv8\n"
    "All Runs on LFW",
    fontsize=13, fontweight="bold", pad=14, color="#1a1a2e"
)

ax.yaxis.grid(True, linestyle="--", alpha=0.6, color="#ccc", zorder=0)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_color("#ccc")
ax.tick_params(axis="y", labelsize=10, colors="#888")

ax.legend(fontsize=8, frameon=False, ncol=6,
          loc="upper center", bbox_to_anchor=(0.5, -0.08))

plt.tight_layout()
plt.savefig("dl_lfw_comparison_all_runs.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved -> dl_lfw_comparison_all_runs.png")


# FPS CHART
fig2, ax2 = plt.subplots(figsize=(9, 4))
fig2.patch.set_facecolor("#F8F9FA")
ax2.set_facecolor("#F8F9FA")

fps_x = np.arange(n_runs)
bar_w = 0.35

bars_mtcnn_fps = ax2.bar(
    fps_x - bar_w / 2, mtcnn_data["fps"],
    width=bar_w, color=MTCNN_COLORS, edgecolor="white",
    linewidth=0.8, zorder=3
)
bars_yolo_fps = ax2.bar(
    fps_x + bar_w / 2, yolo_data["fps"],
    width=bar_w, color=YOLO_COLORS, edgecolor="white",
    linewidth=0.8, zorder=3
)

for bar in list(bars_mtcnn_fps) + list(bars_yolo_fps):
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.5,
             f"{h:.2f}", ha="center", va="bottom",
             fontsize=9, fontweight="bold", color="#1a1a2e")

ax2.axhline(y=30, color="#e74c3c", linestyle="--",
            linewidth=1.2, zorder=4)

ax2.set_xticks(fps_x)
ax2.set_xticklabels(runs, fontsize=11)
ax2.set_ylim(0, 130)
ax2.set_ylabel("Frames per Second (FPS)", fontsize=12, color="#333")
ax2.set_title(
    "Deep Learning Algorithms — FPS Comparison Across All Runs on LFW",
    fontsize=13, fontweight="bold", pad=14, color="#1a1a2e"
)

ax2.yaxis.grid(True, linestyle="--", alpha=0.6, color="#ccc", zorder=0)
ax2.spines[["top", "right", "left"]].set_visible(False)
ax2.spines["bottom"].set_color("#ccc")
ax2.tick_params(axis="y", labelsize=10, colors="#888")

from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=MTCNN_COLORS[0], label="MTCNN — Run 1"),
    Patch(facecolor=MTCNN_COLORS[1], label="MTCNN — Run 2"),
    Patch(facecolor=MTCNN_COLORS[2], label="MTCNN — Run 3"),
    Patch(facecolor=YOLO_COLORS[0],  label="YOLOv8 — Run 1"),
    Patch(facecolor=YOLO_COLORS[1],  label="YOLOv8 — Run 2"),
    Patch(facecolor=YOLO_COLORS[2],  label="YOLOv8 — Run 3"),
]
ax2.legend(handles=legend_elements + [
    plt.Line2D([0], [0], color="#e74c3c", linestyle="--",
               linewidth=1.2, label="30 FPS threshold")
], fontsize=8, frameon=False, ncol=4,
   loc="upper center", bbox_to_anchor=(0.5, -0.15))

plt.tight_layout()
plt.savefig("dl_lfw_fps_all_runs.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved -> dl_lfw_fps_all_runs.png")