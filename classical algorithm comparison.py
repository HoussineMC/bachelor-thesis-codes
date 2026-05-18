import matplotlib.pyplot as plt
import numpy as np

# ─────────────────────────────────────────────
# DATA — all 3 runs for both algorithms on LFW
# ─────────────────────────────────────────────

runs = ["Run 1 (300 imgs)", "Run 2 (600 imgs)", "Run 3 (845 imgs)"]

tm_data = {
    "precision": [0.0000, 0.0000, 0.0088],
    "recall":    [0.0000, 0.0000, 0.0021],
    "f1":        [0.0000, 0.0000, 0.0034],
    "mean_iou":  [0.0000, 0.0000, 0.7233],
    "mAP":       [0.0000, 0.0000, 0.0000],
    "fps":       [469.67, 488.04, 501.72],
}

scs_data = {
    "precision": [0.1003, 0.1059, 0.1171],
    "recall":    [0.1761, 0.1929, 0.2073],
    "f1":        [0.1278, 0.1367, 0.1496],
    "mean_iou":  [0.5906, 0.5824, 0.5857],
    "mAP":       [0.0177, 0.0204, 0.0243],
    "fps":       [431.54, 333.48, 458.93],
}

metric_keys   = ["precision", "recall", "f1", "mean_iou", "mAP"]
metric_labels = ["Precision", "Recall", "F1-Score", "Mean IoU", "mAP"]

# ─────────────────────────────────────────────
# COLORS
# TM  = blue family
# SCS = orange family
# ─────────────────────────────────────────────

TM_COLORS  = ["#4A90D9", "#2E6DB4", "#1A4F8A"]
SCS_COLORS = ["#E07B39", "#C0392B", "#E67E22"]

# ─────────────────────────────────────────────
# DETECTION METRICS CHART
# ─────────────────────────────────────────────

n_metrics = len(metric_keys)
n_runs    = len(runs)
bar_width = 0.13
x         = np.arange(n_metrics)

fig, ax = plt.subplots(figsize=(14, 6))
fig.patch.set_facecolor("#F8F9FA")
ax.set_facecolor("#F8F9FA")
n_algos = 2
for r in range(n_runs):
    offset_tm  = (r - (n_runs * n_algos - 1) / 2) * bar_width
    offset_scs = offset_tm + n_runs * bar_width

    bars_tm = ax.bar(
        x + offset_tm,
        [tm_data[k][r] for k in metric_keys],
        width=bar_width,
        color=TM_COLORS[r],
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
        label=f"TM — {runs[r]}"
    )

    bars_scs = ax.bar(
        x + offset_scs,
        [scs_data[k][r] for k in metric_keys],
        width=bar_width,
        color=SCS_COLORS[r],
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
        label=f"SCS — {runs[r]}"
    )

    for bar in bars_tm:
        h = bar.get_height()
        if h > 0.0001:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004,
                    f"{h:.4f}", ha="center", va="bottom",
                    fontsize=6, color="#1a1a2e", rotation=90)

    for bar in bars_scs:
        h = bar.get_height()
        if h > 0.0001:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004,
                    f"{h:.4f}", ha="center", va="bottom",
                    fontsize=6, color="#1a1a2e", rotation=90)

ax.set_xticks(x)
ax.set_xticklabels(metric_labels, fontsize=12)
ax.set_ylim(0, 0.90)
ax.set_ylabel("Score", fontsize=12, color="#333")
ax.set_title(
    "Classical Algorithms Comparison — Template Matching vs Skin Color Segmentation\n"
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
plt.savefig("classical_lfw_comparison_all_runs.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved -> classical_lfw_comparison_all_runs.png")


# ─────────────────────────────────────────────
# FPS CHART
# ─────────────────────────────────────────────

fig2, ax2 = plt.subplots(figsize=(9, 4))
fig2.patch.set_facecolor("#F8F9FA")
ax2.set_facecolor("#F8F9FA")

fps_x = np.arange(n_runs)
bar_w = 0.35

bars_tm_fps = ax2.bar(
    fps_x - bar_w / 2, tm_data["fps"],
    width=bar_w, color=TM_COLORS, edgecolor="white",
    linewidth=0.8, zorder=3
)
bars_scs_fps = ax2.bar(
    fps_x + bar_w / 2, scs_data["fps"],
    width=bar_w, color=SCS_COLORS, edgecolor="white",
    linewidth=0.8, zorder=3
)

for bar in list(bars_tm_fps) + list(bars_scs_fps):
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width() / 2, h + 3,
             f"{h:.2f}", ha="center", va="bottom",
             fontsize=9, fontweight="bold", color="#1a1a2e")

ax2.axhline(y=30, color="#e74c3c", linestyle="--",
            linewidth=1.2, zorder=4, label="30 FPS real-time threshold")

ax2.set_xticks(fps_x)
ax2.set_xticklabels(runs, fontsize=11)
ax2.set_ylim(0, 620)
ax2.set_ylabel("Frames per Second (FPS)", fontsize=12, color="#333")
ax2.set_title(
    "Classical Algorithms — FPS Comparison Across All Runs on LFW",
    fontsize=13, fontweight="bold", pad=14, color="#1a1a2e"
)

ax2.yaxis.grid(True, linestyle="--", alpha=0.6, color="#ccc", zorder=0)
ax2.spines[["top", "right", "left"]].set_visible(False)
ax2.spines["bottom"].set_color("#ccc")
ax2.tick_params(axis="y", labelsize=10, colors="#888")

from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=TM_COLORS[0],  label="TM — Run 1"),
    Patch(facecolor=TM_COLORS[1],  label="TM — Run 2"),
    Patch(facecolor=TM_COLORS[2],  label="TM — Run 3"),
    Patch(facecolor=SCS_COLORS[0], label="SCS — Run 1"),
    Patch(facecolor=SCS_COLORS[1], label="SCS — Run 2"),
    Patch(facecolor=SCS_COLORS[2], label="SCS — Run 3"),
]
ax2.legend(handles=legend_elements + [
    plt.Line2D([0], [0], color="#e74c3c", linestyle="--",
               linewidth=1.2, label="30 FPS threshold")
], fontsize=8, frameon=False, ncol=4,
   loc="upper center", bbox_to_anchor=(0.5, -0.15))

plt.tight_layout()
plt.savefig("classical_lfw_fps_all_runs.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved -> classical_lfw_fps_all_runs.png")