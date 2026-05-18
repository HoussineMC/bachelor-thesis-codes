import matplotlib.pyplot as plt
import numpy as np

# ─────────────────────────────────────────────
# DATA — all 3 runs for both algorithms
# ─────────────────────────────────────────────

runs = ["Run 1 (300 imgs)", "Run 2 (600 imgs)", "Run 3 (845 imgs)"]

tm_data = {
    "precision": [0.0213, 0.0106, 0.0143],
    "recall":    [0.0018, 0.0009, 0.0012],
    "f1":        [0.0033, 0.0016, 0.0023],
    "mean_iou":  [0.5195, 0.5195, 0.5119],
    "mAP":       [0.0000, 0.0000, 0.0000],
    "fps":       [574.15, 623.70, 460.56],
}

scs_data = {
    "precision": [0.1073, 0.1020, 0.1109],
    "recall":    [0.1835, 0.1718, 0.1860],
    "f1":        [0.1354, 0.1280, 0.1390],
    "mean_iou":  [0.5690, 0.5641, 0.5656],
    "mAP":       [0.0197, 0.0175, 0.0206],
    "fps":       [324.49, 305.01, 297.93],
}

metric_keys   = ["precision", "recall", "f1", "mean_iou", "mAP"]
metric_labels = ["Precision", "Recall", "F1-Score", "Mean IoU", "mAP"]

# ─────────────────────────────────────────────
# COLORS — matches your existing chart style
# TM  = blue family
# SCS = orange family
# ─────────────────────────────────────────────

TM_COLORS  = ["#4A90D9", "#2E6DB4", "#1A4F8A"]   # Run 1, 2, 3
SCS_COLORS = ["#E07B39", "#C0392B", "#E67E22"]    # Run 1, 2, 3

# ─────────────────────────────────────────────
# PLOT
# ─────────────────────────────────────────────

n_metrics = len(metric_keys)
n_runs    = len(runs)
n_algos   = 2
bar_width = 0.13
x         = np.arange(n_metrics)

fig, ax = plt.subplots(figsize=(14, 6))
fig.patch.set_facecolor("#F8F9FA")
ax.set_facecolor("#F8F9FA")

for r in range(n_runs):
    # Template Matching bars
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

    # Value labels on bars
    for bar in bars_tm:
        h = bar.get_height()
        if h > 0.001:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004,
                    f"{h:.4f}", ha="center", va="bottom",
                    fontsize=6, color="#1a1a2e", rotation=90)

    for bar in bars_scs:
        h = bar.get_height()
        if h > 0.001:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004,
                    f"{h:.4f}", ha="center", va="bottom",
                    fontsize=6, color="#1a1a2e", rotation=90)

ax.set_xticks(x)
ax.set_xticklabels(metric_labels, fontsize=12)
ax.set_ylim(0, 0.85)
ax.set_ylabel("Score", fontsize=12, color="#333")
ax.set_title(
    "Classical Algorithms Comparison — Template Matching vs Skin Color Segmentation\n"
    "All Runs on FDDB",
    fontsize=13, fontweight="bold", pad=14, color="#1a1a2e"
)

ax.yaxis.grid(True, linestyle="--", alpha=0.6, color="#ccc", zorder=0)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_color("#ccc")
ax.tick_params(axis="y", labelsize=10, colors="#888")

ax.legend(fontsize=8, frameon=False, ncol=6,
          loc="upper center", bbox_to_anchor=(0.5, -0.08))

plt.tight_layout()
plt.savefig("classical_comparison_all_runs.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved -> classical_comparison_all_runs.png")


# ─────────────────────────────────────────────
# FPS CHART — separate clean chart
# ─────────────────────────────────────────────

fig2, ax2 = plt.subplots(figsize=(9, 4))
fig2.patch.set_facecolor("#F8F9FA")
ax2.set_facecolor("#F8F9FA")

fps_x     = np.arange(n_runs)
bar_w     = 0.35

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
    ax2.text(bar.get_x() + bar.get_width() / 2, h + 5,
             f"{h:.2f}", ha="center", va="bottom",
             fontsize=9, fontweight="bold", color="#1a1a2e")

ax2.axhline(y=30, color="#e74c3c", linestyle="--",
            linewidth=1.2, zorder=4, label="30 FPS real-time threshold")

ax2.set_xticks(fps_x)
ax2.set_xticklabels(runs, fontsize=11)
ax2.set_ylim(0, 750)
ax2.set_ylabel("Frames per Second (FPS)", fontsize=12, color="#333")
ax2.set_title(
    "Classical Algorithms — FPS Comparison Across All Runs",
    fontsize=13, fontweight="bold", pad=14, color="#1a1a2e"
)

ax2.yaxis.grid(True, linestyle="--", alpha=0.6, color="#ccc", zorder=0)
ax2.spines[["top", "right", "left"]].set_visible(False)
ax2.spines["bottom"].set_color("#ccc")
ax2.tick_params(axis="y", labelsize=10, colors="#888")

from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=TM_COLORS[0],  label="Template Matching — Run 1"),
    Patch(facecolor=TM_COLORS[1],  label="Template Matching — Run 2"),
    Patch(facecolor=TM_COLORS[2],  label="Template Matching — Run 3"),
    Patch(facecolor=SCS_COLORS[0], label="Skin Color Segmentation — Run 1"),
    Patch(facecolor=SCS_COLORS[1], label="Skin Color Segmentation — Run 2"),
    Patch(facecolor=SCS_COLORS[2], label="Skin Color Segmentation — Run 3"),
]
ax2.legend(handles=legend_elements + [
    plt.Line2D([0], [0], color="#e74c3c", linestyle="--", linewidth=1.2,
               label="30 FPS threshold")
], fontsize=8, frameon=False, ncol=4,
   loc="upper center", bbox_to_anchor=(0.5, -0.15))

plt.tight_layout()
plt.savefig("classical_comparison_fps_all_runs.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved -> classical_comparison_fps_all_runs.png")