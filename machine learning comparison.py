import matplotlib.pyplot as plt
import numpy as np

# ─────────────────────────────────────────────
# DATA — all 3 runs for both algorithms on LFW
# ─────────────────────────────────────────────

runs = ["Run 1 (300 imgs)", "Run 2 (600 imgs)", "Run 3 (845 imgs)"]

svm_data = {
    "precision": [0.0000, 0.0013, 0.0018],
    "recall":    [0.0000, 0.0015, 0.0021],
    "f1":        [0.0000, 0.0014, 0.0019],
    "mean_iou":  [0.0000, 0.5186, 0.5759],
    "mAP":       [0.0000, 0.0000, 0.0000],
    "fps":       [10.58,  11.00,  10.72],
}

pca_data = {
    "precision": [0.0001, 0.0001, 0.0001],
    "recall":    [0.0060, 0.0074, 0.0083],
    "f1":        [0.0002, 0.0002, 0.0003],
    "mean_iou":  [0.6365, 0.6035, 0.5943],
    "mAP":       [0.0000, 0.0000, 0.0000],
    "fps":       [46.50,  49.05,  53.28],
}

metric_keys   = ["precision", "recall", "f1", "mean_iou", "mAP"]
metric_labels = ["Precision", "Recall", "F1-Score", "Mean IoU", "mAP"]

SVM_COLORS = ["#6A0572", "#9B59B6", "#D7BDE2"]
PCA_COLORS = ["#1A7A4A", "#27AE60", "#A9DFBF"]

n_metrics = len(metric_keys)
n_runs    = len(runs)
n_algos   = 2
bar_width = 0.13
x         = np.arange(n_metrics)

fig, ax = plt.subplots(figsize=(14, 6))
fig.patch.set_facecolor("#F8F9FA")
ax.set_facecolor("#F8F9FA")

for r in range(n_runs):
    offset_svm = (r - (n_runs * n_algos - 1) / 2) * bar_width
    offset_pca = offset_svm + n_runs * bar_width

    bars_svm = ax.bar(
        x + offset_svm,
        [svm_data[k][r] for k in metric_keys],
        width=bar_width,
        color=SVM_COLORS[r],
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
        label=f"SVM — {runs[r]}"
    )

    bars_pca = ax.bar(
        x + offset_pca,
        [pca_data[k][r] for k in metric_keys],
        width=bar_width,
        color=PCA_COLORS[r],
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
        label=f"PCA — {runs[r]}"
    )

    for bar in bars_svm:
        h = bar.get_height()
        if h > 0.0001:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004,
                    f"{h:.4f}", ha="center", va="bottom",
                    fontsize=6, color="#1a1a2e", rotation=90)

    for bar in bars_pca:
        h = bar.get_height()
        if h > 0.0001:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004,
                    f"{h:.4f}", ha="center", va="bottom",
                    fontsize=6, color="#1a1a2e", rotation=90)

ax.set_xticks(x)
ax.set_xticklabels(metric_labels, fontsize=12)
ax.set_ylim(0, 0.85)
ax.set_ylabel("Score", fontsize=12, color="#333")
ax.set_title(
    "Machine Learning Algorithms Comparison — SVM vs PCA (Eigenfaces)\n"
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
plt.savefig("ml_lfw_comparison_all_runs.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved -> ml_lfw_comparison_all_runs.png")


# ─────────────────────────────────────────────
# FPS CHART
# ─────────────────────────────────────────────

fig2, ax2 = plt.subplots(figsize=(9, 4))
fig2.patch.set_facecolor("#F8F9FA")
ax2.set_facecolor("#F8F9FA")

fps_x = np.arange(n_runs)
bar_w = 0.35

bars_svm_fps = ax2.bar(
    fps_x - bar_w / 2, svm_data["fps"],
    width=bar_w, color=SVM_COLORS, edgecolor="white",
    linewidth=0.8, zorder=3
)
bars_pca_fps = ax2.bar(
    fps_x + bar_w / 2, pca_data["fps"],
    width=bar_w, color=PCA_COLORS, edgecolor="white",
    linewidth=0.8, zorder=3
)

for bar in list(bars_svm_fps) + list(bars_pca_fps):
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.3,
             f"{h:.2f}", ha="center", va="bottom",
             fontsize=9, fontweight="bold", color="#1a1a2e")

ax2.axhline(y=30, color="#e74c3c", linestyle="--",
            linewidth=1.2, zorder=4)

ax2.set_xticks(fps_x)
ax2.set_xticklabels(runs, fontsize=11)
ax2.set_ylim(0, 70)
ax2.set_ylabel("Frames per Second (FPS)", fontsize=12, color="#333")
ax2.set_title(
    "Machine Learning Algorithms — FPS Comparison Across All Runs on LFW",
    fontsize=13, fontweight="bold", pad=14, color="#1a1a2e"
)

ax2.yaxis.grid(True, linestyle="--", alpha=0.6, color="#ccc", zorder=0)
ax2.spines[["top", "right", "left"]].set_visible(False)
ax2.spines["bottom"].set_color("#ccc")
ax2.tick_params(axis="y", labelsize=10, colors="#888")

from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=SVM_COLORS[0], label="SVM — Run 1"),
    Patch(facecolor=SVM_COLORS[1], label="SVM — Run 2"),
    Patch(facecolor=SVM_COLORS[2], label="SVM — Run 3"),
    Patch(facecolor=PCA_COLORS[0], label="PCA — Run 1"),
    Patch(facecolor=PCA_COLORS[1], label="PCA — Run 2"),
    Patch(facecolor=PCA_COLORS[2], label="PCA — Run 3"),
]
ax2.legend(handles=legend_elements + [
    plt.Line2D([0], [0], color="#e74c3c", linestyle="--",
               linewidth=1.2, label="30 FPS threshold")
], fontsize=8, frameon=False, ncol=4,
   loc="upper center", bbox_to_anchor=(0.5, -0.15))

plt.tight_layout()
plt.savefig("ml_lfw_fps_all_runs.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved -> ml_lfw_fps_all_runs.png")