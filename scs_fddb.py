# ============================================================
# Face Detection — Skin Color Segmentation on FDDB
# Bachelor Thesis: Research and Implementation of Face Detection Algorithms
# Author: El Houssine El Ouardi
# Algorithm: Classical — Skin Color Segmentation (YCbCr elliptical model)
# Evaluation: 3 runs — 300 / 600 / 845 images (fixed eval set)
# ============================================================

# ─────────────────────────────────────────────
# 0. INSTALL & IMPORTS
# Run this in a separate cell first:
# !pip install kagglehub opencv-python-headless matplotlib numpy tqdm -q
# ─────────────────────────────────────────────

import kagglehub
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from glob import glob
from tqdm import tqdm
import time
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. DATASET DOWNLOAD
# ─────────────────────────────────────────────

def download_dataset():
    path = kagglehub.dataset_download("cormacwc/fddb-dataset")
    print(f"Path to dataset files: {path}")
    return path


# ─────────────────────────────────────────────
# 2. FDDB ANNOTATION PARSER
#    IDENTICAL to Template Matching — do not change
# ─────────────────────────────────────────────

def parse_fddb_annotations(dataset_path):
    folds_dir  = os.path.join(dataset_path, "FDDB copy", "FDDB-folds")
    fold_files = sorted(glob(os.path.join(folds_dir, "*ellipseList.txt")))

    if not fold_files:
        raise FileNotFoundError(
            f"No ellipseList annotation files found in:\n  {folds_dir}"
        )

    print(f"Found {len(fold_files)} annotation fold(s).")
    annotations = {}

    for fold_path in fold_files:
        with open(fold_path, "r") as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]

        i = 0
        while i < len(lines):
            img_rel_path = lines[i]; i += 1
            if i >= len(lines):
                break
            try:
                num_faces = int(lines[i]); i += 1
            except ValueError:
                continue

            boxes = []
            for _ in range(num_faces):
                if i >= len(lines):
                    break
                parts = lines[i].split(); i += 1
                if len(parts) < 5:
                    continue
                major = float(parts[0])
                minor = float(parts[1])
                cx    = float(parts[3])
                cy    = float(parts[4])
                x = int(cx - major)
                y = int(cy - minor)
                w = int(2 * major)
                h = int(2 * minor)
                boxes.append([x, y, w, h])

            annotations[img_rel_path] = boxes

    print(f"Parsed {len(annotations)} annotated images.")
    return annotations


def find_image_path(dataset_path, rel_path):
    base = os.path.join(dataset_path, "FDDB copy", "originalPics")
    for ext in [".jpg", ".jpeg", ".png", ""]:
        candidate = os.path.join(base, rel_path + ext)
        if os.path.exists(candidate):
            return candidate
    return None


# ─────────────────────────────────────────────
# 3. PREPROCESSING
#    IDENTICAL to Template Matching — never change
# ─────────────────────────────────────────────

IMG_SIZE = (256, 256)

def preprocessing(image_path):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        return None, None, None, None

    orig_h, orig_w = img_bgr.shape[:2]
    scale_x = IMG_SIZE[0] / orig_w
    scale_y = IMG_SIZE[1] / orig_h

    img_resized = cv2.resize(img_bgr, IMG_SIZE)
    img_gray    = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    img_norm    = img_gray.astype(np.float32) / 255.0

    return img_norm, scale_x, scale_y, (orig_h, orig_w)


def load_color_resized(image_path):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        return None
    return cv2.resize(img_bgr, IMG_SIZE)


# ─────────────────────────────────────────────
# 4. SKIN COLOR SEGMENTATION — DETECTION
#    YCbCr elliptical skin model — thesis §3.1.2
#    Step 1: RGB → YCbCr
#    Step 2: Elliptical skin model in (Cb, Cr) space
#    Step 3: Binary mask (skin=1, non-skin=0)
#    Step 4: Morphological operations
#    Step 5: Geometric filtering → candidate face areas
# ─────────────────────────────────────────────

# Standard literature values — not tuned to dataset
CB0          = 119.0
CR0          = 152.0
A            = 25.0
B            = 15.0
MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
MIN_AREA     = 300
MAX_AREA     = 40000
MIN_ASPECT   = 0.4
MAX_ASPECT   = 2.5
NMS_IOU_THRESH = 0.3


def _skin_mask(img_bgr):
    img_ycbcr = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    Cb = img_ycbcr[:, :, 2].astype(np.float32)
    Cr = img_ycbcr[:, :, 1].astype(np.float32)
    ellipse = ((Cb - CB0)**2) / (A**2) + ((Cr - CR0)**2) / (B**2)
    mask = (ellipse <= 1.0).astype(np.uint8) * 255
    return mask


def _morphological_processing(mask):
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  MORPH_KERNEL, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, MORPH_KERNEL, iterations=2)
    mask = cv2.dilate(mask, MORPH_KERNEL, iterations=1)
    return mask


def _geometric_filtering(mask):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    candidates = []
    for i in range(1, num_labels):
        x    = stats[i, cv2.CC_STAT_LEFT]
        y    = stats[i, cv2.CC_STAT_TOP]
        w    = stats[i, cv2.CC_STAT_WIDTH]
        h    = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]

        if area < MIN_AREA or area > MAX_AREA:
            continue
        aspect = w / h if h > 0 else 0
        if aspect < MIN_ASPECT or aspect > MAX_ASPECT:
            continue

        ideal_area = 3000.0
        conf = float(np.exp(-abs(area - ideal_area) / ideal_area))
        conf = max(0.01, min(conf, 1.0))
        candidates.append([x, y, w, h, conf])

    return candidates


def _nms(boxes_scores, iou_threshold=NMS_IOU_THRESH):
    if not boxes_scores:
        return []
    boxes_scores = sorted(boxes_scores, key=lambda b: b[4], reverse=True)
    kept = []
    while boxes_scores:
        best = boxes_scores.pop(0)
        kept.append(best)
        bx, by, bw, bh = best[:4]
        remaining = []
        for b in boxes_scores:
            ix1 = max(bx, b[0]);          iy1 = max(by, b[1])
            ix2 = min(bx+bw, b[0]+b[2]);  iy2 = min(by+bh, b[1]+b[3])
            inter = max(0, ix2-ix1) * max(0, iy2-iy1)
            union = bw*bh + b[2]*b[3] - inter
            if (inter/union if union > 0 else 0) < iou_threshold:
                remaining.append(b)
        boxes_scores = remaining
    return kept


def detection(image_path):
    img_bgr = load_color_resized(image_path)
    if img_bgr is None:
        return []
    mask       = _skin_mask(img_bgr)
    mask       = _morphological_processing(mask)
    candidates = _geometric_filtering(mask)
    return _nms(candidates, NMS_IOU_THRESH)


# ─────────────────────────────────────────────
# 5. EVALUATION
#    IDENTICAL to Template Matching — never change
# ─────────────────────────────────────────────

IOU_THRESHOLD = 0.5


def _compute_iou(boxA, boxB):
    ax1, ay1 = boxA[0], boxA[1];  ax2, ay2 = ax1+boxA[2], ay1+boxA[3]
    bx1, by1 = boxB[0], boxB[1];  bx2, by2 = bx1+boxB[2], by1+boxB[3]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    union = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return inter/union if union > 0 else 0.0


def evaluation(all_detections, all_ground_truths, iou_threshold=IOU_THRESHOLD):
    TP = FP = FN = 0
    iou_scores = []

    for dets, gts in zip(all_detections, all_ground_truths):
        matched_gt  = set()
        dets_sorted = sorted(dets, key=lambda d: d[4], reverse=True)

        for det in dets_sorted:
            best_iou, best_gi = 0, -1
            for gi, gt in enumerate(gts):
                if gi in matched_gt:
                    continue
                iou = _compute_iou(det[:4], gt)
                if iou > best_iou:
                    best_iou, best_gi = iou, gi

            if best_iou >= iou_threshold and best_gi >= 0:
                TP += 1
                matched_gt.add(best_gi)
                iou_scores.append(best_iou)
            else:
                FP += 1

        FN += len(gts) - len(matched_gt)

    precision = TP/(TP+FP) if (TP+FP) > 0 else 0.0
    recall    = TP/(TP+FN) if (TP+FN) > 0 else 0.0
    f1        = (2*precision*recall/(precision+recall)
                 if (precision+recall) > 0 else 0.0)
    mean_iou  = float(np.mean(iou_scores)) if iou_scores else 0.0
    mAP       = precision * recall

    return {
        "precision" : round(precision, 4),
        "recall"    : round(recall,    4),
        "f1"        : round(f1,        4),
        "mean_iou"  : round(mean_iou,  4),
        "mAP"       : round(mAP,       4),
    }


# ─────────────────────────────────────────────
# 6. SINGLE RUN PIPELINE
# ─────────────────────────────────────────────

# ── Evaluation split ─────────────────────────
# Total FDDB = 2845 images
# Evaluation set = last 845 images (index 2000+)
# Three runs: 300 / 600 / 845 of those 845 images
# Same split as Template Matching — fair comparison
# ─────────────────────────────────────────────
EVAL_START = 2000
EVAL_RUNS  = [300, 600, 845]


def run_single(dataset_path, annotations, n_eval, run_label):
    print(f"\n{'='*50}")
    print(f"  Skin Color Segmentation — Run {run_label}: {n_eval} images")
    print(f"{'='*50}\n")

    all_items  = list(annotations.items())
    eval_items = all_items[EVAL_START : EVAL_START + n_eval]

    all_detections    = []
    all_ground_truths = []
    processed         = 0
    total_time        = 0.0

    for rel_path, gt_boxes_orig in tqdm(eval_items, desc=f"Run {run_label}"):
        img_path = find_image_path(dataset_path, rel_path)
        if img_path is None:
            continue

        img_norm, sx, sy, _ = preprocessing(img_path)
        if img_norm is None:
            continue

        gt_boxes_scaled = [
            [max(0, int(x*sx)), max(0, int(y*sy)),
             max(1, int(w*sx)), max(1, int(h*sy))]
            for (x, y, w, h) in gt_boxes_orig
        ]

        t0   = time.perf_counter()
        dets = detection(img_path)
        t1   = time.perf_counter()

        total_time += (t1 - t0)
        processed  += 1
        all_detections.append(dets)
        all_ground_truths.append(gt_boxes_scaled)

    fps     = processed / total_time if total_time > 0 else 0.0
    metrics = evaluation(all_detections, all_ground_truths)
    metrics["fps"] = round(fps, 2)

    print(f"\n  Results — Run {run_label} ({n_eval} images)")
    print(f"  {'─'*35}")
    for k, v in metrics.items():
        print(f"  {k:<12}: {v}")

    return metrics, all_detections, all_ground_truths, eval_items


# ─────────────────────────────────────────────
# 7. INDIVIDUAL BAR CHART PER RUN
# ─────────────────────────────────────────────

def plot_single_run(metrics, run_label, n_eval, save_path=None):
    raw_fps  = metrics["fps"]
    fps_norm = min(raw_fps / 30.0, 1.0)

    labels = ["Precision", "Recall", "F1-Score",
              "Mean IoU", "mAP", "FPS (norm.)"]
    values = [metrics["precision"], metrics["recall"], metrics["f1"],
              metrics["mean_iou"],  metrics["mAP"],    fps_norm]
    raws   = [metrics["precision"], metrics["recall"], metrics["f1"],
              metrics["mean_iou"],  metrics["mAP"],    raw_fps]

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#F8F9FA")
    ax.set_facecolor("#F8F9FA")

    bars = ax.bar(labels, values, color="#E07B39", width=0.55,
                  edgecolor="white", linewidth=1.2, zorder=3)

    for bar, raw in zip(bars, raws):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.015,
                f"{raw:.4f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color="#1a1a2e")

    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=12, color="#333")
    ax.set_title(
        f"Skin Color Segmentation — FDDB Evaluation Metrics\n"
        f"Run {run_label}: {n_eval} images",
        fontsize=13, fontweight="bold", pad=14, color="#1a1a2e"
    )
    ax.tick_params(axis="x", labelsize=11, colors="#333")
    ax.tick_params(axis="y", labelsize=10, colors="#888")
    ax.yaxis.grid(True, linestyle="--", alpha=0.6, color="#ccc", zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#ccc")
    ax.text(0.99, 0.02,
            f"FPS normalised to 30 FPS max  |  Raw FPS = {raw_fps:.2f}",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, color="#888", style="italic")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Chart saved -> {save_path}")
    plt.show()


# ─────────────────────────────────────────────
# 8. COMBINED COMPARISON CHART (all 3 runs)
# ─────────────────────────────────────────────

def plot_combined(all_metrics, save_path="scs_combined.png"):
    metric_keys   = ["precision", "recall", "f1", "mean_iou", "mAP"]
    metric_labels = ["Precision", "Recall", "F1-Score", "Mean IoU", "mAP"]
    run_labels    = [f"Run {i+1} ({n} imgs)"
                     for i, n in enumerate(EVAL_RUNS)]
    colors        = ["#E07B39", "#C0392B", "#E67E22"]

    x     = np.arange(len(metric_keys))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("#F8F9FA")
    ax.set_facecolor("#F8F9FA")

    for i, (metrics, label, color) in enumerate(
            zip(all_metrics, run_labels, colors)):
        vals = [metrics[k] for k in metric_keys]
        bars = ax.bar(x + i*width, vals, width,
                      label=label, color=color,
                      edgecolor="white", linewidth=0.8, zorder=3)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.005,
                    f"{v:.4f}", ha="center", va="bottom",
                    fontsize=7, color="#1a1a2e")

    ax.set_xticks(x + width)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylim(0, max(
        max(m[k] for k in metric_keys for m in all_metrics) * 1.5,
        0.05
    ))
    ax.set_ylabel("Score", fontsize=12, color="#333")
    ax.set_title(
        "Skin Color Segmentation — Comparison Across Evaluation Sizes",
        fontsize=13, fontweight="bold", pad=14, color="#1a1a2e"
    )
    ax.legend(fontsize=10, frameon=False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.6, color="#ccc", zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#ccc")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Combined chart saved -> {save_path}")


# ─────────────────────────────────────────────
# 9. SAMPLE VISUALISATION (Run 3 only)
#    Shows skin mask overlay + detections
# ─────────────────────────────────────────────

def visualize_samples(dataset_path, eval_items,
                      all_detections, all_ground_truths,
                      run_label, n=6,
                      save_path="scs_samples.png"):
    indices = list(range(min(n, len(eval_items))))
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.patch.set_facecolor("#1a1a2e")
    axes = axes.flatten()

    for ax_i, idx in enumerate(indices):
        rel_path, _ = eval_items[idx]
        img_path = find_image_path(dataset_path, rel_path)
        if img_path is None:
            axes[ax_i].axis("off"); continue

        img_norm, sx, sy, _ = preprocessing(img_path)
        if img_norm is None:
            axes[ax_i].axis("off"); continue

        img_bgr = load_color_resized(img_path)
        mask    = _skin_mask(img_bgr)
        mask    = _morphological_processing(mask)

        ax = axes[ax_i]
        ax.imshow(img_norm, cmap="gray", vmin=0, vmax=1)

        skin_rgb = np.zeros((*img_norm.shape, 4), dtype=np.float32)
        skin_rgb[mask > 0] = [1.0, 0.5, 0.0, 0.25]
        ax.imshow(skin_rgb)

        ax.set_facecolor("#1a1a2e")
        ax.tick_params(left=False, bottom=False,
                       labelleft=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")

        for (x, y, w, h) in all_ground_truths[idx]:
            ax.add_patch(patches.Rectangle((x,y), w, h,
                         linewidth=1.5, edgecolor="#2ecc71",
                         facecolor="none"))

        for det in all_detections[idx]:
            x, y, w, h, conf = det
            ax.add_patch(patches.Rectangle((x,y), w, h,
                         linewidth=1.5, edgecolor="#e74c3c",
                         facecolor="none"))
            ax.text(x, y-3, f"{conf:.2f}", color="#e74c3c",
                    fontsize=7, fontweight="bold")

        ax.set_title(f"Sample {idx+1}", color="white",
                     fontsize=9, pad=4)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[
        Line2D([0],[0], color="#2ecc71", lw=2, label="Ground Truth"),
        Line2D([0],[0], color="#e74c3c", lw=2, label="Detection"),
        Patch(facecolor="orange", alpha=0.4, label="Skin Mask"),
    ], loc="lower center", ncol=3, frameon=False, fontsize=11,
       labelcolor="white", bbox_to_anchor=(0.5, -0.02))

    fig.suptitle(
        f"Skin Color Segmentation — Sample Detections on FDDB (Run {run_label})",
        color="white", fontsize=13, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.show()
    print(f"Samples saved -> {save_path}")


# ─────────────────────────────────────────────
# 10. ENTRY POINT — runs all 3 evaluations
# ─────────────────────────────────────────────

path        = kagglehub.dataset_download("cormacwc/fddb-dataset")
annotations = parse_fddb_annotations(path)

all_metrics = []

for run_idx, n_eval in enumerate(EVAL_RUNS):
    run_label = run_idx + 1

    metrics, all_dets, all_gts, eval_items = run_single(
        path, annotations, n_eval, run_label
    )
    all_metrics.append(metrics)

    # Individual bar chart for each run
    plot_single_run(
        metrics, run_label, n_eval,
        save_path=f"scs_run{run_label}_metrics.png"
    )

    # Sample detections only for Run 3
    if run_label == 3:
        visualize_samples(  
            path, eval_items, all_dets, all_gts,
            run_label=run_label,
            save_path="scs_run3_samples.png"
        )

# Combined comparison chart
plot_combined(all_metrics, save_path="scs_combined.png")

# Final summary table
print("\n" + "="*55)
print("  SKIN COLOR SEGMENTATION — SUMMARY ACROSS ALL RUNS")
print("="*55)
print(f"  {'Metric':<12} {'Run1 (300)':>12} {'Run2 (600)':>12} {'Run3 (845)':>12}")
print("  " + "─"*51)
for k in ["precision", "recall", "f1", "mean_iou", "mAP", "fps"]:
    vals = [str(m[k]) for m in all_metrics]
    print(f"  {k:<12} {vals[0]:>12} {vals[1]:>12} {vals[2]:>12}")
print("="*55)