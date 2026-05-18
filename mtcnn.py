# ============================================================
# Face Detection — MTCNN on FDDB
# Bachelor Thesis: Research and Implementation of Face Detection Algorithms
# Author: El Houssine El Ouardi
# Algorithm: Deep Learning — Multi-task Cascaded Convolutional Networks
# Evaluation: 3 runs — 300 / 600 / 845 images (fixed eval set)
# Pre-trained: MTCNN weights loaded automatically
# ============================================================

# ─────────────────────────────────────────────
# 0. INSTALL & IMPORTS
# Run this in a separate cell first:
# !pip install kagglehub opencv-python-headless matplotlib numpy tqdm mtcnn tensorflow -q
# ─────────────────────────────────────────────

import kagglehub
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from glob import glob
from tqdm import tqdm
from mtcnn import MTCNN
import time
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


# ─────────────────────────────────────────────
# 1. DATASET DOWNLOAD
# ─────────────────────────────────────────────

def download_dataset():
    path = kagglehub.dataset_download("cormacwc/fddb-dataset")
    print(f"Path to dataset files: {path}")
    return path


# ─────────────────────────────────────────────
# 2. FDDB ANNOTATION PARSER
#    IDENTICAL to all algorithms — do not change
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
#    IDENTICAL to all algorithms — never change
#
#    NOTE: MTCNN internally needs an RGB image.
#    We apply the same resize (256x256) and then
#    convert to RGB for the detector.
#    The grayscale normalized output is kept
#    for display and GT box scaling only.
# ─────────────────────────────────────────────

IMG_SIZE = (256, 256)

def preprocessing(image_path):
    """
    Shared preprocessing pipeline (identical for all algorithms):
      1. Load image
      2. Resize to 256x256
      3. Convert to grayscale
      4. Normalize to [0, 1]
    """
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


def load_rgb_resized(image_path):
    """
    Load image resized to 256x256 in RGB format.
    MTCNN requires RGB input.
    Same resize as preprocessing() — no extra processing.
    """
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        return None
    img_resized = cv2.resize(img_bgr, IMG_SIZE)
    img_rgb     = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    return img_rgb


# ─────────────────────────────────────────────
# 4. MTCNN DETECTION
#    Implements thesis §3.3.1:
#
#    Stage 1 — P-Net: proposes candidate regions
#    Stage 2 — R-Net: refines and filters candidates
#    Stage 3 — O-Net: final detection + landmarks
#
#    MTCNN is pre-trained — no training step needed.
#    We load the model once and reuse it for all images.
#
#    Confidence threshold = 0.55 (same as all algorithms)
#    NMS threshold        = 0.3  (same as all algorithms)
# ─────────────────────────────────────────────

CONF_THRESH    = 0.55   # same as all algorithms
NMS_IOU_THRESH = 0.3    # same as all algorithms


def load_mtcnn():
    """Load the pre-trained MTCNN model."""
    print("\nLoading pre-trained MTCNN model...")
    detector = MTCNN()
    print("MTCNN loaded.")
    return detector


def detection(image_path, detector):
    """
    MTCNN detection pipeline:
      1. Load image in RGB at 256x256
      2. Run through P-Net → R-Net → O-Net cascade
      3. Filter by confidence threshold 0.55
      4. Apply NMS with threshold 0.3
      5. Return [x, y, w, h, confidence]

    This directly implements the three-stage cascade
    described in thesis §3.3.1.
    """
    img_rgb = load_rgb_resized(image_path)
    if img_rgb is None:
        return []

    # Run MTCNN cascade — P-Net → R-Net → O-Net
    results = detector.detect_faces(img_rgb)

    raw_boxes = []
    for r in results:
        conf = float(r["confidence"])
        if conf < CONF_THRESH:
            continue
        x, y, w, h = r["box"]
        # Clip to image boundaries
        x = max(0, x)
        y = max(0, y)
        w = max(1, w)
        h = max(1, h)
        raw_boxes.append([x, y, w, h, conf])

    # Apply NMS — same as all algorithms
    return _nms(raw_boxes, NMS_IOU_THRESH)


def _nms(boxes_scores, iou_threshold=NMS_IOU_THRESH):
    """Non-Maximum Suppression — identical to all algorithms."""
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


# ─────────────────────────────────────────────
# 5. EVALUATION
#    IDENTICAL to all algorithms — never change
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
# Total FDDB     = 2845 images
# Training set   = first 2000 (SVM/PCA only)
# Evaluation set = last  845  (ALL algorithms)
# Three runs use 300 / 600 / 845 of those 845
# ─────────────────────────────────────────────
EVAL_START = 2000
EVAL_RUNS  = [300, 600, 845]


def run_single(dataset_path, annotations, detector, n_eval, run_label):
    print(f"\n{'='*50}")
    print(f"  MTCNN — Run {run_label}: {n_eval} images")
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
        dets = detection(img_path, detector)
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

    bars = ax.bar(labels, values, color="#C0392B", width=0.55,
                  edgecolor="white", linewidth=1.2, zorder=3)

    for bar, raw in zip(bars, raws):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.015,
                f"{raw:.4f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color="#1a1a2e")

    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=12, color="#333")
    ax.set_title(
        f"MTCNN — FDDB Evaluation Metrics\n"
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

def plot_combined(all_metrics, save_path="mtcnn_combined.png"):
    metric_keys   = ["precision", "recall", "f1", "mean_iou", "mAP"]
    metric_labels = ["Precision", "Recall", "F1-Score", "Mean IoU", "mAP"]
    run_labels    = [f"Run {i+1} ({n} imgs)"
                     for i, n in enumerate(EVAL_RUNS)]
    colors        = ["#C0392B", "#E74C3C", "#F1948A"]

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
                    bar.get_height() + 0.004,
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
        "MTCNN — Comparison Across Evaluation Sizes",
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
#    Also shows facial landmarks detected by O-Net
# ─────────────────────────────────────────────

def visualize_samples(dataset_path, eval_items,
                      all_detections, all_ground_truths,
                      detector, run_label, n=6,
                      save_path="mtcnn_samples.png"):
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

        # Get full MTCNN results including landmarks
        img_rgb  = load_rgb_resized(img_path)
        results  = detector.detect_faces(img_rgb) if img_rgb is not None else []

        ax = axes[ax_i]
        ax.imshow(img_norm, cmap="gray", vmin=0, vmax=1)
        ax.set_facecolor("#1a1a2e")
        ax.tick_params(left=False, bottom=False,
                       labelleft=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")

        # Ground truth — green
        for (x, y, w, h) in all_ground_truths[idx]:
            ax.add_patch(patches.Rectangle((x,y), w, h,
                         linewidth=1.5, edgecolor="#2ecc71",
                         facecolor="none"))

        # Detections — red boxes
        for det in all_detections[idx]:
            x, y, w, h, conf = det
            ax.add_patch(patches.Rectangle((x,y), w, h,
                         linewidth=1.5, edgecolor="#e74c3c",
                         facecolor="none"))
            ax.text(x, y-3, f"{conf:.2f}", color="#e74c3c",
                    fontsize=7, fontweight="bold")

        # Facial landmarks — yellow dots (from O-Net)
        for r in results:
            if float(r["confidence"]) < CONF_THRESH:
                continue
            kp = r.get("keypoints", {})
            for pt in kp.values():
                ax.plot(pt[0], pt[1], "y.", markersize=3)

        ax.set_title(f"Sample {idx+1}", color="white",
                     fontsize=9, pad=4)

    from matplotlib.lines import Line2D
    fig.legend(handles=[
        Line2D([0],[0], color="#2ecc71", lw=2, label="Ground Truth"),
        Line2D([0],[0], color="#e74c3c", lw=2, label="Detection"),
        Line2D([0],[0], color="yellow",  marker=".", linestyle="None",
               markersize=6, label="Landmarks"),
    ], loc="lower center", ncol=3, frameon=False, fontsize=11,
       labelcolor="white", bbox_to_anchor=(0.5, -0.02))

    fig.suptitle(
        f"MTCNN — Sample Detections on FDDB (Run {run_label})",
        color="white", fontsize=13, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.show()
    print(f"Samples saved -> {save_path}")


# ─────────────────────────────────────────────
# 10. ENTRY POINT
# ─────────────────────────────────────────────

# Step 1 — Download dataset
path        = kagglehub.dataset_download("cormacwc/fddb-dataset")
annotations = parse_fddb_annotations(path)

# Step 2 — Load pre-trained MTCNN model (no training needed)
detector = load_mtcnn()

# Step 3 — Run 3 evaluations on the fixed eval set
all_metrics = []

for run_idx, n_eval in enumerate(EVAL_RUNS):
    run_label = run_idx + 1

    metrics, all_dets, all_gts, eval_items = run_single(
        path, annotations, detector, n_eval, run_label
    )
    all_metrics.append(metrics)

    # Individual bar chart per run
    plot_single_run(
        metrics, run_label, n_eval,
        save_path=f"mtcnn_run{run_label}_metrics.png"
    )

    # Sample detections with landmarks — Run 3 only
    if run_label == 3:
        visualize_samples(
            path, eval_items, all_dets, all_gts,
            detector, run_label=run_label,
            save_path="mtcnn_run3_samples.png"
        )

# Step 4 — Combined comparison chart
plot_combined(all_metrics, save_path="mtcnn_combined.png")

# Step 5 — Summary table
print("\n" + "="*55)
print("  MTCNN — SUMMARY ACROSS ALL RUNS")
print("="*55)
print(f"  {'Metric':<12} {'Run1 (300)':>12} {'Run2 (600)':>12} {'Run3 (845)':>12}")
print("  " + "─"*51)
for k in ["precision","recall","f1","mean_iou","mAP","fps"]:
    vals = [str(m[k]) for m in all_metrics]
    print(f"  {k:<12} {vals[0]:>12} {vals[1]:>12} {vals[2]:>12}")
print("="*55)