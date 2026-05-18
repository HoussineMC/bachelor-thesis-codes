# ============================================================
# Face Detection — Template Matching on LFW
# Bachelor Thesis: Research and Implementation of Face Detection Algorithms
# Author: El Houssine El Ouardi
# Algorithm: Classical — Normalized Cross-Correlation (NCC)
# Evaluation: 3 runs — 300 / 600 / 845 images (fixed eval set)
# ============================================================

# ─────────────────────────────────────────────
# CELL 1 — run this first:
# !pip install kagglehub opencv-python-headless matplotlib numpy tqdm mtcnn tensorflow -q
#
# CELL 2 — paste everything below and run
# ─────────────────────────────────────────────

import kagglehub
import os
import cv2
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from glob import glob
from tqdm import tqdm
import time
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


# ─────────────────────────────────────────────
# 1. DOWNLOAD DATASET
# ─────────────────────────────────────────────

path = kagglehub.dataset_download("jessicali9530/lfw-dataset")
print(f"Dataset path: {path}")

# LFW images are here
LFW_DIR = os.path.join(path, "lfw-deepfunneled", "lfw-deepfunneled")
if not os.path.exists(LFW_DIR):
    # fallback if nested folder does not exist
    LFW_DIR = os.path.join(path, "lfw-deepfunneled")
print(f"Images directory: {LFW_DIR}")


# ─────────────────────────────────────────────
# 2. GENERATE GROUND TRUTH BOXES USING MTCNN
#    Runs ONCE and saves to lfw_ground_truth.json
#    High confidence threshold (0.90) for reliable GT
#    Reloads from file on subsequent runs
# ─────────────────────────────────────────────

GT_FILE = "lfw_ground_truth.json"

def generate_ground_truth(lfw_dir, gt_file, n_images=845):
    """
    Generate ground truth bounding boxes for LFW images
    using MTCNN at confidence threshold 0.90.

    Since LFW has no bounding box annotations, we use MTCNN
    as a reliable detector to generate pseudo ground truth.
    This is standard practice in face detection benchmarking.

    Saves results to a JSON file for reuse across all algorithms.
    """
    from mtcnn import MTCNN
    detector = MTCNN()

    all_images = sorted(glob(os.path.join(lfw_dir, "*", "*.jpg")))
    print(f"Total LFW images found: {len(all_images)}")

    # Use last 845 images as fixed evaluation set
    eval_images = all_images[-n_images:]
    ground_truth = {}

    for img_path in tqdm(eval_images, desc="Generating GT boxes"):
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            continue

        img_resized = cv2.resize(img_bgr, (256, 256))
        img_rgb     = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        results     = detector.detect_faces(img_rgb)

        boxes = []
        for r in results:
            if r["confidence"] >= 0.90:
                x, y, w, h = r["box"]
                boxes.append([max(0,x), max(0,y), max(1,w), max(1,h)])

        rel_path = os.path.relpath(img_path, lfw_dir)
        ground_truth[rel_path] = boxes

    with open(gt_file, "w") as f:
        json.dump(ground_truth, f)

    n_with_face = sum(1 for v in ground_truth.values() if v)
    print(f"Ground truth saved: {len(ground_truth)} images")
    print(f"Images with at least 1 face detected: {n_with_face}")
    return ground_truth


# Load or generate ground truth
if os.path.exists(GT_FILE):
    print(f"Loading existing ground truth from {GT_FILE}...")
    with open(GT_FILE, "r") as f:
        ground_truth = json.load(f)
    print(f"Loaded {len(ground_truth)} images.")
else:
    print("Ground truth file not found. Generating now (this takes a few minutes)...")
    ground_truth = generate_ground_truth(LFW_DIR, GT_FILE, n_images=845)


# ─────────────────────────────────────────────
# 3. PREPROCESSING
#    IDENTICAL to FDDB implementation — never change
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


# ─────────────────────────────────────────────
# 4. TEMPLATE MATCHING — DETECTION
#    IDENTICAL to FDDB implementation
#    Same template, same threshold, same NMS
# ─────────────────────────────────────────────

TEMPLATE_SIZE  = (40, 40)
NCC_THRESHOLD  = 0.55
NMS_IOU_THRESH = 0.3


def _build_template(template_size=TEMPLATE_SIZE):
    h, w = template_size
    tmpl = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(tmpl, (w//2, h//2), (w//2-2, h//2-2), 0, 0, 360, 0.75, -1)
    cv2.ellipse(tmpl, (w//3, h//3), (w//8, h//10),    0, 0, 360, 0.15, -1)
    cv2.ellipse(tmpl, (2*w//3, h//3), (w//8, h//10),  0, 0, 360, 0.15, -1)
    cv2.ellipse(tmpl, (w//2, 2*h//3), (w//5, h//10),  0, 0, 360, 0.55, -1)
    return tmpl


FACE_TEMPLATE = _build_template(TEMPLATE_SIZE)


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


def detection(img_norm, threshold=NCC_THRESHOLD):
    result    = cv2.matchTemplate(img_norm, FACE_TEMPLATE, cv2.TM_CCOEFF_NORMED)
    th, tw    = FACE_TEMPLATE.shape[:2]
    locations = np.argwhere(result >= threshold)
    raw_boxes = [[col, row, tw, th, float(result[row, col])]
                 for (row, col) in locations]
    return _nms(raw_boxes, NMS_IOU_THRESH)


# ─────────────────────────────────────────────
# 5. EVALUATION
#    IDENTICAL to FDDB implementation — never change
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


def evaluation(all_detections, all_ground_truths):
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

            if best_iou >= IOU_THRESHOLD and best_gi >= 0:
                TP += 1
                matched_gt.add(best_gi)
                iou_scores.append(best_iou)
            else:
                FP += 1

        FN += len(gts) - len(matched_gt)

    precision = TP/(TP+FP) if (TP+FP) > 0 else 0.0
    recall    = TP/(TP+FN) if (TP+FN) > 0 else 0.0
    f1        = 2*precision*recall/(precision+recall) if (precision+recall) > 0 else 0.0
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
# Same structure as FDDB:
# Three runs: 300 / 600 / 845 images
# All from the fixed evaluation set (last 845)
# ─────────────────────────────────────────────
EVAL_RUNS = [300, 600, 845]


def run_single(lfw_dir, ground_truth, n_eval, run_label):
    print(f"\n{'='*50}")
    print(f"  Template Matching LFW — Run {run_label}: {n_eval} images")
    print(f"{'='*50}\n")

    # Get all eval items from ground truth
    all_items  = list(ground_truth.items())
    eval_items = all_items[:n_eval]

    all_detections    = []
    all_ground_truths = []
    processed         = 0
    total_time        = 0.0

    for rel_path, gt_boxes in tqdm(eval_items, desc=f"Run {run_label}"):
        img_path = os.path.join(lfw_dir, rel_path)
        if not os.path.exists(img_path):
            continue

        img_norm, sx, sy, _ = preprocessing(img_path)
        if img_norm is None:
            continue

        # GT boxes already in 256x256 space (generated at that size)
        t0   = time.perf_counter()
        dets = detection(img_norm)
        t1   = time.perf_counter()

        total_time += (t1 - t0)
        processed  += 1
        all_detections.append(dets)
        all_ground_truths.append(gt_boxes)

    fps     = processed / total_time if total_time > 0 else 0.0
    metrics = evaluation(all_detections, all_ground_truths)
    metrics["fps"] = round(fps, 2)

    print(f"\n  Results — Run {run_label} ({n_eval} images)")
    print(f"  {'─'*35}")
    for k, v in metrics.items():
        print(f"  {k:<12}: {v}")

    return metrics, all_detections, all_ground_truths, eval_items


# ─────────────────────────────────────────────
# 7. BAR CHART PER RUN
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

    bars = ax.bar(labels, values, color="#2C7BB6", width=0.55,
                  edgecolor="white", linewidth=1.2, zorder=3)

    for bar, raw in zip(bars, raws):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.015,
                f"{raw:.4f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color="#1a1a2e")

    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=12, color="#333")
    ax.set_title(
        f"Template Matching — LFW Evaluation Metrics\n"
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
# 8. COMBINED COMPARISON CHART
# ─────────────────────────────────────────────

def plot_combined(all_metrics, save_path="tm_lfw_combined.png"):
    metric_keys   = ["precision", "recall", "f1", "mean_iou", "mAP"]
    metric_labels = ["Precision", "Recall", "F1-Score", "Mean IoU", "mAP"]
    run_labels    = [f"Run {i+1} ({n} imgs)" for i, n in enumerate(EVAL_RUNS)]
    colors        = ["#2C7BB6", "#1A5276", "#85C1E9"]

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
        "Template Matching — LFW Comparison Across Evaluation Sizes",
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
# ─────────────────────────────────────────────

def visualize_samples(lfw_dir, eval_items,
                      all_detections, all_ground_truths,
                      run_label, n=6,
                      save_path="tm_lfw_samples.png"):
    indices = list(range(min(n, len(eval_items))))
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.patch.set_facecolor("#1a1a2e")
    axes = axes.flatten()

    for ax_i, idx in enumerate(indices):
        rel_path, _ = eval_items[idx]
        img_path = os.path.join(lfw_dir, rel_path)
        if not os.path.exists(img_path):
            axes[ax_i].axis("off"); continue

        img_norm, sx, sy, _ = preprocessing(img_path)
        if img_norm is None:
            axes[ax_i].axis("off"); continue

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

        # Detections — red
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
    fig.legend(handles=[
        Line2D([0],[0], color="#2ecc71", lw=2, label="Ground Truth"),
        Line2D([0],[0], color="#e74c3c", lw=2, label="Detection"),
    ], loc="lower center", ncol=2, frameon=False, fontsize=11,
       labelcolor="white", bbox_to_anchor=(0.5, -0.02))

    fig.suptitle(
        f"Template Matching — Sample Detections on LFW (Run {run_label})",
        color="white", fontsize=13, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.show()
    print(f"Samples saved -> {save_path}")


# ─────────────────────────────────────────────
# 10. RUN ALL 3 EVALUATIONS
# ─────────────────────────────────────────────

all_metrics = []

for run_idx, n_eval in enumerate(EVAL_RUNS):
    run_label = run_idx + 1

    metrics, all_dets, all_gts, eval_items = run_single(
        LFW_DIR, ground_truth, n_eval, run_label
    )
    all_metrics.append(metrics)

    plot_single_run(
        metrics, run_label, n_eval,
        save_path=f"tm_lfw_run{run_label}_metrics.png"
    )

    if run_label == 3:
        visualize_samples(
            LFW_DIR, eval_items, all_dets, all_gts,
            run_label=run_label,
            save_path="tm_lfw_run3_samples.png"
        )

plot_combined(all_metrics, save_path="tm_lfw_combined.png")

# Summary table
print("\n" + "="*55)
print("  TEMPLATE MATCHING LFW — SUMMARY ACROSS ALL RUNS")
print("="*55)
print(f"  {'Metric':<12} {'Run1 (300)':>12} {'Run2 (600)':>12} {'Run3 (845)':>12}")
print("  " + "─"*51)
for k in ["precision","recall","f1","mean_iou","mAP","fps"]:
    vals = [str(m[k]) for m in all_metrics]
    print(f"  {k:<12} {vals[0]:>12} {vals[1]:>12} {vals[2]:>12}")
print("="*55)