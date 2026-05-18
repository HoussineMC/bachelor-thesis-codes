# ============================================================
# Face Detection — SVM (HOG + SVM) on LFW
# Bachelor Thesis: Research and Implementation of Face Detection Algorithms
# Author: El Houssine El Ouardi
# Algorithm: Machine Learning — HOG + SVM
# Evaluation: 3 runs — 300 / 600 / 845 images (fixed eval set)
# Training:   first 2000 LFW images (never used in evaluation)
# ============================================================

# ─────────────────────────────────────────────
# CELL 1 — run this first:
# !pip install kagglehub opencv-python-headless matplotlib numpy tqdm scikit-learn mtcnn tensorflow -q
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
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import time
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


# ─────────────────────────────────────────────
# 1. DOWNLOAD DATASET
# ─────────────────────────────────────────────

path = kagglehub.dataset_download("jessicali9530/lfw-dataset")
print(f"Dataset path: {path}")

LFW_DIR = os.path.join(path, "lfw-deepfunneled", "lfw-deepfunneled")
if not os.path.exists(LFW_DIR):
    LFW_DIR = os.path.join(path, "lfw-deepfunneled")
print(f"Images directory: {LFW_DIR}")


# ─────────────────────────────────────────────
# 2. GROUND TRUTH
#    Reuses lfw_ground_truth.json generated
#    by Template Matching or SCS run.
#    If not found generates it again.
# ─────────────────────────────────────────────

GT_FILE = "lfw_ground_truth.json"

def generate_ground_truth(lfw_dir, gt_file, n_images=845):
    from mtcnn import MTCNN
    detector    = MTCNN()
    all_images  = sorted(glob(os.path.join(lfw_dir, "*", "*.jpg")))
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
    print(f"Ground truth saved: {len(ground_truth)} images")
    return ground_truth


if os.path.exists(GT_FILE):
    print(f"Loading existing ground truth from {GT_FILE}...")
    with open(GT_FILE, "r") as f:
        ground_truth = json.load(f)
    print(f"Loaded {len(ground_truth)} images.")
else:
    print("Generating ground truth (this takes a few minutes)...")
    ground_truth = generate_ground_truth(LFW_DIR, GT_FILE, n_images=845)


# ─────────────────────────────────────────────
# 3. PREPROCESSING
#    IDENTICAL to all algorithms — never change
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


# ─────────────────────────────────────────────
# 4. HOG FEATURE EXTRACTION
#    IDENTICAL to FDDB SVM implementation
# ─────────────────────────────────────────────

WINDOW_SIZE = (32, 32)

HOG_DESCRIPTOR = cv2.HOGDescriptor(
    WINDOW_SIZE,  # winSize
    (16, 16),     # blockSize
    (8, 8),       # blockStride
    (8, 8),       # cellSize
    9             # nbins
)


def extract_hog(patch):
    patch_resized = cv2.resize(patch, WINDOW_SIZE)
    patch_uint8   = (patch_resized * 255).astype(np.uint8)
    features      = HOG_DESCRIPTOR.compute(patch_uint8)
    return features.flatten()


# ─────────────────────────────────────────────
# 5. TRAINING DATA PREPARATION
#    Uses first 2000 LFW images for training
#    These images are NEVER used in evaluation
#    Same approach as FDDB SVM
# ─────────────────────────────────────────────

TRAIN_IMAGES  = 2000
NEG_PER_IMAGE = 5


def prepare_training_data(lfw_dir, ground_truth):
    """
    Build training data from LFW images.
    Positive samples: face patches from MTCNN GT on training images
    Negative samples: random non-face patches

    Uses first 2000 images — evaluation uses last 845.
    No overlap between training and evaluation sets.

    Since ground_truth only covers eval images, we run
    MTCNN on training images to get face locations.
    """
    from mtcnn import MTCNN
    detector = MTCNN()

    print(f"\nPreparing training data from {TRAIN_IMAGES} images...")

    all_images   = sorted(glob(os.path.join(lfw_dir, "*", "*.jpg")))
    train_images = all_images[:TRAIN_IMAGES]

    X, y = [], []

    for img_path in tqdm(train_images, desc="Building training set"):
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            continue

        # Resize to 256x256 — same as preprocessing
        img_resized = cv2.resize(img_bgr, IMG_SIZE)
        img_rgb     = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_gray    = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
        img_norm    = img_gray.astype(np.float32) / 255.0
        h, w        = img_norm.shape

        # Get face boxes using MTCNN at high confidence
        results  = detector.detect_faces(img_rgb)
        gt_boxes = []
        for r in results:
            if r["confidence"] >= 0.90:
                bx, by, bw, bh = r["box"]
                gt_boxes.append([max(0,bx), max(0,by), max(1,bw), max(1,bh)])

        # Positive samples — face patches
        for (bx, by, bw, bh) in gt_boxes:
            x1 = max(0, bx);      y1 = max(0, by)
            x2 = min(w, bx+bw);   y2 = min(h, by+bh)
            if x2-x1 < 8 or y2-y1 < 8:
                continue
            patch = img_norm[y1:y2, x1:x2]
            X.append(extract_hog(patch))
            y.append(1)

        # Negative samples — random non-face patches
        neg_count = 0
        attempts  = 0
        while neg_count < NEG_PER_IMAGE and attempts < 50:
            attempts += 1
            rx = np.random.randint(0, max(1, w - WINDOW_SIZE[0]))
            ry = np.random.randint(0, max(1, h - WINDOW_SIZE[1]))
            rw, rh = WINDOW_SIZE

            overlap = False
            for (bx, by, bw, bh) in gt_boxes:
                ix1 = max(rx, bx);        iy1 = max(ry, by)
                ix2 = min(rx+rw, bx+bw);  iy2 = min(ry+rh, by+bh)
                if max(0, ix2-ix1) * max(0, iy2-iy1) > 0:
                    overlap = True
                    break

            if not overlap:
                patch = img_norm[ry:ry+rh, rx:rx+rw]
                X.append(extract_hog(patch))
                y.append(-1)
                neg_count += 1

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    n_pos = int(np.sum(y ==  1))
    n_neg = int(np.sum(y == -1))
    print(f"Training set: {n_pos} face patches, {n_neg} non-face patches")
    return X, y


# ─────────────────────────────────────────────
# 6. SVM TRAINING
#    IDENTICAL to FDDB SVM implementation
# ─────────────────────────────────────────────

def train_svm(X, y):
    print("\nTraining SVM...")
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm",    SVC(kernel="rbf", C=1.0, gamma="scale",
                       probability=True, class_weight="balanced"))
    ])
    model.fit(X, y)
    print("SVM training complete.")
    return model


# ─────────────────────────────────────────────
# 7. SVM DETECTION
#    IDENTICAL to FDDB SVM implementation
#    Same stride, same threshold, same NMS
# ─────────────────────────────────────────────

STRIDE         = 16
CONF_THRESH    = 0.55
NMS_IOU_THRESH = 0.3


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


def detection(img_norm, model):
    h, w   = img_norm.shape
    ww, wh = WINDOW_SIZE
    positions    = []
    patches_list = []

    for y in range(0, h - wh, STRIDE):
        for x in range(0, w - ww, STRIDE):
            patch = img_norm[y:y+wh, x:x+ww]
            positions.append((x, y))
            patches_list.append(extract_hog(patch))

    if not patches_list:
        return []

    patches_arr = np.array(patches_list, dtype=np.float32)
    probs       = model.predict_proba(patches_arr)
    face_probs  = probs[:, 1]

    raw_boxes = []
    for (x, y), conf in zip(positions, face_probs):
        if conf >= CONF_THRESH:
            raw_boxes.append([x, y, ww, wh, float(conf)])

    return _nms(raw_boxes, NMS_IOU_THRESH)


# ─────────────────────────────────────────────
# 8. EVALUATION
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
# 9. SINGLE RUN PIPELINE
# ─────────────────────────────────────────────

# ── Split ────────────────────────────────────
# Training : first 2000 LFW images
# Evaluation: last 845 LFW images (fixed)
# Three runs: 300 / 600 / 845 of those 845
# Same split as FDDB SVM — fair comparison
# ─────────────────────────────────────────────
EVAL_RUNS = [300, 600, 845]


def run_single(lfw_dir, ground_truth, model, n_eval, run_label):
    print(f"\n{'='*50}")
    print(f"  SVM LFW — Run {run_label}: {n_eval} images")
    print(f"{'='*50}\n")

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

        t0   = time.perf_counter()
        dets = detection(img_norm, model)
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
# 10. BAR CHART PER RUN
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

    bars = ax.bar(labels, values, color="#6A0572", width=0.55,
                  edgecolor="white", linewidth=1.2, zorder=3)

    for bar, raw in zip(bars, raws):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.015,
                f"{raw:.4f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color="#1a1a2e")

    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=12, color="#333")
    ax.set_title(
        f"SVM — LFW Evaluation Metrics\n"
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
# 11. COMBINED COMPARISON CHART
# ─────────────────────────────────────────────

def plot_combined(all_metrics, save_path="svm_lfw_combined.png"):
    metric_keys   = ["precision", "recall", "f1", "mean_iou", "mAP"]
    metric_labels = ["Precision", "Recall", "F1-Score", "Mean IoU", "mAP"]
    run_labels    = [f"Run {i+1} ({n} imgs)" for i, n in enumerate(EVAL_RUNS)]
    colors        = ["#6A0572", "#9B59B6", "#D7BDE2"]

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
        "SVM — LFW Comparison Across Evaluation Sizes",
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
# 12. SAMPLE VISUALISATION (Run 3 only)
# ─────────────────────────────────────────────

def visualize_samples(lfw_dir, eval_items,
                      all_detections, all_ground_truths,
                      run_label, n=6,
                      save_path="svm_lfw_samples.png"):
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
    fig.legend(handles=[
        Line2D([0],[0], color="#2ecc71", lw=2, label="Ground Truth"),
        Line2D([0],[0], color="#e74c3c", lw=2, label="Detection"),
    ], loc="lower center", ncol=2, frameon=False, fontsize=11,
       labelcolor="white", bbox_to_anchor=(0.5, -0.02))

    fig.suptitle(
        f"SVM — Sample Detections on LFW (Run {run_label})",
        color="white", fontsize=13, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.show()
    print(f"Samples saved -> {save_path}")


# ─────────────────────────────────────────────
# 13. ENTRY POINT
# ─────────────────────────────────────────────

# Step 1 — Train SVM on first 2000 LFW images
X_train, y_train = prepare_training_data(LFW_DIR, ground_truth)
model            = train_svm(X_train, y_train)

# Step 2 — Run 3 evaluations
all_metrics = []

for run_idx, n_eval in enumerate(EVAL_RUNS):
    run_label = run_idx + 1

    metrics, all_dets, all_gts, eval_items = run_single(
        LFW_DIR, ground_truth, model, n_eval, run_label
    )
    all_metrics.append(metrics)

    plot_single_run(
        metrics, run_label, n_eval,
        save_path=f"svm_lfw_run{run_label}_metrics.png"
    )

    if run_label == 3:
        visualize_samples(
            LFW_DIR, eval_items, all_dets, all_gts,
            run_label=run_label,
            save_path="svm_lfw_run3_samples.png"
        )

plot_combined(all_metrics, save_path="svm_lfw_combined.png")

# Summary table
print("\n" + "="*55)
print("  SVM LFW — SUMMARY ACROSS ALL RUNS")
print("="*55)
print(f"  {'Metric':<12} {'Run1 (300)':>12} {'Run2 (600)':>12} {'Run3 (845)':>12}")
print("  " + "─"*51)
for k in ["precision","recall","f1","mean_iou","mAP","fps"]:
    vals = [str(m[k]) for m in all_metrics]
    print(f"  {k:<12} {vals[0]:>12} {vals[1]:>12} {vals[2]:>12}")
print("="*55)