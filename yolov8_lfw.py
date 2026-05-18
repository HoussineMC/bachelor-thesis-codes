# ============================================================
# Face Detection — YOLOv8 on LFW
# Bachelor Thesis: Research and Implementation of Face Detection Algorithms
# Author: El Houssine El Ouardi
# Algorithm: Deep Learning — You Only Look Once (YOLOv8)
# Evaluation: 3 runs — 300 / 600 / 845 images (fixed eval set)
# ============================================================

# ── STEP 1: install packages ──────────────────────────────
import subprocess, sys

for pkg in ["ultralytics", "mtcnn", "tensorflow"]:
    subprocess.run([sys.executable, "-m", "pip", "install", pkg, "-q"],
                   capture_output=True)

# ── STEP 2: imports ───────────────────────────────────────
import os, cv2, json, time, warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from glob import glob
from tqdm import tqdm
from ultralytics import YOLO

warnings.filterwarnings("ignore")
os.environ["YOLO_VERBOSE"]        = "False"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ── STEP 3: find a writable directory ─────────────────────
def find_writable_dir():
    candidates = [
        "/tmp",
        os.getcwd(),
        os.path.expanduser("~"),
    ]
    for d in candidates:
        try:
            test = os.path.join(d, "_write_test.tmp")
            with open(test, "w") as f:
                f.write("ok")
            os.remove(test)
            return d
        except Exception:
            continue
    return os.getcwd()

WORK_DIR = find_writable_dir()
GT_FILE  = os.path.join(WORK_DIR, "lfw_ground_truth.json")
print(f"Working directory : {WORK_DIR}")
print(f"GT file will be   : {GT_FILE}")


# ─────────────────────────────────────────────
# 1. DOWNLOAD DATASET
# ─────────────────────────────────────────────

import kagglehub
path = kagglehub.dataset_download("jessicali9530/lfw-dataset")
print(f"Dataset path: {path}")

# Find images directory
LFW_DIR = os.path.join(path, "lfw-deepfunneled", "lfw-deepfunneled")
if not os.path.exists(LFW_DIR):
    LFW_DIR = os.path.join(path, "lfw-deepfunneled")
if not os.path.exists(LFW_DIR):
    LFW_DIR = path
print(f"Images directory: {LFW_DIR}")

# Verify images exist
sample_images = glob(os.path.join(LFW_DIR, "*", "*.jpg"))
if not sample_images:
    sample_images = glob(os.path.join(LFW_DIR, "*.jpg"))
print(f"Total images found: {len(sample_images)}")


# ─────────────────────────────────────────────
# 2. PREPROCESSING — identical to all algorithms
# ─────────────────────────────────────────────

IMG_SIZE = (256, 256)

def preprocessing(image_path):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        return None, None, None, None
    orig_h, orig_w = img_bgr.shape[:2]
    img_resized    = cv2.resize(img_bgr, IMG_SIZE)
    img_gray       = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    img_norm       = img_gray.astype(np.float32) / 255.0
    return img_norm, IMG_SIZE[0]/orig_w, IMG_SIZE[1]/orig_h, (orig_h, orig_w)


# ─────────────────────────────────────────────
# 3. GROUND TRUTH
#    Generates using MTCNN at confidence 0.90
#    Saves to writable directory
#    Loads if already exists
# ─────────────────────────────────────────────

def generate_ground_truth(lfw_dir, gt_file, all_images, n_images=845):
    from mtcnn import MTCNN
    detector     = MTCNN()
    eval_images  = all_images[-n_images:]
    ground_truth = {}

    for img_path in tqdm(eval_images, desc="Generating GT"):
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            continue
        img_resized = cv2.resize(img_bgr, IMG_SIZE)
        img_rgb     = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        results     = detector.detect_faces(img_rgb)
        boxes = []
        for r in results:
            if r["confidence"] >= 0.90:
                x, y, w, h = r["box"]
                boxes.append([max(0,x), max(0,y), max(1,w), max(1,h)])
        rel_path = os.path.relpath(img_path, lfw_dir)
        ground_truth[rel_path] = boxes

    # Save to writable dir
    with open(gt_file, "w") as f:
        json.dump(ground_truth, f)

    n_with = sum(1 for v in ground_truth.values() if v)
    print(f"GT saved: {len(ground_truth)} images, {n_with} with faces")
    return ground_truth


# Get all images sorted
all_images = sorted(glob(os.path.join(LFW_DIR, "*", "*.jpg")))
if not all_images:
    all_images = sorted(glob(os.path.join(LFW_DIR, "*.jpg")))
print(f"All images: {len(all_images)}")

# Load or generate GT
if os.path.exists(GT_FILE):
    print(f"Loading GT from {GT_FILE}...")
    with open(GT_FILE, "r") as f:
        ground_truth = json.load(f)
    print(f"Loaded {len(ground_truth)} images.")
else:
    print("Generating GT (takes a few minutes)...")
    ground_truth = generate_ground_truth(LFW_DIR, GT_FILE, all_images, n_images=845)


# ─────────────────────────────────────────────
# 4. LOAD YOLO MODEL
# ─────────────────────────────────────────────

print("\nLoading YOLOv8 model...")
model = YOLO("yolov8n.pt")
print("YOLOv8 ready.")


# ─────────────────────────────────────────────
# 5. DETECTION — identical to FDDB YOLOv8
# ─────────────────────────────────────────────

CONF_THRESH    = 0.55
NMS_IOU_THRESH = 0.3


def _nms(boxes_scores):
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
            if (inter/union if union > 0 else 0) < NMS_IOU_THRESH:
                remaining.append(b)
        boxes_scores = remaining
    return kept


def detection(image_path):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        return []
    img_resized = cv2.resize(img_bgr, IMG_SIZE)

    results = model.predict(
        img_resized,
        conf=CONF_THRESH,
        iou=NMS_IOU_THRESH,
        classes=[0],
        verbose=False,
        imgsz=256
    )

    raw_boxes = []
    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            raw_boxes.append([
                max(0, int(x1)), max(0, int(y1)),
                max(1, int(x2-x1)), max(1, int(y2-y1)),
                conf
            ])

    return _nms(raw_boxes)


# ─────────────────────────────────────────────
# 6. EVALUATION — identical to all algorithms
# ─────────────────────────────────────────────

IOU_THRESHOLD = 0.5


def _iou(boxA, boxB):
    ax1,ay1 = boxA[0],boxA[1]; ax2,ay2 = ax1+boxA[2],ay1+boxA[3]
    bx1,by1 = boxB[0],boxB[1]; bx2,by2 = bx1+boxB[2],by1+boxB[3]
    ix1,iy1 = max(ax1,bx1), max(ay1,by1)
    ix2,iy2 = min(ax2,bx2), min(ay2,by2)
    inter   = max(0,ix2-ix1)*max(0,iy2-iy1)
    union   = (ax2-ax1)*(ay2-ay1)+(bx2-bx1)*(by2-by1)-inter
    return inter/union if union > 0 else 0.0


def evaluation(all_dets, all_gts):
    TP=FP=FN=0
    iou_scores=[]
    for dets, gts in zip(all_dets, all_gts):
        matched = set()
        for det in sorted(dets, key=lambda d: d[4], reverse=True):
            best_iou, best_gi = 0, -1
            for gi, gt in enumerate(gts):
                if gi in matched: continue
                v = _iou(det[:4], gt)
                if v > best_iou:
                    best_iou, best_gi = v, gi
            if best_iou >= IOU_THRESHOLD and best_gi >= 0:
                TP+=1; matched.add(best_gi); iou_scores.append(best_iou)
            else:
                FP+=1
        FN += len(gts)-len(matched)

    p = TP/(TP+FP) if (TP+FP)>0 else 0.0
    r = TP/(TP+FN) if (TP+FN)>0 else 0.0
    f = 2*p*r/(p+r) if (p+r)>0 else 0.0
    m = float(np.mean(iou_scores)) if iou_scores else 0.0
    return {
        "precision": round(p,4), "recall": round(r,4),
        "f1":        round(f,4), "mean_iou": round(m,4),
        "mAP":       round(p*r,4),
    }


# ─────────────────────────────────────────────
# 7. PIPELINE
# ─────────────────────────────────────────────

EVAL_RUNS = [300, 600, 845]


def run_single(lfw_dir, ground_truth, n_eval, run_label):
    print(f"\n{'='*50}")
    print(f"  YOLOv8 LFW — Run {run_label}: {n_eval} images")
    print(f"{'='*50}")

    items      = list(ground_truth.items())[:n_eval]
    all_dets   = []
    all_gts    = []
    processed  = 0
    total_time = 0.0

    for rel_path, gt_boxes in tqdm(items, desc=f"Run {run_label}"):
        img_path = os.path.join(lfw_dir, rel_path)
        if not os.path.exists(img_path):
            continue
        img_norm, *_ = preprocessing(img_path)
        if img_norm is None:
            continue

        t0   = time.perf_counter()
        dets = detection(img_path)
        t1   = time.perf_counter()

        total_time += t1-t0
        processed  += 1
        all_dets.append(dets)
        all_gts.append(gt_boxes)

    fps     = processed/total_time if total_time > 0 else 0.0
    metrics = evaluation(all_dets, all_gts)
    metrics["fps"] = round(fps, 2)

    print(f"\n  Results — Run {run_label} ({n_eval} images)")
    for k, v in metrics.items():
        print(f"  {k:<12}: {v}")

    return metrics, all_dets, all_gts, items


# ─────────────────────────────────────────────
# 8. BAR CHART
# ─────────────────────────────────────────────

def plot_single_run(metrics, run_label, n_eval, save_path=None):
    raw_fps  = metrics["fps"]
    fps_norm = min(raw_fps/30.0, 1.0)
    labels   = ["Precision","Recall","F1-Score","Mean IoU","mAP","FPS (norm.)"]
    values   = [metrics["precision"],metrics["recall"],metrics["f1"],
                metrics["mean_iou"], metrics["mAP"],   fps_norm]
    raws     = [metrics["precision"],metrics["recall"],metrics["f1"],
                metrics["mean_iou"], metrics["mAP"],   raw_fps]

    fig, ax = plt.subplots(figsize=(10,5))
    fig.patch.set_facecolor("#F8F9FA"); ax.set_facecolor("#F8F9FA")
    bars = ax.bar(labels, values, color="#F39C12", width=0.55,
                  edgecolor="white", linewidth=1.2, zorder=3)
    for bar, raw in zip(bars, raws):
        h = bar.get_height()
        ax.text(bar.get_x()+bar.get_width()/2, h+0.015,
                f"{raw:.4f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color="#1a1a2e")
    ax.set_ylim(0,1.15)
    ax.set_ylabel("Score", fontsize=12, color="#333")
    ax.set_title(f"YOLOv8 — LFW Evaluation Metrics\nRun {run_label}: {n_eval} images",
                 fontsize=13, fontweight="bold", pad=14, color="#1a1a2e")
    ax.tick_params(axis="x", labelsize=11, colors="#333")
    ax.tick_params(axis="y", labelsize=10, colors="#888")
    ax.yaxis.grid(True, linestyle="--", alpha=0.6, color="#ccc", zorder=0)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.spines["bottom"].set_color("#ccc")
    ax.text(0.99,0.02, f"FPS normalised to 30 FPS max  |  Raw FPS = {raw_fps:.2f}",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, color="#888", style="italic")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Chart saved -> {save_path}")
    plt.show()


# ─────────────────────────────────────────────
# 9. COMBINED CHART
# ─────────────────────────────────────────────

def plot_combined(all_metrics):
    mk = ["precision","recall","f1","mean_iou","mAP"]
    ml = ["Precision","Recall","F1-Score","Mean IoU","mAP"]
    rl = [f"Run {i+1} ({n} imgs)" for i,n in enumerate(EVAL_RUNS)]
    cl = ["#F39C12","#E67E22","#FAD7A0"]
    x  = np.arange(len(mk)); w = 0.25

    fig, ax = plt.subplots(figsize=(12,5))
    fig.patch.set_facecolor("#F8F9FA"); ax.set_facecolor("#F8F9FA")
    for i,(m,l,c) in enumerate(zip(all_metrics,rl,cl)):
        vals = [m[k] for k in mk]
        bars = ax.bar(x+i*w, vals, w, label=l, color=c,
                      edgecolor="white", linewidth=0.8, zorder=3)
        for bar,v in zip(bars,vals):
            ax.text(bar.get_x()+bar.get_width()/2,
                    bar.get_height()+0.004, f"{v:.4f}",
                    ha="center", va="bottom", fontsize=7, color="#1a1a2e")

    ax.set_xticks(x+w); ax.set_xticklabels(ml, fontsize=11)
    ax.set_ylim(0, max(max(m[k] for k in mk for m in all_metrics)*1.5, 0.05))
    ax.set_ylabel("Score", fontsize=12, color="#333")
    ax.set_title("YOLOv8 — LFW Comparison Across Evaluation Sizes",
                 fontsize=13, fontweight="bold", pad=14, color="#1a1a2e")
    ax.legend(fontsize=10, frameon=False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.6, color="#ccc", zorder=0)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.spines["bottom"].set_color("#ccc")
    plt.tight_layout()
    save = os.path.join(WORK_DIR, "yolo_lfw_combined.png")
    plt.savefig(save, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Combined chart saved -> {save}")


# ─────────────────────────────────────────────
# 10. SAMPLE VISUALISATION
# ─────────────────────────────────────────────

def visualize_samples(lfw_dir, items, all_dets, all_gts, run_label, n=6):
    indices = list(range(min(n, len(items))))
    fig, axes = plt.subplots(2,3,figsize=(14,9))
    fig.patch.set_facecolor("#1a1a2e"); axes=axes.flatten()

    for ax_i, idx in enumerate(indices):
        rel_path, _ = items[idx]
        img_path = os.path.join(lfw_dir, rel_path)
        if not os.path.exists(img_path):
            axes[ax_i].axis("off"); continue
        img_norm, *_ = preprocessing(img_path)
        if img_norm is None:
            axes[ax_i].axis("off"); continue

        ax = axes[ax_i]
        ax.imshow(img_norm, cmap="gray", vmin=0, vmax=1)
        ax.set_facecolor("#1a1a2e")
        ax.tick_params(left=False,bottom=False,labelleft=False,labelbottom=False)
        for spine in ax.spines.values(): spine.set_edgecolor("#333")

        for (x,y,w,h) in all_gts[idx]:
            ax.add_patch(patches.Rectangle((x,y),w,h,
                         linewidth=1.5,edgecolor="#2ecc71",facecolor="none"))
        for det in all_dets[idx]:
            x,y,w,h,conf = det
            ax.add_patch(patches.Rectangle((x,y),w,h,
                         linewidth=1.5,edgecolor="#e74c3c",facecolor="none"))
            ax.text(x,y-3,f"{conf:.2f}",color="#e74c3c",fontsize=7,fontweight="bold")

        ax.set_title(f"Sample {idx+1}", color="white", fontsize=9, pad=4)

    from matplotlib.lines import Line2D
    fig.legend(handles=[
        Line2D([0],[0],color="#2ecc71",lw=2,label="Ground Truth"),
        Line2D([0],[0],color="#e74c3c",lw=2,label="Detection"),
    ], loc="lower center", ncol=2, frameon=False, fontsize=11,
       labelcolor="white", bbox_to_anchor=(0.5,-0.02))
    fig.suptitle(f"YOLOv8 — Sample Detections on LFW (Run {run_label})",
                 color="white", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    save = os.path.join(WORK_DIR, "yolo_lfw_run3_samples.png")
    plt.savefig(save, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()
    print(f"Samples saved -> {save}")


# ─────────────────────────────────────────────
# 11. RUN EVERYTHING
# ─────────────────────────────────────────────

all_metrics = []

for run_idx, n_eval in enumerate(EVAL_RUNS):
    run_label = run_idx + 1
    metrics, all_dets, all_gts, items = run_single(
        LFW_DIR, ground_truth, n_eval, run_label
    )
    all_metrics.append(metrics)
    save = os.path.join(WORK_DIR, f"yolo_lfw_run{run_label}_metrics.png")
    plot_single_run(metrics, run_label, n_eval, save_path=save)
    if run_label == 3:
        visualize_samples(LFW_DIR, items, all_dets, all_gts, run_label)

plot_combined(all_metrics)

print("\n" + "="*55)
print("  YOLOv8 LFW — SUMMARY")
print("="*55)
print(f"  {'Metric':<12} {'Run1 (300)':>12} {'Run2 (600)':>12} {'Run3 (845)':>12}")
print("  " + "─"*51)
for k in ["precision","recall","f1","mean_iou","mAP","fps"]:
    vals = [str(m[k]) for m in all_metrics]
    print(f"  {k:<12} {vals[0]:>12} {vals[1]:>12} {vals[2]:>12}")
print("="*55)