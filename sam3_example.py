#!/usr/bin/env python3
"""SAM 3.1 example: automatic segmentation via grid-of-points (no prompt)."""
import os
import numpy as np
import cv2
import torch
from PIL import Image

import sam3 as _sam3_pkg
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

BPE_PATH = os.path.join(os.path.dirname(_sam3_pkg.__file__), "assets", "bpe_simple_vocab_16e6.txt.gz")

# --- Config ---
IMAGE_PATH = "switch_occluded.png"
GRID_SIZE = 16        # NxN grid of sample points
SCORE_THRESHOLD = 0.5 # discard low-confidence masks
IOU_THRESHOLD = 0.7   # suppress duplicate masks

def mask_iou(a, b):
    inter = (a & b).sum()
    union = (a | b).sum()
    return inter / union if union > 0 else 0.0

def nms_masks(masks, scores, iou_threshold):
    """Simple greedy NMS over binary masks."""
    order = np.argsort(scores)[::-1]
    keep = []
    suppressed = set()
    for i in order:
        if i in suppressed:
            continue
        keep.append(i)
        for j in order:
            if j != i and j not in suppressed:
                if mask_iou(masks[i], masks[j]) > iou_threshold:
                    suppressed.add(j)
    return keep

print("Loading SAM 3.1...")
model = build_sam3_image_model(
    bpe_path=BPE_PATH,
    device="cuda",
    enable_inst_interactivity=True,
)
processor = Sam3Processor(model)

pil_image = Image.open(IMAGE_PATH).convert("RGB")
W, H = pil_image.size
print(f"Image: {W}x{H}, grid: {GRID_SIZE}x{GRID_SIZE} = {GRID_SIZE**2} points")

# Build grid of (x, y) points
xs = np.linspace(W / (GRID_SIZE + 1), W * GRID_SIZE / (GRID_SIZE + 1), GRID_SIZE)
ys = np.linspace(H / (GRID_SIZE + 1), H * GRID_SIZE / (GRID_SIZE + 1), GRID_SIZE)
grid_points = np.array([[x, y] for y in ys for x in xs])  # (N*N, 2)

# predict_inst_batch: list entry per image, shape (B, 1, 2) for B points
N = len(grid_points)
pts_batch = [grid_points.reshape(N, 1, 2)]          # [(N, 1, 2)]
labels_batch = [np.ones((N, 1), dtype=np.int32)]    # [(N, 1)]

with torch.autocast("cuda", dtype=torch.bfloat16):
    inference_state = processor.set_image_batch([pil_image])
    masks_batch, scores_batch, _ = model.predict_inst_batch(
        inference_state,
        pts_batch,
        labels_batch,
        box_batch=None,
        multimask_output=True,
    )

# masks_batch[0]: (N, 3, H, W), scores_batch[0]: (N, 3)
masks_all_pts = masks_batch[0]   # (N, 3, H, W)
scores_all_pts = scores_batch[0] # (N, 3)

# Pick the best mask per point, filter by score
all_masks = []
all_scores = []
for i in range(N):
    best = np.argmax(scores_all_pts[i])
    score = scores_all_pts[i][best]
    if score >= SCORE_THRESHOLD:
        all_masks.append(masks_all_pts[i][best].astype(bool))
        all_scores.append(float(score))

print(f"Candidates after score filter: {len(all_masks)}")

# Suppress duplicates
if all_masks:
    keep = nms_masks(all_masks, all_scores, IOU_THRESHOLD)
    all_masks = [all_masks[i] for i in keep]
    all_scores = [all_scores[i] for i in keep]

print(f"Masks after NMS: {len(all_masks)}")

# Render
cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
overlay = cv_image.copy().astype(np.float32)
# Sort largest-first so smaller masks render on top
order = np.argsort([m.sum() for m in all_masks])[::-1]
for i in order:
    color = np.random.randint(0, 255, size=3).astype(np.float32)
    overlay[all_masks[i]] = overlay[all_masks[i]] * 0.4 + color * 0.6

output_path = "sam3_out.jpg"
cv2.imwrite(output_path, overlay.astype(np.uint8))
print(f"Saved to {output_path}")
