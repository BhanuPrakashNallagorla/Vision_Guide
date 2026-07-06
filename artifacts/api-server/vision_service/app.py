"""
Wayfinder vision service.

Flask backend that accepts a single camera frame, runs object detection
(YOLO) and metric depth estimation (Depth Anything V2), and returns one
short spoken sentence describing the closest/most relevant object.

It also returns extra debug/visualization data (full detection list, a
walkable/blocked path overlay computed from SegFormer semantic
segmentation, and a suggested walking direction) for the frontend to draw
on a canvas. None of this changes the core detection/depth/speech logic
above — it is purely additive.

For speed on CPU, inference (YOLO, depth, segmentation) runs on a
downscaled copy of the frame; detection boxes and the path target are
scaled back up to the original frame's coordinate space before being
returned, so the frontend can draw them directly onto the full-resolution
captured frame.

Scope is intentionally narrow: no OCR, no tracking across frames.
"""

import base64
import io
import os
import logging

import cv2
import numpy as np
import torch
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("vision_service")

app = Flask(__name__)
CORS(app)

CONFIDENCE_THRESHOLD = 0.45
LEFT_FRACTION = 1 / 3
RIGHT_FRACTION = 2 / 3

# Downscale frames before running any model, for speed on CPU. Aspect ratio
# is preserved; frames already at or below this height are left untouched.
INFERENCE_MAX_HEIGHT = 480

# Path-finding tuning.
WALKABLE_LABELS = {"road", "sidewalk"}
BLOCKING_LABELS = {"wall", "building", "fence"}
BLOCK_DISTANCE_M = 3.0
MIN_OPEN_REGION_PIXELS = 400
# How far above a floor pixel (as a fraction of frame height) to look for a
# wall/building/fence pixel before hard-blocking that column. This catches a
# wall or pillar directly ahead even when the floor right in front of it is
# still classified as walkable.
WALL_COLUMN_CHECK_FRACTION = 0.35

logger.info("Loading YOLO26n model...")
from ultralytics import YOLO  # noqa: E402  (import after logging setup)

yolo_model = YOLO("yolo26n.pt")
logger.info("YOLO26n model loaded.")

logger.info("Loading Depth Anything V2 (metric, small) model...")
from transformers import pipeline  # noqa: E402

depth_pipe = pipeline(
    task="depth-estimation",
    model="depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
    device=-1,  # CPU
)
logger.info("Depth Anything V2 model loaded.")

logger.info("Loading SegFormer (b0, Cityscapes) semantic segmentation model...")
segmentation_pipe = pipeline(
    task="image-segmentation",
    model="nvidia/segformer-b0-finetuned-cityscapes-1024-1024",
    device=-1,  # CPU
)
logger.info("SegFormer model loaded. Vision service ready.")


def direction_word(center_x: float, image_width: int) -> str:
    fraction = center_x / image_width
    if fraction < LEFT_FRACTION:
        return "left"
    if fraction > RIGHT_FRACTION:
        return "right"
    return "ahead"


def describe_direction(center_x: float, image_width: int) -> str:
    word = direction_word(center_x, image_width)
    return {"left": "to your left", "right": "to your right", "ahead": "ahead"}[word]


def format_distance(meters: float) -> str:
    if meters < 10:
        rounded = round(meters * 2) / 2  # nearest 0.5m
        if rounded == int(rounded):
            rounded = int(rounded)
        return f"{rounded} meter{'s' if rounded != 1 else ''}"
    rounded = round(meters)
    return f"{rounded} meters"


def resize_for_inference(image: Image.Image):
    """Downscale to INFERENCE_MAX_HEIGHT (preserving aspect ratio) for speed.

    Returns (resized_image, scale) where scale = resized_height / original_height.
    A scale of 1.0 means no resize happened.
    """
    width, height = image.size
    if height <= INFERENCE_MAX_HEIGHT:
        return image, 1.0
    scale = INFERENCE_MAX_HEIGHT / height
    new_size = (max(1, round(width * scale)), INFERENCE_MAX_HEIGHT)
    resized = image.resize(new_size, Image.BILINEAR)
    return resized, scale


def compute_walkable_and_blocking_masks(image: Image.Image, width: int, height: int):
    """Run SegFormer semantic segmentation once and return two boolean masks:
    walkable_mask (road/sidewalk) and blocking_mask (wall/building/fence)."""
    seg_results = segmentation_pipe(image)
    walkable_mask = np.zeros((height, width), dtype=bool)
    blocking_mask = np.zeros((height, width), dtype=bool)
    for result in seg_results:
        label = result.get("label", "")
        if label not in WALKABLE_LABELS and label not in BLOCKING_LABELS:
            continue
        mask_img = result["mask"]
        if mask_img.size != (width, height):
            mask_img = mask_img.resize((width, height))
        mask_arr = np.array(mask_img) > 127
        if label in WALKABLE_LABELS:
            walkable_mask |= mask_arr
        else:
            blocking_mask |= mask_arr

    # A wall/building/fence pixel is never walkable, even if it was also
    # (mis)classified as floor by an overlapping mask.
    walkable_mask &= ~blocking_mask
    return walkable_mask, blocking_mask


def compute_path(
    walkable_mask: np.ndarray,
    blocking_mask: np.ndarray,
    candidates: list,
    width: int,
    height: int,
):
    """Carve obstacles (nearby detections and wall/building/fence columns)
    out of the walkable mask and find the largest open region in the lower
    half of the frame, plus a suggested direction."""
    distance_blocked_mask = np.zeros((height, width), dtype=bool)
    for c in candidates:
        if c["distance_m"] >= BLOCK_DISTANCE_M:
            continue
        x1, y1, x2, y2 = c["box_int"]
        obstacle_region = walkable_mask[y1:y2, x1:x2]
        distance_blocked_mask[y1:y2, x1:x2] |= obstacle_region

    # Hard-block any floor pixel that has a wall/building/fence pixel within
    # a vertical column above it (not just directly on it), so a wall or
    # pillar ahead is caught even when the floor right in front of it reads
    # as walkable.
    column_height = max(1, int(round(height * WALL_COLUMN_CHECK_FRACTION)))
    kernel = np.ones((column_height, 1), np.uint8)
    wall_shadow_mask = cv2.dilate(
        blocking_mask.astype(np.uint8), kernel, anchor=(0, column_height - 1)
    ).astype(bool)
    wall_blocked_mask = walkable_mask & wall_shadow_mask

    blocked_mask = distance_blocked_mask | wall_blocked_mask
    open_mask = walkable_mask & ~blocked_mask

    lower_start = height // 2
    region_mask = np.zeros((height, width), dtype=np.uint8)
    region_mask[lower_start:, :] = open_mask[lower_start:, :].astype(np.uint8)

    best_label = None
    best_area = 0
    centroids = None
    if region_mask.any():
        num_labels, _labels_im, stats, centroids = cv2.connectedComponentsWithStats(
            region_mask, connectivity=8
        )
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area > best_area:
                best_area = area
                best_label = lbl

    path_found = best_label is not None and best_area >= MIN_OPEN_REGION_PIXELS
    target = None
    direction = None
    if path_found:
        cx, cy = centroids[best_label]
        target = {"x": float(cx), "y": float(cy)}
        direction = direction_word(cx, width)

    overlay = np.zeros((height, width, 4), dtype=np.uint8)
    overlay[open_mask] = [0, 200, 0, 90]
    overlay[blocked_mask] = [220, 0, 0, 120]
    overlay_img = Image.fromarray(overlay, mode="RGBA")
    buf = io.BytesIO()
    overlay_img.save(buf, format="PNG")
    overlay_png = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    return {
        "overlay_png": overlay_png,
        "found": path_found,
        "target": target,
        "direction": direction,
    }


@app.route("/api/vision/healthz", methods=["GET"])
def healthz():
    return jsonify({"status": "ok"})


@app.route("/api/vision/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "missing 'image' file in request"}), 400

    file = request.files["image"]
    try:
        original_image = Image.open(io.BytesIO(file.read())).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to decode uploaded image")
        return jsonify({"error": f"invalid image: {exc}"}), 400

    orig_width, orig_height = original_image.size
    image, scale = resize_for_inference(original_image)
    width, height = image.size

    yolo_results = yolo_model.predict(
        source=image,
        conf=CONFIDENCE_THRESHOLD,
        verbose=False,
    )[0]

    depth_output = depth_pipe(image)
    predicted_depth = depth_output["predicted_depth"]  # metric depth, meters
    if predicted_depth.dim() == 2:
        predicted_depth = predicted_depth.unsqueeze(0).unsqueeze(0)
    elif predicted_depth.dim() == 3:
        predicted_depth = predicted_depth.unsqueeze(0)

    depth_map = torch.nn.functional.interpolate(
        predicted_depth,
        size=(height, width),
        mode="bicubic",
        align_corners=False,
    ).squeeze().cpu().numpy()

    candidates = []
    names = yolo_results.names
    for box in yolo_results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else names[cls_id]

        xi1, yi1 = max(int(x1), 0), max(int(y1), 0)
        xi2, yi2 = min(int(x2), width), min(int(y2), height)
        if xi2 <= xi1 or yi2 <= yi1:
            continue

        region = depth_map[yi1:yi2, xi1:xi2]
        region = region[np.isfinite(region)]
        if region.size == 0:
            continue
        median_depth = float(np.median(region))
        if median_depth <= 0:
            continue

        candidates.append(
            {
                "label": label,
                "confidence": conf,
                "distance_m": median_depth,
                "center_x": (x1 + x2) / 2,
                "box_int": (xi1, yi1, xi2, yi2),
            }
        )

    # Scale detection boxes back up to the original (full-resolution) frame
    # so the frontend can draw them directly on the captured frame it holds.
    detections_out = [
        {
            "label": c["label"],
            "confidence": round(c["confidence"], 3),
            "distance_m": round(c["distance_m"], 2),
            "box": {
                "x1": round(c["box_int"][0] / scale),
                "y1": round(c["box_int"][1] / scale),
                "x2": round(min(c["box_int"][2] / scale, orig_width)),
                "y2": round(min(c["box_int"][3] / scale, orig_height)),
            },
        }
        for c in candidates
    ]

    try:
        walkable_mask, blocking_mask = compute_walkable_and_blocking_masks(
            image, width, height
        )
        path = compute_path(walkable_mask, blocking_mask, candidates, width, height)
        if path["target"] is not None:
            path["target"] = {
                "x": path["target"]["x"] / scale,
                "y": path["target"]["y"] / scale,
            }
    except Exception:  # noqa: BLE001
        logger.exception("Path computation failed; continuing without it")
        path = {"overlay_png": None, "found": False, "target": None, "direction": None}

    if not candidates:
        sentence = "No obstacles detected."
        return jsonify(
            {"sentence": sentence, "detections": detections_out, "path": path}
        )

    closest = min(candidates, key=lambda c: c["distance_m"])
    direction = describe_direction(closest["center_x"], width)
    distance_str = format_distance(closest["distance_m"])
    sentence = f"{closest['label']} {distance_str} {direction}"

    return jsonify(
        {
            "sentence": sentence,
            "label": closest["label"],
            "distance_m": round(closest["distance_m"], 2),
            "direction": direction,
            "detections": detections_out,
            "path": path,
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8082))
    app.run(host="0.0.0.0", port=port, threaded=False)
