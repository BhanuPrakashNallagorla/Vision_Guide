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

# Path-finding tuning.
WALKABLE_LABELS = {"road", "sidewalk"}
BLOCK_DISTANCE_M = 3.0
MIN_OPEN_REGION_PIXELS = 1500

logger.info("Loading YOLO26x model (this can take a while on CPU)...")
from ultralytics import YOLO  # noqa: E402  (import after logging setup)

yolo_model = YOLO("yolo26x.pt")
logger.info("YOLO26x model loaded.")

logger.info("Loading Depth Anything V2 (metric, large) model...")
from transformers import pipeline  # noqa: E402

depth_pipe = pipeline(
    task="depth-estimation",
    model="depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
    device=-1,  # CPU
)
logger.info("Depth Anything V2 model loaded.")

logger.info("Loading SegFormer (b5, Cityscapes) semantic segmentation model...")
segmentation_pipe = pipeline(
    task="image-segmentation",
    model="nvidia/segformer-b5-finetuned-cityscapes-1024-1024",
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


def compute_walkable_mask(image: Image.Image, width: int, height: int) -> np.ndarray:
    """Run SegFormer semantic segmentation and OR together the walkable classes."""
    seg_results = segmentation_pipe(image)
    walkable_mask = np.zeros((height, width), dtype=bool)
    for result in seg_results:
        label = result.get("label", "")
        if label not in WALKABLE_LABELS:
            continue
        mask_img = result["mask"]
        if mask_img.size != (width, height):
            mask_img = mask_img.resize((width, height))
        mask_arr = np.array(mask_img) > 127
        walkable_mask |= mask_arr
    return walkable_mask


def compute_path(
    walkable_mask: np.ndarray,
    candidates: list,
    width: int,
    height: int,
):
    """Carve obstacles out of the walkable mask and find the largest open
    region in the lower half of the frame, plus a suggested direction."""
    blocked_mask = np.zeros((height, width), dtype=bool)
    for c in candidates:
        if c["distance_m"] >= BLOCK_DISTANCE_M:
            continue
        x1, y1, x2, y2 = c["box_int"]
        obstacle_region = walkable_mask[y1:y2, x1:x2]
        blocked_mask[y1:y2, x1:x2] |= obstacle_region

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
        image = Image.open(io.BytesIO(file.read())).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to decode uploaded image")
        return jsonify({"error": f"invalid image: {exc}"}), 400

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

    detections_out = [
        {
            "label": c["label"],
            "confidence": round(c["confidence"], 3),
            "distance_m": round(c["distance_m"], 2),
            "box": {
                "x1": c["box_int"][0],
                "y1": c["box_int"][1],
                "x2": c["box_int"][2],
                "y2": c["box_int"][3],
            },
        }
        for c in candidates
    ]

    try:
        walkable_mask = compute_walkable_mask(image, width, height)
        path = compute_path(walkable_mask, candidates, width, height)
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
