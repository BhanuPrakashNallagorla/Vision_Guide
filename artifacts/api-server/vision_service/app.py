"""
Wayfinder vision service.

Flask backend that accepts a single camera frame, runs object detection
(YOLO) and metric depth estimation (Depth Anything V2), and returns one
short, natural-language walking-guidance sentence for text-to-speech.

It also returns extra debug/visualization data (full detection list, a
walkable/blocked path overlay computed from SegFormer semantic
segmentation, and a suggested walking direction) for the frontend to draw
on a canvas.

Inference runs on the full-resolution frame (no downscaling) so that every
output coordinate (boxes, overlay mask, arrow target) is already in the
same coordinate space the frontend draws in -- no scale factor to track or
get wrong.

Scope is intentionally narrow: no OCR, no tracking across frames.
"""

import io
import os
import logging
import base64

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

# Ultralytics' own default is 0.25; 0.45 was too conservative and was
# silently dropping legitimate detections after the last model swap.
CONFIDENCE_THRESHOLD = 0.35
LEFT_FRACTION = 1 / 3
RIGHT_FRACTION = 2 / 3

# Distance bands (meters) that drive voice urgency.
STOP_DISTANCE_M = 1.5
CLOSE_DISTANCE_M = 3.0

# Path-finding tuning.
WALKABLE_LABELS = {"road", "sidewalk"}
BLOCKING_LABELS = {"wall", "building", "fence"}
BLOCK_DISTANCE_M = 3.0
# Fraction (of the searched lower-half region) that the largest open
# component must cover to count as a real path, rather than a fixed pixel
# count. A fixed pixel count silently stopped meaning anything once frame
# resolution changed (e.g. downscaling on/off), which is what caused the
# "open ahead" status to look hardcoded.
MIN_OPEN_REGION_FRACTION = 0.04
# How far above a floor pixel (as a fraction of frame height) to look for a
# wall/building/fence pixel before hard-blocking that column. This catches a
# wall or pillar directly ahead even when the floor right in front of it is
# still classified as walkable.
WALL_COLUMN_CHECK_FRACTION = 0.35

logger.info("Loading YOLO26x model...")
try:
    from ultralytics import YOLO  # noqa: E402  (import after logging setup)

    yolo_model = YOLO("yolo26x.pt")
    logger.info("YOLO26x model loaded.")
except Exception:
    logger.exception("FATAL: failed to load YOLO26x model")
    raise

logger.info("Loading Depth Anything V2 (metric, indoor, large) model...")
try:
    from transformers import pipeline  # noqa: E402

    # We deliberately keep the "Indoor" checkpoint domain (not "Outdoor")
    # even though the frame content is often outdoors: Outdoor is calibrated
    # on vehicle dashcam footage (10-80m scenes) and systematically
    # over-estimates distance for close-range, handheld, pedestrian-height
    # photos. Indoor (NYU-calibrated, close-range handheld domain) matches
    # this app's actual camera framing much better. See
    # .agents/memory/cpu-vision-model-selection.md for the measurements.
    # This round only upgrades the size (Small -> Large) for max accuracy.
    depth_pipe = pipeline(
        task="depth-estimation",
        model="depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf",
        device=-1,  # CPU
    )
    logger.info("Depth Anything V2 (Large) model loaded.")
except Exception:
    logger.exception("FATAL: failed to load Depth Anything V2 model")
    raise

logger.info("Loading SegFormer (b5, Cityscapes) semantic segmentation model...")
try:
    segmentation_pipe = pipeline(
        task="image-segmentation",
        model="nvidia/segformer-b5-finetuned-cityscapes-1024-1024",
        device=-1,  # CPU
    )
    logger.info("SegFormer (b5) model loaded. Vision service ready.")
except Exception:
    logger.exception("FATAL: failed to load SegFormer model")
    raise


def direction_word(center_x: float, image_width: int) -> str:
    fraction = center_x / image_width
    if fraction < LEFT_FRACTION:
        return "left"
    if fraction > RIGHT_FRACTION:
        return "right"
    return "ahead"


def location_phrase(word: str) -> str:
    return {"left": "on your left", "right": "on your right", "ahead": "ahead"}[word]


def format_distance(meters: float) -> str:
    if meters < 10:
        rounded = round(meters * 2) / 2  # nearest 0.5m
        if rounded == int(rounded):
            rounded = int(rounded)
        return f"{rounded} meter{'s' if rounded != 1 else ''}"
    rounded = round(meters)
    return f"{rounded} meters"


def build_log_sentence(closest: dict | None, width: int) -> str:
    """Raw, technical description for the text log (class/distance/confidence)."""
    if closest is None:
        return "no obstacles detected"
    direction = direction_word(closest["center_x"], width)
    return (
        f"{closest['label']} {format_distance(closest['distance_m'])} "
        f"{location_phrase(direction)} (conf {closest['confidence']:.2f})"
    )


def build_voice_sentence(closest: dict | None, path: dict, width: int) -> str:
    """Natural, action-oriented walking guidance for text-to-speech.

    Tone scales with urgency: close/blocking obstacles get short, firm
    phrasing; distant ones stay calm. Raw class/distance/confidence data is
    intentionally NOT read out loud here -- that stays in the text log.
    """
    path_status = path.get("status", "unknown")

    if closest is None:
        if path_status == "open":
            return "Path clear, continue ahead."
        if path_status == "blocked":
            return "Stop. No safe path detected."
        return "No clear path detected. Proceed carefully."

    direction = direction_word(closest["center_x"], width)
    loc = location_phrase(direction)
    label = closest["label"]
    distance = closest["distance_m"]

    # Suggested corrective movement, derived from the *same* path result
    # used to draw the arrow -- never invented independently.
    if path_status == "blocked":
        move = " Stop."
    elif path.get("direction") and path["direction"] != direction:
        move = f" Step slightly {path['direction']}."
    elif path_status == "open" and path.get("direction") == "ahead":
        move = " Continue ahead."
    else:
        move = ""

    if distance < STOP_DISTANCE_M:
        return f"Stop, {label} {loc}.{move if move.strip() != 'Stop.' else ''}"
    if distance < CLOSE_DISTANCE_M:
        return f"{label.capitalize()} {loc}, close.{move}"
    return f"{label.capitalize()} {loc}.{move}"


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
    half of the frame, plus a suggested direction.

    The returned target (if any) is guaranteed to be a pixel that is
    genuinely part of the open region -- not just a centroid estimate that
    could land in a concave notch or on the boundary of a blocked area.
    """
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

    # This is the single, final "blocked" mask -- it merges wall/fence/
    # building carve-outs AND YOLO-obstacle carve-outs -- and everything
    # downstream (open-region search, overlay drawing, arrow placement)
    # is computed from this same merged mask in this same coordinate space.
    blocked_mask = distance_blocked_mask | wall_blocked_mask
    open_mask = walkable_mask & ~blocked_mask

    lower_start = height // 2
    region_mask = np.zeros((height, width), dtype=np.uint8)
    region_mask[lower_start:, :] = open_mask[lower_start:, :].astype(np.uint8)
    searched_area = region_mask.size - (lower_start * width) + (lower_start * width)
    searched_area = (height - lower_start) * width

    best_label = None
    best_area = 0
    labels_im = None
    if region_mask.any():
        num_labels, labels_im, stats, _centroids = cv2.connectedComponentsWithStats(
            region_mask, connectivity=8
        )
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area > best_area:
                best_area = area
                best_label = lbl

    min_open_pixels = max(1, int(round(searched_area * MIN_OPEN_REGION_FRACTION)))
    path_found = best_label is not None and best_area >= min_open_pixels
    target = None
    direction = None

    if path_found:
        # Use the point deepest inside the open component (max distance to
        # the component's own boundary), NOT the raw centroid -- guarantees
        # the arrow tip never lands on/over a blocked pixel.
        component_mask = (labels_im == best_label).astype(np.uint8)
        dist_transform = cv2.distanceTransform(component_mask, cv2.DIST_L2, 5)
        _min_val, _max_val, _min_loc, max_loc = cv2.minMaxLoc(dist_transform)
        target_x, target_y = max_loc  # (col, row)
        target = {"x": float(target_x), "y": float(target_y)}
        direction = direction_word(target_x, width)

    if best_label is None:
        status = "blocked"
        reason = "no walkable floor detected in the lower half of the frame"
    elif not path_found:
        status = "partial"
        reason = (
            f"largest open area is only {best_area} px "
            f"(< {min_open_pixels} px needed) -- too small to call a clear path"
        )
    else:
        status = "open"
        reason = f"open path found, {best_area} px, direction={direction}"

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
        "status": status,
        "reason": reason,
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

    # --- YOLO object detection ---------------------------------------
    try:
        yolo_results = yolo_model.predict(
            source=image,
            conf=CONFIDENCE_THRESHOLD,
            verbose=False,
        )[0]
        raw_box_count = len(yolo_results.boxes)
        logger.info(
            "YOLO: %d raw detections above conf=%.2f", raw_box_count, CONFIDENCE_THRESHOLD
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("YOLO detection failed")
        print(f"[vision_service] YOLO detection error: {exc}", flush=True)
        return jsonify({"error": f"object detection failed: {exc}"}), 500

    # --- Depth estimation ----------------------------------------------
    try:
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
    except Exception as exc:  # noqa: BLE001
        logger.exception("Depth estimation failed")
        print(f"[vision_service] Depth estimation error: {exc}", flush=True)
        return jsonify({"error": f"depth estimation failed: {exc}"}), 500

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
            logger.warning(
                "Dropping degenerate box for %s: (%s,%s,%s,%s)", label, x1, y1, x2, y2
            )
            continue

        region = depth_map[yi1:yi2, xi1:xi2]
        region = region[np.isfinite(region)]
        if region.size == 0:
            logger.warning("No finite depth values in box for %s; dropping detection", label)
            continue
        median_depth = float(np.median(region))
        if median_depth <= 0:
            logger.warning(
                "Non-positive median depth (%.3f) for %s; dropping detection", median_depth, label
            )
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

    if raw_box_count > 0 and not candidates:
        logger.error(
            "YOLO found %d raw boxes but ALL were dropped during depth "
            "post-processing -- check depth map validity.",
            raw_box_count,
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

    # --- Semantic segmentation + path finding ---------------------------
    try:
        walkable_mask, blocking_mask = compute_walkable_and_blocking_masks(
            image, width, height
        )
        path = compute_path(walkable_mask, blocking_mask, candidates, width, height)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Path computation failed")
        print(f"[vision_service] Path computation error: {exc}", flush=True)
        path = {
            "overlay_png": None,
            "found": False,
            "target": None,
            "direction": None,
            "status": "error",
            "reason": f"path computation failed: {exc}",
        }

    closest = min(candidates, key=lambda c: c["distance_m"]) if candidates else None
    voice_sentence = build_voice_sentence(closest, path, width)
    log_sentence = build_log_sentence(closest, width)

    logger.info(
        "predict: detections=%d closest=%s path_status=%s (%s) voice=%r",
        len(candidates),
        closest["label"] if closest else None,
        path["status"],
        path["reason"],
        voice_sentence,
    )

    return jsonify(
        {
            "sentence": voice_sentence,
            "log_sentence": log_sentence,
            "label": closest["label"] if closest else None,
            "distance_m": round(closest["distance_m"], 2) if closest else None,
            "detections": detections_out,
            "path": path,
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8082))
    app.run(host="0.0.0.0", port=port, threaded=False)
