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
same coordinate space the frontend draws in — no scale factor to track or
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

# ── Detection thresholds ────────────────────────────────────────────────────
# Ultralytics' own default is 0.25.  0.35 was silently dropping legitimate
# detections after the last model swap — reverted to the safer lower bound.
CONFIDENCE_THRESHOLD = 0.25

LEFT_FRACTION = 1 / 3
RIGHT_FRACTION = 2 / 3

# ── Urgency bands (meters) ──────────────────────────────────────────────────
STOP_DISTANCE_M = 1.5
CLOSE_DISTANCE_M = 3.0

# ── Path-finding tuning ─────────────────────────────────────────────────────
WALKABLE_LABELS = {"road", "sidewalk"}
BLOCKING_LABELS = {"wall", "building", "fence"}

# Carve YOLO-detected obstacles out of the walkable mask up to this distance.
# 8 m (was 3 m) ensures farther obstacles are also excluded from the safe-
# path region so the arrow never points through them.
BLOCK_DISTANCE_M = 8.0

# Fraction of the lower-half search area that the largest open component
# must cover to count as a real path.  A fixed pixel count would break
# whenever frame resolution changes; a fraction is resolution-independent.
MIN_OPEN_REGION_FRACTION = 0.04

# How far above a floor pixel (as a fraction of frame height) to look for a
# wall/building/fence pixel before hard-blocking that column.
WALL_COLUMN_CHECK_FRACTION = 0.35


# ── Model loading ────────────────────────────────────────────────────────────

logger.info("Loading YOLO26x model...")
print("[vision_service] Loading YOLO26x model...", flush=True)
try:
    from ultralytics import YOLO  # noqa: E402

    yolo_model = YOLO("yolo26x.pt")
    logger.info("YOLO26x model loaded.")
    print("[vision_service] YOLO26x model loaded.", flush=True)
except Exception as exc:
    logger.exception("FATAL: failed to load YOLO26x model: %s", exc)
    print(f"[vision_service] FATAL: YOLO26x load failed: {exc}", flush=True)
    raise

logger.info("Loading Depth Anything V2 (metric, indoor, large) model...")
print("[vision_service] Loading Depth-Anything-V2-Metric-Indoor-Large...", flush=True)
try:
    from transformers import pipeline  # noqa: E402

    # We deliberately keep the "Indoor" checkpoint domain (not "Outdoor")
    # even though the frame content is often outdoors: Outdoor is calibrated
    # on vehicle dashcam footage (10–80 m scenes) and systematically
    # over-estimates distance for close-range, handheld, pedestrian-height
    # photos.  Indoor (NYU-calibrated, close-range handheld domain) matches
    # this app's actual camera framing much better.
    depth_pipe = pipeline(
        task="depth-estimation",
        model="depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf",
        device=-1,  # CPU
    )
    logger.info("Depth Anything V2 (Large) model loaded.")
    print("[vision_service] Depth-Anything-V2-Large model loaded.", flush=True)
except Exception as exc:
    logger.exception("FATAL: failed to load Depth Anything V2 model: %s", exc)
    print(f"[vision_service] FATAL: Depth model load failed: {exc}", flush=True)
    raise

logger.info("Loading SegFormer (b5, Cityscapes) semantic segmentation model...")
print("[vision_service] Loading SegFormer-b5-Cityscapes...", flush=True)
try:
    segmentation_pipe = pipeline(
        task="image-segmentation",
        model="nvidia/segformer-b5-finetuned-cityscapes-1024-1024",
        device=-1,  # CPU
    )
    logger.info("SegFormer (b5) model loaded.  Vision service ready.")
    print("[vision_service] SegFormer-b5 model loaded.  Ready.", flush=True)
except Exception as exc:
    logger.exception("FATAL: failed to load SegFormer model: %s", exc)
    print(f"[vision_service] FATAL: SegFormer load failed: {exc}", flush=True)
    raise


# ── Helpers ──────────────────────────────────────────────────────────────────

def direction_word(center_x: float, image_width: int) -> str:
    fraction = center_x / image_width
    if fraction < LEFT_FRACTION:
        return "left"
    if fraction > RIGHT_FRACTION:
        return "right"
    return "ahead"


def format_distance(meters: float) -> str:
    if meters < 10:
        rounded = round(meters * 2) / 2  # nearest 0.5 m
        if rounded == int(rounded):
            rounded = int(rounded)
        return f"{rounded} meter{'s' if rounded != 1 else ''}"
    return f"{round(meters)} meters"


def build_log_sentence(closest: dict | None, width: int) -> str:
    """Detailed technical description kept only in the text log."""
    if closest is None:
        return "no obstacles detected"
    direction = direction_word(closest["center_x"], width)
    loc = {"left": "on your left", "right": "on your right", "ahead": "ahead"}[direction]
    return (
        f"{closest['label']} {format_distance(closest['distance_m'])} "
        f"{loc} (conf {closest['confidence']:.2f})"
    )


def build_voice_sentence(closest: dict | None, path: dict, width: int) -> str:
    """Natural, action-oriented walking guidance for text-to-speech.

    Tone scales with urgency: close/blocking obstacles get short, firm
    phrasing; distant ones stay calm.  Raw class/distance/confidence data
    is intentionally NOT spoken — it stays in the text log only.
    """
    path_status = path.get("status", "unknown")
    path_dir = path.get("direction")  # "left" | "right" | "ahead" | None

    # ── No obstacle detected ────────────────────────────────────────────────
    if closest is None:
        if path_status == "open":
            if path_dir and path_dir != "ahead":
                return f"Path clear. Move {path_dir}."
            return "Path clear. Continue ahead."
        if path_status == "blocked":
            return "Stop. No safe path detected."
        return "Proceed with caution."

    direction = direction_word(closest["center_x"], width)
    label = closest["label"].lower()
    distance = closest["distance_m"]

    # Corrective move derived from the same path result used to draw the
    # arrow — never invented independently of the computed path.
    if path_status == "blocked":
        correction = " Stop and look around."
    elif path_dir and path_dir != direction:
        correction = f" Step {path_dir}."
    elif path_status == "open" and path_dir == "ahead":
        correction = " Continue ahead."
    else:
        correction = ""

    # ── Stop distance — short, firm ─────────────────────────────────────────
    if distance < STOP_DISTANCE_M:
        if direction == "ahead":
            return f"Stop — {label} right in front of you."
        return f"Stop — {label} on your {direction}."

    # ── Close — direct warning with corrective hint ─────────────────────────
    if distance < CLOSE_DISTANCE_M:
        if direction == "ahead":
            return f"{label.capitalize()} close ahead.{correction}"
        return f"{label.capitalize()} close on your {direction}.{correction}"

    # ── Distant — calm guidance ─────────────────────────────────────────────
    if direction == "ahead":
        return f"{label.capitalize()} ahead.{correction}"
    return f"{label.capitalize()} on your {direction}.{correction}"


# ── Segmentation + path computation ─────────────────────────────────────────

def compute_walkable_and_blocking_masks(
    image: Image.Image, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    """Run SegFormer once; return walkable_mask and blocking_mask as boolean arrays.

    Logs each label found so it is easy to see what the model detected per frame.
    """
    try:
        seg_results = segmentation_pipe(image)
    except Exception as exc:
        logger.exception("SegFormer segmentation failed: %s", exc)
        print(f"[vision_service] ERROR: SegFormer failed: {exc}", flush=True)
        raise

    found_labels = [r.get("label", "?") for r in seg_results]
    walkable_found = [l for l in found_labels if l in WALKABLE_LABELS]
    blocking_found = [l for l in found_labels if l in BLOCKING_LABELS]
    print(
        f"[vision_service] Seg labels found: {found_labels} | "
        f"walkable={walkable_found} blocking={blocking_found}",
        flush=True,
    )
    logger.info(
        "Segmentation: %d labels total, walkable=%s, blocking=%s",
        len(found_labels), walkable_found, blocking_found,
    )

    walkable_mask = np.zeros((height, width), dtype=bool)
    blocking_mask = np.zeros((height, width), dtype=bool)

    for result in seg_results:
        label = result.get("label", "")
        if label not in WALKABLE_LABELS and label not in BLOCKING_LABELS:
            continue
        mask_img = result["mask"]
        if mask_img.size != (width, height):
            mask_img = mask_img.resize((width, height), Image.NEAREST)
        mask_arr = np.array(mask_img) > 127
        if label in WALKABLE_LABELS:
            walkable_mask |= mask_arr
        else:
            blocking_mask |= mask_arr

    # A wall/building/fence pixel is never walkable even if an overlapping
    # SegFormer mask also classified it as road/sidewalk.
    walkable_mask &= ~blocking_mask
    return walkable_mask, blocking_mask


def compute_path(
    walkable_mask: np.ndarray,
    blocking_mask: np.ndarray,
    candidates: list,
    width: int,
    height: int,
) -> dict:
    """Carve YOLO obstacles and wall-shadow pixels out of the walkable mask,
    then find the largest open region in the lower half of the frame.

    The arrow target (if returned) is guaranteed to be inside open_mask via
    distance-transform maximisation followed by an explicit safety check.
    The overlay PNG uses the same merged blocking information so the arrow
    is never drawn over an area that appears red.
    """
    # ── YOLO carve-outs ─────────────────────────────────────────────────────
    distance_blocked_mask = np.zeros((height, width), dtype=bool)
    for c in candidates:
        if c["distance_m"] >= BLOCK_DISTANCE_M:
            continue
        x1, y1, x2, y2 = c["box_int"]
        # Only carve walkable pixels inside the box (preserves non-walkable
        # areas that are separately tracked by blocking_mask).
        distance_blocked_mask[y1:y2, x1:x2] |= walkable_mask[y1:y2, x1:x2]

    # ── Wall-shadow carve-outs ──────────────────────────────────────────────
    # Dilate wall/building/fence pixels downward so that floor pixels directly
    # in front of a wall are also treated as blocked, even when SegFormer
    # classified that floor strip as walkable.
    column_height = max(1, int(round(height * WALL_COLUMN_CHECK_FRACTION)))
    kernel = np.ones((column_height, 1), np.uint8)
    wall_shadow_mask = cv2.dilate(
        blocking_mask.astype(np.uint8), kernel, anchor=(0, column_height - 1)
    ).astype(bool)
    wall_blocked_mask = walkable_mask & wall_shadow_mask

    # ── Merged blocked / open masks ─────────────────────────────────────────
    # This single merged mask drives BOTH the open-region search AND the
    # overlay drawing, so they are always in the same coordinate space.
    blocked_mask = distance_blocked_mask | wall_blocked_mask
    open_mask = walkable_mask & ~blocked_mask

    # ── Connected-component search in the lower half ─────────────────────────
    lower_start = height // 2
    region_mask = np.zeros((height, width), dtype=np.uint8)
    region_mask[lower_start:, :] = open_mask[lower_start:, :].astype(np.uint8)
    searched_area = (height - lower_start) * width

    best_label = None
    best_area = 0
    labels_im = None

    if region_mask.any():
        num_labels, labels_im, stats, _ = cv2.connectedComponentsWithStats(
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
        # Use the point deepest inside the open component (max of the
        # distance-transform to the component boundary).  This guarantees
        # the arrow tip is well inside the open area, not on an edge pixel.
        component_mask = (labels_im == best_label).astype(np.uint8)
        dist_transform = cv2.distanceTransform(component_mask, cv2.DIST_L2, 5)
        _, _, _, max_loc = cv2.minMaxLoc(dist_transform)
        target_x, target_y = max_loc  # (col, row) — matches canvas (x, y)

        # ── Safety check ────────────────────────────────────────────────────
        # The arrow must ALWAYS land in open_mask.  If the distance-transform
        # maximum somehow falls outside (e.g. rounding at component boundary),
        # suppress the arrow rather than drawing it over a blocked pixel.
        if not open_mask[target_y, target_x]:
            logger.error(
                "Arrow target (%d, %d) failed open_mask safety check — suppressing arrow",
                target_x, target_y,
            )
            print(
                f"[vision_service] SAFETY: arrow target ({target_x},{target_y}) "
                "not in open_mask; arrow suppressed",
                flush=True,
            )
            path_found = False
            _safety_check_failed = True
        else:
            target = {"x": float(target_x), "y": float(target_y)}
            direction = direction_word(target_x, width)
            _safety_check_failed = False
    else:
        _safety_check_failed = False

    # ── Status string ────────────────────────────────────────────────────────
    if best_label is None:
        status = "blocked"
        reason = "no walkable floor detected in the lower half of the frame"
    elif _safety_check_failed:
        # Distinct from "area too small" — the region existed but its
        # computed target pixel failed the open_mask boundary check.
        status = "partial"
        reason = (
            f"open area found ({best_area} px) but arrow target failed "
            "open_mask safety check — arrow suppressed"
        )
    elif not path_found:
        status = "partial"
        reason = (
            f"largest open area is {best_area} px "
            f"(need ≥ {min_open_pixels} px, {MIN_OPEN_REGION_FRACTION*100:.0f}% of lower half)"
        )
    else:
        status = "open"
        reason = f"open path, {best_area} px, direction={direction}"

    print(
        f"[vision_service] Path: status={status} dir={direction} area={best_area}px "
        f"min={min_open_pixels}px target={target} | {reason}",
        flush=True,
    )
    logger.info("Path: status=%s direction=%s area=%dpx (%s)", status, direction, best_area, reason)

    # ── Overlay PNG ──────────────────────────────────────────────────────────
    # Drawing order: raw SegFormer walls (dark red) → YOLO/wall-shadow carved
    # walkable (bright red) → open path (green, on top).
    # This ensures that every pixel the arrow could point to appears green and
    # every genuinely blocked pixel appears red — no gaps in the visual.
    overlay = np.zeros((height, width, 4), dtype=np.uint8)
    overlay[blocking_mask] = [180, 0, 0, 80]    # raw SegFormer walls/fences
    overlay[blocked_mask] = [220, 0, 0, 130]    # YOLO-carved + wall-shadow blocked walkable
    overlay[open_mask] = [0, 200, 0, 90]        # safe open path — drawn last, always on top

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


# ── Flask routes ─────────────────────────────────────────────────────────────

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
    except Exception as exc:
        logger.exception("Failed to decode uploaded image")
        return jsonify({"error": f"invalid image: {exc}"}), 400

    width, height = image.size
    print(f"[vision_service] New frame: {width}x{height}", flush=True)

    # ── YOLO object detection ────────────────────────────────────────────────
    try:
        yolo_results = yolo_model.predict(
            source=image,
            conf=CONFIDENCE_THRESHOLD,
            verbose=False,
        )[0]
        raw_box_count = len(yolo_results.boxes)
        logger.info("YOLO: %d raw detections (conf≥%.2f)", raw_box_count, CONFIDENCE_THRESHOLD)
        print(
            f"[vision_service] YOLO: {raw_box_count} raw detections "
            f"(conf≥{CONFIDENCE_THRESHOLD})",
            flush=True,
        )
        if raw_box_count == 0:
            print("[vision_service] YOLO: no detections this frame", flush=True)
    except Exception as exc:
        logger.exception("YOLO detection failed: %s", exc)
        print(f"[vision_service] ERROR: YOLO detection failed: {exc}", flush=True)
        return jsonify({"error": f"object detection failed: {exc}"}), 500

    # ── Depth estimation ─────────────────────────────────────────────────────
    try:
        depth_output = depth_pipe(image)
        predicted_depth = depth_output["predicted_depth"]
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

        finite = depth_map[np.isfinite(depth_map)]
        if finite.size > 0:
            print(
                f"[vision_service] Depth map: min={finite.min():.2f}m "
                f"max={finite.max():.2f}m mean={finite.mean():.2f}m "
                f"finite={finite.size}/{depth_map.size}",
                flush=True,
            )
        else:
            logger.error("Depth map contains NO finite values — depth estimation may have failed")
            print("[vision_service] ERROR: depth map is entirely non-finite", flush=True)
    except Exception as exc:
        logger.exception("Depth estimation failed: %s", exc)
        print(f"[vision_service] ERROR: depth estimation failed: {exc}", flush=True)
        return jsonify({"error": f"depth estimation failed: {exc}"}), 500

    # ── Build candidate list ──────────────────────────────────────────────────
    candidates = []
    names = yolo_results.names
    dropped_reasons: list[str] = []

    for box in yolo_results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else names[cls_id]

        xi1, yi1 = max(int(x1), 0), max(int(y1), 0)
        xi2, yi2 = min(int(x2), width), min(int(y2), height)
        if xi2 <= xi1 or yi2 <= yi1:
            msg = f"{label}: degenerate box ({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})"
            logger.warning("Dropping %s", msg)
            dropped_reasons.append(msg)
            continue

        region = depth_map[yi1:yi2, xi1:xi2]
        region = region[np.isfinite(region)]
        if region.size == 0:
            msg = f"{label}: no finite depth values in box"
            logger.warning("Dropping detection — %s", msg)
            dropped_reasons.append(msg)
            continue

        median_depth = float(np.median(region))
        if median_depth <= 0:
            msg = f"{label}: non-positive median depth {median_depth:.3f}m"
            logger.warning("Dropping detection — %s", msg)
            dropped_reasons.append(msg)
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

    print(
        f"[vision_service] Candidates after depth filter: {len(candidates)}/{raw_box_count}"
        + (f" | dropped: {dropped_reasons}" if dropped_reasons else ""),
        flush=True,
    )
    if raw_box_count > 0 and not candidates:
        logger.error(
            "YOLO found %d raw boxes but ALL were dropped during depth "
            "post-processing — check depth map validity.  Reasons: %s",
            raw_box_count, dropped_reasons,
        )
        print(
            f"[vision_service] ERROR: all {raw_box_count} YOLO boxes dropped. "
            f"Reasons: {dropped_reasons}",
            flush=True,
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

    # ── Semantic segmentation + path finding ──────────────────────────────────
    try:
        walkable_mask, blocking_mask = compute_walkable_and_blocking_masks(
            image, width, height
        )
        path = compute_path(walkable_mask, blocking_mask, candidates, width, height)
    except Exception as exc:
        logger.exception("Path computation failed: %s", exc)
        print(f"[vision_service] ERROR: path computation failed: {exc}", flush=True)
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
        "predict: detections=%d closest=%s path=%s(%s) voice=%r",
        len(candidates),
        closest["label"] if closest else None,
        path["status"],
        path["direction"],
        voice_sentence,
    )
    print(
        f"[vision_service] Result: detections={len(candidates)} "
        f"closest={closest['label'] if closest else None} "
        f"path={path['status']}({path['direction']}) "
        f"voice={voice_sentence!r}",
        flush=True,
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
