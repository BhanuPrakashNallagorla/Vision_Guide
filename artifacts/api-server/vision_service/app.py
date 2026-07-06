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
import threading
import time
import traceback

import cv2
import numpy as np
import torch
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image

try:
    import psutil as _psutil
    _PSUTIL_AVAILABLE = True
except ImportError:
    _PSUTIL_AVAILABLE = False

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
BLOCK_DISTANCE_M = 8.0

# Fraction of the lower-half search area that the largest open component
# must cover to count as a real path.
MIN_OPEN_REGION_FRACTION = 0.04

# How far above a floor pixel (as a fraction of frame height) to look for a
# wall/building/fence pixel before hard-blocking that column.
WALL_COLUMN_CHECK_FRACTION = 0.35

# ── Inference timeout ────────────────────────────────────────────────────────
# Each model's inference call gets at most this many seconds.  If it exceeds
# this limit a TimeoutError is raised and the endpoint returns a 504 JSON error
# so the frontend can show a visible message instead of hanging indefinitely.
INFERENCE_TIMEOUT_S = 20


# ── Utility helpers ──────────────────────────────────────────────────────────

def _rss_mb() -> str:
    """Return current process RSS in MB as a human-readable string, or '?' if psutil unavailable."""
    if not _PSUTIL_AVAILABLE:
        return "? MB (psutil unavailable)"
    try:
        rss = _psutil.Process().memory_info().rss / (1024 * 1024)
        return f"{rss:.0f} MB"
    except Exception:
        return "? MB"


def log_memory(label: str) -> None:
    """Print current RSS memory to stdout so it is visible in workflow logs."""
    msg = f"[vision_service] MEM after {label}: {_rss_mb()} RSS"
    print(msg, flush=True)
    logger.info(msg)


def run_with_timeout(fn, args=(), kwargs=None, timeout=INFERENCE_TIMEOUT_S, label="inference"):
    """Run *fn* in a daemon thread; raise TimeoutError if it takes longer than *timeout* seconds.

    Notes
    -----
    The thread itself cannot be forcibly killed — if it times out it will keep
    running in the background until it finishes.  This is a Python limitation.
    The important thing is that the calling thread (and the HTTP response) is
    unblocked promptly.
    """
    if kwargs is None:
        kwargs = {}

    result_holder = [None]
    error_holder = [None]

    def _target():
        try:
            result_holder[0] = fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            error_holder[0] = exc

    t = threading.Thread(target=_target, daemon=True, name=f"timeout-{label}")
    t0 = time.monotonic()
    t.start()
    t.join(timeout=timeout)
    elapsed = time.monotonic() - t0

    if t.is_alive():
        msg = (
            f"{label} timed out after {timeout}s "
            f"(elapsed ≥ {elapsed:.1f}s — thread still running in background)"
        )
        logger.error(msg)
        print(f"[vision_service] TIMEOUT: {msg}", flush=True)
        raise TimeoutError(msg)

    if error_holder[0] is not None:
        raise error_holder[0]

    print(f"[vision_service] {label} completed in {elapsed:.2f}s", flush=True)
    return result_holder[0]


# ── Model loading ────────────────────────────────────────────────────────────
# Models are loaded once at startup, sequentially, so that:
#   (a) memory is allocated in a predictable order,
#   (b) a failure in one model is immediately visible in the log with a clear
#       error message rather than being masked by a parallel load.
#
# Model choices (lighter-weight variants that still deliver strong accuracy):
#   YOLO   : yolo26l   (was 26x)  — ~30% fewer params, meaningfully faster CPU
#   Depth  : Depth-Anything-V2-Metric-Indoor-Base-hf  (was Large)
#   SegFmr : segformer-b3-finetuned-cityscapes-1024-1024  (was b5)

print("[vision_service] ═══ STARTUP: loading models sequentially ═══", flush=True)
logger.info("STARTUP: loading models sequentially")
print(f"[vision_service] MEM at startup: {_rss_mb()} RSS", flush=True)

# ── YOLO ─────────────────────────────────────────────────────────────────────
_t0 = time.monotonic()
print("[vision_service] Loading YOLO26l model...", flush=True)
logger.info("Loading YOLO26l model...")
try:
    from ultralytics import YOLO  # noqa: E402

    yolo_model = YOLO("yolo26l.pt")
    _elapsed = time.monotonic() - _t0
    logger.info("YOLO26l model loaded in %.1fs.", _elapsed)
    print(f"[vision_service] YOLO26l model loaded in {_elapsed:.1f}s.", flush=True)
    log_memory("YOLO load")
except Exception as _exc:
    logger.exception("FATAL: failed to load YOLO26l model: %s", _exc)
    print(
        f"[vision_service] FATAL: YOLO26l load failed after {time.monotonic()-_t0:.1f}s\n"
        f"{traceback.format_exc()}",
        flush=True,
    )
    raise

# ── Depth Anything V2 ─────────────────────────────────────────────────────────
_t0 = time.monotonic()
_DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf"
print(f"[vision_service] Loading {_DEPTH_MODEL}...", flush=True)
logger.info("Loading %s...", _DEPTH_MODEL)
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
        model=_DEPTH_MODEL,
        device=-1,  # CPU
    )
    _elapsed = time.monotonic() - _t0
    logger.info("Depth model loaded in %.1fs.", _elapsed)
    print(f"[vision_service] Depth model loaded in {_elapsed:.1f}s.", flush=True)
    log_memory("Depth load")
except Exception as _exc:
    logger.exception("FATAL: failed to load Depth model: %s", _exc)
    print(
        f"[vision_service] FATAL: Depth model load failed after {time.monotonic()-_t0:.1f}s\n"
        f"{traceback.format_exc()}",
        flush=True,
    )
    raise

# ── SegFormer ─────────────────────────────────────────────────────────────────
_t0 = time.monotonic()
_SEG_MODEL = "nvidia/segformer-b3-finetuned-cityscapes-1024-1024"
print(f"[vision_service] Loading {_SEG_MODEL}...", flush=True)
logger.info("Loading %s...", _SEG_MODEL)
try:
    segmentation_pipe = pipeline(
        task="image-segmentation",
        model=_SEG_MODEL,
        device=-1,  # CPU
    )
    _elapsed = time.monotonic() - _t0
    logger.info("SegFormer-b3 model loaded in %.1fs.  Vision service ready.", _elapsed)
    print(
        f"[vision_service] SegFormer-b3 model loaded in {_elapsed:.1f}s.  Ready.",
        flush=True,
    )
    log_memory("SegFormer load")
except Exception as _exc:
    logger.exception("FATAL: failed to load SegFormer model: %s", _exc)
    print(
        f"[vision_service] FATAL: SegFormer load failed after {time.monotonic()-_t0:.1f}s\n"
        f"{traceback.format_exc()}",
        flush=True,
    )
    raise

print("[vision_service] ═══ STARTUP COMPLETE — all models ready ═══", flush=True)
logger.info("STARTUP COMPLETE — all models ready.  Total RSS: %s", _rss_mb())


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

def _run_segmentation(image: Image.Image):
    """Thin wrapper so run_with_timeout can call it cleanly."""
    return segmentation_pipe(image)


def compute_walkable_and_blocking_masks(
    image: Image.Image, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    """Run SegFormer once; return walkable_mask and blocking_mask as boolean arrays.

    Logs each label found so it is easy to see what the model detected per frame.
    Raises TimeoutError if segmentation exceeds INFERENCE_TIMEOUT_S.
    """
    print(
        f"[vision_service]   SEG start (timeout={INFERENCE_TIMEOUT_S}s)...",
        flush=True,
    )
    seg_results = run_with_timeout(
        _run_segmentation,
        args=(image,),
        timeout=INFERENCE_TIMEOUT_S,
        label="SegFormer inference",
    )

    found_labels = [r.get("label", "?") for r in seg_results]
    walkable_found = [l for l in found_labels if l in WALKABLE_LABELS]
    blocking_found = [l for l in found_labels if l in BLOCKING_LABELS]
    print(
        f"[vision_service]   SEG labels: {found_labels} | "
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
    _safety_check_failed = False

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
        f"[vision_service]   PATH: status={status} dir={direction} area={best_area}px "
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
    return jsonify({"status": "ok", "memory_rss": _rss_mb()})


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

    # ── Input size guard ─────────────────────────────────────────────────────
    # Very large frames can cause each model's inference to stall for minutes
    # and also exhaust RAM.  Cap at 8 MP (roughly 3264×2448 or any equivalent
    # area) which is well above what a phone camera needs for navigation.
    MAX_PIXELS = 8_000_000
    if width * height > MAX_PIXELS:
        msg = (
            f"image too large: {width}×{height} = {width*height:,} px "
            f"(max {MAX_PIXELS:,} px).  Resize before sending."
        )
        logger.warning(msg)
        return jsonify({"error": msg}), 413

    t_frame = time.monotonic()
    print(
        f"[vision_service] ── NEW FRAME {width}x{height} "
        f"mem={_rss_mb()} ──",
        flush=True,
    )

    # ── YOLO object detection ────────────────────────────────────────────────
    print(
        f"[vision_service]   YOLO start (timeout={INFERENCE_TIMEOUT_S}s)...",
        flush=True,
    )
    try:
        yolo_results = run_with_timeout(
            yolo_model.predict,
            kwargs={"source": image, "conf": CONFIDENCE_THRESHOLD, "verbose": False},
            timeout=INFERENCE_TIMEOUT_S,
            label="YOLO inference",
        )[0]
        raw_box_count = len(yolo_results.boxes)
        logger.info("YOLO: %d raw detections (conf≥%.2f)", raw_box_count, CONFIDENCE_THRESHOLD)
        print(
            f"[vision_service]   YOLO: {raw_box_count} raw detections "
            f"(conf≥{CONFIDENCE_THRESHOLD})",
            flush=True,
        )
    except TimeoutError as exc:
        logger.error("YOLO timed out: %s", exc)
        return jsonify({"error": f"object detection timed out: {exc}"}), 504
    except Exception as exc:
        logger.exception("YOLO detection failed: %s", exc)
        print(
            f"[vision_service]   YOLO ERROR:\n{traceback.format_exc()}",
            flush=True,
        )
        return jsonify({"error": f"object detection failed: {exc}"}), 500

    # ── Depth estimation ─────────────────────────────────────────────────────
    print(
        f"[vision_service]   DEPTH start (timeout={INFERENCE_TIMEOUT_S}s)...",
        flush=True,
    )
    try:
        depth_output = run_with_timeout(
            depth_pipe,
            args=(image,),
            timeout=INFERENCE_TIMEOUT_S,
            label="Depth inference",
        )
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
                f"[vision_service]   DEPTH map: min={finite.min():.2f}m "
                f"max={finite.max():.2f}m mean={finite.mean():.2f}m "
                f"finite={finite.size}/{depth_map.size}",
                flush=True,
            )
        else:
            logger.error("Depth map contains NO finite values — depth estimation may have failed")
            print("[vision_service]   DEPTH ERROR: map is entirely non-finite", flush=True)
    except TimeoutError as exc:
        logger.error("Depth timed out: %s", exc)
        return jsonify({"error": f"depth estimation timed out: {exc}"}), 504
    except Exception as exc:
        logger.exception("Depth estimation failed: %s", exc)
        print(
            f"[vision_service]   DEPTH ERROR:\n{traceback.format_exc()}",
            flush=True,
        )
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
        f"[vision_service]   Candidates after depth filter: {len(candidates)}/{raw_box_count}"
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
            f"[vision_service]   ERROR: all {raw_box_count} YOLO boxes dropped. "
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
    except TimeoutError as exc:
        logger.error("Segmentation timed out: %s", exc)
        return jsonify({"error": f"segmentation timed out: {exc}"}), 504
    except Exception as exc:
        logger.exception("Path computation failed: %s", exc)
        print(
            f"[vision_service]   PATH ERROR:\n{traceback.format_exc()}",
            flush=True,
        )
        return jsonify({"error": f"path computation failed: {exc}"}), 500

    closest = min(candidates, key=lambda c: c["distance_m"]) if candidates else None
    voice_sentence = build_voice_sentence(closest, path, width)
    log_sentence = build_log_sentence(closest, width)

    t_total = time.monotonic() - t_frame
    logger.info(
        "predict done in %.2fs: detections=%d closest=%s path=%s(%s) voice=%r",
        t_total,
        len(candidates),
        closest["label"] if closest else None,
        path["status"],
        path["direction"],
        voice_sentence,
    )
    print(
        f"[vision_service] ── FRAME DONE in {t_total:.2f}s "
        f"dets={len(candidates)} "
        f"closest={closest['label'] if closest else None} "
        f"path={path['status']}({path['direction']}) "
        f"voice={voice_sentence!r} "
        f"mem={_rss_mb()} ──",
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
