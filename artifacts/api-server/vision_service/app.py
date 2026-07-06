"""
Wayfinder vision service.

Flask backend that accepts a single camera frame, runs object detection
(YOLO) and metric depth estimation (Depth Anything V2), and returns one
short spoken sentence describing the closest/most relevant object.

Scope is intentionally narrow: no segmentation, no OCR, no tracking across
frames. One image in, one sentence out.
"""

import io
import os
import logging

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
logger.info("Depth Anything V2 model loaded. Vision service ready.")


def describe_direction(box_center_x: float, image_width: int) -> str:
    fraction = box_center_x / image_width
    if fraction < LEFT_FRACTION:
        return "to your left"
    if fraction > RIGHT_FRACTION:
        return "to your right"
    return "ahead"


def format_distance(meters: float) -> str:
    if meters < 10:
        rounded = round(meters * 2) / 2  # nearest 0.5m
        if rounded == int(rounded):
            rounded = int(rounded)
        return f"{rounded} meter{'s' if rounded != 1 else ''}"
    rounded = round(meters)
    return f"{rounded} meters"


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
            }
        )

    if not candidates:
        sentence = "No obstacles detected."
        return jsonify({"sentence": sentence, "detections": []})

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
            "detections": len(candidates),
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8082))
    app.run(host="0.0.0.0", port=port, threaded=False)
