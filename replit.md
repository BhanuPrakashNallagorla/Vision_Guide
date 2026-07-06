# Wayfinder

A mobile-friendly web app that helps visually impaired users navigate by pointing their phone camera ahead — it detects nearby objects and speaks out their distance and direction (e.g. "chair 1 meter to your left").

## Run & Operate

- Frontend (`wayfinder` artifact) and backend services run automatically via their workflows — use the preview pane, no manual start needed.
- `pnpm --filter @workspace/wayfinder run typecheck` — typecheck the frontend
- Vision backend: `artifacts/api-server/vision_service/app.py` (Flask), runs as the "Vision Service" workflow on port 8082, proxied at `/api/vision`.
- No database or OpenAPI codegen involved — the frontend calls the Flask endpoint directly via `fetch`.

## Stack

- Frontend: React + Vite (`artifacts/wayfinder`), plain `fetch` (no generated API client, since the backend is Flask not the TS api-server)
- Backend: Python 3.11 + Flask, a second service inside the `api-server` artifact
- Object detection: `ultralytics` YOLO26x (`yolo26x.pt`)
- Depth estimation: HuggingFace `transformers` pipeline, `depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf` (metric depth in meters)
- Inference runs on CPU (no GPU in this environment); both models load once at process startup, not per-request

## Where things live

- `artifacts/wayfinder/src/pages/home.tsx` — camera UI: getUserMedia, frame capture loop, SpeechSynthesis, start/stop
- `artifacts/api-server/vision_service/app.py` — Flask service: YOLO + depth inference, combines into one spoken sentence
- `artifacts/api-server/.replit-artifact/artifact.toml` — defines both the Node API server (port 8080, `/api`) and the Vision Service (port 8082, `/api/vision`) as two `[[services]]` entries

## Architecture decisions

- Vision backend lives as a second service inside the existing `api-server` artifact rather than a new artifact, since there's no standalone Python artifact type.
- Frontend awaits each vision response before scheduling the next capture (not a fixed setInterval) since CPU inference is slow — this naturally throttles the loop to the true round-trip time.
- Scope is intentionally narrow: no segmentation, OCR, or tracking — one frame in, one detection+distance sentence out.

## Product

- Live rear-camera preview with a Start/Stop button.
- Every ~2s (throttled by inference time), captures a frame, sends it to the backend, and speaks + displays the closest/most relevant object with its distance and left/right/ahead direction.

## User preferences

_Populate as you build — explicit user instructions worth remembering across sessions._

## Gotchas

- Heavy ML pip installs (`transformers`, `ultralytics`) may fail via the normal package-install path due to the workspace's global uv resolver constraints — see `.agents/memory/ml-python-uv-install.md` for the workaround.
- `ultralytics`/`opencv-python` require system `libGL.so.1` — install via Nix system packages if missing.

## Pointers

- See the `pnpm-workspace` skill for workspace structure, TypeScript setup, and package details
