# Wayfinder

A mobile-friendly web app that helps visually impaired users navigate by pointing their phone camera ahead — it detects nearby objects and speaks out their distance and direction (e.g. "chair 1 meter to your left").

## Run & Operate

- Two workflows run the app: **Wayfinder** (React frontend, port 5173) and **Vision Service** (Python Flask, port 8000). Both auto-start; use the preview pane and select the Wayfinder workflow.
- The Vite dev server proxies `/api/vision` → `http://localhost:8000` so the frontend's `${BASE_URL}api/vision/predict` calls reach Flask directly.
- `pnpm --filter @workspace/wayfinder run typecheck` — typecheck the frontend
- Vision backend: `artifacts/api-server/vision_service/app.py` (Flask), runs as the "Vision Service" workflow on port 8000.
- No database or OpenAPI codegen involved — the frontend calls the Flask endpoint directly via `fetch`.
- **Clean install note:** `transformers`, `ultralytics`, `timm`, `accelerate` cannot be installed via `uv add` due to python-version marker conflicts in the workspace resolver. Run `scripts/post-merge.sh` after a fresh clone, or install manually: `VIRTUAL_ENV=$(python3 -c 'import site; print(site.getsitepackages()[0])' | sed 's|/lib/python.*/site-packages||') uv pip install transformers ultralytics timm accelerate huggingface-hub`

## Stack

- Frontend: React + Vite (`artifacts/wayfinder`), plain `fetch` (no generated API client, since the backend is Flask not the TS api-server)
- Backend: Python 3.11 + Flask, a second service inside the `api-server` artifact
- Object detection: `ultralytics` YOLO26n (`yolo26n.pt`, lightweight variant for CPU speed)
- Depth estimation: HuggingFace `transformers` pipeline, `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` (metric depth in meters — see Gotchas re: Indoor vs Outdoor checkpoint choice)
- Semantic segmentation (walkable path + wall/building/fence blocking): HuggingFace `transformers` pipeline, `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` (see Gotchas re: b0 vs b1)
- All frames are downscaled to 480px height before inference (aspect-preserved); detection boxes/path target are scaled back up to the original frame for the frontend to draw on
- Inference runs on CPU (no GPU in this environment); all three models load once at process startup, not per-request
- Full predict round-trip: ~1.3-2s/frame on this 480p pipeline (was 7-9s before the b0 segmentation swap)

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
- See `.agents/memory/cpu-vision-model-selection.md` for why SegFormer b0 (not b1) and the Indoor (not Outdoor) Depth-Anything-V2 checkpoint were chosen — both are non-obvious and easy to regress back to if re-optimizing this pipeline later.

## Pointers

- See the `pnpm-workspace` skill for workspace structure, TypeScript setup, and package details
