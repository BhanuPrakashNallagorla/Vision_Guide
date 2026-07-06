#!/bin/bash
set -e
pnpm install --frozen-lockfile
pnpm --filter db push

# Heavy ML packages (transformers, ultralytics, etc.) cannot be resolved
# by the workspace-level uv lock due to python-version marker conflicts.
# Install them directly into the venv as a workaround.
# See .agents/memory/ml-python-uv-install.md for details.
VENV_PATH="$(python3 -c 'import site; print(site.getsitepackages()[0])' | sed 's|/lib/python.*/site-packages||')"
VIRTUAL_ENV="$VENV_PATH" uv pip install \
  "accelerate>=1.7.0" \
  "huggingface-hub>=0.33.0" \
  "timm>=1.0.0" \
  "transformers>=4.50.0" \
  "ultralytics>=8.0.0"
