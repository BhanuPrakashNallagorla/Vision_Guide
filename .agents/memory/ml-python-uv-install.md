---
name: ML package install via uv
description: transformers/ultralytics fail through the project's uv resolver but install fine directly into the venv
---

In this workspace's Python setup, the global `pyproject.toml` carries a huge `[tool.uv.sources]` block pinning hundreds of ML packages to a `pytorch-cpu` index, plus resolution-markers split across python 3.11/3.12+. Running the normal package-install path (`installLanguagePackages` / `uv add`) for packages like `transformers` can fail with an unsatisfiable-marker resolution error even though the package installs fine in isolation.

**Workaround:** install straight into the existing venv, bypassing the project resolver:

```
VIRTUAL_ENV=.pythonlibs uv pip install <package>
```

This worked for `transformers` and `ultralytics` after `torch`/`torchvision` were already present. It does not update `pyproject.toml`/`uv.lock`, so it's a workspace-local fix, not a tracked dependency — fine for dev, but note it if reproducibility across environments matters later.

Also: `ultralytics` (via opencv-python) needs system `libGL.so.1` — install via `installSystemDependencies(["libGL", "glib", "libglvnd", "mesa"])` or `cv2` import fails.
