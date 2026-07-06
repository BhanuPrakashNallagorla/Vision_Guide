---
name: Multi-service artifact.toml
description: adding a second [[services]] block (e.g. Python backend alongside Node) to an existing artifact
---

To add a second backend service to an existing artifact (e.g. a Python Flask service alongside the Node API server in the `api-server` artifact), append a new `[[services]]` array-of-tables entry after the first service's full config block (including its `[services.development]`/`[services.production...]` sub-tables). Nested `[services.xxx]` headers apply to whichever `[[services]]` entry was most recently opened — so each service's nested tables must immediately follow its own `[[services]]` block, before the next one starts.

Give the new service a distinct `localPort` and a more specific `paths` prefix (e.g. `["/api/vision"]` vs the existing `["/api"]"`) — the proxy matches most-specific-first so they don't conflict.

**Gotcha:** the `run` command in `[services.development]` executes with the artifact directory as cwd, not the repo root — use a path relative to the artifact dir (e.g. `python3 vision_service/app.py`), not the full `artifacts/<name>/...` path, or it fails with a doubled path.

Always edit via `verifyAndReplaceArtifactToml` (temp sibling file), never the toml directly.
