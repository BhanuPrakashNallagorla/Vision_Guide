---
name: Wayfinder path overlay layering and arrow safety
description: How the path overlay PNG is layered and why the arrow safety check exists in compute_path.
---

## Overlay draw order (compute_path)

Three masks are drawn in this order so the arrow endpoint always visually lands on green:

1. `blocking_mask` (raw SegFormer wall/fence/building pixels) — dark red, alpha 80
2. `blocked_mask` (YOLO-carved + wall-shadow carved walkable pixels) — bright red, alpha 130
3. `open_mask` (walkable & not blocked) — green, alpha 90 — drawn LAST, overwrites anything beneath

**Why:** An earlier version only drew `blocked_mask` in red, leaving raw SegFormer wall pixels transparent. The arrow could visually appear to point into an uncoloured wall region even though the endpoint was technically in `open_mask`. Drawing walls first and open areas last closes that gap.

**How to apply:** Always draw blocking information before safe information; overlay ordering must match the set logic (`open_mask = walkable_mask & ~blocked_mask`).

## Arrow safety check

After `cv2.distanceTransform` + `cv2.minMaxLoc`, verify `open_mask[target_y, target_x]` is True (row, col ordering) before returning a target. If the check fails, set `path_found=False`, `target=None`, and use a distinct `reason` string (not the area-threshold partial reason) so logs stay meaningful.

**Why:** Distance-transform maximum can fall on a component boundary pixel due to integer rounding; a direct mask check is the only reliable guard.

## Key tuning values (current)

- `CONFIDENCE_THRESHOLD = 0.25` — ultralytics default; 0.35 silently dropped legitimate detections
- `BLOCK_DISTANCE_M = 8.0` — carves YOLO obstacles up to 8 m from the walkable mask; 3.0 left farther objects in the open path
- `MIN_OPEN_REGION_FRACTION = 0.04` — fraction of the lower-half search area that must be open
- `WALL_COLUMN_CHECK_FRACTION = 0.35` — fraction of frame height above a floor pixel to check for wall labels
