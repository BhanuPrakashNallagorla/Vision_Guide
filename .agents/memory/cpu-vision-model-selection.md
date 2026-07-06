---
name: CPU vision model selection for the Wayfinder pipeline
description: Why SegFormer b0 (not b1) and Depth-Anything-V2 Indoor (not Outdoor) were chosen for a CPU-only, close-range walking-navigation vision pipeline.
---

## SegFormer segmentation size: b0, not b1

Downscaling the input frame does NOT proportionally speed up a HuggingFace SegFormer
pipeline — its own internal preprocessing resizes to a fixed resolution regardless of
input size, so the model variant itself (not input resolution) dominates latency.

Measured on CPU at a 480p-height input: b1 ≈ 6.2s/frame, b0 ≈ 0.65s/frame (after
warmup) — roughly a 10x difference for one pipeline stage.

**Why:** A ~3s/frame end-to-end budget (YOLO + depth + segmentation) is infeasible
with b1 on CPU; b0 is the largest SegFormer Cityscapes variant that fits the budget.

**How to apply:** When tuning a CPU-only HF segmentation pipeline for latency, profile
each pipeline stage in isolation before assuming resizing the input is sufficient —
model variant choice matters far more than input resolution for transformer-based
segmentation models.

## Depth-Anything-V2 metric checkpoint: Indoor, not Outdoor

The "Outdoor" metric checkpoint is calibrated on KITTI-style vehicle dashcam driving
footage (scenes routinely 10-80m deep) and systematically over-estimates distance for
close-range, pedestrian-height, handheld photos — even for genuinely outdoor scenes
like a sidewalk or a person standing near a bus. Verified via pinhole-geometry
cross-check (known ~1.7m person height + bbox height + assumed phone FOV) against
model output on a test photo: Outdoor gave ~10-13m, pinhole estimate was ~3.5m, Indoor
(NYU-calibrated, close-range handheld domain) gave ~5-8m — much closer to the
geometric estimate.

**Why:** This app's actual camera framing (phone held at chest/eye height, pointed a
few meters ahead while walking) is far closer to NYU's handheld indoor capture domain
than KITTI's vehicle-mounted driving domain, even when the scene itself is outdoors.
Checkpoint name ("Indoor"/"Outdoor") describes training-data domain, not usage
environment — don't pick based on the literal word matching your use case.

**How to apply:** For any handheld/pedestrian-distance depth-estimation use case
(as opposed to vehicle/drone/long-range), prefer the Indoor metric checkpoint and
validate with a pinhole-geometry sanity check (real object height ÷ bbox height,
compared against known camera FOV) rather than trusting checkpoint naming alone.
