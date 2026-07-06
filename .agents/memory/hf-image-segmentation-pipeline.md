---
name: HF image-segmentation pipeline for semantic segmentation models
description: transformers' pipeline(task="image-segmentation") returns per-class full-size masks directly, no manual resize/argmax needed
---

For a semantic segmentation model (e.g. SegFormer fine-tuned on Cityscapes), `transformers.pipeline(task="image-segmentation", model=...)` auto-detects the semantic subtask and returns a list of `{"score": None, "label": <class name>, "mask": <PIL Image>}` — one entry per class present in the image, with the mask already upsampled to (close to) the original image size.

This means you don't need to manually run the model, take logits, argmax over classes, and interpolate to the original resolution — the pipeline does it. Just OR together the masks for the classes you care about (e.g. `{"road", "sidewalk"}` for a "walkable area" mask). Still worth defensively resizing (`mask.resize((width, height))`) in case the returned mask size doesn't exactly match the source image.

**Why:** saved a full manual segmentation post-processing implementation (resize logits, argmax, map class ids to labels) when building a walkable-area mask for the Wayfinder path-detection feature.
