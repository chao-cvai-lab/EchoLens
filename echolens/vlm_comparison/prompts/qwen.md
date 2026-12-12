# Qwen2.5-VL: frozen prompt

Fixed on the internal validation set (163 frames, 931 queries) before either test set was used.

- repo: `Qwen/Qwen2.5-VL-72B-Instruct`
- revision: `89c86200743eec961a297729e7990e8f2ddbc4c5`
- software: transformers 4.52.4, torch 2.8.0+cu128
- decoding: greedy, seed 0

## Prompt

One prompt per structure:

```
You are given a single frame from a transthoracic echocardiogram, {VIEW_FULL_NAME} view.
Locate this cardiac structure: {STRUCTURE_NAME} ({STRUCTURE_DEFINITION}).
The image is 640 x 640 pixels.
Return only JSON, with no other text:
{"structure": "{STRUCTURE_CODE}", "present": true or false, "box": [x_min, y_min, x_max, y_max]}
Use pixel coordinates of this image. If the structure is not visible, set "present" to false and "box" to null.
```

View names, structure names and definitions: `evaluation/query_definitions.py`. Template: `run_vlm.py`.

## Coordinates and parsing

Qwen2.5-VL returns pixels of its resized input image (640 -> 644); boxes are scaled back to 640 x 640 and clipped. This
convention was chosen on five synthetic frames (`qwen_coord_check.py`; mean IoU 0.989).

The first JSON object of the reply is read. `present: false` is a declined answer; a reply without a positive-area box is
a miss.
