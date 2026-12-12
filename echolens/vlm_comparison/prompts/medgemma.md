# MedGemma: frozen settings

- repo: `google/medgemma-4b-it`
- revision: `290cda5eeccbee130f987c4ad74a59ae6f196408`
- software: transformers 4.57.3
- decoding: greedy, seed 0

Prompt and box parser are those of Qwen2.5-VL (`qwen.md`), imported from `run_vlm.py`.

## Coordinates

Five conventions were scored on the five synthetic frames (`medgemma_coord_check.py`). None localized the rectangle;
`abs640` (pixels of the 640 x 640 image) scored highest and matches the range of the returned values, so it is used.

| convention | mean IoU | frames at IoU >= 0.5 |
|---|---|---|
| `abs640` | 0.0731 | 0/5 |
| `bins1024` | 0.0598 | 0/5 |
| `norm1000` | 0.0579 | 0/5 |
| `absresize896` | 0.0518 | 0/5 |
| `norm1` | 0.0000 | 0/5 |
