# Grounding DINO: frozen settings

Fixed on the internal validation set (163 frames, 931 queries) before either test set was used.

- repo: `IDEA-Research/grounding-dino-base`
- revision: `12bdfa3120f3e7ec7b434d90674b3396eccf88eb`
- software: transformers 4.52.4, torch 2.8.0+cu128

## Prompt

One pass per image. The prompt lists the structure names of the image's view, e.g. A4C:

    interatrial septum . interventricular septum . left atrium . left ventricle .
    left ventricular apex . left ventricular lateral wall . mitral valve .
    right atrium . right ventricle . right ventricular free wall . tricuspid valve .

The phrases, including the Doppler ones, are in `run_gdino.py` (`PHRASE`).

## Settings

- `box_threshold = 0.01`, so that the precision-recall curve is complete
- `text_threshold = 0.25` (default)
- at most 100 boxes per class and image, as in COCO evaluation

Each of the 900 candidate boxes is scored for each structure by the highest token score of its phrase (`dets_span`).
