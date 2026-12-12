"""Build 5 synthetic 640x640 frames, each one bright filled rectangle on dark background.
Known boxes are written to synthetic_gt.json in absolute pixel [x_min,y_min,x_max,y_max].
"""
import json, os
from PIL import Image, ImageDraw

OUT = os.path.join("sanity", "synthetic")   # in the working directory
os.makedirs(OUT, exist_ok=True)

# (name, box) -- spread across quadrants/centre, varied aspect ratios
CASES = [
    ("synth_tl", [ 64,  48, 224, 208]),   # top-left, square-ish
    ("synth_tr", [400,  32, 608, 160]),   # top-right, wide
    ("synth_c",  [256, 256, 384, 448]),   # centre, tall
    ("synth_bl", [ 48, 432, 240, 592]),   # bottom-left
    ("synth_br", [448, 448, 592, 592]),   # bottom-right, small
]

gt = {}
for name, box in CASES:
    img = Image.new("RGB", (640, 640), (12, 12, 12))
    d = ImageDraw.Draw(img)
    # inclusive-exclusive -> draw to x2-1,y2-1 so the bright area is exactly the box
    d.rectangle([box[0], box[1], box[2] - 1, box[3] - 1], fill=(245, 245, 245))
    img.save(os.path.join(OUT, name + ".png"))
    gt[name] = box

with open(os.path.join(OUT, "synthetic_gt.json"), "w") as f:
    json.dump(gt, f, indent=2)
print("wrote", len(gt), "frames to", OUT)
