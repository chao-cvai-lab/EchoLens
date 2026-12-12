"""Coordinate check for Grounding DINO on five synthetic 640 x 640 frames. Its boxes are already
returned in image pixels; passes at mean IoU >= 0.75 with every box at IoU >= 0.5.
"""
from echolens.paths import PATHS  # noqa: E402  (data locations: configs/paths.yaml)
import json, torch, numpy as np
from PIL import Image
from transformers import AutoProcessor, GroundingDinoForObjectDetection

MP = f"{PATHS.gdino_weights}"
PHRASE = "bright rectangle"
TEXT = "bright rectangle ."

def iou(a, b):
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    if inter <= 0:
        return 0.0
    ar = lambda z: (z[2] - z[0]) * (z[3] - z[1])
    return inter / (ar(a) + ar(b) - inter)

torch.manual_seed(0); np.random.seed(0)
proc = AutoProcessor.from_pretrained(MP)
model = GroundingDinoForObjectDetection.from_pretrained(MP).eval().cuda()

gt = json.load(open("sanity/synthetic/synthetic_gt.json"))
rows, ious = [], []
for name, box in gt.items():
    img = Image.open(f"sanity/synthetic/{name}.png").convert("RGB")
    inputs = proc(images=img, text=TEXT, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model(**inputs)
    res = proc.post_process_grounded_object_detection(
        out, inputs["input_ids"], threshold=0.05, text_threshold=0.05,
        target_sizes=[img.size[::-1]])[0]
    # highest-scoring box for the phrase
    best, bs = None, -1.0
    for bx, sc, lab in zip(res["boxes"], res["scores"], res["text_labels"]):
        if lab.strip().lower() in PHRASE and float(sc) > bs:
            bs, best = float(sc), [round(float(v), 2) for v in bx]
    i = iou(best, box) if best else 0.0
    ious.append(i)
    rows.append({"frame": name, "gt": box, "pred": best,
                 "score": round(bs, 4) if best else None, "iou": round(i, 4),
                 "n_det": len(res["boxes"]),
                 "labels": [l for l in res["text_labels"]]})
    print(f"{name:9s} gt={box} pred={best} score={bs:.3f} IoU={i:.4f}")

mean_iou = float(np.mean(ious))
n_pass = sum(1 for i in ious if i >= 0.5)
print(f"\nmean IoU {mean_iou:.4f}   boxes at IoU>=0.5: {n_pass}/{len(ious)}")
gate = mean_iou >= 0.75 and n_pass == len(ious)
print("GATE:", "PASS" if gate else "FAIL")
json.dump({"model": "grounding-dino-base", "phrase": PHRASE, "text_prompt": TEXT,
           "box_threshold": 0.05, "text_threshold": 0.05,
           "mean_iou": mean_iou, "n_iou_ge_0.5": n_pass, "n": len(ious),
           "gate_pass": gate, "per_frame": rows},
          open("logs/gdino_coord_check.json", "w"), indent=2)
print("wrote logs/gdino_coord_check.json")
