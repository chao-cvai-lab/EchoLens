"""Convert EchoLens YOLO predictions into the detection JSONL that score_top_box.py
reads, so EchoLens and the baselines are scored by identical metric code
(matched top-1 operating point).

Reads the raw predictions (threshold 0.0, top 300 per frame).
"""
from echolens.paths import PATHS  # noqa: E402  (data locations: configs/paths.yaml)
import json, os, sys

queryset, split, out = sys.argv[1], sys.argv[2], sys.argv[3]
# optional 4th argument: prediction folder (default: paths bmode_test_pred)
PRED_DIR = sys.argv[4] if len(sys.argv) > 4 else f"{PATHS.bmode_test_pred}"
# split may instead be an explicit COCO GT json path (any dataset, e.g. CAMUS)
GT_PATH = split if split.endswith(".json") else f"{PATHS.bmode_coco}/instances_{split}.json"
print("pred dir:", PRED_DIR)
print("GT:", GT_PATH)
gt = json.load(open(GT_PATH))
cats = {c["id"]: c["name"] for c in gt["categories"]}
id2file = {im["id"]: im["file_name"] for im in gt["images"]}

per_img = {}
for line in open(queryset):
    q = json.loads(line)
    per_img.setdefault(q["image_id"], {"file_name": q["file_name"], "view": q["view"],
                                       "codes": []})
    if q["structure_code"] not in per_img[q["image_id"]]["codes"]:
        per_img[q["image_id"]]["codes"].append(q["structure_code"])

missing, nkept, nview = 0, 0, 0
with open(out, "w") as fo:
    for iid, d in per_img.items():
        stem = d["file_name"].rsplit(".", 1)[0]
        p = os.path.join(PRED_DIR, stem + ".txt")
        dets = []
        if not os.path.exists(p):
            missing += 1
        else:
            for line in open(p):
                parts = line.split()
                if len(parts) < 6:
                    continue
                c = int(float(parts[0]))
                cx, cy, w, h, s = (float(v) for v in parts[1:6])
                nm = cats.get(c)
                if nm is None:
                    continue
                view, code = nm.split("_", 1)
                # only the view's own classes are queried for this frame
                if view != d["view"]:
                    nview += 1
                    continue
                x0, y0 = max(0.0, (cx - w / 2) * 640), max(0.0, (cy - h / 2) * 640)
                x1, y1 = min(640.0, (cx + w / 2) * 640), min(640.0, (cy + h / 2) * 640)
                if x1 <= x0 or y1 <= y0:
                    continue
                dets.append({"c": code, "s": round(s, 5),
                             "b": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]})
        nkept += len(dets)
        fo.write(json.dumps({"image_id": iid, "file_name": d["file_name"],
                             "view": d["view"], "queried_codes": d["codes"],
                             "dets_span": dets, "dets_label": dets}) + "\n")
print(f"{len(per_img)} images, {nkept} detections kept, "
      f"{nview} dropped as other-view classes, {missing} missing pred files")
print("wrote", out)
