"""Build the COCO file of the manual CAMUS boxes (640 x 640 letterbox space, internal 54-class ids) from YOLO labels."""
from echolens.paths import PATHS  # noqa: E402  (data locations: configs/paths.yaml)
import json, os, re, sys, glob

if len(sys.argv) != 3:
    raise SystemExit("usage: python -m echolens.external_validation.camus.build_camus_box_coco_gt <label_folder> <out.json>")
GT_DIR, OUT = sys.argv[1], sys.argv[2]
YAML = os.path.join(GT_DIR, "dataset_class_names.yaml")

names = re.findall(r"'([^']*)'", open(YAML).read().split("names:", 1)[1])
internal = re.findall(r"'([^']*)'", open(
    f"{PATHS.bmode_coco}/dataset.yaml").read().split("names:", 1)[1])
assert names == internal, "class list differs from the internal dataset.yaml"

images, anns = [], []
aid = 1
for iid, f in enumerate(sorted(glob.glob(os.path.join(GT_DIR, "*.txt"))), start=1):
    stem = os.path.basename(f)[:-4]
    images.append({"id": iid, "file_name": stem + ".jpg", "width": 640, "height": 640})
    for line in open(f):
        p = line.split()
        if len(p) < 5:
            continue
        c = int(p[0]); cx, cy, w, h = (float(v) for v in p[1:5])
        bw, bh = w * 640, h * 640
        x, y = cx * 640 - bw / 2, cy * 640 - bh / 2
        anns.append({"id": aid, "image_id": iid, "category_id": c,
                     "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 0})
        aid += 1
json.dump({"images": images, "annotations": anns,
           "categories": [{"id": i, "name": n} for i, n in enumerate(names)]},
          open(OUT, "w"))
print(f"wrote {OUT}: {len(images)} images, {len(anns)} annotations, {len(names)} categories")
print(f"annotated classes: {len({a['category_id'] for a in anns})}")
