"""Build a query set (one JSON line per frame and structure-view class) from a COCO ground-truth file.

Category names follow ``<view>_<structure>``; boxes are written in pixels, xyxy.
--probes all        query every class of the frame's view, including classes with no box (an unannotated structure is absent)
--probes annotated  query only the classes annotated on the frame (CAMUS)
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os

from echolens.evaluation.query_definitions import DEFINITIONS


def frame_view(im: dict, annotated_classes, known_views) -> str:
    if im.get("view"):
        return im["view"]
    views = {c.split("_", 1)[0] for c in annotated_classes}
    if len(views) > 1:
        raise ValueError(f"{im['file_name']}: annotations from several views {sorted(views)}")
    if views:
        return views.pop()
    prefix = im["file_name"].split("_")[0]
    if prefix not in known_views:
        raise ValueError(f"{im['file_name']}: no annotation, no 'view' field and no view prefix in the file name")
    return prefix


def build(gt_path: str, images_dir: str, out: str, frame_list: str | None = None, probes: str = "all",
          definitions: str = "bmode") -> dict:
    view_full, struct_def = DEFINITIONS[definitions]
    gt = json.load(open(gt_path))
    cats = {c["id"]: c["name"] for c in gt["categories"]}

    # image_id -> class -> list of boxes (a class can carry several boxes on one frame; every box is scored)
    boxes = collections.defaultdict(lambda: collections.defaultdict(list))
    for a in gt["annotations"]:
        boxes[a["image_id"]][cats[a["category_id"]]].append(a["bbox"])

    view_classes = collections.defaultdict(list)          # every class of the taxonomy, per view, sorted
    for n in cats.values():
        view_classes[n.split("_", 1)[0]].append(n)
    for v in view_classes:
        view_classes[v].sort()

    if frame_list:
        by_stem = {im["file_name"].rsplit(".", 1)[0]: im for im in gt["images"]}
        with open(frame_list) as fh:
            images = [by_stem[r["file_name"].rsplit(".", 1)[0]] for r in csv.DictReader(fh)]
    else:
        images = sorted(gt["images"], key=lambda im: im["id"])

    n_q = n_pos = n_neg = 0
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        for im in images:
            iid, fn = im["id"], im["file_name"]
            view = frame_view(im, boxes[iid], view_classes)
            classes = view_classes[view] if probes == "all" else sorted(boxes[iid])
            for cls in classes:
                struct = cls.split("_", 1)[1]
                name, defn = struct_def[struct]
                gtboxes = [[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in boxes[iid].get(cls, [])]
                f.write(json.dumps({
                    "image_id": iid, "file_name": fn,
                    "image_path": os.path.join(images_dir, fn),
                    "view": view, "view_full": view_full[view],
                    "structure_view_class": cls, "structure_code": struct,
                    "structure_name": name, "structure_definition": defn,
                    "gt_boxes_xyxy": gtboxes, "n_gt": len(gtboxes),
                    "present_in_gt": len(gtboxes) > 0,
                }) + "\n")
                n_q += 1
                n_pos += len(gtboxes)
                n_neg += len(gtboxes) == 0

    expected = sum(len(b) for im in images for b in boxes[im["id"]].values())
    summary = {"frames": len(images), "queries": n_q, "gt_boxes": n_pos, "absent_probes": n_neg,
               "all_gt_boxes_covered": n_pos == expected}
    if n_pos != expected:
        raise RuntimeError(f"query set covers {n_pos} GT boxes, the frames hold {expected}")
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, help="COCO ground-truth json")
    ap.add_argument("--images", required=True, help="folder with the frames")
    ap.add_argument("--out", required=True, help="query set JSONL to write")
    ap.add_argument("--frame-list", default=None, help="CSV with a file_name column (default: every image)")
    ap.add_argument("--probes", choices=["all", "annotated"], default="all")
    ap.add_argument("--definitions", choices=sorted(DEFINITIONS), default="bmode")
    a = ap.parse_args(argv)
    s = build(a.gt, a.images, a.out, a.frame_list, a.probes, a.definitions)
    print(f"{a.out}: {s['frames']} frames, {s['queries']} queries, {s['gt_boxes']} GT boxes, "
          f"{s['absent_probes']} absent probes")


if __name__ == "__main__":
    main()
