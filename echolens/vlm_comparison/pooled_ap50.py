"""Pooled structure-level AP50 of EchoLens and Grounding DINO.

All scored boxes of a structure are pooled whatever their view label, then NMS at IoU 0.7 within each structure. AP50 is
averaged over the structures that have reference boxes.
"""
import argparse, collections, csv, json, os

from faster_coco_eval import COCO, COCOeval_faster

from echolens.vlm_comparison.score_top_box import ALIAS, iou


def nms(dets, thr=0.7):
    out = []
    for s, b in sorted(dets, key=lambda t: -t[0]):
        if all(iou(b, kept) < thr for _, kept in out):
            out.append((s, b))
    return out


def load_jsonl(path):
    out = collections.defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        for d in r["dets_span"]:
            out[(r["image_id"], ALIAS.get(d["c"], d["c"]))].append((d["s"], d["b"]))
    return out


def load_yolo(folder, names, files):
    out = collections.defaultdict(list)
    for image_id, fn in files.items():
        for line in open(os.path.join(folder, os.path.splitext(fn)[0] + ".txt")):
            c, cx, cy, w, h, s = (float(v) for v in line.split()[:6])
            b = [max(0.0, (cx - w / 2) * 640), max(0.0, (cy - h / 2) * 640),
                 min(640.0, (cx + w / 2) * 640), min(640.0, (cy + h / 2) * 640)]
            if b[2] > b[0] and b[3] > b[1]:
                st = names[int(c)].split("_", 1)[1]
                out[(image_id, ALIAS.get(st, st))].append((s, b))
    return out


def coco_box(b):
    return dict(bbox=[b[0], b[1], b[2] - b[0], b[3] - b[1]], area=(b[2] - b[0]) * (b[3] - b[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queryset", required=True)
    ap.add_argument("--gt", required=True, help="COCO file, for the class names of the raw EchoLens predictions")
    ap.add_argument("--model", action="append", required=True, help="name=path:kind, kind = yolo (folder) | jsonl")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    names = {c["id"]: c["name"] for c in json.load(open(args.gt))["categories"]}
    queries = [json.loads(l) for l in open(args.queryset)]
    files = {q["image_id"]: q["file_name"] for q in queries}
    ref = [(q["image_id"], ALIAS.get(q["structure_code"], q["structure_code"]), g)
           for q in queries for g in q["gt_boxes_xyxy"]]
    cat = {s: i for i, s in enumerate(sorted({s for _, s, _ in ref}), start=1)}
    gt = COCO({"images": [{"id": i, "width": 640, "height": 640} for i in sorted(files)],
               "categories": [{"id": i, "name": s} for s, i in cat.items()],
               "annotations": [dict(id=n, image_id=i, category_id=cat[s], iscrowd=0, **coco_box(g))
                               for n, (i, s, g) in enumerate(ref, start=1)]})

    rows = []
    for spec in args.model:
        name, rest = spec.split("=", 1)
        path, kind = rest.rsplit(":", 1)
        raw = load_yolo(path, names, files) if kind == "yolo" else load_jsonl(path)
        dets = [dict(image_id=i, category_id=cat[s], score=sc, **coco_box(b))
                for (i, s), d in raw.items() if s in cat and i in files for sc, b in nms(d)]
        e = COCOeval_faster(gt, gt.loadRes(dets), "bbox")
        e.evaluate(); e.accumulate(); e.summarize()
        rows.append(dict(dataset=args.tag, model=name, n_detections=len(dets), AP50=f"{e.stats[1]:.4f}"))
        print(rows[-1])

    out = f"metrics/pooled_ap50_{args.tag}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
