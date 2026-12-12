"""Doppler scoring of EchoLens and the comparison models.

One unit per queried signal with a reference box: the model's highest-scoring box for that signal against the
best-matching reference box (IoU >= 0.5 and >= 0.1), and its area relative to the median reference box. No box = a miss.
"""
import argparse, csv, json, os, statistics

from echolens.vlm_comparison.score_top_box import iou, load_gdino, load_vlm


def load_yolo(folder, gt, queries):
    names = {c["id"]: c["name"].split("_", 1)[1] for c in json.load(open(gt))["categories"]}
    best = {}
    for fn, image_id in {q["file_name"]: q["image_id"] for q in queries}.items():
        for line in open(os.path.join(folder, os.path.splitext(fn)[0] + ".txt")):
            c, cx, cy, w, h, s = (float(v) for v in line.split()[:6])
            k = (image_id, names[int(c)])
            if k not in best or s > best[k][0]:
                best[k] = (s, [(cx - w / 2) * 640, (cy - h / 2) * 640, (cx + w / 2) * 640, (cy + h / 2) * 640])
    return best


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queryset", required=True)
    ap.add_argument("--gt", required=True, help="COCO file, for the class names of the raw EchoLens predictions")
    ap.add_argument("--model", action="append", required=True, help="name=path:kind, kind = yolo (folder) | gdino | vlm")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    queries = [json.loads(l) for l in open(args.queryset)]
    rows = []
    for spec in args.model:
        name, rest = spec.split("=", 1)
        path, kind = rest.rsplit(":", 1)
        if kind == "yolo":
            top = load_yolo(path, args.gt, queries)
        elif kind == "gdino":
            top = {k: v[0] for k, v in load_gdino(path).items()}
        else:
            top = load_vlm(path)
        n = hit50 = hit10 = 0
        ratios = []
        for q in queries:
            refs = q["gt_boxes_xyxy"]
            if not refs:
                continue
            n += 1
            pred = top.get((q["image_id"], q["structure_code"]))
            if pred is None:
                continue
            best = max(iou(pred[1], g) for g in refs)
            hit50 += best >= 0.5
            hit10 += best >= 0.1
            ratios.append(area(pred[1]) / statistics.median(area(g) for g in refs))
        rows.append(dict(model=name, n=n, hit_iou50=round(hit50 / n, 4), hit_iou10=round(hit10 / n, 4),
                         area_ratio=round(statistics.median(ratios), 2)))
        print(rows[-1])

    out = f"metrics/doppler_comparison_{args.tag}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
