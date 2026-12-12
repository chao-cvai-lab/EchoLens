"""Score the top box of each structure-view class: recall at IoU 0.5, mean IoU, centre-hit, precision and area ratio.

EchoLens and Grounding DINO: the highest-scoring box; vision-language models: the returned box. A miss scores 0.
"""
import argparse, json, collections
import numpy as np
import pandas as pd

ALIAS = {"TV": "Tricuspid Valve", "Apex": "LV Apex"}


def iou(a, b):
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    if inter <= 0:
        return 0.0
    ar = lambda z: (z[2] - z[0]) * (z[3] - z[1])
    u = ar(a) + ar(b) - inter
    return inter / u if u > 0 else 0.0


def iomin(a, b):
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    ar = lambda z: (z[2] - z[0]) * (z[3] - z[1])
    m = min(ar(a), ar(b))
    return inter / m if m > 0 else 0.0


def load_gdino(path):
    """(image_id, structure_code) -> list of (score, box) sorted desc."""
    top = collections.defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        for d in r["dets_span"]:
            top[(r["image_id"], d["c"])].append((d["s"], d["b"]))
    for k in top:
        top[k].sort(key=lambda t: -t[0])
    return top


def load_vlm(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r["parse_status"] == "ok":
            out[(r["image_id"], r["structure_code"])] = (1.0, r["pred_box_xyxy_640"])
    return out


def score(queries, getbox):
    """getbox(image_id, code) -> (score, box) or None."""
    hits = lowiou = fp_absent = 0
    n_gt = n_absent = n_pred_absent = 0
    ious, iomins, chits, ratios = [], [], [], []
    per_cls = collections.defaultdict(lambda: {"gt": 0, "hit": 0, "iou": []})

    for q in queries:
        pred = getbox(q["image_id"], q["structure_code"])
        cls = q["structure_view_class"]

        if not q["present_in_gt"]:
            n_absent += 1
            if pred is not None:
                fp_absent += 1
                n_pred_absent += 1
            continue

        for g in q["gt_boxes_xyxy"]:
            n_gt += 1
            per_cls[cls]["gt"] += 1
            if pred is None:
                ious.append(0.0); iomins.append(0.0); chits.append(0.0)
                per_cls[cls]["iou"].append(0.0)
                continue
            b = pred[1]
            i = iou(b, g)
            ious.append(i); iomins.append(iomin(b, g))
            per_cls[cls]["iou"].append(i)
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            chits.append(1.0 if (g[0] <= cx <= g[2] and g[1] <= cy <= g[3]) else 0.0)
            if i >= 0.5:
                hits += 1
                per_cls[cls]["hit"] += 1
                ag = (g[2] - g[0]) * (g[3] - g[1])
                if ag > 0:
                    ratios.append(((b[2] - b[0]) * (b[3] - b[1])) / ag)
            else:
                lowiou += 1

    denom = hits + fp_absent + lowiou
    prec = hits / denom if denom else float("nan")
    rec = hits / n_gt if n_gt else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "n_gt_boxes": n_gt, "hits": hits, "low_iou": lowiou,
        "n_absent_queries": n_absent, "fp_absent": fp_absent,
        "recall_at_0.5": rec, "precision": prec, "f1_at_0.5": f1,
        "mean_iou": float(np.mean(ious)) if ious else float("nan"),
        "mean_iomin": float(np.mean(iomins)) if iomins else float("nan"),
        "center_hit": float(np.mean(chits)) if chits else float("nan"),
        "median_area_ratio_on_hits": float(np.median(ratios)) if ratios else float("nan"),
        "fp_rate_absent": fp_absent / n_absent if n_absent else float("nan"),
    }, per_cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queryset", required=True)
    ap.add_argument("--gdino", default=None)
    ap.add_argument("--vlm", default=None)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    queries = [json.loads(l) for l in open(args.queryset)]
    print(f"{len(queries)} queries, "
          f"{sum(q['n_gt'] for q in queries)} GT boxes, "
          f"{sum(1 for q in queries if not q['present_in_gt'])} absent probes")

    if args.gdino:
        top = load_gdino(args.gdino)
        getbox = lambda i, c: top[(i, c)][0] if top.get((i, c)) else None
    else:
        preds = load_vlm(args.vlm)
        getbox = lambda i, c: preds.get((i, c))

    s, per_cls = score(queries, getbox)
    pc = pd.DataFrame([
        {"class": k, "n_gt": v["gt"], "hits": v["hit"],
         "recall_at_0.5": v["hit"] / v["gt"] if v["gt"] else float("nan"),
         "mean_iou": float(np.mean(v["iou"])) if v["iou"] else float("nan")}
        for k, v in sorted(per_cls.items())])
    pc["structure"] = [ALIAS.get(c.split("_", 1)[1], c.split("_", 1)[1]) for c in pc["class"]]
    pc.to_csv(f"metrics/top_box_{args.tag}_perclass.csv", index=False)

    df = pd.DataFrame([s])
    df.to_csv(f"metrics/top_box_{args.tag}.csv", index=False)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"wrote metrics/top_box_{args.tag}.csv and _perclass.csv ({len(pc)} classes)")


if __name__ == "__main__":
    main()
