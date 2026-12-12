#!/usr/bin/env python
"""Precision, recall and matched-box IoU with cluster-bootstrap CIs (internal test by default, CAMUS with --gt etc.).

Two protocols: all boxes scoring >= 0.50, and the five highest-scoring boxes per frame (as in the MIMIC review), whose
recall is given both capped at five structures per frame and uncapped.
"""
from echolens.paths import PATHS  # noqa: E402  (data locations: configs/paths.yaml)
import json, os, collections
import numpy as np
from echolens.evaluation.cluster_map import cluster_of

ALIAS = {"TV": "Tricuspid Valve", "Apex": "LV Apex"}
NMS, TOPK, B, SEED = 0.7, 5, 1000, 0
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--gt", default=None, help="COCO GT (default: <bmode_coco>/instances_test.json)")
_ap.add_argument("--pred-dir", default=None, help="raw YOLO predictions (default: bmode_test_pred)")
_ap.add_argument("--queryset", default="logs/queryset_internal_test.jsonl")
_ap.add_argument("--dataset", choices=["internal", "camus"], default="internal", help="bootstrap cluster unit")
_ap.add_argument("--out", default="metrics/internal_operating_point_ci.csv")
_args = _ap.parse_args()
GT = _args.gt or f"{PATHS.bmode_coco}/instances_test.json"
PRED = _args.pred_dir or f"{PATHS.bmode_test_pred}"


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    I = (x1 - x0) * (y1 - y0)
    U = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - I
    return I / U if U > 0 else 0.0


g = json.load(open(GT))
cat = {c["id"]: c["name"] for c in g["categories"]}
so = lambda n: ALIAS.get(n.split("_", 1)[1], n.split("_", 1)[1])
vstruct = collections.defaultdict(set)
for n in cat.values():
    vstruct[n.split("_", 1)[0]].add(so(n))

qs = [json.loads(l) for l in open(_args.queryset)]
fname = {q["image_id"]: q["file_name"] for q in qs}
vof = {q["image_id"]: q["view"] for q in qs}
gtb = collections.defaultdict(list)
for x in g["annotations"]:
    if x["image_id"] not in fname:
        continue
    b = x["bbox"]
    gtb[(x["image_id"], so(cat[x["category_id"]]))].append(
        [b[0], b[1], b[0] + b[2], b[1] + b[3]])

raw = {}
for iid, fn in fname.items():
    p = os.path.join(PRED, fn.rsplit(".jpg", 1)[0] + ".txt")
    if not os.path.exists(p):
        continue
    dets = []
    for line in open(p):
        q = line.split()
        if len(q) < 6:
            continue
        c = int(float(q[0]))
        if c not in cat:
            continue
        cx, cy, w, h, s = (float(v) for v in q[1:6])
        dets.append((s, [(cx - w / 2) * 640, (cy - h / 2) * 640,
                         (cx + w / 2) * 640, (cy + h / 2) * 640], so(cat[c])))
    dets.sort(key=lambda t: -t[0])
    raw[iid] = dets
print(f"{len(raw)} test frames | {sum(len(v) for v in gtb.values())} GT boxes")


def per_frame(mode):
    """mode 'thr050' = (1) threshold, no cap; 'top5' = (2) cap 5, no threshold."""
    out = {}
    for iid, dets in raw.items():
        sel = [d for d in dets if d[0] >= 0.50] if mode == "thr050" else dets[:TOPK]
        grp = collections.defaultdict(list)
        for s, b, st in sel:
            grp[st].append((s, b))
        TP = U = 0
        hit = set()
        iou_sum = 0.0
        for st, lst in grp.items():
            kept = []
            for s, b in sorted(lst, key=lambda t: -t[0]):
                if all(iou(b, kb) < NMS for _, kb in kept):
                    kept.append((s, b))
            for s, b in kept:
                U += 1
                G = gtb[(iid, st)]
                if G:
                    best = max(iou(b, x) for x in G)
                    if best >= 0.5:
                        TP += 1
                        iou_sum += best
                        hit.add(st)
        exp = {st for st in vstruct[vof[iid]] if gtb[(iid, st)]}
        C = len(exp) if mode == "thr050" else min(TOPK, len(exp))
        out[iid] = dict(TP=TP, U=U, H=len(hit & exp), C=C,
                        C_unc=len(exp), iou_sum=iou_sum)
    return out


def agg(pf, ids):
    TP = sum(pf[i]["TP"] for i in ids); U = sum(pf[i]["U"] for i in ids)
    H = sum(pf[i]["H"] for i in ids);   C = sum(pf[i]["C"] for i in ids)
    S = sum(pf[i]["iou_sum"] for i in ids)
    Cu = sum(pf[i]["C_unc"] for i in ids)
    return dict(precision=TP / U if U else 0.0, recall=H / C if C else 0.0,
                recall_uncapped=H / Cu if Cu else 0.0,
                mean_iou_matched=S / TP if TP else float("nan"),
                TP=TP, U=U, H=H, C=C)


clusters = sorted({cluster_of(fname[i], _args.dataset) for i in raw})
by_cl = collections.defaultdict(list)
for i in raw:
    by_cl[cluster_of(fname[i], _args.dataset)].append(i)
print(f"{len(clusters)} study clusters | B={B}, seed {SEED}\n")

rng = np.random.default_rng(SEED)
draws = [rng.choice(len(clusters), size=len(clusters), replace=True) for _ in range(B)]

rows = []
for mode, label in (("thr050", "operating point, threshold 0.50 (no cap)"), ("top5", "top-5 per frame")):
    pf = per_frame(mode)
    point = agg(pf, list(raw))
    print(label)
    reps = collections.defaultdict(list)
    for d in draws:
        ids = [i for j in d for i in by_cl[clusters[j]]]
        a = agg(pf, ids)
        for k in ("precision", "recall", "recall_uncapped", "mean_iou_matched"):
            reps[k].append(a[k])
    for k in ("precision", "recall", "recall_uncapped", "mean_iou_matched"):
        v = np.array(reps[k], float)
        v = v[~np.isnan(v)]
        lo, hi = np.percentile(v, [2.5, 97.5])
        rows.append(dict(item=label.split()[0], protocol=mode, metric=k,
                         point=round(point[k], 4), ci_lo=round(float(lo), 4),
                         ci_hi=round(float(hi), 4), boot_sd=round(float(v.std(ddof=1)), 4),
                         n_clusters=len(clusters), n_boot=B))
        print(f"  {k:<18} {point[k]:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
    print(f"  (TP {point['TP']}, emissions {point['U']}, hits {point['H']}/{point['C']})\n")

import csv
with open(_args.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"wrote {_args.out}")
