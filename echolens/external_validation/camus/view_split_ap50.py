"""CAMUS AP50 by whether the assigned view is correct, with patient-bootstrap CIs.

Uses the 100 highest-scoring detections of each frame, without NMS (as the internal comparison in view_call_both_rules).
"""
import argparse, json, os, collections, csv
import numpy as np

from echolens import ontology
from echolens.paths import PATHS
from echolens.postprocessing.view_assignment import ALIAS, implied_view

B, SEED, MAXDETS = 1000, 0, 100
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--pred-dir", default=None, help="raw EchoLens predictions on CAMUS (default: paths camus_pred)")
ap.add_argument("--gt", default=None, help="manual CAMUS boxes, COCO (default: paths camus_GT_boxes)")
ap.add_argument("--out", default="metrics/camus_view_split_ap50.csv")
args = ap.parse_args()
PRED = args.pred_dir or PATHS.camus_pred
GT = args.gt or PATHS.camus_GT_boxes

names = ontology.bmode_classes()
cat_pred = dict(enumerate(names))
key = lambda nm: ALIAS.get(nm.split("_", 1)[1], nm.split("_", 1)[1])

g = json.load(open(GT))
gcat = {c["id"]: c["name"] for c in g["categories"]}
assert [gcat[i] for i in sorted(gcat)] == names, "GT and prediction class lists differ"
fname = {im["id"]: im["file_name"] for im in g["images"]}
frames = sorted(fname)
ref_view = {i: ("A2C" if "_2CH_" in fname[i] else "A4C") for i in frames}
patient = {i: fname[i].split("_")[0] for i in frames}

gt = collections.defaultdict(lambda: collections.defaultdict(list))
for a in g["annotations"]:
    x, y, w, h = a["bbox"]
    assert gcat[a["category_id"]].split("_")[0] == ref_view[a["image_id"]]
    gt[a["image_id"]][key(gcat[a["category_id"]])].append([x, y, x + w, y + h])

raw, full = {}, {}
for i in frames:
    d = []
    for line in open(os.path.join(PRED, fname[i].rsplit(".jpg", 1)[0] + ".txt")):
        z = line.split()
        c = int(float(z[0])); cx, cy, w, h, s = map(float, z[1:6])
        d.append((s, cat_pred[c], [(cx - w / 2) * 640, (cy - h / 2) * 640, (cx + w / 2) * 640, (cy + h / 2) * 640]))
    full[i] = d
    raw[i] = [(s, key(n), b) for s, n, b in sorted(d, key=lambda t: -t[0])[:MAXDETS]]


def implied(dets, rule):
    return implied_view([(s, n.split("_", 1)[0], key(n)) for s, n, _ in dets], rule)


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    I = (x1 - x0) * (y1 - y0)
    return I / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - I)


pf = {}
for i in frames:
    per, bycat = {}, collections.defaultdict(list)
    for s, k, b in raw[i]:
        bycat[k].append((s, b))
    for k in set(bycat) | set(gt[i]):
        G = gt[i].get(k, []); used = [False] * len(G); sc, tp = [], []
        for s, b in sorted(bycat.get(k, []), key=lambda t: -t[0]):
            best, bi = 0.5, -1
            for j, gg in enumerate(G):
                if not used[j]:
                    v = iou(b, gg)
                    if v >= best:
                        best, bi = v, j
            sc.append(s); tp.append(bi >= 0)
            if bi >= 0:
                used[bi] = True
        per[k] = (np.array(sc), np.array(tp, bool), len(G))
    pf[i] = per
keys = sorted({k for i in frames for k in pf[i]})
REC = np.linspace(0, 1, 101)


def ap50(ids):
    tot = n = 0
    for k in keys:
        rows = [pf[i][k] for i in ids if k in pf[i]]
        ng = sum(r[2] for r in rows)
        if ng == 0:
            continue
        n += 1
        sc = np.concatenate([r[0] for r in rows]); tp = np.concatenate([r[1] for r in rows])
        if sc.size == 0:
            continue
        t = tp[np.argsort(-sc, kind="stable")]
        ctp, cfp = np.cumsum(t), np.cumsum(~t)
        rc, pr = ctp / ng, ctp / np.maximum(ctp + cfp, 1e-12)
        pr = np.maximum.accumulate(pr[::-1])[::-1]
        idx = np.searchsorted(rc, REC, side="left")
        q = np.where(idx < len(pr), pr[np.minimum(idx, len(pr) - 1)], 0.0)
        tot += q.mean()
    return tot / n if n else float("nan")


def ci(ids):
    by = collections.defaultdict(list)
    for i in ids:
        by[patient[i]].append(i)
    cl = sorted(by); rng = np.random.default_rng(SEED); reps = []
    for _ in range(B):
        v = ap50([i for j in rng.choice(len(cl), len(cl)) for i in by[cl[j]]])
        if not np.isnan(v):
            reps.append(v)
    return np.percentile(reps, [2.5, 97.5]), len(cl)


print(f"{len(frames)} frames, {sum(len(v) for i in frames for v in gt[i].values())} reference boxes; "
      f"all frames AP50 {ap50(frames):.4f}")
out = []
for rule in ("max_per_structure", "conf_mass"):
    imp = {i: implied(full[i], rule) for i in frames}
    off = collections.Counter(imp[i] for i in frames if imp[i] != ref_view[i])
    print(f"\n{rule}: implied view matches {sum(imp[i] == ref_view[i] for i in frames)}/200; mismatched views: {dict(off)}")
    for nm, ids in (("matches", [i for i in frames if imp[i] == ref_view[i]]),
                    ("differs", [i for i in frames if imp[i] != ref_view[i]])):
        p = ap50(ids); (lo, hi), ncl = ci(ids)
        nbox = sum(len(v) for i in ids for v in gt[i].values())
        print(f"  {nm:<8} AP50 {p:.3f} [{lo:.3f}, {hi:.3f}]  {len(ids)} frames, {ncl} patients, {nbox} boxes")
        out.append(dict(rule=rule, stratum=nm, ap50=round(p, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                        n_frames=len(ids), n_patients=ncl, n_boxes=nbox))
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
