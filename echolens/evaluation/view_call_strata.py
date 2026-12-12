#!/usr/bin/env python3
"""Internal view assignment: AP50 in frames with a correct and an incorrect assigned view, and the share of correctly
localized structures whose top class carries another view label. Study-bootstrap CIs.
"""
from echolens.paths import PATHS  # noqa: E402  (data locations: configs/paths.yaml)
import json, os, collections, csv
import numpy as np
from faster_coco_eval import COCO, COCOeval_faster
from echolens.evaluation.cluster_map import cluster_of

ALIAS = {"TV": "Tricuspid Valve", "Apex": "LV Apex"}
COCO_DIR = f"{PATHS.bmode_coco}"
PRED = (f"{PATHS.bmode_test_pred}")
QS = "logs/queryset_internal_test.jsonl"
B, SEED = 1000, 0

g = json.load(open(f"{COCO_DIR}/instances_test.json"))
cat_name = {c["id"]: c["name"] for c in g["categories"]}
qs = [json.loads(l) for l in open(QS)]
ref_view = {q["image_id"]: q["view"] for q in qs}
fname = {q["image_id"]: q["file_name"] for q in qs}
frames = sorted(fname)

raw = {}
for iid, fn in fname.items():
    p = os.path.join(PRED, fn.rsplit(".jpg", 1)[0] + ".txt")
    d = []
    if os.path.exists(p):
        for line in open(p):
            q = line.split()
            if len(q) < 6:
                continue
            c = int(float(q[0]))
            if c not in cat_name:
                continue
            cx, cy, w, h, s = (float(v) for v in q[1:6])
            d.append((s, cat_name[c], [(cx - w / 2) * 640, (cy - h / 2) * 640,
                                       (cx + w / 2) * 640, (cy + h / 2) * 640]))
    raw[iid] = sorted(d, key=lambda t: -t[0])

# ---- 1. the two rules -------------------------------------------------------
def implied_conf_mass(iid):
    m = collections.Counter()
    for s, nm, _ in raw[iid]:
        m[nm.split("_", 1)[0]] += s
    return m.most_common(1)[0][0] if m else None


def implied_max_per_structure(iid):
    """highest-confidence prediction PER STRUCTURE, then those sums by view"""
    best = {}
    for s, nm, _ in raw[iid]:
        v, st = nm.split("_", 1)
        st = ALIAS.get(st, st)
        if st not in best or s > best[st][0]:
            best[st] = (s, v)
    m = collections.Counter()
    for s, v in best.values():
        m[v] += s
    return m.most_common(1)[0][0] if m else None


rules = {"conf_mass": implied_conf_mass,
         "max_per_structure": implied_max_per_structure}
print(f"internal test: {len(frames)} frames\n")
print("1. Implied-view accuracy under each rule")
acc = {}
for label, fn in rules.items():
    imp = {i: fn(i) for i in frames}
    k = sum(imp[i] == ref_view[i] for i in frames)
    acc[label] = (imp, k)
    print(f"   {label:<46} {k}/{len(frames)} = {100*k/len(frames):.1f}%")
agree = sum(acc["conf_mass"][0][i]
            == acc["max_per_structure"][0][i] for i in frames)
print(f"   the two rules agree on {agree}/{len(frames)} frames "
      f"({100*agree/len(frames):.1f}%)")
IMP = acc["conf_mass"][0]          # the rule used below

# ---- 2. AP50 by view-match stratum -----------------------------------------
def key_of(nm):
    return ALIAS.get(nm.split("_", 1)[1], nm.split("_", 1)[1])


keys = sorted({key_of(n) for n in cat_name.values()})
kid = {k: i + 1 for i, k in enumerate(keys)}
anns_by_img = collections.defaultdict(list)
for a in g["annotations"]:
    if a["image_id"] in fname:
        anns_by_img[a["image_id"]].append(a)


def ap50(ids):
    """structure-level AP50 over these image ids (ids may repeat: bootstrap)."""
    imgs, anns, dets, aid = [], [], [], 1
    for n, iid in enumerate(ids):
        vid = 10 ** 7 + n                       # a fresh id per occurrence
        imgs.append({"id": vid, "width": 640, "height": 640})
        for a in anns_by_img[iid]:
            b = a["bbox"]
            anns.append({"id": aid, "image_id": vid,
                         "category_id": kid[key_of(cat_name[a["category_id"]])],
                         "bbox": b, "area": b[2] * b[3], "iscrowd": 0})
            aid += 1
        for s, nm, bx in raw[iid]:
            dets.append({"image_id": vid, "category_id": kid[key_of(nm)],
                         "bbox": [bx[0], bx[1], bx[2] - bx[0], bx[3] - bx[1]],
                         "score": s})
    if not anns or not dets:
        return float("nan")
    gt = COCO({"images": imgs, "annotations": anns,
               "categories": [{"id": v, "name": k} for k, v in kid.items()]})
    dt = gt.loadRes(dets)
    e = COCOeval_faster(gt, dt, "bbox")
    e.evaluate(); e.accumulate(); e.summarize()
    return float(e.stats[1])


match = [i for i in frames if IMP[i] == ref_view[i]]
mismatch = [i for i in frames if IMP[i] != ref_view[i]]
print(f"\n2. Structure-level AP50 by view-call stratum "
      f"({len(match)} match / {len(mismatch)} mismatch frames)")
rng = np.random.default_rng(SEED)
res = {}
for nm, ids in (("view MATCHES reference", match), ("view DIFFERS", mismatch)):
    cl = sorted({cluster_of(fname[i], "internal") for i in ids})
    by = collections.defaultdict(list)
    for i in ids:
        by[cluster_of(fname[i], "internal")].append(i)
    point = ap50(ids)
    reps = []
    for _ in range(B):
        d = rng.choice(len(cl), size=len(cl), replace=True)
        v = ap50([i for j in d for i in by[cl[j]]])
        if not np.isnan(v):
            reps.append(v)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    res[nm] = (point, lo, hi, len(ids), len(cl))
    print(f"   {nm:<24} AP50 {point:.4f}  [{lo:.4f}, {hi:.4f}]   "
          f"({len(ids)} frames, {len(cl)} clusters)")
print(f"   difference (match − differs): {res['view MATCHES reference'][0] - res['view DIFFERS'][0]:+.4f}")

# ---- 3. correct localizations carrying an off-reference view label ----------
gtb = collections.defaultdict(list)
for q in qs:
    st = ALIAS.get(q["structure_code"], q["structure_code"])
    for bx in q["gt_boxes_xyxy"]:
        gtb[(q["image_id"], st)].append(bx)


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    I = (x1 - x0) * (y1 - y0)
    return I / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - I)


per_frame = {}
for iid in frames:
    best = {}
    for s, nm, bx in raw[iid]:
        v, st = nm.split("_", 1)
        st = ALIAS.get(st, st)
        if st not in best or s > best[st][0]:
            best[st] = (s, v, bx)
    tot = off = 0
    for st, (s, v, bx) in best.items():
        G = gtb[(iid, st)]
        if G and max(iou(bx, x) for x in G) >= 0.5:
            tot += 1
            off += (v != ref_view[iid])
    per_frame[iid] = (off, tot)

cl = sorted({cluster_of(fname[i], "internal") for i in frames})
by = collections.defaultdict(list)
for i in frames:
    by[cluster_of(fname[i], "internal")].append(i)
O = sum(per_frame[i][0] for i in frames); T = sum(per_frame[i][1] for i in frames)
rng = np.random.default_rng(SEED)
reps = []
for _ in range(B):
    d = rng.choice(len(cl), size=len(cl), replace=True)
    ids = [i for j in d for i in by[cl[j]]]
    o = sum(per_frame[i][0] for i in ids); t = sum(per_frame[i][1] for i in ids)
    if t:
        reps.append(o / t)
lo3, hi3 = np.percentile(reps, [2.5, 97.5])
print(f"\n3. Correct localizations whose class carries a NON-reference view label")
print(f"   {O}/{T} = {100*O/T:.1f}%  [{100*lo3:.1f}, {100*hi3:.1f}]")

with open("metrics/view_call_strata.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["quantity", "stratum", "point", "ci_lo", "ci_hi", "n_frames",
                "n_clusters", "n_boot", "seed"])
    for label, (imp, k) in acc.items():
        w.writerow(["implied_view_accuracy", label, round(k/len(frames), 4), "", "",
                    len(frames), "", "", ""])
    for nm, (p, lo, hi, nf, nc) in res.items():
        w.writerow(["structure_AP50", nm, round(p, 4), round(float(lo), 4),
                    round(float(hi), 4), nf, nc, B, SEED])
    w.writerow(["offview_share_of_correct_localizations", "all frames", round(O/T, 4),
                round(float(lo3), 4), round(float(hi3), 4), len(frames), len(cl), B, SEED])
print("\nwrote metrics/view_call_strata.csv")
