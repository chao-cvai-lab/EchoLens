#!/usr/bin/env python3
"""Per-structure COCO AP with cluster-bootstrap CIs.

Three levels, one code path:
  --level structure       21 internal structures, view-independent
  --level structure_view  54 internal structure-view classes
  --level doppler         11 Doppler flow classes, TDI MV merged

Aggregates only. Writes metrics/per_structure_ap_<level>.csv.
"""
import argparse, collections, csv, json, os, random
from faster_coco_eval import COCO, COCOeval_faster
from echolens.evaluation.cluster_map import cluster_of as _cluster_of

ALIAS = {"TV": "Tricuspid Valve", "Apex": "LV Apex"}
MERGE = {"TDI MV Lateral": "TDI MV annulus", "TDI MV Medial": "TDI MV annulus"}
B, SEED, NMS = 1000, 0, 0.7


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    i = (x1-x0)*(y1-y0)
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)


def nms(lst):
    out = []
    for s, b in sorted(lst, key=lambda t: -t[0]):
        if all(iou(b, kb) < NMS for _, kb in out):
            out.append((s, b))
    return out


def cluster_internal(fn):
    """Delegates to cluster_map -- the single definition of the unit (study)."""
    return _cluster_of(fn, "internal")


ap = argparse.ArgumentParser()
ap.add_argument("--level", required=True,
                choices=["structure", "structure_view", "doppler"])
ap.add_argument("--gt", required=True)
ap.add_argument("--pred-dir", required=True)
ap.add_argument("--queryset", default=None,
                help="restricts to the evaluated frames; required for the B-mode levels")
ap.add_argument("-B", type=int, default=B)
ap.add_argument("--tag", required=True,
                help="dataset tag for the output filename, e.g. internal_test or camus_box")
ap.add_argument("--cluster", choices=["study", "patient", "frame"], default=None,
                help="resampling unit; 'study' is the Study_ID from cluster_map.py.\n                     default: study for B-mode, frame for doppler")
a = ap.parse_args()

gt_all = json.load(open(a.gt))
cat_name = {c["id"]: c["name"] for c in gt_all["categories"]}
img_name = {i["id"]: i["file_name"] for i in gt_all["images"]}

if a.queryset:
    keep = {json.loads(l)["image_id"] for l in open(a.queryset)}
else:
    keep = set(img_name)
img_name = {i: f for i, f in img_name.items() if i in keep}


def key_of(nm):
    if a.level == "structure_view":
        v, st = nm.split("_", 1)
        return f"{v}_{ALIAS.get(st, st)}"
    st = nm.split("_", 1)[1]
    st = ALIAS.get(st, st)
    return MERGE.get(st, st) if a.level == "doppler" else st


# ---- GT and detections per frame, keyed by class
gtf = collections.defaultdict(lambda: collections.defaultdict(list))
for x in gt_all["annotations"]:
    if x["image_id"] not in keep:
        continue
    b = x["bbox"]
    gtf[x["image_id"]][key_of(cat_name[x["category_id"]])].append(
        [b[0], b[1], b[0]+b[2], b[1]+b[3]])

detf = collections.defaultdict(lambda: collections.defaultdict(list))
nmiss = 0
for iid, fn in img_name.items():
    p = os.path.join(a.pred_dir, fn.rsplit(".jpg", 1)[0] + ".txt")
    if not os.path.exists(p):
        nmiss += 1
        continue
    for line in open(p):
        q = line.split()
        if len(q) < 6:
            continue
        c = int(float(q[0]))
        nm = cat_name.get(c)
        if nm is None:
            continue
        cx, cy, w, h, s = (float(v) for v in q[1:6])
        x0, y0 = max(0.0, (cx-w/2)*640), max(0.0, (cy-h/2)*640)
        x1, y1 = min(640.0, (cx+w/2)*640), min(640.0, (cy+h/2)*640)
        if x1 <= x0 or y1 <= y0:
            continue
        detf[iid][key_of(nm)].append((s, [x0, y0, x1, y1]))
if a.level in ("structure", "doppler"):          # pooling creates duplicates
    for iid in detf:
        for k in detf[iid]:
            detf[iid][k] = nms(detf[iid][k])

classes = sorted({k for i in gtf for k in gtf[i]})
cid = {c: i+1 for i, c in enumerate(classes)}
frames = sorted(img_name)
# The cluster unit is a property of the DATASET, not of the level: CAMUS at
# --level structure is clustered by patient, not by internal study UID. Inferring it
# from the level crashed the CAMUS run, so it is now explicit.
unit = a.cluster or ("frame" if a.level == "doppler" else "study")
if unit == "frame":
    clus = {i: str(i) for i in frames}
elif unit == "patient":
    clus = {i: img_name[i].split("_")[0] for i in frames}
else:
    clus = {i: cluster_internal(img_name[i]) for i in frames}
byclus = collections.defaultdict(list)
for i in frames:
    byclus[clus[i]].append(i)
cl_keys = sorted(byclus)
print(f"level={a.level} | {len(frames)} frames | {len(classes)} classes | "
      f"{len(cl_keys)} clusters (unit={unit}) | missing pred files {nmiss}")


def evaluate(draw):
    """draw = list of cluster keys (with repeats). Returns {class: AP50,AP75,AP5095,AR100}"""
    images, anns, dets = [], [], []
    aid = 1
    nid = 0
    for ck in draw:
        for src in byclus[ck]:
            nid += 1
            images.append({"id": nid, "width": 640, "height": 640})
            for k, gs in gtf[src].items():
                for g in gs:
                    anns.append(dict(id=aid, image_id=nid, category_id=cid[k],
                                     bbox=[g[0], g[1], g[2]-g[0], g[3]-g[1]],
                                     area=(g[2]-g[0])*(g[3]-g[1]), iscrowd=0))
                    aid += 1
            for k, ds in detf[src].items():
                if k not in cid:
                    continue
                for s, b in ds:
                    dets.append(dict(image_id=nid, category_id=cid[k], score=s,
                                     bbox=[b[0], b[1], b[2]-b[0], b[3]-b[1]]))
    cg = COCO({"images": images, "annotations": anns,
               "categories": [{"id": v, "name": k} for k, v in cid.items()]})
    e = COCOeval_faster(cg, cg.loadRes(dets), "bbox")
    e.params.imgIds = [im["id"] for im in images]
    e.evaluate(); e.accumulate()
    pr = e.eval["precision"]          # [T, R, K, A, M]
    rc = e.eval["recall"]             # [T, K, A, M]
    out = {}
    for k, j in cid.items():
        ki = j - 1
        def ap(ti=None):
            v = pr[:, :, ki, 0, 2] if ti is None else pr[ti, :, ki, 0, 2]
            v = v[v > -1]
            return float(v.mean()) if v.size else float("nan")
        r = rc[:, ki, 0, 2]
        r = r[r > -1]
        out[k] = (ap(0), ap(5), ap(), float(r.mean()) if r.size else float("nan"))
    return out


point = evaluate(cl_keys)
rng = random.Random(SEED)
reps = collections.defaultdict(lambda: collections.defaultdict(list))
for bi in range(a.B):
    draw = [rng.choice(cl_keys) for _ in cl_keys]
    r = evaluate(draw)
    for k, v in r.items():
        for mi in range(4):
            if v[mi] == v[mi]:
                reps[k][mi].append(v[mi])
    if (bi+1) % 200 == 0:
        print(f"   bootstrap {bi+1}/{a.B}")

METR = ["AP50", "AP75", "AP50:95", "AR@100"]
rows = []
nbox = {c: sum(len(gtf[i].get(c, [])) for i in frames) for c in classes}
ncl = {c: len({clus[i] for i in frames if gtf[i].get(c)}) for c in classes}
print(f"\n{'class':<26}{'n':>5}{'ncl':>5}" + "".join(f"{m:>22}" for m in METR))
for c in sorted(classes, key=lambda c: -nbox[c]):
    cells = []
    row = dict(level=a.level, cls=c, n_boxes=nbox[c], n_clusters=ncl[c])
    for mi, m in enumerate(METR):
        v = sorted(reps[c][mi])
        pt = point[c][mi]
        if v:
            lo, hi = v[int(.025*len(v))], v[int(.975*len(v))]
        else:
            lo = hi = float("nan")
        cells.append(f"{pt:.3f} [{lo:.3f},{hi:.3f}]")
        row[m] = f"{pt:.4f}"; row[m+"_lo"] = f"{lo:.4f}"; row[m+"_hi"] = f"{hi:.4f}"
    print(f"{c:<26}{nbox[c]:>5}{ncl[c]:>5}" + "".join(f"{x:>22}" for x in cells)
          + ("  thin" if nbox[c] < 15 or ncl[c] < 5 else ""))
    rows.append(row)

# unweighted mean over classes, labelled as such
print()
for mi, m in enumerate(METR):
    vals = [point[c][mi] for c in classes if point[c][mi] == point[c][mi]]
    print(f"   unweighted mean over {len(vals)} classes, {m:<8} {sum(vals)/len(vals):.4f}")
# The output name must carry the DATASET as well as the level: keyed on level alone,
# the CAMUS structure-level run silently overwrote the internal one.
out = f"metrics/per_structure_ap_{a.level}_{a.tag}.csv"
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"\nwrote {out}  (B={a.B}, seed {SEED}, clusters resampled)")
print("'thin' marks classes with <15 GT boxes or <5 contributing clusters; their")
print("bootstrap intervals are wide or degenerate and should be read with the n.")
