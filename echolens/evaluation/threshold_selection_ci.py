#!/usr/bin/env python3
"""Uncertainty of the Doppler confidence threshold: re-select it by maximum F1 on resampled
validation frames and apply each choice to the unchanged test set. B-mode: threshold_selection_bmode.py.
"""
from echolens.paths import PATHS  # noqa: E402  (data locations: configs/paths.yaml)
import argparse, collections, json, os, random

D = f"{PATHS.doppler_coco}"
MERGE = {"TDI MV Lateral": "TDI MV annulus", "TDI MV Medial": "TDI MV annulus"}
mg = lambda c: MERGE.get(c, c)
GRID = [round(0.02 * i, 2) for i in range(0, 46)]
B, SEED = 2000, 0


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    I = (x1-x0)*(y1-y0)
    U = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - I
    return I/U if U > 0 else 0.0


def load(split, preddir):
    g = json.load(open(f"{D}/instances_{split}.json"))
    cat = {c["id"]: c["name"] for c in g["categories"]}
    img = {i["id"]: i["file_name"] for i in g["images"]}
    gtb = collections.defaultdict(list)
    for x in g["annotations"]:
        _, s = cat[x["category_id"]].split("_", 1)
        bb = x["bbox"]
        gtb[(x["image_id"], mg(s))].append([bb[0], bb[1], bb[0]+bb[2], bb[1]+bb[3]])
    preds = {}
    for iid, fn in img.items():
        p = os.path.join(preddir, fn.rsplit(".jpg", 1)[0] + ".txt")
        ds = []
        if os.path.exists(p):
            for l in open(p):
                q = l.split()
                if len(q) < 6:
                    continue
                k = int(float(q[0]))
                if k not in cat:
                    continue
                cx, cy, w, h, s = (float(v) for v in q[1:6])
                ds.append((s, mg(cat[k].split("_", 1)[1]),
                           [(cx-w/2)*640, (cy-h/2)*640, (cx+w/2)*640, (cy+h/2)*640]))
        ds.sort(key=lambda t: -t[0])
        preds[iid] = ds
    return gtb, preds


ap = argparse.ArgumentParser()
a = ap.parse_args()

VAL = load("val", PATHS.doppler_val_pred)
TEST = load("test", f"{PATHS.doppler_test_pred}")


def tabulate(gtb, preds):
    """Per frame and per threshold, the four additive quantities.

    P and R are both ratios of sums over frames -- the recall `matched` key
    (iid, class, gt index) is frame-local, so nothing couples two frames. That makes
    the bootstrap a sum over precomputed arrays instead of a rescoring, which is the
    difference between seconds and hours.
    """
    per = {}
    for iid, ds in preds.items():
        ngt = sum(len(v) for (i2, _), v in gtb.items() if i2 == iid)
        n = [0]*len(GRID); tp = [0]*len(GRID); mt = [0]*len(GRID)
        if ds:
            top1 = ds[0][1]
            seen = [set() for _ in GRID]
            for s, c, b in ds:
                if c != top1:
                    continue
                G = gtb.get((iid, c), [])
                best, bi = 0.0, None
                for j, x in enumerate(G):
                    v = iou(b, x)
                    if v > best:
                        best, bi = v, j
                hit = best >= 0.5
                for k, t in enumerate(GRID):
                    if s >= t:
                        n[k] += 1
                        if hit:
                            tp[k] += 1
                            if bi not in seen[k]:
                                seen[k].add(bi); mt[k] += 1
        per[iid] = (n, tp, mt, ngt)
    return per


def agg(per, frames):
    n = [0]*len(GRID); tp = [0]*len(GRID); mt = [0]*len(GRID); ngt = 0
    for iid in frames:
        a_, b_, c_, g_ = per[iid]
        ngt += g_
        for k in range(len(GRID)):
            n[k] += a_[k]; tp[k] += b_[k]; mt[k] += c_[k]
    out = []
    for k in range(len(GRID)):
        P = tp[k]/n[k] if n[k] else 0.0
        R = mt[k]/ngt if ngt else 0.0
        out.append((P, R, 2*P*R/(P+R) if P+R else 0.0))
    return out


vper, tper = tabulate(*VAL), tabulate(*TEST)
vframes, tframes = sorted(vper), sorted(tper)
print(f"validation {len(vframes)} frames | test {len(tframes)} frames")

vrows = agg(vper, vframes)
ki = max(range(len(GRID)), key=lambda k: vrows[k][2])
sel, f1b = GRID[ki], vrows[ki][2]
plateau = [GRID[k] for k in range(len(GRID)) if vrows[k][2] >= f1b - 0.01]
print(f"argmax-F1 threshold on validation = {sel} (val F1 {100*f1b:.1f}%)")
print(f"F1 plateau within 1 pp: {min(plateau)}-{max(plateau)} "
      f"({len(plateau)} of {len(GRID)} grid points)")
trows = agg(tper, tframes)
tP, tR, tF = trows[ki]
print(f"test at the selected threshold: P {100*tP:.1f}%  R {100*tR:.1f}%  "
      f"F1 {100*tF:.1f}%\n")

rng = random.Random(SEED)
sel_hist = collections.Counter()
outP, outR, outF = [], [], []
for _ in range(B):
    bs = [rng.choice(vframes) for _ in vframes]
    rows = agg(vper, bs)
    kb = max(range(len(GRID)), key=lambda k: rows[k][2])
    sel_hist[GRID[kb]] += 1
    P, R, F = trows[kb]
    outP.append(P); outR.append(R); outF.append(F)


def pct(v):
    v = sorted(v)
    return v[int(.025*len(v))], v[int(.975*len(v))]


print(f"SELECTION BOOTSTRAP: {B} resamples of the validation set, seed {SEED}")
print(f"  distinct thresholds chosen: {len(sel_hist)}, "
      f"range {min(sel_hist)}-{max(sel_hist)}")
tot = sum(sel_hist.values())
for t, c in sel_hist.most_common(8):
    k = GRID.index(t)
    print(f"     thr {t:<5} chosen {100*c/tot:5.1f}% of resamples"
          f"   -> test F1 {100*trows[k][2]:.1f}%")
flat = [t for t, c in sel_hist.items() for _ in range(c)]
lo, hi = pct(flat)
print(f"  selected threshold, 95% range: {lo} - {hi}")
print()
print("  TEST figures under a resampled selection:")
for nm, v, point in (("precision", outP, tP), ("recall", outR, tR), ("F1", outF, tF)):
    lo, hi = pct(v)
    print(f"     {nm:<10} selected {100*point:5.1f}%   "
          f"selection 95% interval [{100*lo:.1f}, {100*hi:.1f}]"
          f"   width {100*(hi-lo):.1f} pp")
print()
print("  Read this as: how much the reported test figure would move if the validation")
print("  set that chose the threshold had come out differently. It is NOT a test-set")
print("  sampling interval -- the Wilson/bootstrap intervals are that, and")
print("  the two are separate sources of uncertainty.")
