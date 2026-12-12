"""Select the Doppler confidence threshold on validation and apply it once to the internal test set.

Detections of the frame's top-ranked class scoring >= t are kept. t is selected by maximum F1 (R1); R2 and R3 are
alternative rules printed for comparison. Recall is the share of reference boxes matched at IoU >= 0.5.
"""
from echolens.paths import PATHS  # noqa: E402  (data locations: configs/paths.yaml)
import json, os, collections, math, argparse
D = f"{PATHS.doppler_coco}"
MERGE = {"TDI MV Lateral": "TDI MV annulus", "TDI MV Medial": "TDI MV annulus"}
mg = lambda c: MERGE.get(c, c)
GRID = [round(0.02 * i, 2) for i in range(0, 46)]

def wil(k, n, z=1.96):
    if n == 0: return (float('nan'),) * 3
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0, c - h), min(1, c + h)
def ci(k, n):
    if n == 0: return "     n/a     "
    p, lo, hi = wil(k, n); return f"{100*p:5.1f}% [{100*lo:3.0f}-{100*hi:3.0f}]"
def iou(a, b):
    x0,y0,x1,y1 = max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])
    if x1<=x0 or y1<=y0: return 0.0
    I=(x1-x0)*(y1-y0); U=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-I
    return I/U if U>0 else 0.0

def load(split, preddir):
    g = json.load(open(f"{D}/instances_{split}.json"))
    cat = {c["id"]: c["name"] for c in g["categories"]}
    img = {i["id"]: i["file_name"] for i in g["images"]}
    gtb = collections.defaultdict(list)
    for a in g["annotations"]:
        _, s = cat[a["category_id"]].split("_", 1); b = a["bbox"]
        gtb[(a["image_id"], mg(s))].append([b[0], b[1], b[0]+b[2], b[1]+b[3]])
    preds = {}
    for iid, fn in img.items():
        p = os.path.join(preddir, fn.rsplit(".jpg", 1)[0] + ".txt"); ds = []
        if os.path.exists(p):
            for l in open(p):
                q = l.split()
                if len(q) < 6: continue
                k = int(float(q[0]))
                if k not in cat: continue
                cx, cy, w, h, s = (float(x) for x in q[1:6])
                ds.append((s, mg(cat[k].split("_", 1)[1]),
                           [(cx-w/2)*640, (cy-h/2)*640, (cx+w/2)*640, (cy+h/2)*640]))
        ds.sort(key=lambda t: -t[0]); preds[iid] = ds
    return gtb, preds

def score(gtb, preds, t):
    tp = n = 0; matched = set()
    for iid, ds in preds.items():
        if not ds: continue
        top1 = ds[0][1]
        for s, c, b in ds:
            if c != top1 or s < t: continue
            n += 1
            G = gtb.get((iid, c), [])
            best, bi = 0.0, None
            for j, x in enumerate(G):
                v = iou(b, x)
                if v > best: best, bi = v, j
            if best >= 0.5:
                tp += 1; matched.add((iid, c, bi))
    ngt = sum(len(v) for v in gtb.values())
    P = tp / n if n else 0.0
    R = len(matched) / ngt if ngt else 0.0
    return dict(t=t, n=n, tp=tp, P=P, R=R,
                F1=2*P*R/(P+R) if P+R else 0.0,
                per_frame=n/len(preds) if preds else 0.0, ngt=ngt)

def top_ranked(gtb, preds):
    """Frames whose top-ranked detection names a labelled signal type; signals whose best box of that type has IoU >= 0.5."""
    frame_cls = collections.defaultdict(set)
    for iid, c in gtb: frame_cls[iid].add(c)
    typed = sum(ds[0][1] in frame_cls[iid] for iid, ds in preds.items() if ds)
    found = 0
    for (iid, c), G in gtb.items():
        box = next((b for s, k, b in preds[iid] if k == c), None)
        found += box is not None and max(iou(box, x) for x in G) >= 0.5
    print(f"  signal type of the top-ranked detection correct {ci(typed, len(preds))} of {len(preds)} frames")
    print(f"  top-ranked box of each labelled signal type at IoU >= 0.5 {ci(found, len(gtb))} of {len(gtb)}")
    for true in sorted({c for _, c in gtb}):
        fr = [i for i in frame_cls if true in frame_cls[i]]
        wrong = collections.Counter(preds[i][0][1] for i in fr if preds[i] and preds[i][0][1] not in frame_cls[i])
        if wrong: print(f"    {true} ({len(fr)} frames) named as: {dict(wrong)}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--apply", type=float, default=None)
    a = ap.parse_args()
    VAL = load("val", PATHS.doppler_val_pred)
    rows = {t: score(*VAL, t) for t in GRID}
    print("=== internal VALIDATION sweep (selection set, 331 frames) ===")
    print(f"  {'thr':>5}{'emitted':>9}{'/frame':>8}{'precision':>11}{'recall':>9}{'F1':>8}")
    for t in GRID:
        r = rows[t]
        if round(t*100) % 6 == 0:
            print(f"  {t:>5}{r['n']:>9}{r['per_frame']:>8.2f}{100*r['P']:>10.1f}%{100*r['R']:>8.1f}%{100*r['F1']:>7.1f}%")
    best = max(GRID, key=lambda t: rows[t]["F1"])
    plateau = [t for t in GRID if rows[t]["F1"] >= rows[best]["F1"] - 0.01]
    r2 = min(plateau)
    cand = [t for t in GRID if rows[t]["R"] >= 0.80]
    r3 = max(cand, key=lambda t: rows[t]["P"]) if cand else None
    print(f"\n  R1 argmax F1                 -> thr {best}  (P {100*rows[best]['P']:.1f}% R {100*rows[best]['R']:.1f}% F1 {100*rows[best]['F1']:.1f}%)")
    print(f"  R2 smallest t within 1pp F1  -> thr {r2}   (plateau {min(plateau)}-{max(plateau)}, {len(plateau)} grid points)")
    if r3 is not None:
        print(f"  R3 max P s.t. recall>=80%    -> thr {r3}  (P {100*rows[r3]['P']:.1f}% R {100*rows[r3]['R']:.1f}%)")
    print(f"\n  SELECTED (R1, primary): thr {best}")
    if a.apply is not None:
        best = a.apply; print(f"  [override] applying thr {best}")
    print(f"\n=== applying thr {best} ONCE to held-out data ===")
    TEST = load("test", f"{PATHS.doppler_test_pred}")
    rt = score(*TEST, best)
    print(f"  internal TEST   emitted {rt['n']} ({rt['per_frame']:.2f}/frame)  "
          f"precision {ci(rt['tp'],rt['n'])}  recall {100*rt['R']:.1f}% ({rt['ngt']} GT boxes)")
    top_ranked(*TEST)
