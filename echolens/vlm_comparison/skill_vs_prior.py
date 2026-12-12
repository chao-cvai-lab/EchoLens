"""Image responsiveness: does a model's deviation from the image-independent prior box track the reference's deviation?

r_centered  corr(prediction - prior, reference - prior), centred within class
skill       1 - SSE_model / SSE_prior (0: no better than the prior)
"""
import argparse, json, collections
import numpy as np, pandas as pd

def load_q(path):
    return [json.loads(l) for l in open(path)]

def load_det(path):
    top = collections.defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        for d in r["dets_span"]:
            top[(r["image_id"], d["c"])].append((d["s"], d["b"]))
    for k in top:
        top[k].sort(key=lambda t: -t[0])
    return {k: v[0][1] for k, v in top.items()}

def load_vlm(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r["parse_status"] == "ok":
            out[(r["image_id"], r["structure_code"])] = r["pred_box_xyxy_640"]
    return out

def cwh(b):
    return np.array([(b[0]+b[2])/2, (b[1]+b[3])/2, b[2]-b[0], b[3]-b[1]])

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix*iy; u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i/u if u > 0 else 0.0

ap = argparse.ArgumentParser()
ap.add_argument("--queryset", required=True)
ap.add_argument("--model", action="append", required=True, help="name=path:det|vlm")
ap.add_argument("--tag", required=True)
a = ap.parse_args()

qs = [q for q in load_q(a.queryset) if q["present_in_gt"]]
# per-class prior = median GT box of that class, fitted on this same set (ORACLE)
acc = collections.defaultdict(list)
for q in qs:
    for g in q["gt_boxes_xyxy"]:
        acc[q["structure_view_class"]].append(g)
prior = {k: np.median(np.array(v), axis=0) for k, v in acc.items()}

arms = {}
for spec in a.model:
    nm, rest = spec.split("=", 1); path, kind = rest.rsplit(":", 1)
    arms[nm] = load_det(path) if kind == "det" else load_vlm(path)

PARAM = ["cx", "cy", "w", "h"]
rows = []
for nm, pred in arms.items():
    sse_m = np.zeros(4); sse_p = np.zeros(4)
    dp, dg = [], []
    wins = ties = n = 0
    for q in qs:
        cls = q["structure_view_class"]; pr = prior[cls]
        b = pred.get((q["image_id"], q["structure_code"]))
        for g in q["gt_boxes_xyxy"]:
            n += 1
            gv, pv = cwh(g), cwh(pr)
            bv = cwh(b) if b is not None else pv   # no prediction -> fall back to prior
            sse_m += (bv - gv)**2
            sse_p += (pv - gv)**2
            dp.append(bv - pv); dg.append(gv - pv)
            i_m = iou(b, g) if b is not None else iou(pr, g)
            i_p = iou(pr, g)
            wins += i_m > i_p + 1e-9; ties += abs(i_m - i_p) <= 1e-9
    dp, dg = np.array(dp), np.array(dg)
    r = [np.corrcoef(dp[:, k], dg[:, k])[0, 1] if dp[:, k].std() > 1e-9 else 0.0 for k in range(4)]
    skill = 1 - sse_m / sse_p
    rows.append(dict(arm=nm, n=n, **{f"skill_{p}": round(skill[k], 4) for k, p in enumerate(PARAM)},
                     **{f"r_{p}": round(r[k], 4) for k, p in enumerate(PARAM)},
                     win_rate=round(wins/n, 4), tie_rate=round(ties/n, 4)))
df = pd.DataFrame(rows)
df.to_csv(f"metrics/skill_vs_prior_{a.tag}.csv", index=False)
print(df.to_string(index=False))

# how stereotyped is the GT? spread of GT around its own class prior
sp = []
for q in qs:
    for g in q["gt_boxes_xyxy"]:
        sp.append(cwh(g) - cwh(prior[q["structure_view_class"]]))
sp = np.array(sp)
print(f"\nGT spread around its own class prior (px, sd): " +
      "  ".join(f"{p}={sp[:,k].std():.1f}" for k, p in enumerate(PARAM)))
print(f"prior IoU vs GT: mean {np.mean([iou(prior[q['structure_view_class']], g) for q in qs for g in q['gt_boxes_xyxy']]):.4f}")
