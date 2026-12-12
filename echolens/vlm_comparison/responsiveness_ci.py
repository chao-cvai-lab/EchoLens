#!/usr/bin/env python
"""Study-bootstrap CIs of image responsiveness, corr(prediction - prior, reference - prior), for each box parameter on the
internal test set. The prior is kept fixed across resamples.
"""
import json, collections
import numpy as np, pandas as pd
from echolens.evaluation.cluster_map import cluster_of as _cluster_of

QS   = "logs/queryset_internal_test.jsonl"
PUB  = "metrics/skill_vs_prior_internal_test.csv"
OUT  = "metrics/responsiveness_ci.csv"
B, SEED = 1000, 0
PARAM = ["cx", "cy", "w", "h"]
ARMS = [("echolens",   "raw/echolens_internal_test_dets.jsonl",                "det"),
        ("gdino",      "raw/gdino_internal_test.jsonl",                        "det"),
        ("qwen72b",    "raw/qwen25vl-72b_zeroshot_view_internal_test.jsonl",   "vlm"),
        ("medgemma4b", "raw/medgemma-4b-it_zeroshot_view_internal_test.jsonl", "vlm")]


def cluster_of(file_name):
    """Delegates to cluster_map -- the single definition of the unit (study)."""
    return _cluster_of(file_name, "internal")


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
    return np.array([(b[0]+b[2])/2, (b[1]+b[3])/2, b[2]-b[0], b[3]-b[1]], float)


qs = [json.loads(l) for l in open(QS)]
qs = [q for q in qs if q["present_in_gt"]]

acc = collections.defaultdict(list)
for q in qs:
    for g in q["gt_boxes_xyxy"]:
        acc[q["structure_view_class"]].append(g)
prior = {k: np.median(np.array(v), axis=0) for k, v in acc.items()}

clusters = sorted({cluster_of(q["file_name"]) for q in qs})
cidx = {c: i for i, c in enumerate(clusters)}
print(f"{len(qs)} present queries | {sum(len(q['gt_boxes_xyxy']) for q in qs)} GT boxes "
      f"| {len(clusters)} clusters (study)")

# per-arm, per-record deviation pairs, tagged with cluster
dev = {}
for nm, path, kind in ARMS:
    pred = load_det(path) if kind == "det" else load_vlm(path)
    rows_c, rows_p, rows_g = [], [], []
    for q in qs:
        pv = cwh(prior[q["structure_view_class"]])
        b = pred.get((q["image_id"], q["structure_code"]))
        bv = cwh(b) if b is not None else pv      # no prediction -> fall back to prior
        for g in q["gt_boxes_xyxy"]:
            rows_c.append(cidx[cluster_of(q["file_name"])])
            rows_p.append(bv - pv)
            rows_g.append(cwh(g) - pv)
    dev[nm] = (np.array(rows_c), np.array(rows_p), np.array(rows_g))


def rvec(dp, dg):
    return np.array([np.corrcoef(dp[:, k], dg[:, k])[0, 1] if dp[:, k].std() > 1e-9 else 0.0
                     for k in range(4)])


# ---- check the point estimates against skill_vs_prior.py ----------------------
pub = pd.read_csv(PUB).set_index("arm")
point = {}
for nm, _, _ in ARMS:
    c, dp, dg = dev[nm]
    point[nm] = rvec(dp, dg)
    assert len(c) == pub.loc[nm, "n"], f"{nm}: n {len(c)} != reference {pub.loc[nm,'n']}"
    for k, p in enumerate(PARAM):
        got, exp = round(float(point[nm][k]), 4), float(pub.loc[nm, f"r_{p}"])
        assert abs(got - exp) < 1e-9, f"{nm} r_{p}: recomputed {got} != reference {exp}"
print(f"point estimates match {PUB} for all 4 arms x 4 parameters")

# ---- cluster bootstrap, same draws for every arm ----------------------------
rng = np.random.default_rng(SEED)
draws = [rng.choice(len(clusters), size=len(clusters), replace=True) for _ in range(B)]
# precompute record indices per cluster, per arm
byc = {nm: [np.where(dev[nm][0] == j)[0] for j in range(len(clusters))] for nm, _, _ in ARMS}

reps = {nm: np.empty((B, 4)) for nm, _, _ in ARMS}
for bi, d in enumerate(draws):
    for nm, _, _ in ARMS:
        sel = np.concatenate([byc[nm][j] for j in d])
        _, dp, dg = dev[nm]
        reps[nm][bi] = rvec(dp[sel], dg[sel])

rows = []
for nm, _, _ in ARMS:
    for k, p in enumerate(PARAM):
        lo, hi = np.percentile(reps[nm][:, k], [2.5, 97.5])
        rows.append(dict(arm=nm, param=p, r=round(float(point[nm][k]), 4),
                         ci_lo=round(float(lo), 4), ci_hi=round(float(hi), 4),
                         boot_sd=round(float(reps[nm][:, k].std(ddof=1)), 4),
                         n_boxes=int(len(dev[nm][0])), n_clusters=len(clusters), n_boot=B))
df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)
print(df.to_string(index=False))
print(f"\nwrote {OUT}")
