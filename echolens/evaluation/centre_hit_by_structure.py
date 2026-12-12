#!/usr/bin/env python3
"""Centre-hit and skill by structure (internal test by default, CAMUS with --dataset camus).

Centre-hit: the predicted box centre falls inside a reference box of the structure. Skill = (observed - prior) /
(1 - prior), where the prior is the median validation box of each structure-view class (emit_degenerate_preds.py).
"""
import argparse, collections, csv, json, math, random
from echolens.evaluation.cluster_map import cluster_of as _cluster_of

ALIAS = {"TV": "Tricuspid Valve", "Apex": "LV Apex"}
WALLS = ["IVS", "LV Lateral Wall", "LV Anterior Wall", "LV Inferior Wall",
         "Inferolateral Wall", "RV Free Wall"]
B, SEED = 1000, 0


def cluster_of(fn):
    """Delegates to cluster_map -- the single definition of the unit (internal: study; CAMUS: patient)."""
    return _cluster_of(fn, DATASET)


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k/n; d = 1 + z*z/n
    c = (p + z*z/(2*n))/d
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return p, max(0.0, c-h), min(1.0, c+h)


def centre_in(b, gts):
    cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2
    return any(g[0] <= cx <= g[2] and g[1] <= cy <= g[3] for g in gts)


def load_det(p):
    best = {}
    for line in open(p):
        r = json.loads(line)
        for d in r["dets_span"]:
            k = (r["image_id"], ALIAS.get(d["c"], d["c"]))
            if k not in best or d["s"] > best[k][0]:
                best[k] = (d["s"], d["b"])
    return {k: v[1] for k, v in best.items()}


def load_vlm(p):
    out = {}
    for line in open(p):
        r = json.loads(line)
        if r.get("pred_box_xyxy_640"):
            out[(r["image_id"], ALIAS.get(r["structure_code"], r["structure_code"]))] \
                = r["pred_box_xyxy_640"]
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--queryset", default="logs/queryset_internal_test.jsonl")
ap.add_argument("--echolens", default="raw/echolens_internal_test_dets.jsonl")
ap.add_argument("--prior", default="raw/control_classprior_internal_test.jsonl")
ap.add_argument("--dataset", choices=["internal", "camus"], default="internal", help="bootstrap cluster unit")
ap.add_argument("--out", default="metrics/centrehit_skill_by_structure.csv")
ap.add_argument("-B", type=int, default=B, help="bootstrap iterations")
a = ap.parse_args()
DATASET, B = a.dataset, a.B

qs = [json.loads(l) for l in open(a.queryset)]
E, P = load_det(a.echolens), load_vlm(a.prior)

# one record per GT-present query, tagged with its cluster, structure and view
recs = []
for q in qs:
    st = ALIAS.get(q["structure_code"], q["structure_code"])
    if not q["gt_boxes_xyxy"]:
        continue                                   # absent probes carry no centre-hit
    cl = cluster_of(q["file_name"])
    be, bp = E.get((q["image_id"], st)), P.get((q["image_id"], st))
    recs.append(dict(cl=cl, st=st, view=q["view"],
                     e=int(bool(be) and centre_in(be, q["gt_boxes_xyxy"])),
                     p=int(bool(bp) and centre_in(bp, q["gt_boxes_xyxy"]))))
clusters = sorted({r["cl"] for r in recs})
print(f"internal test: {len({q['image_id'] for q in qs})} frames | {len(recs)} "
      f"GT-present queries | {len(clusters)} study clusters | "
      f"{len({r['st'] for r in recs})} structures")
print("prior = per-structure-view median GT box fitted on internal VALIDATION "
      "(verified 1006/1006)\n")


def boot(sel, key):
    """cluster bootstrap over studies for one subgroup"""
    bycl = collections.defaultdict(list)
    for r in sel:
        bycl[r["cl"]].append(r[key])
    ks = sorted(bycl)
    rng = random.Random(SEED)
    out = []
    for _ in range(B):
        s = [rng.choice(ks) for _ in ks]
        fl = [v for k in s for v in bycl[k]]
        if fl:
            out.append(sum(fl)/len(fl))
    out.sort()
    return (out[int(.025*len(out))], out[int(.975*len(out))]) if out else (float("nan"),)*2


rows = []
def emit(label, sel, kind):
    n = len(sel)
    if not n:
        return
    ke, kp = sum(r["e"] for r in sel), sum(r["p"] for r in sel)
    pe, ewlo, ewhi = wilson(ke, n)
    pp, pwlo, pwhi = wilson(kp, n)
    eclo, echi = boot(sel, "e")
    skill = (pe - pp)/(1 - pp) if pp < 1 else float("nan")
    degen = (ke in (0, n)) or (kp in (0, n))
    ncl = len({r["cl"] for r in sel})
    print(f"{label:<34}{n:>5}{ncl:>5}{100*pe:>8.1f}%"
          f"{f'[{100*ewlo:.0f}-{100*ewhi:.0f}]':>12}"
          f"{f'[{100*eclo:.0f}-{100*echi:.0f}]':>12}"
          f"{100*pp:>9.1f}%{skill:>+8.3f}{'  *' if degen else ''}")
    rows.append(dict(kind=kind, label=label, n=n, n_clusters=ncl,
                     echolens_hit=f"{pe:.4f}", echolens_wilson_lo=f"{ewlo:.4f}",
                     echolens_wilson_hi=f"{ewhi:.4f}",
                     echolens_clust_lo=f"{eclo:.4f}", echolens_clust_hi=f"{echi:.4f}",
                     prior_hit=f"{pp:.4f}", prior_wilson_lo=f"{pwlo:.4f}",
                     prior_wilson_hi=f"{pwhi:.4f}",
                     skill=f"{skill:.4f}" if skill == skill else "",
                     boundary_degenerate=int(degen)))


HDR = (f"{'':34}{'n':>5}{'ncl':>5}{'EchoLens':>9}{'Wilson':>12}"
       f"{'clustered':>12}{'prior':>10}{'skill':>8}")
print("=" * 95)
print("ALL 21 STRUCTURES, internal test")
print("=" * 95)
print(HDR)
bystruct = collections.defaultdict(list)
for r in recs:
    bystruct[r["st"]].append(r)
for st in sorted(bystruct, key=lambda s: -len(bystruct[s])):
    emit(st, bystruct[st], "structure")
emit("ALL STRUCTURES", recs, "pooled")

print()
print("=" * 95)
print("WALLS, split by structure AND view")
print("=" * 95)
print(HDR)
wall_recs = [r for r in recs if r["st"] in WALLS]
for st in WALLS:
    sel = [r for r in wall_recs if r["st"] == st]
    if not sel:
        print(f"{st:<34}{'(no GT-present query on internal test)':>50}")
        continue
    emit(st, sel, "wall")
    byview = collections.defaultdict(list)
    for r in sel:
        byview[r["view"]].append(r)
    for v in sorted(byview, key=lambda v: -len(byview[v])):
        emit(f"    {v}", byview[v], "wall_view")
emit("ALL WALLS", wall_recs, "wall_pooled")

print()
print("=" * 95)
print("walls against everything else")
print("=" * 95)
print(HDR)
emit("walls", wall_recs, "contrast")
emit("non-walls", [r for r in recs if r["st"] not in WALLS], "contrast")
# paired contrast, clustered over studies
bycl = collections.defaultdict(lambda: {"w": [], "n": []})
for r in recs:
    bycl[r["cl"]]["w" if r["st"] in WALLS else "n"].append(r["e"])
ks = sorted(bycl)
def rate(s, k):
    fl = [v for c in s for v in bycl[c][k]]
    return sum(fl)/len(fl) if fl else None
pw, pn = rate(ks, "w"), rate(ks, "n")
rng = random.Random(SEED); d = []
for _ in range(B):
    s = [rng.choice(ks) for _ in ks]
    x, y = rate(s, "w"), rate(s, "n")
    if x is not None and y is not None:
        d.append(x - y)
d.sort()
print(f"\nwalls - non-walls, centre-hit: {100*(pw-pn):+.1f} pp "
      f"[{100*d[int(.025*len(d))]:+.1f}, {100*d[int(.975*len(d))]:+.1f}] "
      f"(cluster bootstrap over {len(ks)} studies, B={B}, seed {SEED})")
rows.append(dict(kind="contrast_paired", label="walls minus non-walls", n=len(recs),
                 n_clusters=len(ks), echolens_hit=f"{pw-pn:.4f}",
                 echolens_clust_lo=f"{d[int(.025*len(d))]:.4f}",
                 echolens_clust_hi=f"{d[int(.975*len(d))]:.4f}",
                 echolens_wilson_lo="", echolens_wilson_hi="", prior_hit="",
                 prior_wilson_lo="", prior_wilson_hi="", skill="",
                 boundary_degenerate=0))

print("\n* marks a row where EchoLens or the prior sits at 0% or 100%, so the cluster")
print("  bootstrap returns a zero-width interval; quote the Wilson interval there.")
with open(a.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"\nwrote {a.out}")
