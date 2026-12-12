#!/usr/bin/env python3
"""View assignment under both rules (max_per_structure and conf_mass), internal and CAMUS: accuracy, per-view table,
confusion matrix, AUROC, and AP50 by whether the assigned view is correct.
"""
from echolens.paths import PATHS  # noqa: E402  (data locations: configs/paths.yaml)
import json, os, collections, csv
import numpy as np
from echolens.evaluation.cluster_map import cluster_of
from echolens.postprocessing.view_assignment import read_dets, implied_view, view_scores, ALIAS, RULES

B, SEED, MAXDETS = 1000, 0, 100
BM = f"{PATHS.bmode_coco}"
SETS = {
 "internal": dict(gt=f"{BM}/instances_test.json", qs="logs/queryset_internal_test.jsonl",
                  pred=(f"{PATHS.bmode_test_pred}"), clust="internal"),
 "camus":    dict(gt=PATHS.camus_GT_boxes, qs="logs/queryset_camus_box.jsonl",
                  pred=f"{PATHS.camus_pred}",
                  clust="camus"),
}
REC = np.linspace(0, 1, 101)


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    I = (x1 - x0) * (y1 - y0)
    return I / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - I)


def load(cfg):
    g = json.load(open(cfg["gt"]))
    cat = {c["id"]: c["name"] for c in g["categories"]}
    qs = [json.loads(l) for l in open(cfg["qs"])]
    fname = {q["image_id"]: q["file_name"] for q in qs}
    ref = {q["image_id"]: q["view"] for q in qs}
    key = lambda nm: ALIAS.get(nm.split("_", 1)[1], nm.split("_", 1)[1])
    gtb = collections.defaultdict(lambda: collections.defaultdict(list))
    for a in g["annotations"]:
        if a["image_id"] in fname:
            b = a["bbox"]
            gtb[a["image_id"]][key(cat[a["category_id"]])].append(
                [b[0], b[1], b[0]+b[2], b[1]+b[3]])
    raw, boxes = {}, {}
    for iid, fn in fname.items():
        raw[iid] = read_dets(cfg["pred"], fn, cat)
        p = os.path.join(cfg["pred"], fn.rsplit(".jpg", 1)[0] + ".txt")
        bb = []
        if os.path.exists(p):
            for line in open(p):
                z = line.split()
                if len(z) < 6 or int(float(z[0])) not in cat:
                    continue
                cx, cy, w, h, s = (float(v) for v in z[1:6])
                bb.append((s, key(cat[int(float(z[0]))]),
                           [(cx-w/2)*640, (cy-h/2)*640, (cx+w/2)*640, (cy+h/2)*640]))
        boxes[iid] = sorted(bb, key=lambda t: -t[0])[:MAXDETS]
    keys = sorted({key(n) for n in cat.values()})
    return fname, ref, gtb, raw, boxes, keys


def precompute(ids, gtb, boxes, keys):
    pf = {}
    for iid in ids:
        per = {}
        bycat = collections.defaultdict(list)
        for s, k, b in boxes[iid]:
            bycat[k].append((s, b))
        for k in set(list(bycat) + list(gtb[iid])):
            G = list(gtb[iid].get(k, []))
            used = [False]*len(G); sc, tp = [], []
            for s, b in sorted(bycat.get(k, []), key=lambda t: -t[0]):
                best, bi = 0.5, -1
                for j, gg in enumerate(G):
                    if used[j]:
                        continue
                    v = iou(b, gg)
                    if v >= best:
                        best, bi = v, j
                sc.append(s); tp.append(bi >= 0)
                if bi >= 0:
                    used[bi] = True
            per[k] = (np.array(sc), np.array(tp, bool), len(G))
        pf[iid] = per
    return pf


def ap50(pf, ids, keys):
    tot = n = 0
    for k in keys:
        ng = sum(pf[i][k][2] for i in ids if k in pf[i])
        if ng == 0:
            continue
        n += 1
        sc = [pf[i][k][0] for i in ids if k in pf[i]]
        tp = [pf[i][k][1] for i in ids if k in pf[i]]
        sc = np.concatenate(sc) if sc else np.zeros(0)
        tp = np.concatenate(tp) if tp else np.zeros(0, bool)
        if sc.size == 0:
            continue
        o = np.argsort(-sc, kind="stable"); t = tp[o]
        ctp = np.cumsum(t); cfp = np.cumsum(~t)
        rc = ctp/ng; pr = ctp/np.maximum(ctp+cfp, 1e-12)
        pr = np.maximum.accumulate(pr[::-1])[::-1]
        idx = np.searchsorted(rc, REC, side="left")
        q = np.where(idx < len(pr), pr[np.minimum(idx, len(pr)-1)], 0.0)
        q[idx >= len(pr)] = 0.0
        tot += q.mean()
    return tot/n if n else float("nan")


TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz   # NumPy 2 renamed trapz


def roc_auc(sc, lb):
    o = np.argsort(-np.asarray(sc)); y = np.asarray(lb)[o]
    P, N = y.sum(), len(y)-y.sum()
    if P == 0 or N == 0:
        return float("nan")
    return float(TRAPZ(np.concatenate([[0], np.cumsum(y)/P]),
                          np.concatenate([[0], np.cumsum(1-y)/N])))


def wil(k, n, z=1.96):
    if n == 0:
        return (float("nan"),)*2
    p = k/n; d = 1+z*z/n; c = (p+z*z/(2*n))/d
    h = z*(p*(1-p)/n + z*z/(4*n*n))**0.5/d
    return max(0, c-h), min(1, c+h)


rows_acc, rows_view, rows_ap, rows_auc, conf_out = [], [], [], [], []
for ds, cfg in SETS.items():
    fname, ref, gtb, raw, boxes, keys = load(cfg)
    ids = sorted(fname)
    pf = precompute(ids, gtb, boxes, keys)
    views = sorted({ref[i] for i in ids})
    print(f"\n{'='*74}\n{ds}: {len(ids)} frames, {len(views)} reference views\n{'='*74}")
    for rule in RULES:
        imp = {i: implied_view(raw[i], rule) for i in ids}
        k = sum(imp[i] == ref[i] for i in ids)
        lo, hi = wil(k, len(ids))
        print(f"\n-- rule = {rule} --")
        print(f"   implied-view accuracy {k}/{len(ids)} = {100*k/len(ids):.1f}% "
              f"[{100*lo:.0f}-{100*hi:.0f}]")
        # Skill over the degenerate predictor, because the two datasets have very
        # different chance floors: internal chooses among 11 views, CAMUS among 2.
        # Raw accuracy is not comparable across them; skill is.
        prev = collections.Counter(ref[i] for i in ids)
        maj = max(prev.values()) / len(ids)
        acc_v = k / len(ids)
        skill = (acc_v - maj) / (1 - maj) if maj < 1 else float("nan")
        print(f"   majority class {100*maj:.1f}% ({len(prev)} views) "
              f"-> skill {skill:+.3f}")
        rows_acc.append(dict(dataset=ds, rule=rule, k=k, n=len(ids),
                             n_views=len(prev),
                             accuracy=round(acc_v, 4),
                             wilson_lo=round(lo, 4), wilson_hi=round(hi, 4),
                             majority_rate=round(maj, 4),
                             uniform_chance=round(1/len(prev), 4),
                             skill_over_majority=round(skill, 4)))
        # per view
        for v in views:
            nref = sum(1 for i in ids if ref[i] == v)
            npred = sum(1 for i in ids if imp[i] == v)
            tp = sum(1 for i in ids if ref[i] == v and imp[i] == v)
            rl, rh = wil(tp, nref); pl, ph = wil(tp, npred)
            # The degenerate comparator for PRECISION on view v is "call every frame
            # v", which scores precision = prevalence of v. Recall has no useful
            # degenerate comparator: that same predictor scores recall 1.0.
            prev_v = nref / len(ids)
            pskill = ((tp/npred - prev_v) / (1 - prev_v)) if npred and prev_v < 1 else ""
            rows_view.append(dict(dataset=ds, rule=rule, view=v, n_reference=nref,
                                  n_predicted=npred, tp=tp,
                                  prevalence=round(prev_v, 4),
                                  recall=round(tp/nref, 4) if nref else "",
                                  recall_lo=round(rl, 4), recall_hi=round(rh, 4),
                                  precision=round(tp/npred, 4) if npred else "",
                                  precision_lo=round(pl, 4), precision_hi=round(ph, 4),
                                  precision_skill=round(pskill, 4) if pskill != "" else ""))
        # confusion
        for i in ids:
            conf_out.append(dict(dataset=ds, rule=rule, reference=ref[i],
                                 implied=imp[i] or ""))
        # AUROC
        aucs = []
        for v in views:
            vs = [view_scores(raw[i], views, rule)[v] for i in ids]
            lb = [1 if ref[i] == v else 0 for i in ids]
            a = roc_auc(vs, lb)
            aucs.append(a)
            rows_auc.append(dict(dataset=ds, rule=rule, view=v, n=sum(lb),
                                 auroc=round(a, 4)))
        macro = float(np.nanmean(aucs))
        rows_auc.append(dict(dataset=ds, rule=rule, view="MACRO", n=len(ids),
                             auroc=round(macro, 4)))
        print(f"   macro one-vs-rest AUROC {macro:.3f}")
        # AP50 by stratum
        strata = {"view MATCHES": [i for i in ids if imp[i] == ref[i]],
                  "view DIFFERS": [i for i in ids if imp[i] != ref[i]]}
        rng = np.random.default_rng(SEED)
        for nm, sub in strata.items():
            if not sub:
                continue
            point = ap50(pf, sub, keys)
            cl = sorted({cluster_of(fname[i], cfg["clust"]) for i in sub})
            by = collections.defaultdict(list)
            for i in sub:
                by[cluster_of(fname[i], cfg["clust"])].append(i)
            reps = []
            for _ in range(B):
                d = rng.choice(len(cl), size=len(cl), replace=True)
                v = ap50(pf, [i for j in d for i in by[cl[j]]], keys)
                if not np.isnan(v):
                    reps.append(v)
            l2, h2 = np.percentile(reps, [2.5, 97.5])
            print(f"   AP50 {nm:<13} {point:.4f} [{l2:.4f}, {h2:.4f}]  "
                  f"({len(sub)} frames, {len(cl)} clusters)")
            rows_ap.append(dict(dataset=ds, rule=rule, stratum=nm, point=round(point, 4),
                                ci_lo=round(float(l2), 4), ci_hi=round(float(h2), 4),
                                n_frames=len(sub), n_clusters=len(cl), n_boot=B))

for nm, rows in (("accuracy", rows_acc), ("per_view", rows_view), ("ap_by_stratum", rows_ap),
                 ("auroc", rows_auc), ("confusion", conf_out)):
    with open(f"metrics/view_rule_{nm}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"\nwrote metrics/view_rule_{{accuracy,per_view,ap_by_stratum,auroc,confusion}}.csv")
