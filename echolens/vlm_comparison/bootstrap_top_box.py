#!/usr/bin/env python
"""Cluster-bootstrap CIs and paired differences for the top-box metrics of score_top_box.py (clusters: studies internally,
patients for CAMUS; the same resamples for every model).
"""
import argparse, json, collections
import numpy as np, pandas as pd
from echolens.vlm_comparison.score_top_box import iou, iomin, load_gdino, load_vlm
from echolens.evaluation.cluster_map import cluster_of as _cluster_of

WALLS = {"IVS", "LV Anterior Wall", "LV Inferior Wall", "LV Lateral Wall"}


def cluster_of(file_name, dataset):
    """Delegates to cluster_map -- the single definition of the unit (study)."""
    return _cluster_of(file_name, dataset)


def build_units(queries, getbox, dataset):
    """One record per GT box (present) or per absent probe, tagged with cluster.

    Mirrors score_top_box.score().
    """
    units = collections.defaultdict(list)   # cluster -> list of records
    for q in queries:
        cl = cluster_of(q["file_name"], dataset)
        pred = getbox(q["image_id"], q["structure_code"])
        if not q["present_in_gt"]:
            units[cl].append({"kind": "absent",
                              "fp": 1.0 if pred is not None else 0.0})
            continue
        for g in q["gt_boxes_xyxy"]:
            if pred is None:
                # score_top_box does NOT count a declined query toward low-IoU,
                # so it is excluded from the precision denominator: has_pred=0.
                units[cl].append({"kind": "gt", "iou": 0.0, "iomin": 0.0,
                                  "chit": 0.0, "hit": 0.0, "has_pred": 0.0})
                continue
            b = pred[1]
            i = iou(b, g)
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            units[cl].append({
                "kind": "gt", "iou": i, "iomin": iomin(b, g),
                "chit": 1.0 if (g[0] <= cx <= g[2] and g[1] <= cy <= g[3]) else 0.0,
                "hit": 1.0 if i >= 0.5 else 0.0, "has_pred": 1.0})
    return units


def agg(recs):
    """Overall top-box metrics from a flat list of records."""
    gt = [r for r in recs if r["kind"] == "gt"]
    ab = [r for r in recs if r["kind"] == "absent"]
    n_gt = len(gt)
    if n_gt == 0:
        return {k: float("nan") for k in
                ("recall", "mean_iou", "mean_iomin", "center_hit", "precision", "f1")}
    hits = sum(r["hit"] for r in gt)
    # low-IoU counts only present GT boxes that actually received a prediction
    lowiou = sum(r["has_pred"] for r in gt) - hits
    fp_absent = sum(r["fp"] for r in ab)
    denom = hits + fp_absent + lowiou
    rec = hits / n_gt
    prec = hits / denom if denom else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"recall": rec,
            "mean_iou": float(np.mean([r["iou"] for r in gt])),
            "mean_iomin": float(np.mean([r["iomin"] for r in gt])),
            "center_hit": float(np.mean([r["chit"] for r in gt])),
            "precision": prec, "f1": f1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queryset", required=True)
    ap.add_argument("--dataset", required=True, choices=["internal", "camus"])
    ap.add_argument("--model", action="append", required=True,
                    help="name=path:kind  (kind = det | vlm)")
    ap.add_argument("--reference", default="echolens",
                    help="arm that paired differences are computed FROM")
    ap.add_argument("--scope", default="all", choices=["all", "nonwall"])
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    queries = [json.loads(l) for l in open(args.queryset)]
    if args.scope == "nonwall":
        queries = [q for q in queries if q["structure_code"] not in WALLS]

    arms = {}
    for spec in args.model:
        name, rest = spec.split("=", 1)
        path, kind = rest.rsplit(":", 1)
        if kind == "det":
            top = load_gdino(path)
            getbox = lambda i, c, t=top: t[(i, c)][0] if t.get((i, c)) else None
        else:
            pr = load_vlm(path)
            getbox = lambda i, c, p=pr: p.get((i, c))
        arms[name] = build_units(queries, getbox, args.dataset)

    clusters = sorted(set().union(*[set(u) for u in arms.values()]))
    n_gt_tot = sum(1 for u in arms[args.reference].values() for r in u if r["kind"] == "gt")
    print(f"{len(queries)} queries | {n_gt_tot} GT boxes | {len(clusters)} clusters "
          f"({'patient' if args.dataset=='camus' else 'study'}) | scope={args.scope}")

    point = {m: agg([r for cl in clusters for r in arms[m][cl]]) for m in arms}

    rng = np.random.default_rng(args.seed)
    draws = [rng.choice(len(clusters), size=len(clusters), replace=True)
             for _ in range(args.iters)]

    boot = {m: [] for m in arms}
    for d in draws:
        picked = [clusters[j] for j in d]
        for m in arms:
            boot[m].append(agg([r for cl in picked for r in arms[m][cl]]))

    METRICS = ["recall", "mean_iou", "mean_iomin", "center_hit", "precision", "f1"]
    rows = []
    for m in arms:
        for k in METRICS:
            v = np.array([b[k] for b in boot[m]], dtype=float)
            v = v[~np.isnan(v)]
            rows.append({"arm": m, "metric": k, "point": round(point[m][k], 4),
                         "ci_lo": round(float(np.percentile(v, 2.5)), 4),
                         "ci_hi": round(float(np.percentile(v, 97.5)), 4),
                         "boot_sd": round(float(np.std(v, ddof=1)), 4),
                         "n_boot": len(v)})
    ci = pd.DataFrame(rows)
    ci.to_csv(f"metrics/bootstrap_ci_{args.tag}.csv", index=False)

    prows = []
    ref = args.reference
    for m in arms:
        if m == ref:
            continue
        for k in ["recall", "mean_iou"]:
            d = np.array([boot[ref][i][k] - boot[m][i][k] for i in range(args.iters)],
                         dtype=float)
            d = d[~np.isnan(d)]
            B = len(d)
            # two-sided bootstrap p: 2*min(P(d*<=0), P(d*>=0)), (count+1)/(B+1)
            p = 2 * min((np.sum(d <= 0) + 1) / (B + 1), (np.sum(d >= 0) + 1) / (B + 1))
            prows.append({"metric": k, "reference": ref, "comparator": m,
                          "diff_point": round(point[ref][k] - point[m][k], 4),
                          "ci_lo": round(float(np.percentile(d, 2.5)), 4),
                          "ci_hi": round(float(np.percentile(d, 97.5)), 4),
                          "p_two_sided": round(min(p, 1.0), 4),
                          "excludes_zero": bool(np.percentile(d, 2.5) > 0
                                                or np.percentile(d, 97.5) < 0),
                          "n_boot": B})
    pd.DataFrame(prows).to_csv(f"metrics/paired_differences_{args.tag}.csv", index=False)

    print("\n-- 95% cluster-bootstrap CIs --")
    print(ci.pivot(index="arm", columns="metric",
                   values=["point", "ci_lo", "ci_hi"])
            .reindex(columns=METRICS, level=1).to_string())
    print(f"\n-- paired differences ({ref} minus comparator) --")
    print(pd.DataFrame(prows).to_string(index=False))
    print(f"\nwrote metrics/bootstrap_ci_{args.tag}.csv and "
          f"metrics/paired_differences_{args.tag}.csv")
    print(f"iters={args.iters} seed={args.seed}; p resolution floor = {1/(args.iters+1):.4f}")


if __name__ == "__main__":
    main()
