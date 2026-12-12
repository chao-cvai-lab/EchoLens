#!/usr/bin/env python
"""Pooled AP50 on the internal B-mode test set by sex and LVEF, with study-bootstrap CIs.

--demo-root: folder with sop_to_study_anon_mapping.csv and echo_study_cohort_anon.xlsx.
"""
import argparse, collections, contextlib, io, json, os, re
import numpy as np, pandas as pd
from faster_coco_eval import COCO, COCOeval_faster


def ap50(gi, ga, cats, dets):
    with contextlib.redirect_stdout(io.StringIO()):
        c_gt = COCO({"images": gi, "annotations": ga, "categories": cats})
        if not dets:
            return 0.0
        E = COCOeval_faster(c_gt, c_gt.loadRes(dets), iouType="bbox")
        E.evaluate(); E.accumulate(); E.summarize()
    return float(E.stats[1])


def load(gt_json, queryset, pred_dir):
    gt = json.load(open(gt_json))
    qs = [json.loads(l) for l in open(queryset)]
    fname = {q["image_id"]: q["file_name"] for q in qs}
    imgs = {im["id"]: im for im in gt["images"] if im["id"] in fname}
    anns = collections.defaultdict(list)
    for a in gt["annotations"]:
        if a["image_id"] in fname:
            anns[a["image_id"]].append(a)
    dets = collections.defaultdict(list)
    for iid, fn in fname.items():
        f = os.path.join(pred_dir, fn.rsplit(".jpg", 1)[0] + ".txt")
        if not os.path.exists(f):
            continue
        for line in open(f):
            p = line.split()
            if len(p) < 6:
                continue
            c = int(float(p[0])); cx, cy, w, h, sc = map(float, p[1:6])
            x0, y0 = max(0.0, (cx - w / 2) * 640), max(0.0, (cy - h / 2) * 640)
            x1, y1 = min(640.0, (cx + w / 2) * 640), min(640.0, (cy + h / 2) * 640)
            if x1 > x0 and y1 > y0:
                dets[iid].append({"category_id": c, "bbox": [x0, y0, x1 - x0, y1 - y0],
                                  "score": sc})
    return gt["categories"], fname, imgs, anns, dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default=None, help="default: <bmode_coco>/instances_test.json")
    ap.add_argument("--queryset", default="logs/queryset_internal_test.jsonl")
    ap.add_argument("--pred-dir", default=None, help="raw EchoLens test predictions (default: paths bmode_test_pred)")
    ap.add_argument("--demo-root", required=True)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ef-cut", type=float, default=50.0)
    ap.add_argument("--out", default="metrics/subgroup_ap50.csv")
    a = ap.parse_args()

    from echolens.paths import PATHS
    cats, fname, imgs, anns, dets = load(a.gt or os.path.join(PATHS.bmode_coco, "instances_test.json"), a.queryset,
                                         a.pred_dir or PATHS.bmode_test_pred)
    IMG_STRIDE = max(imgs) + 1
    ANN_STRIDE = max(x["id"] for v in anns.values() for x in v) + 1

    # frame -> study -> demographics
    mp = pd.read_csv(f"{a.demo_root}/sop_to_study_anon_mapping.csv")
    sop2study = dict(zip(mp.sop_anonymized_id, mp.study_key))
    st = pd.read_excel(f"{a.demo_root}/echo_study_cohort_anon.xlsx", "studies", header=1)
    st = st.set_index("study_key")
    study_of = {iid: sop2study[re.search(r"(sop\d+)", fn).group(1)] for iid, fn in fname.items()}
    assert set(study_of.values()) <= set(st.index[st.split == "test"]), "non-test study"

    def ef_grp(s):
        v = st.loc[s, "echo: lv ejection fraction"]
        return np.nan if pd.isna(v) else (f"LVEF <{a.ef_cut:g}%" if v < a.ef_cut
                                          else f"LVEF ≥{a.ef_cut:g}%")
    factors = {
        "Overall": lambda s: "All",
        "Sex": lambda s: st.loc[s, "sex"].title(),
        "LVEF": ef_grp,
    }

    clusters = collections.defaultdict(list)          # study -> [image ids]
    for iid, s in study_of.items():
        clusters[s].append(iid)

    def build(picked):
        gi, ga, dd = [], [], []
        seen = collections.Counter()
        for s in picked:
            k = seen[s]; seen[s] += 1
            for iid in clusters[s]:
                im = imgs[iid]; nid = iid + k * IMG_STRIDE
                gi.append({"id": nid, "file_name": f"{nid}.jpg",
                           "width": im["width"], "height": im["height"]})
                for x in anns[iid]:
                    b = dict(x); b["image_id"] = nid; b["id"] = x["id"] + k * ANN_STRIDE
                    ga.append(b)
                for x in dets.get(iid, []):
                    y = dict(x); y["image_id"] = nid; dd.append(y)
        return gi, ga, dd

    rng = np.random.default_rng(a.seed)
    rows, diffs = [], []
    for fac, fn in factors.items():
        groups = collections.defaultdict(list)
        for s in sorted(clusters):
            g = fn(s)
            if not (isinstance(g, float) and np.isnan(g)):
                groups[g].append(s)
        boot = {}
        for g, studies in sorted(groups.items()):
            gi, ga, dd = build(studies)
            pt = ap50(gi, ga, cats, dd)
            bs = []
            for _ in range(a.iters):
                pick = [studies[j] for j in rng.integers(0, len(studies), len(studies))]
                gi, ga, dd = build(pick)
                bs.append(ap50(gi, ga, cats, dd))
            bs = np.array(bs); boot[g] = (pt, bs)
            n_fr = sum(len(clusters[s]) for s in studies)
            n_gt = sum(len(anns[i]) for s in studies for i in clusters[s])
            rows.append({"factor": fac, "subgroup": g, "n_studies": len(studies),
                         "n_frames": n_fr, "n_gt_boxes": n_gt, "ap50": round(pt, 3),
                         "ci_lo": round(np.percentile(bs, 2.5), 3),
                         "ci_hi": round(np.percentile(bs, 97.5), 3)})
            print(rows[-1], flush=True)
        if len(boot) == 2:
            (g1, (p1, b1)), (g2, (p2, b2)) = sorted(boot.items())
            d = b1 - b2; B = len(d)
            # p: same two-sided bootstrap p as bootstrap_top_box.py's paired differences
            p = min(1.0, 2 * min((np.sum(d <= 0) + 1) / (B + 1), (np.sum(d >= 0) + 1) / (B + 1)))
            diffs.append({"factor": fac, "contrast": f"{g1} − {g2}",
                          "diff": round(p1 - p2, 3),
                          "ci_lo": round(np.percentile(d, 2.5), 3),
                          "ci_hi": round(np.percentile(d, 97.5), 3),
                          "p_two_sided": round(p, 3)})
            print(diffs[-1], flush=True)

    pd.DataFrame(rows).to_csv(a.out, index=False)
    pd.DataFrame(diffs).to_csv(a.out.replace(".csv", "_diff.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(diffs).to_string(index=False))


if __name__ == "__main__":
    main()
