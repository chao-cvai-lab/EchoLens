"""MIMIC-IV-ECHO B-mode review: precision of each reader and agreement between readers.

95% CIs: bootstrap over frames (2,000 iterations, seed 0). Detections without a verdict are left out. Recall is not
computed, because structures that were visible but not detected were not recorded.
"""
import collections
import csv
import json

import numpy as np

from echolens.paths import PATHS

B, SEED = 2000, 0


def load():
    """{frame: [(reader 1 verdict, reader 2 verdict, structure), ...]} and {frame: (view verdict 1, view verdict 2)}."""
    r1 = json.load(open(PATHS.mimic_bmode_reader1))                      # JSON export of the review page
    dets, views = collections.defaultdict(list), {}
    for r in csv.DictReader(open(PATHS.mimic_bmode_reader2)):            # detection CSV export of the review page
        if r.get("in_review_set", "true") != "true":
            continue
        a = r1[r["image"]]
        dets[r["image"]].append((a["dets"].get(str(int(r["det_rank"]) - 1)), r["verdict"], r["structure"]))
        views[r["image"]] = (a.get("vc_correct"), r["vc_correct"])
    assert set(dets) == set(r1), "the two readers reviewed different frames"
    return dict(dets), views


def ratio(num, den):
    return num / den if den else float("nan")


def kappa(pairs):
    po = np.mean([a == b for a, b in pairs])
    pe = sum(np.mean([a == k for a, _ in pairs]) * np.mean([b == k for _, b in pairs]) for k in {x for p in pairs for x in p})
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main():
    dets, views = load()
    frames = sorted(dets)
    ok = ("tp", "fp")
    rows = []

    def report(metric, stat, over=frames, n=""):
        rng = np.random.default_rng(SEED)
        reps = [stat([over[i] for i in rng.choice(len(over), len(over))]) for _ in range(B)]
        lo, hi = np.nanpercentile(reps, [2.5, 97.5])
        rows.append(dict(metric=metric, point=round(float(stat(over)), 4), ci_lo=round(float(lo), 4),
                         ci_hi=round(float(hi), 4), n=n, frames=len(over)))
        print("  {metric:<58} {point:7.3f} [{ci_lo:.3f}, {ci_hi:.3f}]  n={n}, {frames} frames".format(**rows[-1]))

    def cells(fs):
        """Detections judged by both readers."""
        return [(a, b) for f in fs for a, b, _ in dets[f] if a in ok and b in ok]

    def precision(reader):
        def stat(fs):
            v = [d[reader] for f in fs for d in dets[f] if d[reader] in ok]
            return ratio(v.count("tp"), len(v))
        return stat

    for k in (0, 1):
        report(f"precision, reader {k + 1}", precision(k), n=sum(d[k] in ok for f in frames for d in dets[f]))
    both = len(cells(frames))
    report("precision difference, reader 2 - reader 1", lambda fs: ratio(sum((b == "tp") - (a == "tp") for a, b in cells(fs)),
                                                                      len(cells(fs))), n=both)
    report("precision, both readers (strict)", lambda fs: ratio(sum(a == b == "tp" for a, b in cells(fs)), len(cells(fs))), n=both)
    report("precision, either reader (lenient)", lambda fs: ratio(sum("tp" in c for c in cells(fs)), len(cells(fs))), n=both)
    agreement = lambda fs: np.mean([a == b for a, b in cells(fs)])
    report("detection agreement", agreement, n=both)
    report("detection agreement, Cohen's kappa", lambda fs: kappa(cells(fs)), n=both)
    report("detection agreement, prevalence-adjusted kappa", lambda fs: 2 * agreement(fs) - 1, n=both)
    report("frames with a detection both readers accept", lambda fs: np.mean([any(d[0] == d[1] == "tp" for d in dets[f]) for f in fs]),
           n=len(frames))

    for label, allowed in (("", ("yes", "no", "unsure")), (", without unsure", ("yes", "no"))):
        fs = [f for f in frames if all(v in allowed for v in views[f])]
        report(f"view agreement{label}", lambda g: np.mean([views[f][0] == views[f][1] for f in g]), over=fs, n=len(fs))
        report(f"view agreement{label}, Cohen's kappa", lambda g: kappa([views[f] for f in g]), over=fs, n=len(fs))
    for k in (0, 1):
        for verdict in ("yes", "no"):
            fs = [f for f in frames if views[f][k] == verdict]
            report(f"precision, reader {k + 1}, classifier view correct: {verdict}", precision(k), over=fs,
                   n=sum(d[k] in ok for f in fs for d in dets[f]))

    disagree = collections.defaultdict(list)
    for f in frames:
        for a, b, s in dets[f]:
            if a in ok and b in ok:
                disagree[s].append(a != b)
    print("  disagreement by structure")
    for s, v in sorted(disagree.items(), key=lambda t: -np.mean(t[1])):
        rows.append(dict(metric=f"disagreement, {s}", point=round(float(np.mean(v)), 4), ci_lo="", ci_hi="", n=len(v), frames=""))
        print(f"    {s:<24} {100 * np.mean(v):5.1f}%  ({sum(v)}/{len(v)})")

    with open("metrics/mimic_bmode_ci.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
