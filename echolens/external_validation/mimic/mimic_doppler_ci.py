"""MIMIC-IV-ECHO spectral Doppler review: signal-type identification, out-of-ontology frames and precision.

Reference signal type: the label shared by both readers (reader 1: the label given before the detections were shown), or
the consensus label where they disagreed. "Credited" precision also counts a rejected detection as correct when its class
equals the reference signal type. 95% CIs: bootstrap over frames (1,000 iterations, seed 0).
"""
import collections
import csv
import json
import os

import numpy as np

from echolens import ontology
from echolens.paths import PATHS

THR, B, SEED = 0.36, 1000, 0
# ontology rule: two reviewer options name signals the model covers; the other three are outside its ontology
REMAP = {"MV forward flow": "PW MV Inflow", "Abdominal Aorta regurgitant": "PW Abdominal Aorta Flow",
         "TDI MV Medial": "TDI MV annulus", "TDI MV Lateral": "TDI MV annulus"}
OUTSIDE = {"Hepatic Vein", "Pulmonary Vein", "other - not in ontology"}
NO_TYPE = {"unsure", "not spectral", ""}


def group(label):
    label = REMAP.get(label, label)
    return "outside" if label in OUTSIDE else "none" if label in NO_TYPE else label


def load():
    """Reviews of the frames labelled before the detections were shown, reference signal types, the share of equal first labels."""
    ann = {im: a for im, a in json.load(open(PATHS.mimic_doppler_reader1)).items() if a.get("pre")}
    second = {r["image"]: r["frame_flow"] for r in csv.DictReader(open(PATHS.mimic_doppler_reader2))}
    consensus = json.load(open(PATHS.mimic_doppler_consensus))
    ref, pairs = {}, []
    for im, a in ann.items():
        one, two = a["pre"].get("flow") or "", second.get(im, "")
        pairs.append((REMAP.get(one, one), REMAP.get(two, two)))
        ref[im] = group(consensus[im]["final"] if two and group(one) != group(two) else one)
    return ann, ref, pairs


def detections(image):
    """[(score, class)], by decreasing score."""
    names = [n.split("_", 1)[1] for n in ontology.doppler_classes()]
    out = []
    for line in open(os.path.join(PATHS.mimic_doppler_pred, image + ".txt")):
        q = line.split()
        name = names[int(float(q[0]))]
        out.append((float(q[5]), REMAP.get(name, name)))
    return sorted(out, key=lambda t: -t[0])


def main():
    ann, ref, pairs = load()
    frames = sorted(ann)
    dets = {f: detections(f) for f in frames}
    rows = []

    def report(metric, counts):
        """counts: {frame: (numerator, denominator)}"""
        fs = [f for f in frames if f in counts and counts[f][1]]
        c = np.array([counts[f] for f in fs], float)
        rng = np.random.default_rng(SEED)
        reps = [np.divide(*c[rng.choice(len(fs), len(fs))].sum(0)) for _ in range(B)]
        lo, hi = np.percentile(reps, [2.5, 97.5])
        k, n = c.sum(0).astype(int)
        rows.append(dict(metric=metric, point=round(k / n, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4), k=k, n=n, frames=len(fs)))
        print(f"  {metric:<52} {100 * k / n:5.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]  {k}/{n}, {len(fs)} frames")

    inside = [f for f in frames if ref[f] != "outside"]
    typed = [f for f in inside if ref[f] != "none"]
    print(f"{len(frames)} frames: {len(frames) - len(inside)} outside the ontology, {len(inside) - len(typed)} without an "
          f"adjudicable signal type, {len(typed)} scored for the signal type")
    report("frames outside the ontology", {f: (ref[f] == "outside", 1) for f in frames})
    report("signal type identified (top-ranked detection)", {f: (bool(dets[f]) and dets[f][0][1] == ref[f], 1) for f in typed})

    plain, credited, top = {}, {}, {}
    by_class = collections.defaultdict(lambda: [0, 0])
    for f in inside:
        judged = []                                       # (rank, class, correct, correct or credited)
        for i, v in ann[f]["v"].items():
            if v in ("TP", "FP") and int(i) < len(dets[f]):
                s, c = dets[f][int(i)]
                judged.append((int(i), s, c, v == "TP", v == "TP" or c == ref[f]))
        kept = [d for d in judged if d[2] == dets[f][0][1] and d[1] >= THR] if judged else []
        plain[f] = (sum(d[3] for d in kept), len(kept))
        credited[f] = (sum(d[4] for d in kept), len(kept))
        top[f] = (sum(d[4] for d in judged if d[0] == 0), sum(d[0] == 0 for d in judged))
        for d in kept:
            by_class[d[2]][0] += d[3]
            by_class[d[2]][1] += 1
    report("precision at the operating point", plain)
    report("precision at the operating point, credited", credited)
    report("precision of the top-ranked detection, credited", top)

    po = np.mean([a == b for a, b in pairs])
    pe = sum(np.mean([a == k for a, _ in pairs]) * np.mean([b == k for _, b in pairs]) for k in {x for p in pairs for x in p})
    print(f"  readers give the same signal type: {100 * po:.1f}%, Cohen's kappa {(po - pe) / (1 - pe):.3f}")
    rows.append(dict(metric="reader agreement on the signal type", point=round(po, 4), ci_lo="", ci_hi="",
                     k=sum(a == b for a, b in pairs), n=len(pairs), frames=len(pairs)))
    rows.append(dict(metric="reader agreement on the signal type, Cohen's kappa", point=round((po - pe) / (1 - pe), 4),
                     ci_lo="", ci_hi="", k="", n=len(pairs), frames=len(pairs)))
    for c, (k, n) in sorted(by_class.items(), key=lambda t: -t[1][1]):
        rows.append(dict(metric=f"precision at the operating point, {c}", point=round(k / n, 4), ci_lo="", ci_hi="", k=k, n=n, frames=""))

    with open("metrics/mimic_doppler_ci.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
