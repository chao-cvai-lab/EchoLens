"""Confidence-weighted view assignment.

max_per_structure  the highest-confidence detection of each structure votes for its view (used in the paper)
conf_mass          every detection votes for its view (comparison)
"""
import os, collections

ALIAS = {"TV": "Tricuspid Valve", "Apex": "LV Apex"}
RULES = ("conf_mass", "max_per_structure")


def read_dets(pred_dir, file_name, cat_name):
    """-> list of (score, view, structure) from the RAW 54-class YOLO dump."""
    p = os.path.join(pred_dir, file_name.rsplit(".jpg", 1)[0] + ".txt")
    out = []
    if not os.path.exists(p):
        return out
    for line in open(p):
        z = line.split()
        if len(z) < 6:
            continue
        c = int(float(z[0]))
        if c not in cat_name:
            continue
        v, st = cat_name[c].split("_", 1)
        out.append((float(z[5]), v, ALIAS.get(st, st)))
    return out


def implied_view(dets, rule):
    if not dets:
        return None
    if rule == "conf_mass":
        m = collections.Counter()
        for s, v, st in dets:
            m[v] += s
        return m.most_common(1)[0][0]
    if rule == "max_per_structure":
        best = {}
        for s, v, st in dets:
            if st not in best or s > best[st][0]:
                best[st] = (s, v)
        m = collections.Counter()
        for s, v in best.values():
            m[v] += s
        return m.most_common(1)[0][0]
    raise ValueError(rule)


def view_scores(dets, views, rule):
    """each view's SHARE of the mass the rule uses -- the ROC score."""
    m = collections.Counter()
    if rule == "conf_mass":
        for s, v, st in dets:
            m[v] += s
    else:
        best = {}
        for s, v, st in dets:
            if st not in best or s > best[st][0]:
                best[st] = (s, v)
        for s, v in best.values():
            m[v] += s
    tot = sum(m.values())
    return {v: (m.get(v, 0.0) / tot if tot else 0.0) for v in views}
