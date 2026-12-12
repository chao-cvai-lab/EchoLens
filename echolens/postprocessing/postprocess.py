"""Post-process raw EchoLens predictions (YOLO files, ``class cx cy w h score``) and assign a view to each frame.

    python -m echolens.postprocessing.postprocess -i <raw_predictions> -o <output> -m bmode|doppler --operating-point

--operating-point: B-mode keeps scores >= 0.50, then NMS at IoU 0.7 within each structure; Doppler keeps detections of
the top-ranked class scoring >= 0.36. --view-assignment uses the raw predictions (see view_assignment.py).

Writes labels/, detections.csv, views.csv (with --view-assignment) and run.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Dict, List, Optional

from .. import ontology
from ..yolo_io import Box, read_file, write_file
from .nms import nms_per_class, top1_per_class
from .view_assignment import RULES, view_scores

OPERATING_POINT = {"bmode": 0.50, "doppler": 0.36}


def class_names(modality: str) -> List[str]:
    return ontology.bmode_classes() if modality == "bmode" else ontology.doppler_classes()


def group_of_id(modality: str, level: str) -> Dict[int, str]:
    """Trained class id -> 'structure' (merged across views; Doppler: signal, TDI merged) or 'structure_view'."""
    names = ontology.class_id_to_level_name(modality, level)
    if modality == "doppler" and level == "structure":           # '<view>_<signal>' -> '<signal>'
        names = {i: n.split(ontology.SEP, 1)[-1] for i, n in names.items()}
    return names


def postprocess(boxes: List[Box], modality: str, conf: float = 0.0, nms_iou: Optional[float] = 0.7,
                group: str = "structure", top1: bool = False, operating_point: bool = False) -> List[Box]:
    """Post-process the detections of one frame; the result is sorted by descending score."""
    groups = group_of_id(modality, group)
    if operating_point:
        thr = OPERATING_POINT[modality]
        merged = group_of_id(modality, "structure")
        if modality == "bmode":
            out = nms_per_class([b for b in boxes if b.score >= thr], merged, 0.7)
        else:
            ranked = sorted((b for b in boxes if b.cls in merged), key=lambda q: -q.score)
            out = [b for b in ranked if merged[b.cls] == merged[ranked[0].cls] and b.score >= thr]
    else:
        out = [b for b in boxes if b.score >= conf and b.cls in groups]
        if nms_iou:
            out = nms_per_class(out, groups, nms_iou)
    if top1:
        out = top1_per_class(out, groups)
    return sorted(out, key=lambda q: -q.score)


def assign_view(boxes: List[Box], modality: str, rule: str = "max_per_structure") -> Dict[str, float]:
    """Vote share of each view (B-mode) or signal type (Doppler) on one frame, from the raw detections."""
    names = class_names(modality)
    merged = group_of_id(modality, "structure")
    known = [b for b in boxes if b.cls in merged]
    if modality == "bmode":
        dets = [(b.score, ontology.view_of(names[b.cls]), merged[b.cls]) for b in known]
        shares = view_scores(dets, ontology.bmode_views(), rule)
        return {k: v for k, v in shares.items() if v > 0}
    pooled: Dict[str, float] = {}
    for b in known:
        pooled[merged[b.cls]] = max(pooled.get(merged[b.cls], 0.0), b.score)
    total = sum(pooled.values())
    return {k: v / total for k, v in pooled.items()} if total > 0 else {}


def _frames(root: str) -> List[str]:
    out = []
    for d, _, files in os.walk(root):
        out += [os.path.relpath(os.path.join(d, f), root) for f in files if f.endswith(".txt")]
    return sorted(out)


def run(a) -> None:
    names = class_names(a.modality)
    structure = group_of_id(a.modality, "structure")
    labels = ontology.bmode_views() if a.modality == "bmode" else list(dict.fromkeys(structure.values()))
    os.makedirs(a.output, exist_ok=True)
    n_boxes, views = 0, []
    frames = _frames(a.input)
    with open(os.path.join(a.output, "detections.csv"), "w", newline="") as fd:
        wd = csv.writer(fd)
        wd.writerow(["frame", "class_id", "class", "structure", "view", "cx", "cy", "w", "h", "score"])
        for rel in frames:
            raw = read_file(os.path.join(a.input, rel), has_score=True)
            kept = postprocess(raw, a.modality, a.conf, a.nms_iou or None, a.group, a.top1, a.operating_point)
            write_file(os.path.join(a.output, "labels", rel), kept, with_score=True)
            frame = rel[:-4]
            for b in kept:
                wd.writerow([frame, b.cls, names[b.cls], structure[b.cls], ontology.view_of(names[b.cls]),
                             f"{b.cx:.6f}", f"{b.cy:.6f}", f"{b.w:.6f}", f"{b.h:.6f}", f"{b.score:.6f}"])
            n_boxes += len(kept)
            if a.view_assignment:
                shares = assign_view(raw, a.modality, a.view_rule)
                ranked = sorted(shares, key=lambda k: (-shares[k], k))
                row = {"frame": frame, "view": ranked[0] if ranked else "",
                       "share": round(shares[ranked[0]], 6) if ranked else 0.0,
                       "runner_up": ranked[1] if len(ranked) > 1 else "",
                       "margin": round(shares[ranked[0]] - shares[ranked[1]], 6) if len(ranked) > 1 else (1.0 if ranked else 0.0)}
                row.update({f"share:{k}": round(shares.get(k, 0.0), 6) for k in labels})
                views.append(row)
    if views:
        with open(os.path.join(a.output, "views.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(views[0]))
            w.writeheader()
            w.writerows(views)
    settings = {k: getattr(a, k) for k in ("input", "modality", "conf", "nms_iou", "group", "top1", "operating_point",
                                           "view_assignment", "view_rule")}
    with open(os.path.join(a.output, "run.json"), "w") as f:
        json.dump(settings, f, indent=2)
    print(f"done: {len(frames)} frames, {n_boxes} boxes after post-processing -> {a.output}")


def build_parser(p: Optional[argparse.ArgumentParser] = None) -> argparse.ArgumentParser:
    p = p or argparse.ArgumentParser(prog="echolens-postprocess", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--input", required=True, help="folder of raw YOLO prediction files (threshold 0.0)")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("-m", "--modality", required=True, choices=["bmode", "doppler"])
    p.add_argument("--operating-point", action="store_true", help="validation-selected rule (replaces --conf/--nms-iou)")
    p.add_argument("--conf", type=float, default=0.0, help="minimum score (default 0: keep all)")
    p.add_argument("--nms-iou", type=float, default=0.7, help="NMS IoU threshold; 0 disables NMS (default 0.7)")
    p.add_argument("--group", choices=["structure", "structure_view"], default="structure",
                   help="NMS and top-1 within each structure whatever its view label (default), or each trained class")
    p.add_argument("--top1", action="store_true", help="keep the highest-scoring box of each group")
    p.add_argument("--view-assignment", action="store_true", help="assign a view (B-mode) or signal type (Doppler) per frame")
    p.add_argument("--view-rule", choices=RULES, default="max_per_structure", help="B-mode rule (default: as in the paper)")
    return p


def main(argv=None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
