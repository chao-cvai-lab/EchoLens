"""Optional prediction post-processing (not applied unless requested)."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from ..yolo_io import Box


def top1_per_class(boxes: List[Box], category_of_id: Dict[int, int]) -> List[Box]:
    """Keep the highest-confidence box per group of ``category_of_id`` (first one wins on exact ties).

    ``category_of_id`` maps a trained class id to its group (a structure, or the trained structure-view class); boxes
    whose class is not in it are dropped.
    """
    best: Dict[int, Box] = {}
    for b in boxes:
        cat = category_of_id.get(b.cls)
        if cat is None:
            continue
        if cat not in best or b.score > best[cat].score:
            best[cat] = b
    return list(best.values())


def nms_per_class(boxes: List[Box], category_of_id: Dict[int, int], iou_thr: float) -> List[Box]:
    """Greedy non-maximum suppression within each group of one image.

    Boxes are grouped by ``category_of_id[box.cls]`` (with the ``structure`` grouping the predictions of one structure from
    different views form one group; with ``structure_view`` each trained class is its own group), sorted by confidence (stable, so input order breaks ties), and a box is removed when its
    IoU with an already kept box of the same group is greater than ``iou_thr``. Boxes whose class is not in ``category_of_id`` are dropped.
    The highest-confidence box of every group is always kept, so top-1-based analyses (view voting, extent) are unchanged.
    """
    groups: Dict[int, List[Box]] = {}
    for b in boxes:
        cat = category_of_id.get(b.cls)
        if cat is not None:
            groups.setdefault(cat, []).append(b)
    kept: List[Box] = []
    for cat in sorted(groups):
        g = sorted(groups[cat], key=lambda q: -q.score)
        xy = np.array([q.xyxy() for q in g], dtype=float).reshape(-1, 4)
        area = (xy[:, 2] - xy[:, 0]) * (xy[:, 3] - xy[:, 1])
        alive = np.ones(len(g), dtype=bool)
        for i in range(len(g)):
            if not alive[i]:
                continue
            kept.append(g[i])
            j = np.arange(i + 1, len(g))[alive[i + 1:]]
            if not len(j):
                continue
            iw = np.clip(np.minimum(xy[i, 2], xy[j, 2]) - np.maximum(xy[i, 0], xy[j, 0]), 0, None)
            ih = np.clip(np.minimum(xy[i, 3], xy[j, 3]) - np.maximum(xy[i, 1], xy[j, 1]), 0, None)
            inter = iw * ih
            union = area[i] + area[j] - inter
            iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
            alive[j[iou > iou_thr]] = False
    return kept
