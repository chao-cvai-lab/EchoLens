"""Reading and writing YOLO-format label and prediction files.

Labels:      ``class cx cy w h``            (normalised to [0, 1])
Predictions: ``class cx cy w h score``
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List


@dataclass
class Box:
    cls: int
    cx: float
    cy: float
    w: float
    h: float
    score: float = 1.0

    def xyxy(self):
        return (self.cx - self.w / 2, self.cy - self.h / 2, self.cx + self.w / 2, self.cy + self.h / 2)


def read_file(path: str, has_score: bool = False) -> List[Box]:
    boxes: List[Box] = []
    if not os.path.exists(path):
        return boxes
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 5:
                continue
            score = float(p[5]) if has_score and len(p) > 5 else 1.0
            boxes.append(Box(int(float(p[0])), *map(float, p[1:5]), score))
    return boxes


def write_file(path: str, boxes: List[Box], with_score: bool = False) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for b in boxes:
            line = f"{b.cls} {b.cx:.6f} {b.cy:.6f} {b.w:.6f} {b.h:.6f}"
            if with_score:
                line += f" {b.score:.6f}"
            f.write(line + "\n")
