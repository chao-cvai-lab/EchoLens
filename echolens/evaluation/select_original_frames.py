#!/usr/bin/env python3
"""Select the evaluation frames: originally annotated frames, one per clip (the lowest index if a clip has several).

Writes logs/internal_{test,val}_original_1perclip.csv and logs/internal_clip_to_study.csv (clusters for the bootstrap).
"""
import collections
import json
import os

import pandas as pd

from echolens.paths import PATHS

os.makedirs("logs", exist_ok=True)
master = pd.read_csv(PATHS.annotation_csv, low_memory=False)
master["Frame_Number"] = pd.to_numeric(master.Frame_Number, errors="coerce")
master.dropna(subset=["SOPInstanceUID", "Study_ID"])[["SOPInstanceUID", "Study_ID"]].astype(str).drop_duplicates(
    "SOPInstanceUID").to_csv("logs/internal_clip_to_study.csv", index=False)
annotated = set(master.SOPInstanceUID.astype(str) + "_" + master.Frame_Number.astype("Int64").astype(str))

for split in ("test", "val"):
    coco = json.load(open(os.path.join(PATHS.bmode_coco, f"instances_{split}.json")))
    n_ann = collections.Counter(a["image_id"] for a in coco["annotations"])
    rows = []
    for im in coco["images"]:
        stem = im["file_name"].rsplit(".", 1)[0]          # <view>_<sop>_<frame>
        view, rest = stem.split("_", 1)
        sop, frame = rest.rsplit("_", 1)
        rows.append(dict(image_id=im["id"], file_name=im["file_name"], view=view, sop=sop, frame=int(frame),
                         n_boxes=n_ann[im["id"]]))
    df = pd.DataFrame(rows)
    orig = df[(df.sop + "_" + df.frame.astype(str)).isin(annotated)]
    first = orig.sort_values(["sop", "frame"]).drop_duplicates("sop")
    first.to_csv(f"logs/internal_{split}_original_1perclip.csv", index=False)
    print(f"{split}: {len(df)} frames in COCO, {len(orig)} originally annotated, "
          f"{len(first)} kept (one per clip, lowest index), {int(first.n_boxes.sum())} boxes, "
          f"clips with >1 annotated frame: {int((orig.groupby('sop').size() > 1).sum())}")
