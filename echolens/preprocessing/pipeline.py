"""Preprocess DICOM files into 640 x 640 JPG frames and transformed labels, in parallel.

dicom_root  <study>/<series>/<sop>.dcm
labels_dir  <view>/<sop>[_<frame>].txt (class id and DICOM-normalised box)
frame_csv   SOPInstanceUID and Frame_Number of the annotated frames
Output      <out>/frames/<study>/<series>/<view>_SOP_<sop>/frame_XXX.jpg and <out>/labels/<view>/<sop>.txt
"""
from __future__ import annotations

import concurrent.futures
import os
import time
import traceback
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .. import ontology


@dataclass
class PreprocessConfig:
    dicom_root: str
    labels_dir: str
    out_dir: str
    frame_csv: Optional[str] = None
    size: int = 640
    zoom: List[float] = field(default_factory=lambda: [0.0, 0.0])
    blackout_edges: bool = True           # B-mode: zero the top 20% and right 20% of the output image
    remove_ecg: bool = False              # default 'keepECG_noTEXT': ECG kept, text removed
    remove_text: bool = True
    remove_top_bar: bool = True
    remove_triangle_text: bool = True
    triangle_iterations: int = 10
    remove_top_corners: bool = True       # Doppler
    spare_right_frac: float = 0.10        # Doppler
    letterbox: bool = True                # Doppler
    normalize: bool = True                # also save ImageNet-normalised .npy frames
    workers: int = 8
    skip_existing: bool = True


def build_sop_index(dicom_root: str) -> Dict[str, Tuple[str, str, str]]:
    """Scan the DICOM tree once: ``{sop_uid: (study_id, series_id, path)}``."""
    index: Dict[str, Tuple[str, str, str]] = {}
    for study in os.listdir(dicom_root):
        sp = os.path.join(dicom_root, study)
        if not os.path.isdir(sp):
            continue
        for series in os.listdir(sp):
            rp = os.path.join(sp, series)
            if not os.path.isdir(rp):
                continue
            for fn in os.listdir(rp):
                if fn.endswith(".dcm"):
                    index[fn[:-4]] = (study, series, os.path.join(rp, fn))
    return index


def load_sop_frames(csv_path: str) -> Dict[str, int]:
    import pandas as pd

    df = pd.read_csv(csv_path, usecols=["SOPInstanceUID", "Frame_Number"])
    # one evaluation frame per clip: the lowest originally annotated frame (a clip may carry two annotated frames)
    df["Frame_Number"] = df["Frame_Number"].fillna(0).astype(int)
    return df.groupby("SOPInstanceUID")["Frame_Number"].min().to_dict()


def _bmode_worker(task: dict):
    from . import image_ops as ops

    try:
        ops.preprocess_bmode_dicom(task["dcm"], task["study"], task["series"], task["sop"], task["view"],
                                   output_dir=task["frames_out"], labels_output=task["labels_out"],
                                   original_labels_dir=task["labels_dir"], target_size=task["size"], zoom=task["zoom"],
                                   remove_ecg=task["remove_ecg"], remove_text=task["remove_text"],
                                   remove_top_bar_flag=task["remove_top_bar"], remove_triangle_text=task["remove_triangle_text"],
                                   triangle_iterations=task["triangle_iterations"],
                                   blackout_edges=task["blackout_edges"],
                                   save_image=True, normalize=task["normalize"], frame_number=task["frame"])
        return "ok", task["sop"], None
    except Exception:
        return "fail", task["sop"], traceback.format_exc()


def _doppler_worker(task: dict):
    from . import image_ops as ops

    try:
        ops.preprocess_doppler_dicom(task["dcm"], task["study"], task["series"], task["sop"], task["view"],
                                     output_dir=task["frames_out"], labels_output=task["labels_out"],
                                     original_labels_dir=task["labels_dir"], target_size=task["size"],
                                     remove_top_bar_flag=task["remove_top_bar"], remove_top_corners=task["remove_top_corners"],
                                     remove_ecg=False, remove_text=False, spare_right_frac=task["spare_right_frac"],
                                     letterbox=task["letterbox"], normalize=task["normalize"], frame_number=task["frame"])
        return "ok", task["sop"], None
    except Exception:
        return "fail", task["sop"], traceback.format_exc()


def build_tasks(cfg: PreprocessConfig, sop_index, sop_frame, views: List[str], kind: str) -> List[dict]:
    frames_out = os.path.join(cfg.out_dir, "frames")
    labels_out = os.path.join(cfg.out_dir, "labels")
    tasks, seen_all = [], set()
    for view in views:
        vdir = os.path.join(cfg.labels_dir, view)
        if not os.path.isdir(vdir):
            continue
        seen: Set[str] = set()
        for fn in sorted(os.listdir(vdir)):
            if not fn.endswith(".txt"):
                continue
            base = fn[:-4]
            sop = base.rsplit("_", 1)[0] if "_" in base else base
            if sop in seen or sop not in sop_index:
                continue
            seen.add(sop)
            if cfg.skip_existing and os.path.isfile(os.path.join(labels_out, view, f"{sop}.txt")):
                continue
            study, series, dcm = sop_index[sop]
            tasks.append(dict(dcm=dcm, study=study, series=series, sop=sop, view=view, frames_out=frames_out,
                              labels_out=labels_out, labels_dir=cfg.labels_dir, size=cfg.size, zoom=cfg.zoom,
                              remove_ecg=cfg.remove_ecg, remove_text=cfg.remove_text, remove_top_bar=cfg.remove_top_bar,
                              remove_triangle_text=cfg.remove_triangle_text, triangle_iterations=cfg.triangle_iterations,
                              blackout_edges=cfg.blackout_edges, normalize=cfg.normalize, frame=(sop_frame or {}).get(sop),
                              remove_top_corners=cfg.remove_top_corners, spare_right_frac=cfg.spare_right_frac,
                              letterbox=cfg.letterbox, kind=kind))
    return tasks


def run(cfg: PreprocessConfig) -> Dict[str, Tuple[int, int]]:
    """Preprocess all B-mode and Doppler DICOMs that have labels; returns ``{kind: (n_ok, n_fail)}``."""
    sop_index = build_sop_index(cfg.dicom_root)
    sop_frame = load_sop_frames(cfg.frame_csv) if cfg.frame_csv else {}
    result = {}
    for kind, views, worker in (("bmode", ontology.bmode_views(), _bmode_worker),
                                ("doppler", ontology.doppler_views(), _doppler_worker)):
        tasks = build_tasks(cfg, sop_index, sop_frame, views, kind)
        n_ok = n_fail = 0
        t0 = time.time()
        with concurrent.futures.ProcessPoolExecutor(max_workers=cfg.workers) as pool:
            for i, fut in enumerate(concurrent.futures.as_completed([pool.submit(worker, t) for t in tasks]), 1):
                status, sop, tb = fut.result()
                if status == "ok":
                    n_ok += 1
                else:
                    n_fail += 1
                    print(f"FAIL {sop}\n{tb}")
                if i % max(50, len(tasks) // 20) == 0 or i == len(tasks):
                    print(f"[{kind}] {i}/{len(tasks)} ok={n_ok} fail={n_fail} elapsed={time.time() - t0:.0f}s")
        result[kind] = (n_ok, n_fail)
    return result
