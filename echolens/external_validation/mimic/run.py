"""MIMIC-IV-ECHO external validation, run in <workdir>/mimic_bmode or <workdir>/mimic_doppler.

    sample      draw the review frames (B-mode: by view; Doppler: at random)
    preprocess  apply the internal preprocessing (then run EchoLens on frames640/ at threshold 0.0, into echolens_result/)
    review      build the physician review page
    score       precision and reader agreement, from the review exports set in configs/paths.yaml

MIMIC-IV-ECHO is credentialed data: frames and row-level outputs must stay in the approved environment.
"""
from __future__ import annotations

import os
import subprocess
import sys
from typing import Iterable

SCRIPTS = {
    "bmode": {"sample": "sample_mimic_frames", "preprocess": "preprocess_bmode_frames",
              "review": "build_bmode_review", "score": "mimic_bmode_ci"},
    "doppler": {"sample": "sample_doppler_frames", "preprocess": "preprocess_doppler_frames",
                "review": "build_doppler_review", "score": "mimic_doppler_ci"},
}
STAGES = ("sample", "preprocess", "review", "score")


def run(modality: str, stages: Iterable[str], workdir: str = ".") -> None:
    work = os.path.abspath(workdir)
    folder = os.path.join(work, f"mimic_{modality}")
    os.makedirs(folder, exist_ok=True)
    os.makedirs(os.path.join(work, "metrics"), exist_ok=True)
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 3))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([repo, os.environ.get("PYTHONPATH", "")]))
    for stage in STAGES:
        if stage in set(stages):
            print(f"[{modality}] {stage}", flush=True)
            subprocess.run([sys.executable, "-m", f"echolens.external_validation.mimic.{SCRIPTS[modality][stage]}"],
                           cwd=work if stage == "score" else folder, env=env, check=True)
