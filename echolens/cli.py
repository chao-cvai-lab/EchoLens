"""Command line interface: ``echolens <command> ...`` (see ``echolens --help``).

Individual analysis scripts are run as ``python -m echolens.<folder>.<script>``; ``run_all.sh`` runs them in order.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess

import yaml

from .paths import CONFIG_DIR

REPO = os.path.dirname(CONFIG_DIR)


def cmd_preprocess(a):
    from .preprocessing.pipeline import PreprocessConfig, run

    with open(a.config) as f:
        cfg = yaml.safe_load(f)["preprocess"]
    print(json.dumps(run(PreprocessConfig(**cfg)), indent=1))


def cmd_postprocess(a):
    from .postprocessing import postprocess

    postprocess.run(a)


def cmd_camus_letterbox(a):
    from .external_validation.camus import letterbox

    print(f"letterboxed {letterbox.letterbox_images(a.images, a.out_images)} CAMUS frames -> {a.out_images}")


def cmd_mimic(a):
    from .external_validation.mimic import run

    run.run(a.modality, a.stages, a.workdir)


def cmd_init_config(a):
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} already exists")
    shutil.copy(os.path.join(CONFIG_DIR, "paths.example.yaml"), a.out)
    print(f"wrote {a.out}")


def cmd_run_all(a):
    raise SystemExit(subprocess.call(["bash", os.path.join(REPO, "run_all.sh"), a.workdir, *a.stages]))


def main(argv=None):
    from .postprocessing.postprocess import build_parser

    p = argparse.ArgumentParser(prog="echolens", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("preprocess", help="DICOMs -> 640x640 letterboxed frames + transformed labels")
    s.add_argument("--config", default=os.path.join(CONFIG_DIR, "preprocess.yaml"))
    s.set_defaults(fn=cmd_preprocess)

    s = build_parser(sub.add_parser("postprocess", help="operating point, NMS and view assignment on raw detections"))
    s.set_defaults(fn=cmd_postprocess)

    s = sub.add_parser("camus-letterbox", help="letterbox the CAMUS frames to 640 x 640")
    s.add_argument("--images", required=True, help="folder of CAMUS PNG frames")
    s.add_argument("--out-images", required=True)
    s.set_defaults(fn=cmd_camus_letterbox)

    s = sub.add_parser("mimic", help="MIMIC-IV-ECHO: sampling, preprocessing, review pages and scoring")
    s.add_argument("-m", "--modality", required=True, choices=["bmode", "doppler"])
    s.add_argument("--stages", nargs="+", required=True, choices=["sample", "preprocess", "review", "score"])
    s.add_argument("--workdir", default=".")
    s.set_defaults(fn=cmd_mimic)

    s = sub.add_parser("init-config", help="write a template of the data-location file")
    s.add_argument("--out", default="configs/paths.yaml")
    s.set_defaults(fn=cmd_init_config)

    s = sub.add_parser("run-all", help="run every evaluation stage in dependency order (run_all.sh)")
    s.add_argument("workdir")
    s.add_argument("stages", nargs="*")
    s.set_defaults(fn=cmd_run_all)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
