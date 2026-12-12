"""The ONE definition of the bootstrap cluster unit. Import it; do not re-derive it.

The unit is the **study**

"""
import functools, os, re

MAP_CSV = os.path.join("logs", "internal_clip_to_study.csv")   # written by echolens/evaluation/select_original_frames.py
_SOP_RE = re.compile(r'^[A-Za-z0-9\-]+_([0-9.]+)_\d+\.jpg$')


def sop_of(file_name):
    m = _SOP_RE.match(file_name)
    if not m:
        raise ValueError(f"cannot parse a SOP UID from {file_name!r}")
    return m.group(1)


@functools.lru_cache(maxsize=1)
def _study_of_sop():
    import csv
    with open(MAP_CSV) as fh:
        d = {r["SOPInstanceUID"]: r["Study_ID"] for r in csv.DictReader(fh)}
    if not d:
        raise RuntimeError(f"{MAP_CSV} is empty")
    return d


def cluster_of(file_name, dataset):
    """internal -> Study_ID; camus -> patient (the filename stem)."""
    if dataset == "camus":
        return file_name.split("_")[0]
    s = sop_of(file_name)
    try:
        return _study_of_sop()[s]
    except KeyError:
        raise KeyError(
            f"SOP {s} (from {file_name!r}) is not in {MAP_CSV}. The map is built from\n"
            "the full annotation master (3,503 SOPs, 137 studies) and covers internal\n"
            "B-mode train/val/test AND Doppler. A miss means the file is from another\n"
            "cohort. Do NOT fall back to a UID prefix silently.") from None

