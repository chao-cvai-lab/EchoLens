"""Location of a MIMIC-IV-ECHO DICOM file under ``paths.yaml: mimic_root``."""
import glob
import os

from echolens.paths import PATHS


def find_dcm(image, study_id):
    """Path of a DICOM file, or "" if it is not available locally."""
    hits = glob.glob(f"{PATHS.mimic_root}/cache/dicom/files/p*/p*/s{study_id}/{image}.dcm")
    matched = f"{PATHS.mimic_root}/cache/dicom_matched/s{study_id}/{image}.dcm"
    return hits[0] if hits else (matched if os.path.exists(matched) else "")
