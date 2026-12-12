"""Apply the internal B-mode preprocessing to the first frame of each review clip: frames640/<image>.jpg.

The text and top-bar masks are computed from the whole clip.
"""
import os

import cv2
import numpy as np
import pandas as pd
import pydicom
from pydicom.pixel_data_handlers.util import convert_color_space

from echolens.external_validation.mimic.dicom import find_dcm
from echolens.preprocessing.image_ops import (mask_outside_ultrasound, mask_triangle_writings, pad_and_scale,
                                              remove_top_bar)


def colour_difference(frame):
    f = frame.astype(np.float32)
    return np.abs(f[..., 0] - f[..., 1]).mean() + np.abs(f[..., 1] - f[..., 2]).mean()


def to_rgb(path):
    """RGB frames. pydicom returns these JPEG files as YBR; the conversion is kept only if it makes the frame greyer."""
    d = pydicom.dcmread(path)
    px = d.pixel_array
    if px.ndim == 3:
        px = px[None]
    if px.shape[-1] != 3:
        px = np.repeat(px[..., None], 3, axis=-1)
    if "YBR" in str(getattr(d, "PhotometricInterpretation", "")):
        rgb = convert_color_space(px, d.PhotometricInterpretation, "RGB")
        if colour_difference(rgb[0]) < colour_difference(px[0]):
            px = rgb
    return px.astype(np.uint8)


def main():
    man = pd.read_csv("manifest.csv")
    man = man[man.in_review == 1]
    os.makedirs("frames640", exist_ok=True)
    for r in man.itertuples():
        px = mask_triangle_writings(to_rgb(find_dcm(r.image, r.study_id)), iterations=10)
        px = np.stack([remove_top_bar(f.copy()) for f in px])
        px = mask_outside_ultrasound(px, remove_ecg=False, remove_text=True)
        frame = pad_and_scale(px[0], res=(640, 640), zoom=[0.0, 0.0])
        cv2.imwrite(f"frames640/{r.image}.jpg", cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_RGB2BGR))
    print(f"wrote {len(man)} frames to frames640/")


if __name__ == "__main__":
    main()
