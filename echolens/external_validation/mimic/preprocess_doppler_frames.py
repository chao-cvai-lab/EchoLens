"""Preprocess the spectral Doppler review frames.

frames640/      EchoLens input: top bar, upper corners and on-screen text removed, letterboxed to 640 x 640
frames_review/  the same geometry without the masking, shown to the physicians
"""
import os

import cv2
import numpy as np
import pandas as pd

from echolens.external_validation.mimic.dicom import find_dcm
from echolens.preprocessing.image_ops import (convert_to_rgb, crop_and_scale_doppler, mask_outside_ultrasound_doppler,
                                              remove_top_bar)


def masked(pixels):
    pixels = np.stack([remove_top_bar(f.copy()) for f in pixels])
    H, W = pixels.shape[1:3]
    spare = int(W * 0.9)                                       # the rightmost 10% is never masked
    pixels[:, :H // 4, :W // 4] = 0
    pixels[:, :H // 4, W - W // 4 - W // 10:spare] = 0
    right = pixels[:, :, spare:].copy()
    pixels = mask_outside_ultrasound_doppler(pixels, remove_ecg=False, remove_text=True)
    pixels[:, :, spare:] = right
    return pixels[0]


def save(frame, path):
    frame = crop_and_scale_doppler(frame, res=(640, 640))
    cv2.imwrite(path, cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_RGB2BGR))


def main():
    man = pd.read_csv("manifest.csv")
    man = man[man.in_review == 1]
    os.makedirs("frames640", exist_ok=True)
    os.makedirs("frames_review", exist_ok=True)
    for r in man.itertuples():
        pixels = convert_to_rgb(find_dcm(r.image, r.study_id))
        save(masked(pixels), f"frames640/{r.image}.jpg")
        save(pixels[0], f"frames_review/{r.image}.jpg")
    print(f"wrote {len(man)} frames to frames640/ and frames_review/")


if __name__ == "__main__":
    main()
