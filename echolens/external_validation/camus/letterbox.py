"""Letterbox the 200 CAMUS test frames (50 patients, A2C and A4C, ED and ES) to 640 x 640, without cropping."""
from __future__ import annotations

from pathlib import Path


def letterbox_images(images_dir: str, out_images: str, size: int = 640) -> int:
    """Letterbox every CAMUS PNG of ``images_dir`` to ``size`` x ``size`` JPGs in ``out_images``; returns the count."""
    from ...preprocessing import image_ops as ops

    n = 0
    for img_path in sorted(Path(images_dir).glob("*.png")):
        ops.preprocess_external_image(img_path, out_images, stem=img_path.stem, target_size=size,
                                      zoom=[0.0, 0.0], blackout_edges=False)
        n += 1
    return n
