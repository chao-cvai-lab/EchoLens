"""Image and label operations of the preprocessing pipeline (B-mode: preprocess_bmode_dicom)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image


class _MissingDependency:
    """Placeholder for an optional dependency that is not installed."""

    def __init__(self, name: str, extra: str):
        self._name, self._extra = name, extra

    def __getattr__(self, attr):
        return _MissingCall(f"{self._name}.{attr}", self._extra)

    def __call__(self, *a, **k):
        raise ImportError(f"'{self._name}' is required for this step; install it (pip install {self._extra}).")


class _MissingCall(_MissingDependency):
    pass


try:  # image processing
    import cv2
except ImportError:  # pragma: no cover
    cv2 = _MissingDependency("cv2", "opencv-python-headless")
try:  # DICOM reading
    import pydicom
    from pydicom.pixel_data_handlers.util import convert_color_space
except ImportError:  # pragma: no cover
    pydicom = _MissingDependency("pydicom", "pydicom")
    convert_color_space = _MissingDependency("pydicom.convert_color_space", "pydicom")


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)


IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def normalize_pixels(frame_rgb_uint8: np.ndarray) -> np.ndarray:
    """Scale to [0, 1] then apply ImageNet mean/std normalization (matches DEIMv2)."""
    x = frame_rgb_uint8.astype(np.float32) / 255.0
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def pad_and_scale(img, res=(224, 224), interpolation=cv2.INTER_CUBIC, zoom=[0.0, 0.0], blackout_edges=True):
    """
    blackout_edges: zero out the top 20% and right 20% of the output canvas.
    This targets the fixed-position Mayo DICOM-viewer overlay (text bar, scale
    bar) that survives at those screen coordinates after resizing to `res` -
    it is NOT a general-purpose crop. Pass blackout_edges=False for images
    that never had that overlay (e.g. external datasets like CAMUS), since it
    would otherwise delete real image content.
    """
    zoom_x, zoom_y = zoom if isinstance(zoom, (list, tuple)) else (zoom, zoom)
    h, w = img.shape[:2]
    if h < w:
        total_pad = w - h
        top = total_pad // 2
        img = cv2.copyMakeBorder(img, top, total_pad - top, 0, 0, cv2.BORDER_CONSTANT, value=0)
    elif w < h:
        total_pad = h - w
        left = total_pad // 2
        img = cv2.copyMakeBorder(img, 0, 0, left, total_pad - left, cv2.BORDER_CONSTANT, value=0)
    if zoom_x != 0:
        pad_x = round(int(img.shape[1] * zoom_x))
        img = img[:, pad_x:-pad_x]
    if zoom_y != 0:
        pad_y = round(int(img.shape[0] * zoom_y))
        img = img[pad_y:-pad_y, :]
    img = cv2.resize(img, res, interpolation=interpolation)
    if blackout_edges:
        dim = img.shape[0]
        bz = dim // 5
        img[:bz, :] = 0
        img[:, dim - bz:] = 0
    return img


def load_external_image_rgb(image_path):
    """
    Load a plain image file (PNG/JPG/...) as (H, W, 3) uint8 RGB, for
    preprocessing pipelines built around DICOM frames (which are always
    already RGB via convert_to_rgb). Grayscale images are broadcast to 3
    identical channels, matching convert_to_rgb's handling of MONOCHROME2
    DICOMs.
    """
    img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f'Could not read image: {image_path}')
    if img.ndim == 2:
        img = np.broadcast_to(img[..., None], img.shape + (3,)).copy()
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def preprocess_external_image(
    image_path, output_dir, stem=None,
    target_size=640, zoom=None, blackout_edges=False,
):
    """
    Apply the same geometric preprocessing as preprocess_bmode_dicom's
    pad/scale step to an already-extracted image file (no DICOM, no
    ECG/text/triangle-overlay removal - those target Mayo DICOM-viewer
    artifacts that don't exist in external datasets like CAMUS).

    Returns (original_height, original_width) of the source image, so the
    same transform can be applied to that image's GT boxes via
    transform_coordinates_pad.
    """
    if zoom is None:
        zoom = [0.0, 0.0]
    stem = stem or Path(image_path).stem

    pixels = load_external_image_rgb(image_path)
    orig_shape = pixels.shape[:2]  # (H, W)

    out = pad_and_scale(pixels, res=(target_size, target_size), zoom=zoom, blackout_edges=blackout_edges)

    os.makedirs(output_dir, exist_ok=True)
    cv2.imwrite(str(Path(output_dir) / f'{stem}.jpg'), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    return orig_shape


def transform_coordinates_pad(coords, original_shape, target_res=(640, 640), zoom=None):
    """
    Transform bounding box coordinates to match pad_and_scale transformations.

    pad_and_scale pads the shorter dimension to make the image square, then resizes.

    Args:
        coords: (N, 4) array of [x_center, y_center, width, height] normalized [0, 1]
        original_shape: (height, width) of the image before pad_and_scale
        target_res: (target_w, target_h) — must match the res argument to pad_and_scale
        zoom: [zoom_x, zoom_y] passed to pad_and_scale (applied after padding)

    Returns:
        (N, 4) transformed coordinates in the same normalized format
    """
    if zoom is None:
        zoom = [0.0, 0.0]
    H_orig, W_orig = original_shape
    zoom_x, zoom_y = zoom if isinstance(zoom, (list, tuple)) else (zoom, zoom)

    coords_pixel = coords.copy().astype(float)
    coords_pixel[:, 0] *= W_orig
    coords_pixel[:, 1] *= H_orig
    coords_pixel[:, 2] *= W_orig
    coords_pixel[:, 3] *= H_orig

    # Step 1: pad the shorter side to make a square canvas
    if H_orig < W_orig:  # wider than tall — pad top/bottom
        top = (W_orig - H_orig) // 2
        coords_pixel[:, 1] += top   # shift y down into the padded canvas
        pad_size = W_orig
    elif W_orig < H_orig:  # taller than wide — pad left/right
        left = (H_orig - W_orig) // 2
        coords_pixel[:, 0] += left  # shift x right into the padded canvas
        pad_size = H_orig
    else:
        pad_size = W_orig  # already square

    # Step 2: apply zoom (crops from the now-square padded image)
    if zoom_x != 0:
        pad_x = round(int(pad_size * zoom_x))
        coords_pixel[:, 0] -= pad_x
        pad_size_x = pad_size - 2 * pad_x
    else:
        pad_size_x = pad_size

    if zoom_y != 0:
        pad_y = round(int(pad_size * zoom_y))
        coords_pixel[:, 1] -= pad_y
        pad_size_y = pad_size - 2 * pad_y
    else:
        pad_size_y = pad_size

    # Step 3: scale to target resolution
    scale_x = target_res[0] / pad_size_x
    scale_y = target_res[1] / pad_size_y
    coords_pixel[:, 0] *= scale_x
    coords_pixel[:, 1] *= scale_y
    coords_pixel[:, 2] *= scale_x
    coords_pixel[:, 3] *= scale_y

    coords_normalized = coords_pixel.copy()
    coords_normalized[:, 0] /= target_res[0]
    coords_normalized[:, 1] /= target_res[1]
    coords_normalized[:, 2] /= target_res[0]
    coords_normalized[:, 3] /= target_res[1]

    return coords_normalized


def transform_coordinates_doppler(coords, original_shape, target_res=(640, 640)):
    """
    Transform bounding box coordinates to match crop_and_scale_doppler transformations.

    crop_and_scale_doppler does aspect-ratio-preserving resize + center padding (letterbox),
    without cropping or zoom.

    Args:
        coords: (N, 4) array of [x_center, y_center, width, height] normalized [0, 1]
        original_shape: (height, width) of the masked frame (before crop_and_scale_doppler)
        target_res: (target_w, target_h) — must match the res argument to crop_and_scale_doppler

    Returns:
        (N, 4) transformed coordinates in the same normalized format
    """
    H_orig, W_orig = original_shape
    target_w, target_h = target_res

    aspect = W_orig / H_orig
    target_aspect = target_w / target_h

    if aspect > target_aspect:  # wider than target — fit to width
        new_w = target_w
        new_h = int(target_w / aspect)
    else:                        # taller than target — fit to height
        new_h = target_h
        new_w = int(target_h * aspect)

    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2

    # A pixel at cy_orig*H_orig → after cv2.resize → cy_orig*new_h → after padding
    # → cy_orig*new_h + pad_y → normalized by target_h → cy_orig*(new_h/target_h) + pad_y/target_h
    scale_x = new_w / target_w
    scale_y = new_h / target_h

    result = coords.copy().astype(float)
    result[:, 0] = coords[:, 0] * scale_x + pad_x / target_w  # cx
    result[:, 1] = coords[:, 1] * scale_y + pad_y / target_h  # cy
    result[:, 2] = coords[:, 2] * scale_x                      # w
    result[:, 3] = coords[:, 3] * scale_y                      # h

    return result


def is_box_out_of_bounds_normalized(coords, epsilon=1e-6):
    """
    Return a boolean mask (N,) where True = box extends outside [0, 1].

    Args:
        coords: (N, 4) array in [x_center, y_center, width, height] format
    """
    x_min = coords[:, 0] - coords[:, 2] / 2
    x_max = coords[:, 0] + coords[:, 2] / 2
    y_min = coords[:, 1] - coords[:, 3] / 2
    y_max = coords[:, 1] + coords[:, 3] / 2

    return (
        (x_min < -epsilon) |
        (y_min < -epsilon) |
        (x_max > 1 + epsilon) |
        (y_max > 1 + epsilon)
    )


def clamp_bounding_boxes(coords):
    """
    Clamp normalized [x_center, y_center, width, height] boxes to [0, 1].

    Returns:
        clamped: (N, 4) array with adjusted coordinates
        valid_mask: (N,) bool — True where box still has nonzero area after clamping
    """
    clamped = coords.copy()

    x_min = np.clip(clamped[:, 0] - clamped[:, 2] / 2, 0.0, 1.0)
    x_max = np.clip(clamped[:, 0] + clamped[:, 2] / 2, 0.0, 1.0)
    y_min = np.clip(clamped[:, 1] - clamped[:, 3] / 2, 0.0, 1.0)
    y_max = np.clip(clamped[:, 1] + clamped[:, 3] / 2, 0.0, 1.0)

    clamped[:, 0] = (x_min + x_max) / 2
    clamped[:, 1] = (y_min + y_max) / 2
    clamped[:, 2] = x_max - x_min
    clamped[:, 3] = y_max - y_min

    valid_mask = (clamped[:, 2] > 0) & (clamped[:, 3] > 0)
    return clamped, valid_mask


def convert_to_rgb(dicom_path) -> np.ndarray | None:
    """
    Convert DICOM pixel array to (T, H, W, 3) RGB uint8.
    Handles grayscale, YBR, and RGB source data.
    """

    dcm = pydicom.dcmread(dicom_path)

    pixels = dcm.pixel_array

    if pixels is None:
        raise ValueError(f"Unsupported pixel array shape: {dcm.pixel_array.shape}")
    
    samples = getattr(dcm, 'SamplesPerPixel', 1)
    pi = str(getattr(dcm, 'PhotometricInterpretation', 'MONOCHROME2'))

    if samples == 1:
        # Grayscale: (H, W) or (T, H, W) → (T, H, W, 3)
        if pixels.ndim == 2:
            pixels = pixels[None]  # (1, H, W)
        pixels = np.broadcast_to(pixels[..., None], pixels.shape + (3,)).copy()

    elif samples == 3:
        # Ensure (T, H, W, 3) first
        if pixels.ndim == 3:
            pixels = pixels[None]  # (1, H, W, 3)
        if pixels.ndim != 4 or pixels.shape[-1] != 3:
            return None

        if 'YBR' in pi:
            pixels = convert_color_space(pixels, pi, 'RGB')
    else:
        return None

    return pixels


def crop_and_scale_doppler(img, res=(224, 224), interpolation=cv2.INTER_CUBIC, blackout_top_bar=True):
    """
    Crop and scale image while optionally removing the top bar (red/grey bar in ultrasound images)
    
    Args:
        img: Input image (numpy array)
        res: Target resolution (width, height)
        interpolation: OpenCV interpolation method
        blackout_top_bar: Whether to detect and blackout the top bar
    
    Returns:
        Processed image
    """
    # Make a copy to avoid modifying the original image
    img = img.copy()
    
    # Blackout the top bar if requested
    if blackout_top_bar:
        img = remove_top_bar(img)
    
    # Get original dimensions
    h, w = img.shape[:2]
    target_w, target_h = res
    
    # Calculate aspect ratios
    aspect_ratio = w / h
    target_aspect_ratio = target_w / target_h
    
    # Calculate new dimensions while preserving aspect ratio
    if aspect_ratio > target_aspect_ratio:
        # Image is wider than target - fit to width
        new_w = target_w
        new_h = int(target_w / aspect_ratio)
    else:
        # Image is taller than target - fit to height
        new_h = target_h
        new_w = int(target_h * aspect_ratio)
    
    # Resize the image
    resized_img = cv2.resize(img, (new_w, new_h), interpolation=interpolation)

    # Create a black canvas of target size
    result = np.zeros((target_h, target_w, img.shape[2] if len(img.shape) == 3 else 1), dtype=img.dtype)
    if len(img.shape) == 2:
        result = np.zeros((target_h, target_w), dtype=img.dtype)
    
    # Calculate padding to center the image
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2
    
    # Place the resized image in the center
    if len(img.shape) == 3:
        result[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized_img
    else:
        result[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized_img
            
    #blackout possible measurement bars        
    result[:, :50] = 0  
    
    return result


def remove_top_bar(img, min_bar_height_ratio=0.3):
    """
    Detect and remove the top bar (colored/text band) from ultrasound images.
    Contour detection is restricted to a safe horizontal strip:
    
    - right 1/3 of image
    - excluding rightmost 1/6 (color scale bar)

    The top bar is always 51 or 57 pixels high in Mayo images, so we search the top 60 rows.

    """
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, w = img.shape[:2]

    # search_height = int(h * min_bar_height_ratio)
    search_height = 60  # fixed height for Mayo Clinic images

    # Define safe ROI: right 1/3 minus right 1/6
    x1 = int(2/3 * w)
    x2 = int(5/6 * w)   # exclude rightmost scale bar
    roi = hsv[0:search_height, x1:x2]

    # Extract saturation channel
    sat = roi[:, :, 1]
    _, mask = cv2.threshold(sat, 40, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    top_bar_height = 0
    if contours:
        for c in contours:
            _, y, _, bh = cv2.boundingRect(c)
            top_bar_height = max(top_bar_height, y + bh)

        # Small margin for safety
        top_bar_height = min(search_height, top_bar_height + 1)

        img[0:top_bar_height, :] = 0
    else:
        # fallback if no contour is found
        img[0:search_height, :] = 0

    return img


def signal_mask(frames):
    """(H, W) bool: pixels that carry signal in at least one frame of the clip."""
    mask = frames[0].any(axis=-1)
    for frame in frames:
        mask |= cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_RGB2GRAY) > 0
    return mask


def erode_rows(mask, rows, radius=10):
    """Shrink the mask by ``radius`` pixels within the given rows, which removes thin text and traces."""
    window = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    mask[rows] = cv2.erode(mask[rows].astype(np.uint8), window) > 0


def mask_outside_ultrasound_doppler(frames, remove_ecg=True, remove_text=False):
    """Zero the pixels without signal in any frame. Doppler: text is removed in the upper 4/5, ECG in the lower 1/8."""
    mask = signal_mask(frames)
    h = mask.shape[0]
    if remove_text:
        erode_rows(mask, slice(0, 4 * h // 5))
    if remove_ecg:
        erode_rows(mask, slice(7 * h // 8, h))
    return frames * mask[None, :, :, None].astype(frames.dtype)


def mask_outside_ultrasound(frames, remove_ecg=False, remove_text=False):
    """Zero the pixels without signal in any frame. B-mode: text is removed in the upper 3/4, ECG in the lower 1/4."""
    mask = signal_mask(frames)
    split = 3 * mask.shape[0] // 4
    if remove_text:
        erode_rows(mask, slice(0, split))
    if remove_ecg:
        erode_rows(mask, slice(split, None))
    return frames * mask[None, :, :, None].astype(frames.dtype)


def mask_triangle_writings(pixels: np.ndarray, iterations: int = 10) -> np.ndarray:
    """Remove writing from the upper-left triangle (image corner, middle of the top edge, middle of the left edge).

    A higher ``iterations`` removes thicker text. Pixels outside the triangle are unchanged.
    """
    h, w = pixels.shape[1:3]
    signal = np.zeros((h, w), dtype=bool)
    for frame in pixels:
        signal |= cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_RGB2GRAY) > 0
    erode_rows(signal, slice(None), iterations)
    triangle = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(triangle, [np.array([[0, 0], [w // 2, 0], [0, h // 2]], dtype=np.int32)], 1)
    keep = signal | (triangle == 0)
    return pixels * keep[None, :, :, None].astype(pixels.dtype)


def read_yolo_label_file(path):
    """
    Read a YOLO label file.

    Returns list of (cls_id, x_c, y_c, w, h) tuples in normalised [0,1] space.
    Returns an empty list if the file does not exist or has no valid lines.
    """
    rows = []
    if not path or not os.path.exists(path):
        return rows
    with open(path) as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) == 5:
                rows.append((int(float(parts[0])), float(parts[1]),
                             float(parts[2]), float(parts[3]), float(parts[4])))
    return rows


def preprocess_bmode_dicom(
    dicom_path, study_id, series_id, sop_uid, view,
    output_dir, labels_output,
    original_labels_dir=None,
    target_size=640, zoom=None,
    remove_ecg=False, remove_text=False,
    remove_top_bar_flag=True, remove_triangle_text=True,
    triangle_iterations=10, blackout_edges=True,
    save_image=True, normalize=True,
    frame_number: Optional[int] = None,
):
    """
    Process one B-mode DICOM file.

    Pipeline: raw → triangle masking → top-bar removal → ultrasound mask →
              pad/scale → transform coordinates → write frames + label file.

    Labels are read from original_labels_dir/{view}/{sop_uid}.txt (per-view
    local class IDs, DICOM-normalised coordinates). Coordinates are transformed
    to processed-image space; class IDs are kept unchanged.

    Parameters
    ----------
    dicom_path          : str
    study_id, series_id, sop_uid, view : str
    output_dir          : str   root for per-frame JPGs
    labels_output       : str   root for transformed label .txt files
    original_labels_dir : str | None
    target_size         : int   output square size
    zoom                : list [zoom_x, zoom_y] passed to pad_and_scale
    remove_ecg          : bool
    remove_text         : bool
    remove_top_bar_flag : bool
    remove_triangle_text: bool
    triangle_iterations : int
    blackout_edges      : bool  zero the top 20% and right 20% of the output
    save_image          : bool
    """
    if zoom is None:
        zoom = [0.0, 0.0]

    os.makedirs(output_dir, exist_ok=True)

    pixels = convert_to_rgb(dicom_path)

    if remove_triangle_text:
        pixels = mask_triangle_writings(pixels, iterations=triangle_iterations)

    if remove_top_bar_flag:
        pixels = np.stack([remove_top_bar(f.copy()) for f in pixels])

    pixels = mask_outside_ultrasound(pixels, remove_ecg=remove_ecg, remove_text=remove_text)
    masked_frame = pixels[0]

    x = np.stack([pad_and_scale(f, res=(target_size, target_size), zoom=zoom, blackout_edges=blackout_edges)
                  for f in pixels])

    if original_labels_dir:
        view_dir = os.path.join(original_labels_dir, view)
        # Try filenames in priority order to handle mixed naming conventions:
        #   1. {sop_uid}_{frame_number}.txt  — exact frame match
        #   2. {sop_uid}.txt                 — no frame suffix (e.g. A4C convention)
        #   3. {sop_uid}_0.txt               — frame 0 fallback when CSV frame is wrong
        lbl_src = None
        candidates = []
        if frame_number is not None:
            candidates.append(f'{sop_uid}_{frame_number}.txt')
        candidates.append(f'{sop_uid}.txt')
        if frame_number not in (None, 0):
            candidates.append(f'{sop_uid}_0.txt')
        for cname in candidates:
            p = os.path.join(view_dir, cname)
            if os.path.isfile(p):
                lbl_src = p
                break
    else:
        lbl_src = None
    local_labels  = read_yolo_label_file(lbl_src)
    class_ids     = [l[0] for l in local_labels]
    orig_coords   = (np.array([[l[1], l[2], l[3], l[4]] for l in local_labels])
                     if local_labels else np.zeros((0, 4)))

    trans_coords = transform_coordinates_pad(orig_coords, masked_frame.shape[:2],
                                             target_res=(target_size, target_size), zoom=zoom)

    valid_mask = np.ones(len(trans_coords), dtype=bool)
    if len(trans_coords) > 0:
        oob = is_box_out_of_bounds_normalized(trans_coords)
        if np.any(oob):
            trans_coords, valid_mask = clamp_bounding_boxes(trans_coords)

    labels_dir = os.path.join(labels_output, view)
    os.makedirs(labels_dir, exist_ok=True)
    with open(os.path.join(labels_dir, f'{sop_uid}.txt'), 'w') as fh:
        for cls_id, (xc, yc, w, h), keep in zip(class_ids, trans_coords, valid_mask):
            if keep:
                fh.write(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

    video_name = f'{view}_SOP_{sop_uid}'
    video_dir  = os.path.join(output_dir, study_id, series_id)

    if save_image:
        frames_folder = os.path.join(video_dir, video_name)
        os.makedirs(frames_folder, exist_ok=True)
        for i, frame in enumerate(x):
            cv2.imwrite(str(Path(frames_folder) / f'frame_{i:03d}.jpg'),
                        cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            if normalize:
                np.save(Path(frames_folder) / f'frame_{i:03d}.npy', normalize_pixels(frame))


def preprocess_doppler_dicom(
    dicom_path, study_id, series_id, sop_uid, view,
    output_dir, labels_output,
    original_labels_dir=None,
    target_size=640,
    remove_top_bar_flag=True,
    remove_top_corners=True,
    remove_ecg=False,
    remove_text=False,
    spare_right_frac=0.10,
    letterbox=True,
    save_image=True, normalize=True,
    frame_number: Optional[int] = None,
):
    """
    Process one Doppler DICOM file.

    Pipeline: raw → top-bar removal → ultrasound mask → (optional) corner
              blackout → (optional) letterbox resize → transform coordinates →
              write frames + label file.

    Labels are read from original_labels_dir/{view}/{sop_uid}.txt (per-view
    local class IDs, DICOM-normalised coordinates). Coordinates are transformed
    to processed-image space; class IDs are kept unchanged.

    Parameters
    ----------
    dicom_path          : str
    study_id, series_id, sop_uid, view : str
    output_dir          : str   root for per-frame JPGs
    labels_output       : str   root for transformed label .txt files
    original_labels_dir : str | None
    target_size         : int   output square size (used when letterbox=True)
    remove_top_bar_flag : bool
    remove_top_corners  : bool  blackout upper-left and upper-right 1/4 H × 1/4 W corners
    remove_ecg          : bool
    remove_text         : bool
    spare_right_frac    : float rightmost fraction of image spared from corner masking
    letterbox           : bool  if True, apply letterbox resize to target_size × target_size
    save_image          : bool
    """
    os.makedirs(output_dir, exist_ok=True)

    pixels = convert_to_rgb(dicom_path)

    if remove_top_bar_flag:
        pixels = np.stack([remove_top_bar(f.copy()) for f in pixels])

    pixels     = mask_outside_ultrasound_doppler(pixels, remove_ecg=remove_ecg, remove_text=remove_text)
    masked_frame = pixels[0]

    if remove_top_corners:
        H, W    = pixels.shape[1], pixels.shape[2]
        c_h     = H // 4
        c_w     = W // 4
        spare_w = int(W * spare_right_frac)
        for frame in pixels:
            frame[:c_h, :max(0, c_w - spare_w)] = 0
            frame[:c_h, W - c_w + spare_w:]      = 0

    if original_labels_dir:
        fname = f'{sop_uid}_{frame_number}.txt' if frame_number is not None else f'{sop_uid}.txt'
        lbl_src = os.path.join(original_labels_dir, view, fname)
    else:
        lbl_src = None
    local_labels = read_yolo_label_file(lbl_src)
    class_ids    = [l[0] for l in local_labels]
    orig_coords  = (np.array([[l[1], l[2], l[3], l[4]] for l in local_labels])
                    if local_labels else np.zeros((0, 4)))

    if letterbox:
        x = np.zeros((len(pixels), target_size, target_size, 3), dtype=np.uint8)
        try:
            for i in range(len(x)):
                x[i] = crop_and_scale_doppler(pixels[i], res=(target_size, target_size),
                                              blackout_top_bar=remove_top_bar_flag)
        except Exception as e:
            print(f"  ❌ crop_and_scale_doppler failed for {sop_uid}: {e}")
            raise
        trans_coords = transform_coordinates_doppler(
            orig_coords, masked_frame.shape[:2], target_res=(target_size, target_size),
        )
    else:
        x            = pixels
        trans_coords = orig_coords.copy()

    valid_mask = np.ones(len(trans_coords), dtype=bool)
    if len(trans_coords) > 0:
        oob = is_box_out_of_bounds_normalized(trans_coords)
        if np.any(oob):
            trans_coords, valid_mask = clamp_bounding_boxes(trans_coords)

    labels_dir = os.path.join(labels_output, view)
    os.makedirs(labels_dir, exist_ok=True)
    with open(os.path.join(labels_dir, f'{sop_uid}.txt'), 'w') as fh:
        for cls_id, (xc, yc, w, h), keep in zip(class_ids, trans_coords, valid_mask):
            if keep:
                fh.write(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

    if save_image:
        frames_folder = os.path.join(output_dir, study_id, series_id, f'{view}_SOP_{sop_uid}')
        os.makedirs(frames_folder, exist_ok=True)
        for i, frame in enumerate(x):
            cv2.imwrite(str(Path(frames_folder) / f'frame_{i:03d}.jpg'),
                        cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            if normalize:
                np.save(Path(frames_folder) / f'frame_{i:03d}.npy', normalize_pixels(frame))
