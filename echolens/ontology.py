"""Views, classes and merge maps (loaded from ``echolens/ontology.yaml``).

Class names follow ``<view>_<structure>`` (e.g. ``A4C_LV Apex``); the YOLO class id is the position
of the name in ``bmode_classes`` (54 classes) or ``doppler_classes`` (12 classes).
"""
from __future__ import annotations

from functools import lru_cache
from importlib import resources
from typing import Dict, List

import yaml

SEP = "_"


@lru_cache(maxsize=1)
def load() -> dict:
    with resources.files("echolens").joinpath("ontology.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def bmode_classes() -> List[str]:
    return list(load()["bmode_classes"])


def doppler_classes() -> List[str]:
    return list(load()["doppler_classes"])


def bmode_views() -> List[str]:
    return list(load()["bmode_views"])


def doppler_views() -> List[str]:
    return list(load()["doppler_views"])


def view_of(class_name: str) -> str:
    """View prefix of a ``<view>_<structure>`` class name."""
    return class_name.split(SEP, 1)[0]


def structure_map() -> Dict[str, str]:
    """B-mode class name -> structure merged across views (21 structures)."""
    return dict(load()["bmode_structure_of_class"])


def doppler_merge_map() -> Dict[str, str]:
    """Doppler class name -> merged class (medial and lateral mitral TDI pooled; 11 classes)."""
    return dict(load()["doppler_merged_class_of_class"])


def class_id_to_level_name(dataset: str, level: str) -> Dict[int, str]:
    """Map every trained class id to its class name at the requested evaluation level."""
    base = doppler_classes() if dataset == "doppler" else bmode_classes()
    if dataset == "doppler":
        m = doppler_merge_map()
        return {i: (n if level == "structure_view" else m[n]) for i, n in enumerate(base)}
    if level == "structure_view":
        return {i: n for i, n in enumerate(base)}
    if level == "structure":
        m = structure_map()
        return {i: m[n] for i, n in enumerate(base)}
    if level == "view":
        return {i: view_of(n) for i, n in enumerate(base)}
    raise ValueError(f"unknown level {level!r}")
