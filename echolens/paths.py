"""Data and model locations used by the analysis scripts.

All locations are read from one YAML file: ``$ECHOLENS_PATHS`` if set, otherwise ``configs/paths.yaml`` in the current
working directory. ``echolens init-config`` copies ``configs/paths.example.yaml`` there to fill in.
A missing key raises an error that names the key, so a script never silently reads the wrong folder.
"""
from __future__ import annotations

import os

import yaml

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")  # <repo>/configs


def _config_file() -> str:
    env = os.environ.get("ECHOLENS_PATHS")
    if env:
        return env
    p = os.path.join(os.getcwd(), "configs", "paths.yaml")
    if os.path.exists(p):
        return p
    raise FileNotFoundError("No paths file: set ECHOLENS_PATHS or run `echolens init-config`")


class _Paths:
    """Attribute access to the entries of the paths file (``PATHS.bmode_coco`` etc.)."""

    def __init__(self) -> None:
        self._values = None

    def _load(self) -> dict:
        if self._values is None:
            with open(_config_file()) as f:
                self._values = {k: os.path.expanduser(str(v)) for k, v in (yaml.safe_load(f) or {}).items() if v is not None}
        return self._values

    def __getattr__(self, key: str) -> str:
        if key.startswith("_"):
            raise AttributeError(key)
        values = self._load()
        if key not in values:
            raise KeyError(f"'{key}' is not set in {_config_file()}")
        return values[key]


PATHS = _Paths()
