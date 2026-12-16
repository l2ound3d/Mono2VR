"""Output names that DeoVR, Skybox, and Pigasus detect from the filename."""

from __future__ import annotations

from pathlib import Path

LAYOUTS = ("full_sbs", "half_sbs", "full_tb", "half_tb")

LAYOUT_SUFFIX = {
    "full_sbs": "_LRF_Full_SBS",
    "half_sbs": "_Half_SBS",
    "full_tb": "_Full_TB",
    "half_tb": "_Half_TB",
}

_INVALID = '\\/:*?"<>|'


def make_output_name(source_name: str, layout: str, preview: bool = False, ext: str = ".mp4") -> str:
    """Build ``stem[_preview]_LRF_Full_SBS.mp4`` (or the matching layout suffix)."""
    if layout not in LAYOUT_SUFFIX:
        raise ValueError(f"Unknown layout {layout!r}. Choose from {', '.join(LAYOUTS)}.")
    stem = Path(source_name).stem
    cleaned = "".join("_" if char in _INVALID else char for char in stem).rstrip(" .")
    if not cleaned:
        cleaned = "video"
    marker = "_preview" if preview else ""
    suffix = ext if ext.startswith(".") else f".{ext}"
    return f"{cleaned}{marker}{LAYOUT_SUFFIX[layout]}{suffix}"
