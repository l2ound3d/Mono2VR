"""Output names that DeoVR, Skybox, and Pigasus detect from the filename."""

from __future__ import annotations

LAYOUTS = ("full_sbs", "half_sbs", "full_tb", "half_tb")

LAYOUT_SUFFIX = {
    "full_sbs": "_LRF_Full_SBS",
    "half_sbs": "_Half_SBS",
    "full_tb": "_Full_TB",
    "half_tb": "_Half_TB",
}

_INVALID = '\\/:*?"<>|'


def source_stem(source_name: str) -> str:
    """Filename stem, without treating a colon as a Windows drive.

    ``pathlib.Path('a:b.mp4').stem`` is ``b`` on Windows, so a title like
    ``a:b`` lost everything before the colon. Split the name directly.
    """
    name = str(source_name).replace("\\", "/").rstrip("/")
    name = name.rsplit("/", 1)[-1]
    dot = name.rfind(".")
    if dot > 0:
        name = name[:dot]
    return name


def make_output_name(source_name: str, layout: str, preview: bool = False, ext: str = ".mp4") -> str:
    """Build ``stem[_preview]_LRF_Full_SBS.mp4`` (or the matching layout suffix)."""
    if layout not in LAYOUT_SUFFIX:
        raise ValueError(f"Unknown layout {layout!r}. Choose from {', '.join(LAYOUTS)}.")
    stem = source_stem(source_name)
    cleaned = "".join("_" if char in _INVALID else char for char in stem).rstrip(" .")
    if not cleaned:
        cleaned = "video"
    marker = "_preview" if preview else ""
    suffix = ext if ext.startswith(".") else f".{ext}"
    return f"{cleaned}{marker}{LAYOUT_SUFFIX[layout]}{suffix}"
