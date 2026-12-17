"""Depth backends the GUI and CLI offer.

A backend that is not in this list is still accepted: it is sent to iw3 as a
relative model. Metric models that iw3 ships (ZoeDepth, Video Depth Anything
metric, Depth Anything V2 metric) report negated meters, so true-baseline mode
flips the sign before the disparity formula.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Backend:
    id: str
    label: str
    metric: bool
    focal: str
    polarity: str
    license_note: str
    group: str


_DP2 = (
    "Depth Pro 2 weights are licensed for non-commercial research. "
    "Personal use is fine. Do not redistribute the weights."
)
_VDA_NC = (
    "Video Depth Anything B and L weights are CC-BY-NC-4.0. "
    "Personal use is fine. Place the checkpoint yourself."
)

BACKENDS: tuple[Backend, ...] = (
    Backend("DP2_S", "Depth Pro 2 S (metric, estimates focal length)", True, "estimated", "positive", _DP2, "Depth Pro 2"),
    Backend("DP2_B", "Depth Pro 2 B (metric, estimates focal length)", True, "estimated", "positive", _DP2, "Depth Pro 2"),
    Backend("DP2_L", "Depth Pro 2 L (metric, estimates focal length)", True, "estimated", "positive", _DP2, "Depth Pro 2"),
    Backend("DP2_H", "Depth Pro 2 H+ (metric, estimates focal length)", True, "estimated", "positive", _DP2, "Depth Pro 2"),
    Backend("VDA_S", "Video Depth Anything S (relative)", False, "none", "positive", "Downloaded by iw3. See the model license.", "iw3"),
    Backend("VDA_B", "Video Depth Anything B (relative)", False, "none", "positive", _VDA_NC, "iw3"),
    Backend("VDA_L", "Video Depth Anything L (relative)", False, "none", "positive", _VDA_NC, "iw3"),
    Backend(
        "VDA_Metric_S",
        "Video Depth Anything metric S",
        True,
        "fov",
        "negated",
        "Downloaded by iw3. Focal length falls back to the field-of-view setting.",
        "iw3",
    ),
    Backend(
        "VDA_Metric_B",
        "Video Depth Anything metric B",
        True,
        "fov",
        "negated",
        _VDA_NC + " Focal length falls back to the field-of-view setting.",
        "iw3",
    ),
    Backend(
        "VDA_Metric_L",
        "Video Depth Anything metric L",
        True,
        "fov",
        "negated",
        _VDA_NC + " Focal length falls back to the field-of-view setting.",
        "iw3",
    ),
    Backend(
        "Any_V3_Mono",
        "Depth Anything 3 mono (relative in iw3)",
        False,
        "none",
        "positive",
        "iw3 ships the relative DA3 mono checkpoints, not a metric one.",
        "iw3",
    ),
    Backend(
        "Any_V3_Mono_01",
        "Depth Anything 3 mono 01 (relative in iw3)",
        False,
        "none",
        "positive",
        "iw3 ships the relative DA3 mono checkpoints, not a metric one.",
        "iw3",
    ),
    Backend(
        "ZoeD_Any_N",
        "ZoeDepth indoor metric",
        True,
        "fov",
        "negated",
        "Metric indoor depth. Focal length falls back to the field-of-view setting.",
        "iw3",
    ),
    Backend(
        "mock",
        "Mock metric depth (tests)",
        True,
        "fov",
        "positive",
        "Synthetic depth. No download.",
        "test",
    ),
)

BY_ID = {item.id: item for item in BACKENDS}

# DP2_S is about 9 fps on an RTX 5090. DP2_H is about 1.3 fps and uses much more VRAM.
DEFAULT_BACKEND = "DP2_S"

_METRIC_PREFIXES = ("Any_V2_N", "Any_V2_K", "ZoeD")


def get_backend(name: str) -> Backend:
    known = BY_ID.get(name)
    if known is not None:
        return known
    metric = "Metric" in name or name.startswith(_METRIC_PREFIXES)
    return Backend(
        id=name,
        label=name,
        metric=metric,
        focal="fov" if metric else "none",
        polarity="negated" if metric else "positive",
        license_note="Custom iw3 model. Check that model's license before downloading it.",
        group="iw3",
    )


def resolve_baseline_mode(spec: Backend, requested: str) -> str:
    if requested not in ("auto", "true", "relative"):
        raise ValueError("Baseline mode must be auto, true, or relative.")
    if requested == "relative":
        return "relative"
    if requested == "true" and not spec.metric:
        raise ValueError(
            f"{spec.id} produces relative depth, so true-baseline mode is not available. "
            "Use a metric model, or leave the baseline mode on auto."
        )
    if requested == "auto":
        return "true" if spec.metric else "relative"
    return "true"
