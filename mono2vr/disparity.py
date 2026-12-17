"""True-baseline disparity and the mapping onto iw3's warp.

iw3's ``forward_fill`` (and the row-flow models trained to copy it) shifts one
eye by ``divergence * 0.01 * base_size * (depth_norm - convergence)`` pixels.
``base_size`` is the longer frame side. Depth 0 is far and depth 1 is near.
With convergence fixed at 0.5, a positive full left-to-right disparity of
``d`` pixels is the depth

    depth_norm = 0.5 + d / (divergence * 0.01 * base_size)

The divergence is chosen so the comfort clamp (a fraction of the frame width)
lands on depth 0 and depth 1, and it is then capped at the value that stereo
method was trained for. The same capped value is what the encoder is given, so
the clamp and the warp agree.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BASELINE_M = 0.065
DEFAULT_CONVERGENCE_M = 2.0
# Nearer part of a scene, not the single nearest pixel (that is often a speck).
AUTO_CONVERGENCE_PERCENTILE = 10.0
# Spatial stride when estimating that percentile. Index 0 is always kept.
AUTO_DEPTH_STRIDE = 8
DEFAULT_MAX_DISPARITY_FRACTION = 0.025
DEFAULT_FOV_DEG = 60.0
WARP_CONVERGENCE = 0.5

# Training ranges from iw3. A larger value would be a warp the model never saw.
METHOD_DIVERGENCE_CAP = {
    "row_flow_v3": 5.0,
    "row_flow_v3_sym": 5.0,
    "row_flow_v2": 2.5,
    "row_flow": 2.5,
    "mlbw_l2": 10.0,
    "mlbw_l4": 10.0,
    "mlbw_l2s": 5.0,
    "mlbw_l4s": 5.0,
    "forward_fill": 20.0,
    "forward": 20.0,
    "grid_sample": 20.0,
    "backward": 20.0,
    "forward_inpaint": 5.0,
}
DEFAULT_DIVERGENCE_CAP = 5.0

Z_MIN_M = 0.05
Z_MAX_M = 1.0e4


@dataclass
class BaselineSettings:
    baseline_m: float = BASELINE_M
    strength: float = 1.0
    # None means "pick Z_c from this scene's nearer depth and hold it until the next cut".
    convergence_m: float | None = DEFAULT_CONVERGENCE_M
    max_disparity_fraction: float = DEFAULT_MAX_DISPARITY_FRACTION
    fov_deg: float = DEFAULT_FOV_DEG
    focal_px: float | None = None
    method: str = "row_flow_v3"
    divergence: float | None = None
    frame_height: int | None = None
    frame_width: int | None = None

    @property
    def effective_baseline_m(self) -> float:
        """65 mm times the depth boost. 1.0 is a real interpupillary baseline."""
        return float(self.baseline_m) * float(self.strength)


def full_disparity(z, focal_px: float, baseline_m: float, convergence_m: float):
    """Full left-right disparity in pixels. Positive means closer than the screen."""
    if focal_px <= 0:
        raise ValueError("Focal length in pixels must be positive.")
    if convergence_m <= 0:
        raise ValueError("Convergence distance Z_c must be positive meters.")
    if baseline_m <= 0:
        raise ValueError("Baseline must be positive meters.")
    depth = np.asarray(z, dtype=np.float64)
    safe = np.where(np.isfinite(depth) & (depth > 0), depth, Z_MAX_M)
    safe = np.clip(safe, Z_MIN_M, Z_MAX_M)
    return float(focal_px) * float(baseline_m) * (1.0 / safe - 1.0 / float(convergence_m))


def focal_px_from_fov(width: int, fov_deg: float = DEFAULT_FOV_DEG) -> float:
    """Horizontal focal length implied by a field of view, in pixels."""
    if width <= 0:
        raise ValueError("Frame width must be positive.")
    if not 0 < fov_deg < 180:
        raise ValueError("Field of view must be between 0 and 180 degrees.")
    return (width / 2.0) / np.tan(np.deg2rad(fov_deg) / 2.0)


def implied_fov_deg(focal_px: float, width: int) -> float:
    """Horizontal field of view implied by a focal length, in degrees."""
    if focal_px <= 0 or width <= 0:
        raise ValueError("Focal length and frame width must be positive.")
    return float(np.rad2deg(2.0 * np.arctan(float(width) / (2.0 * float(focal_px)))))


def effective_focal_px(settings: BaselineSettings, width: int | None = None) -> float:
    """The focal length the warp will use, including the field-of-view fallback."""
    if settings.focal_px is not None and settings.focal_px > 0:
        return float(settings.focal_px)
    frame_width = int(width or settings.frame_width or 0)
    if frame_width <= 0:
        raise ValueError("Frame width is required when no focal length was estimated.")
    return float(focal_px_from_fov(frame_width, settings.fov_deg))


def nearer_convergence_m(depth_m, percentile: float = AUTO_CONVERGENCE_PERCENTILE) -> float:
    """Screen distance from the nearer part of one scene, in meters.

    A fixed screen at 2 m puts a subject standing at 12 m beyond the comfort
    clamp, so every pixel gets the same shift. The low percentile is the
    nearer subject, and it ignores a one-pixel speck at the very front.
    """
    if not 0.0 < float(percentile) < 100.0:
        raise ValueError("The convergence percentile must be between 0 and 100.")
    values = np.asarray(depth_m, dtype=np.float64)
    if values.size == 0:
        return float(DEFAULT_CONVERGENCE_M)
    if values.ndim >= 2 and AUTO_DEPTH_STRIDE > 1:
        slc = [slice(None)] * values.ndim
        slc[-1] = slice(None, None, AUTO_DEPTH_STRIDE)
        slc[-2] = slice(None, None, AUTO_DEPTH_STRIDE)
        values = values[tuple(slc)]
    finite = values[np.isfinite(values) & (values > 0)]
    if finite.size == 0:
        return float(DEFAULT_CONVERGENCE_M)
    distance = float(np.percentile(finite, float(percentile)))
    return float(np.clip(distance, Z_MIN_M, Z_MAX_M))


class SceneConvergence:
    """One screen distance per scene. A cut calls ``reset``."""

    def __init__(self, percentile: float = AUTO_CONVERGENCE_PERCENTILE):
        self.percentile = float(percentile)
        self.locked: float | None = None

    def reset(self) -> None:
        self.locked = None

    def resolve(self, depth_m) -> float:
        if self.locked is None:
            self.locked = nearer_convergence_m(depth_m, self.percentile)
        return self.locked


def divergence_cap(method: str) -> float:
    return METHOD_DIVERGENCE_CAP.get(method, DEFAULT_DIVERGENCE_CAP)


def divergence_for_frame(height: int, width: int, fraction: float, method: str) -> float:
    """Divergence that maps the comfort clamp onto the warp's 0..1 depth range."""
    if height <= 0 or width <= 0:
        raise ValueError("Frame size must be positive.")
    if fraction <= 0:
        raise ValueError("The comfort clamp must be a positive fraction of the width.")
    base = float(max(height, width))
    disparity_limit = float(fraction) * float(width)
    raw = disparity_limit / (0.01 * base * WARP_CONVERGENCE)
    return float(min(raw, divergence_cap(method)))


def pixels_to_warp_depth(disparity_px, divergence: float, base_size: int):
    """Map a full left-right disparity onto iw3 depth, with convergence 0.5."""
    if divergence <= 0:
        raise ValueError("Divergence must be positive.")
    if base_size <= 0:
        raise ValueError("Base size must be positive.")
    scale = float(divergence) * 0.01 * float(base_size)
    depth = WARP_CONVERGENCE + np.asarray(disparity_px, dtype=np.float64) / scale
    return np.clip(depth, 0.0, 1.0)


def meters_from_model_depth(depth, polarity: str = "positive"):
    """Turn a model output into meters. ``negated`` means the model returned ``-Z``."""
    values = np.asarray(depth, dtype=np.float64)
    if polarity == "negated":
        return -values
    if polarity == "auto":
        finite = values[np.isfinite(values)]
        if finite.size and float(np.median(finite)) < 0:
            return -values
        return values
    if polarity != "positive":
        raise ValueError(f"Unknown depth polarity {polarity!r}.")
    return values


def warp_depth_from_z(z, settings: BaselineSettings, frame_hw: tuple[int, int] | None = None):
    """Meters in, iw3 warp depth out. Nearer than ``Z_c`` is above 0.5."""
    if frame_hw is None:
        if settings.frame_height is None or settings.frame_width is None:
            raise ValueError("Frame size is required to map metric depth onto the warp.")
        height, width = settings.frame_height, settings.frame_width
    else:
        height, width = frame_hw
    if settings.convergence_m is None:
        raise ValueError("Screen distance is automatic and has not been set for this scene.")
    divergence = settings.divergence
    if divergence is None:
        divergence = divergence_for_frame(height, width, settings.max_disparity_fraction, settings.method)
    focal = effective_focal_px(settings, width)
    disparity = full_disparity(z, focal, settings.effective_baseline_m, settings.convergence_m)
    return pixels_to_warp_depth(disparity, divergence, max(height, width))


def prepare_metric_depth(depth, settings: BaselineSettings, polarity: str = "positive"):
    """Model output (meters, or negated meters) to warp depth."""
    return warp_depth_from_z(meters_from_model_depth(depth, polarity), settings)


def eye_pixel_shifts(disparity_px: float) -> tuple[int, int]:
    """Integer shifts for a direct pixel warp. Left eye first, right eye second."""
    half = int(np.round(float(disparity_px) / 2.0))
    return half, -half
