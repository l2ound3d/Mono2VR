"""One conversion job, shared by the GUI and the CLI."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path

from mono2vr.backends import DEFAULT_BACKEND, get_backend, resolve_baseline_mode
from mono2vr.disparity import BASELINE_M, DEFAULT_FOV_DEG, DEFAULT_MAX_DISPARITY_FRACTION

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".ts", ".m2ts", ".mpg", ".mpeg", ".wmv"}

# row_flow_v3 copies a ghost of the foreground into one eye and smears edges.
# forward_inpaint with iw3's light_inpaint_v1 fills those holes instead.
DEFAULT_METHOD = "forward_inpaint"
# HEVC NVENC on the RTX 5090. yuv420p stays the default so players that only
# accept 8-bit still open the file. yuv420p10le is the 10-bit choice.
DEFAULT_CODEC = "hevc_nvenc"
FALLBACK_CODEC = "libx264"
DEFAULT_PIX_FMT = "yuv420p"
# Depth Pro 2 inference height. 0 and None keep the source resolution.
DEFAULT_DEPTH_MAX_HEIGHT = 1080
# Cleaner mask for forward_inpaint. 0 disables that half of it.
DEFAULT_INPAINT_MASK_DILATION = 2
DEFAULT_INPAINT_MASK_FEATHER = 2
DEFAULT_TENSORRT = "auto"
TENSORRT_MODES = ("auto", "on", "off")
DEFAULT_CONTAINER = "auto"
CONTAINER_MODES = ("auto", "mp4", "mkv")
DEFAULT_PASSTHROUGH_TRACKS = "all"
PASSTHROUGH_MODES = ("all", "default", "none")

logger = logging.getLogger("mono2vr")


@dataclass
class Job:
    inputs: tuple[Path, ...]
    output_dir: Path
    backend: str = DEFAULT_BACKEND
    layout: str = "full_sbs"
    method: str = DEFAULT_METHOD
    inpaint_model: str | None = None
    mask_inner_dilation: int = 0
    mask_outer_dilation: int = 0
    inpaint_mask_dilation: int = DEFAULT_INPAINT_MASK_DILATION
    inpaint_mask_feather: int = DEFAULT_INPAINT_MASK_FEATHER
    synthetic_view: str = "both"
    pix_fmt: str = DEFAULT_PIX_FMT
    baseline_mode: str = "auto"
    strength: float | None = None
    convergence: float | None = None
    fov_deg: float = DEFAULT_FOV_DEG
    focal_px: float | None = None
    max_disparity_fraction: float = DEFAULT_MAX_DISPARITY_FRACTION
    baseline_m: float = BASELINE_M
    window: int = 16
    overlap: int = 4
    depth_max_height: int | None = DEFAULT_DEPTH_MAX_HEIGHT
    protect_borders: bool = True
    upscale_4k: bool = False
    interpolate_60: bool = False
    scene_detect: bool = True
    ema: bool | None = None
    codec: str = DEFAULT_CODEC
    crf: int = 18
    max_fps: float = 120.0
    gpu: int = 0
    low_vram: bool = False
    preview_seconds: float | None = None
    preview_frame: bool = False
    edge_dilation: tuple[int, int] = (2, 1)
    start_time: str | None = None
    tensorrt: str = DEFAULT_TENSORRT
    container: str = DEFAULT_CONTAINER
    keep_subtitles: bool = True
    passthrough_tracks: str = DEFAULT_PASSTHROUGH_TRACKS


def parse_convergence(text: str | None) -> float | None:
    """``auto`` or a blank value means per-scene screen distance. A number is fixed."""
    if text is None:
        return None
    stripped = str(text).strip()
    if not stripped or stripped.lower() == "auto":
        return None
    try:
        return float(stripped)
    except ValueError as exc:
        raise ValueError("Convergence must be 'auto' or a number.") from exc


def hevc_nvenc_available() -> bool:
    """True when this FFmpeg build lists the hevc_nvenc encoder."""
    try:
        import av
    except ImportError:
        return False
    available = getattr(av.codec, "codecs_available", ())
    return "hevc_nvenc" in available


def resolve_codec(codec: str) -> str:
    """Use hevc_nvenc when FFmpeg has it. Otherwise use libx264.

    Any other codec is left as given, including an explicit libx264 or libx265.
    """
    if codec != DEFAULT_CODEC:
        return codec
    if hevc_nvenc_available():
        return codec
    logger.warning(
        "hevc_nvenc is not available in this FFmpeg build. Using libx264. "
        "Pass --codec with another encoder to keep that choice."
    )
    return FALLBACK_CODEC


def resolve_job(job: Job) -> Job:
    spec = get_backend(job.backend)
    mode = resolve_baseline_mode(spec, job.baseline_mode)
    if mode == "true":
        strength = 1.0 if job.strength is None else job.strength
        # None stays automatic: each scene picks Z_c from its nearer depth.
        convergence = None if job.convergence is None else float(job.convergence)
        ema = False if job.ema is None else job.ema
        if convergence is not None and convergence <= 0:
            raise ValueError("Convergence distance Z_c must be positive meters, or 'auto'.")
    else:
        strength = 2.0 if job.strength is None else job.strength
        convergence = 0.5 if job.convergence is None else float(job.convergence)
        ema = True if job.ema is None else job.ema
        if not 0.0 <= convergence <= 1.0:
            raise ValueError(
                "Relative convergence must be between 0 and 1. "
                "In true-baseline mode the same control is a distance in meters, or 'auto'."
            )
    if strength <= 0:
        raise ValueError("Strength must be positive.")
    if job.max_disparity_fraction <= 0:
        raise ValueError("The comfort clamp must be a positive fraction of the width.")
    if job.depth_max_height is not None and job.depth_max_height < 0:
        raise ValueError("Depth cap must be a positive height, or 0 for the source resolution.")
    if job.inpaint_mask_dilation < 0 or job.inpaint_mask_feather < 0:
        raise ValueError("Inpaint mask dilation and feather must be zero or a positive pixel count.")
    tensorrt = str(job.tensorrt or DEFAULT_TENSORRT).strip().lower()
    if tensorrt not in TENSORRT_MODES:
        raise ValueError(f"TensorRT mode must be one of {', '.join(TENSORRT_MODES)}, got {job.tensorrt!r}.")
    container = str(job.container or DEFAULT_CONTAINER).strip().lower()
    if container not in CONTAINER_MODES:
        raise ValueError(f"Container must be one of {', '.join(CONTAINER_MODES)}, got {job.container!r}.")
    passthrough = str(job.passthrough_tracks or DEFAULT_PASSTHROUGH_TRACKS).strip().lower()
    if passthrough not in PASSTHROUGH_MODES:
        raise ValueError(
            f"Passthrough tracks must be one of {', '.join(PASSTHROUGH_MODES)}, got {job.passthrough_tracks!r}."
        )
    return replace(
        job,
        baseline_mode=mode,
        strength=float(strength),
        convergence=None if convergence is None else float(convergence),
        ema=bool(ema),
        codec=resolve_codec(job.codec),
        tensorrt=tensorrt,
        container=container,
        keep_subtitles=bool(job.keep_subtitles),
        passthrough_tracks=passthrough,
    )


def expand_inputs(inputs: tuple[Path, ...]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            found = [child for child in sorted(path.iterdir()) if child.suffix.lower() in VIDEO_EXTENSIONS]
            if not found:
                raise FileNotFoundError(f"No videos in {path}")
            files.extend(found)
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(path)
    return files


def upscale_size(width: int, height: int) -> tuple[int, int]:
    """Fit within UHD in source orientation, without cropping or downscaling."""
    limit_w, limit_h = (3840, 2160) if width >= height else (2160, 3840)
    if width >= limit_w or height >= limit_h:
        return width, height
    factor = min(limit_w / width, limit_h / height)
    return (max(2, int(width * factor / 2 + 0.5) * 2),
            max(2, int(height * factor / 2 + 0.5) * 2))
