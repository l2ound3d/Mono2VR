"""One conversion job, shared by the GUI and the CLI."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from mono2vr.backends import get_backend, resolve_baseline_mode
from mono2vr.disparity import BASELINE_M, DEFAULT_CONVERGENCE_M, DEFAULT_FOV_DEG, DEFAULT_MAX_DISPARITY_FRACTION

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".ts", ".m2ts", ".mpg", ".mpeg", ".wmv"}


@dataclass
class Job:
    inputs: tuple[Path, ...]
    output_dir: Path
    backend: str = "DP2_H"
    layout: str = "full_sbs"
    method: str = "row_flow_v3"
    baseline_mode: str = "auto"
    strength: float | None = None
    convergence: float | None = None
    fov_deg: float = DEFAULT_FOV_DEG
    focal_px: float | None = None
    max_disparity_fraction: float = DEFAULT_MAX_DISPARITY_FRACTION
    baseline_m: float = BASELINE_M
    window: int = 16
    overlap: int = 4
    scene_detect: bool = True
    ema: bool | None = None
    codec: str = "libx264"
    crf: int = 18
    max_fps: float = 120.0
    gpu: int = 0
    low_vram: bool = False
    preview_seconds: float | None = None
    preview_frame: bool = False
    edge_dilation: tuple[int, int] = (2, 1)
    start_time: str | None = None


def resolve_job(job: Job) -> Job:
    spec = get_backend(job.backend)
    mode = resolve_baseline_mode(spec, job.baseline_mode)
    if mode == "true":
        strength = 1.0 if job.strength is None else job.strength
        convergence = DEFAULT_CONVERGENCE_M if job.convergence is None else job.convergence
        ema = False if job.ema is None else job.ema
        if convergence <= 0:
            raise ValueError("Convergence distance Z_c must be positive meters.")
    else:
        strength = 2.0 if job.strength is None else job.strength
        convergence = 0.5 if job.convergence is None else job.convergence
        ema = True if job.ema is None else job.ema
        if not 0.0 <= convergence <= 1.0:
            raise ValueError(
                "Relative convergence must be between 0 and 1. "
                "In true-baseline mode the same control is a distance in meters."
            )
    if strength <= 0:
        raise ValueError("Strength must be positive.")
    if job.max_disparity_fraction <= 0:
        raise ValueError("The comfort clamp must be a positive fraction of the width.")
    return replace(
        job,
        baseline_mode=mode,
        strength=float(strength),
        convergence=float(convergence),
        ema=bool(ema),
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
