"""Direct stereo used when the backend is ``mock``.

The mock depth is a flat plane at 1 meter. Each eye is an integer pixel roll
of the source frame, using the same disparity formula as true-baseline mode.
It does not call iw3. The CPU tests use it as a stand-in for the warp.
"""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
from PIL import Image

from mono2vr.audio import remux_with_source_audio
from mono2vr.disparity import (
    BaselineSettings,
    eye_pixel_shifts,
    focal_px_from_fov,
    full_disparity,
)
from mono2vr.job import Job
from mono2vr.naming import make_output_name
from mono2vr.paths import work_dir

MOCK_DEPTH_M = 1.0


def pack_layout(left: np.ndarray, right: np.ndarray, layout: str) -> np.ndarray:
    if layout == "full_sbs":
        return np.concatenate([left, right], axis=1)
    if layout == "half_sbs":
        return np.concatenate([left[:, ::2], right[:, ::2]], axis=1)
    if layout == "full_tb":
        return np.concatenate([left, right], axis=0)
    if layout == "half_tb":
        return np.concatenate([left[::2], right[::2]], axis=0)
    raise ValueError(f"Unknown layout {layout!r}.")


def render_sbs_frame(rgb: np.ndarray, settings: BaselineSettings, layout: str, z_m: float = MOCK_DEPTH_M) -> np.ndarray:
    frame = _even(rgb)
    height, width = frame.shape[:2]
    focal = settings.focal_px if settings.focal_px else focal_px_from_fov(width, settings.fov_deg)
    disparity = float(full_disparity(z_m, float(focal), settings.effective_baseline_m, settings.convergence_m))
    limit = float(settings.max_disparity_fraction) * width
    disparity = float(np.clip(disparity, -limit, limit))
    left_shift, right_shift = eye_pixel_shifts(disparity)
    left = np.roll(frame, left_shift, axis=1)
    right = np.roll(frame, right_shift, axis=1)
    return pack_layout(left, right, layout)


def convert_mock(job: Job, video: Path, progress=None, stop_event=None) -> Path:
    preview = job.preview_seconds is not None or job.preview_frame
    output = Path(job.output_dir) / make_output_name(video.name, job.layout, preview=preview)
    output.parent.mkdir(parents=True, exist_ok=True)
    frames = _decode(video, job, stop_event)
    if not frames:
        raise RuntimeError(f"No frames decoded from {video}")
    height, width = frames[0].shape[:2]
    settings = BaselineSettings(
        baseline_m=job.baseline_m,
        strength=float(job.strength),
        convergence_m=float(job.convergence),
        max_disparity_fraction=job.max_disparity_fraction,
        fov_deg=job.fov_deg,
        focal_px=job.focal_px if job.focal_px is not None else focal_px_from_fov(width, job.fov_deg),
        method=job.method,
        frame_height=height,
        frame_width=width,
    )
    stereo = [render_sbs_frame(frame, settings, job.layout) for frame in frames]
    if progress is not None:
        progress(len(stereo), len(stereo), "mock stereo")
    _write_video(output, stereo, _fps(video))
    if job.preview_frame or job.preview_seconds is not None:
        png = output.with_suffix(".png")
        Image.fromarray(stereo[0]).save(png)
    scratch = work_dir() / f"{output.parent.name}-{output.stem}.mux.mp4"
    remux_with_source_audio(output, video, output, scratch)
    return output


def write_synthetic_video(path: Path, frames: list[np.ndarray], fps: int = 10, audio: bool = True) -> None:
    """Write a tiny clip. Used by the app's tests and safe to call from them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    video_codec = first_encoder(("libx264", "mpeg4"))
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream(video_codec, rate=fps)
        _configure_video(stream, frames[0].shape[1], frames[0].shape[0], video_codec, crf="28")
        audio_stream = None
        if audio:
            audio_codec = first_encoder(("aac", "mp3", "ac3"))
            audio_stream = container.add_stream(audio_codec, rate=44100)
            getattr(audio_stream, "cctx", audio_stream).layout = "mono"
        for frame in frames:
            video_frame = av.VideoFrame.from_ndarray(_even(frame), format="rgb24").reformat(format="yuv420p")
            for packet in stream.encode(video_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        if audio_stream is not None:
            samples = (0.2 * np.sin(2 * np.pi * 440 * np.arange(4410) / 44100)).astype(np.float32)
            audio_frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="fltp", layout="mono")
            audio_frame.sample_rate = 44100
            audio_frame.pts = 0
            for packet in audio_stream.encode(audio_frame):
                container.mux(packet)
            for packet in audio_stream.encode():
                container.mux(packet)


def first_encoder(names: tuple[str, ...]) -> str:
    for name in names:
        try:
            av.Codec(name, "w")
        except Exception:
            continue
        return name
    raise RuntimeError(f"None of these encoders are available: {', '.join(names)}")


def _decode(video: Path, job: Job, stop_event) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    limit = _frame_limit(video, job)
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            if stop_event is not None and stop_event.is_set():
                break
            array = frame.to_ndarray(format="rgb24")
            frames.append(array)
            if limit is not None and len(frames) >= limit:
                break
    return frames


def _frame_limit(video: Path, job: Job) -> int | None:
    if job.preview_seconds is not None:
        return max(1, int(round(job.preview_seconds * _fps(video))))
    if job.preview_frame:
        return 1
    return None


def _fps(video: Path) -> float:
    with av.open(str(video)) as container:
        rate = container.streams.video[0].average_rate
        return float(rate) if rate else 30.0


def _write_video(path: Path, frames: list[np.ndarray], fps: float) -> None:
    codec = first_encoder(("libx264", "mpeg4"))
    rate = max(1, int(round(fps)))
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream(codec, rate=rate)
        _configure_video(stream, frames[0].shape[1], frames[0].shape[0], codec, crf="23")
        for frame in frames:
            video_frame = av.VideoFrame.from_ndarray(frame, format="rgb24").reformat(format="yuv420p")
            for packet in stream.encode(video_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _configure_video(stream, width: int, height: int, codec: str, crf: str) -> None:
    context = getattr(stream, "cctx", stream)
    context.width = int(width)
    context.height = int(height)
    context.pix_fmt = "yuv420p"
    if codec == "libx264":
        context.options = {"preset": "ultrafast", "crf": crf}


def _even(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    return np.ascontiguousarray(frame[: height - (height % 2), : width - (width % 2)])
