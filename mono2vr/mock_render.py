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

from mono2vr.audio import choose_container, probe_tracks, remux_with_source_audio
from mono2vr.disparity import (
    BaselineSettings,
    eye_pixel_shifts,
    focal_px_from_fov,
    full_disparity,
    nearer_convergence_m,
)
from mono2vr.job import Job, upscale_size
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
    convergence = settings.convergence_m
    if convergence is None:
        convergence = nearer_convergence_m(z_m)
    disparity = float(full_disparity(z_m, float(focal), settings.effective_baseline_m, convergence))
    limit = float(settings.max_disparity_fraction) * width
    disparity = float(np.clip(disparity, -limit, limit))
    left_shift, right_shift = eye_pixel_shifts(disparity)
    left = np.roll(frame, left_shift, axis=1)
    right = np.roll(frame, right_shift, axis=1)
    return pack_layout(left, right, layout)


def convert_mock(job: Job, video: Path, progress=None, stop_event=None) -> Path:
    tracks = probe_tracks(video)
    decision = choose_container(
        tracks,
        container_mode=job.container,
        keep_subtitles=job.keep_subtitles,
        passthrough_tracks=job.passthrough_tracks,
    )
    preview = job.preview_seconds is not None or job.preview_frame
    frames = _decode(video, job, stop_event)
    if not frames:
        raise RuntimeError(f"No frames decoded from {video}")
    height, width = frames[0].shape[:2]
    original = width, height
    if job.upscale_4k:
        width, height = upscale_size(width, height)
    name = video.name
    if (width, height) != original:
        name = video.stem + "_4K" + video.suffix
        frames = (np.asarray(Image.fromarray(frame).resize((width, height), Image.Resampling.LANCZOS))
                  for frame in frames)
    output = Path(job.output_dir) / make_output_name(name, job.layout, preview=preview, ext=decision.ext)
    output.parent.mkdir(parents=True, exist_ok=True)
    settings = BaselineSettings(
        baseline_m=job.baseline_m,
        strength=float(job.strength),
        convergence_m=None if job.convergence is None else float(job.convergence),
        max_disparity_fraction=job.max_disparity_fraction,
        fov_deg=job.fov_deg,
        focal_px=job.focal_px * width / original[0] if job.focal_px is not None else focal_px_from_fov(width, job.fov_deg),
        method=job.method,
        frame_height=height,
        frame_width=width,
    )
    stereo = [render_sbs_frame(frame, settings, job.layout) for frame in frames]
    if progress is not None:
        progress(len(stereo), len(stereo), "mock stereo")
    render_target = (
        work_dir() / f"{output.parent.name}-{output.stem}.video.mp4"
        if decision.ext != ".mp4"
        else output
    )
    render_target.parent.mkdir(parents=True, exist_ok=True)
    _write_video(render_target, stereo, _fps(video))
    if job.preview_frame or job.preview_seconds is not None:
        png = output.with_suffix(".png")
        Image.fromarray(stereo[0]).save(png)
    scratch = work_dir() / f"{output.parent.name}-{output.stem}.mux{output.suffix}"
    audio_start = None
    audio_end = None
    if job.preview_seconds is not None or job.preview_frame:
        rate = _fps(video)
        audio_start, audio_end = 0.0, len(stereo) / rate
    try:
        remux_with_source_audio(
            render_target,
            video,
            output,
            scratch,
            audio_start=audio_start,
            audio_end=audio_end,
            container=job.container,
            keep_subtitles=job.keep_subtitles,
            passthrough_tracks=job.passthrough_tracks,
            decision=decision,
            tracks=tracks,
        )
    finally:
        if render_target != output and render_target.exists():
            render_target.unlink()
    return output


def write_synthetic_video(
    path: Path,
    frames: list[np.ndarray],
    fps: int = 10,
    audio: bool = True,
    audio_seconds: float | None = None,
    gop: int | None = None,
) -> None:
    """Write a tiny clip. Used by the app's tests and safe to call from them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    video_codec = first_encoder(("libx264", "mpeg4"))
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream(video_codec, rate=fps)
        _configure_video(stream, frames[0].shape[1], frames[0].shape[0], video_codec, crf="28", gop=gop)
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
            _write_tone(container, audio_stream, 0.1 if audio_seconds is None else audio_seconds)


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


def _configure_video(stream, width: int, height: int, codec: str, crf: str, gop: int | None = None) -> None:
    context = getattr(stream, "cctx", stream)
    context.width = int(width)
    context.height = int(height)
    context.pix_fmt = "yuv420p"
    if gop is not None and gop > 0:
        context.gop_size = int(gop)
    if codec == "libx264":
        options = {"preset": "ultrafast", "crf": crf}
        if gop is not None and gop > 0:
            options["g"] = str(int(gop))
            options["keyint_min"] = str(int(gop))
            options["sc_threshold"] = "0"
        context.options = options


def _write_tone(container, audio_stream, seconds: float) -> None:
    sample_rate = 44100
    count = max(1, int(round(float(seconds) * sample_rate)))
    samples = (0.2 * np.sin(2 * np.pi * 440 * np.arange(count) / sample_rate)).astype(np.float32)
    frame_size = 1024
    pts = 0
    for offset in range(0, count, frame_size):
        chunk = samples[offset : offset + frame_size]
        if chunk.size < frame_size:
            chunk = np.pad(chunk, (0, frame_size - chunk.size))
        audio_frame = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="fltp", layout="mono")
        audio_frame.sample_rate = sample_rate
        audio_frame.pts = pts
        pts += frame_size
        for packet in audio_stream.encode(audio_frame):
            container.mux(packet)
    for packet in audio_stream.encode():
        container.mux(packet)


def _even(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    return np.ascontiguousarray(frame[: height - (height % 2), : width - (width % 2)])

