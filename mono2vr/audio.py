"""Multi-track audio, subtitle, and chapter passthrough with smart MP4/MKV selection.

iw3 writes a stereo video stream and may drop extra audio tracks, subtitles,
chapters, or re-encode surround sound. This pass copies the encoded stereo
video stream together with the original audio tracks, subtitle tracks, and
chapters from the source file.

For previews (``--preview-seconds``, ``--preview-frame``, ``--start-time``),
packets are trimmed to the exact source-time window of the frames written.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import av

logger = logging.getLogger("mono2vr")

# One AAC frame is about 21-23 ms. Keep a packet that starts just inside the window.
_TRIM_SLACK_S = 0.03

MP4_SAFE_AUDIO_CODECS = frozenset({"aac", "ac3", "eac3", "mp3", "opus", "alac", "mp2", "mp1"})
MP4_COPY_SUBTITLE_CODECS = frozenset({"mov_text"})
MP4_CONVERT_SUBTITLE_CODECS = frozenset({"subrip", "srt", "webvtt", "text", "ttml"})

_FRIENDLY_CODEC_NAMES = {
    "truehd": "TrueHD",
    "dts": "DTS",
    "dca": "DTS",
    "flac": "FLAC",
    "mlp": "MLP",
    "vorbis": "Vorbis",
    "hdmv_pgs_subtitle": "PGS",
    "pgssub": "PGS",
    "dvd_subtitle": "VobSub",
    "vobsub": "VobSub",
    "ass": "ASS",
    "ssa": "SSA",
    "dvb_subtitle": "DVB",
    "dvb_teletext": "Teletext",
    "subrip": "SRT",
    "mov_text": "MP4 Text",
    "webvtt": "WebVTT",
    "ac3": "AC3",
    "eac3": "E-AC3",
    "aac": "AAC",
    "opus": "Opus",
    "alac": "ALAC",
    "mp3": "MP3",
}


@dataclass(frozen=True)
class TrackInfo:
    index: int
    kind: str  # "audio" or "subtitle"
    codec: str
    language: str | None = None
    title: str | None = None
    channels: int | None = None
    channel_layout: str | None = None
    default: bool = False
    forced: bool = False


@dataclass(frozen=True)
class SourceTracks:
    audio: tuple[TrackInfo, ...] = ()
    subtitles: tuple[TrackInfo, ...] = ()
    chapters: int = 0


@dataclass(frozen=True)
class ContainerDecision:
    ext: str  # ".mp4" or ".mkv"
    reason: str | None
    warnings: tuple[str, ...]
    selected_audio: tuple[TrackInfo, ...]
    selected_subtitles: tuple[TrackInfo, ...]
    transcode_audio_indices: tuple[int, ...] = ()
    convert_subtitle_indices: tuple[int, ...] = ()
    dropped_subtitles: tuple[TrackInfo, ...] = ()


def normalize_codec(codec: str | None) -> str:
    return (codec or "").strip().lower()


def friendly_codec_name(codec: str) -> str:
    norm = normalize_codec(codec)
    if norm in _FRIENDLY_CODEC_NAMES:
        return _FRIENDLY_CODEC_NAMES[norm]
    if norm.startswith("pcm_"):
        return "PCM"
    return norm.upper() if norm else "Unknown"


def is_mp4_safe_audio(codec: str) -> bool:
    return normalize_codec(codec) in MP4_SAFE_AUDIO_CODECS


def is_mp4_copy_subtitle(codec: str) -> bool:
    return normalize_codec(codec) in MP4_COPY_SUBTITLE_CODECS


def is_mp4_convertible_subtitle(codec: str) -> bool:
    return normalize_codec(codec) in MP4_CONVERT_SUBTITLE_CODECS


def is_mp4_compatible_subtitle(codec: str) -> bool:
    norm = normalize_codec(codec)
    return norm in MP4_COPY_SUBTITLE_CODECS or norm in MP4_CONVERT_SUBTITLE_CODECS


def format_tracks_summary(tracks: SourceTracks) -> str:
    parts: list[str] = []
    if tracks.audio:
        if len(tracks.audio) == 1:
            t = tracks.audio[0]
            label = friendly_codec_name(t.codec)
            ch = f" {t.channel_layout}" if t.channel_layout else ""
            parts.append(f"1 audio ({label}{ch})")
        else:
            parts.append(f"{len(tracks.audio)} audio")
    if tracks.subtitles:
        n = len(tracks.subtitles)
        parts.append(f"{n} sub" if n == 1 else f"{n} subs")
    if tracks.chapters:
        n = tracks.chapters
        parts.append(f"{n} chapter" if n == 1 else f"{n} chapters")
    return " · ".join(parts)


def probe_tracks(path: Path) -> SourceTracks:
    """Inspect all audio streams, subtitle streams, and chapters in ``path``."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            return _probe_tracks_ffprobe(ffprobe, path)
        except Exception as exc:
            logger.debug("ffprobe failed for %s (%s); falling back to PyAV.", path, exc)
    return _probe_tracks_pyav(path)


def _probe_tracks_ffprobe(ffprobe: str, path: Path) -> SourceTracks:
    completed = subprocess.run(
        [
            ffprobe,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_streams",
            "-show_chapters",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=30,
    )
    if completed.returncode != 0 or not completed.stdout.strip():
        raise RuntimeError(completed.stderr.strip() or f"ffprobe returned {completed.returncode}")
    data = json.loads(completed.stdout)
    audio: list[TrackInfo] = []
    subtitles: list[TrackInfo] = []
    audio_idx = 0
    sub_idx = 0
    for stream in data.get("streams") or []:
        codec_type = str(stream.get("codec_type") or "").lower()
        codec_name = normalize_codec(stream.get("codec_name"))
        tags = stream.get("tags") or {}
        disp = stream.get("disposition") or {}
        lang = tags.get("language") or tags.get("LANGUAGE")
        title = tags.get("title") or tags.get("TITLE")
        is_default = bool(disp.get("default"))
        is_forced = bool(disp.get("forced"))
        if codec_type == "audio":
            channels = stream.get("channels")
            audio.append(
                TrackInfo(
                    index=audio_idx,
                    kind="audio",
                    codec=codec_name,
                    language=str(lang) if lang else None,
                    title=str(title) if title else None,
                    channels=int(channels) if channels is not None else None,
                    channel_layout=str(stream["channel_layout"]) if stream.get("channel_layout") else None,
                    default=is_default,
                    forced=is_forced,
                )
            )
            audio_idx += 1
        elif codec_type == "subtitle":
            subtitles.append(
                TrackInfo(
                    index=sub_idx,
                    kind="subtitle",
                    codec=codec_name,
                    language=str(lang) if lang else None,
                    title=str(title) if title else None,
                    default=is_default,
                    forced=is_forced,
                )
            )
            sub_idx += 1
    chapters = len(data.get("chapters") or [])
    return SourceTracks(audio=tuple(audio), subtitles=tuple(subtitles), chapters=chapters)


def _probe_tracks_pyav(path: Path) -> SourceTracks:
    audio: list[TrackInfo] = []
    subtitles: list[TrackInfo] = []
    with av.open(str(path)) as container:
        for idx, stream in enumerate(container.streams.audio):
            ctx = stream.codec_context
            meta = stream.metadata or {}
            layout = getattr(ctx, "layout", None)
            audio.append(
                TrackInfo(
                    index=idx,
                    kind="audio",
                    codec=normalize_codec(getattr(ctx, "name", None)),
                    language=meta.get("language"),
                    title=meta.get("title"),
                    channels=getattr(ctx, "channels", None),
                    channel_layout=getattr(layout, "name", None) if layout else None,
                    default=bool(getattr(stream, "disposition", 0) & 1),
                    forced=bool(getattr(stream, "disposition", 0) & 64),
                )
            )
        for idx, stream in enumerate(container.streams.subtitles):
            ctx = stream.codec_context
            meta = stream.metadata or {}
            subtitles.append(
                TrackInfo(
                    index=idx,
                    kind="subtitle",
                    codec=normalize_codec(getattr(ctx, "name", None)),
                    language=meta.get("language"),
                    title=meta.get("title"),
                    default=bool(getattr(stream, "disposition", 0) & 1),
                    forced=bool(getattr(stream, "disposition", 0) & 64),
                )
            )
    return SourceTracks(audio=tuple(audio), subtitles=tuple(subtitles), chapters=0)


def _select_tracks(
    tracks: SourceTracks,
    keep_subtitles: bool,
    passthrough_tracks: str,
) -> tuple[tuple[TrackInfo, ...], tuple[TrackInfo, ...]]:
    mode = (passthrough_tracks or "all").strip().lower()
    if mode == "none":
        return (), ()
    if mode == "default":
        audio = tuple(t for t in tracks.audio if t.default)
        if not audio and tracks.audio:
            audio = (tracks.audio[0],)
        if not keep_subtitles:
            subs: tuple[TrackInfo, ...] = ()
        else:
            subs = tuple(t for t in tracks.subtitles if t.default or t.forced)
            if not subs and tracks.subtitles:
                subs = (tracks.subtitles[0],)
        return audio, subs
    # "all"
    return tracks.audio, (tracks.subtitles if keep_subtitles else ())


def choose_container(
    tracks: SourceTracks,
    container_mode: str = "auto",
    keep_subtitles: bool = True,
    passthrough_tracks: str = "all",
) -> ContainerDecision:
    """Select .mp4 or .mkv and per-stream copy/convert/transcode actions."""
    mode = (container_mode or "auto").strip().lower()
    selected_audio, selected_subs = _select_tracks(tracks, keep_subtitles, passthrough_tracks)

    if mode == "mkv":
        return ContainerDecision(
            ext=".mkv",
            reason=None,
            warnings=(),
            selected_audio=selected_audio,
            selected_subtitles=selected_subs,
        )

    incompatible_audio = [t for t in selected_audio if not is_mp4_safe_audio(t.codec)]
    incompatible_subs = [t for t in selected_subs if not is_mp4_compatible_subtitle(t.codec)]

    if mode == "auto" and (incompatible_audio or incompatible_subs):
        reasons: list[str] = []
        if incompatible_audio:
            names = list(dict.fromkeys(friendly_codec_name(t.codec) for t in incompatible_audio))
            reasons.append(f"{'/'.join(names)} audio")
        if incompatible_subs:
            names = list(dict.fromkeys(friendly_codec_name(t.codec) for t in incompatible_subs))
            reasons.append(f"{'/'.join(names)} subtitles")
        return ContainerDecision(
            ext=".mkv",
            reason=f"Switched output to .mkv to preserve {' / '.join(reasons)}",
            warnings=(),
            selected_audio=selected_audio,
            selected_subtitles=selected_subs,
        )

    # Target is .mp4 (either auto with MP4-compatible tracks, or forced mp4)
    warnings: list[str] = []
    transcode_audio_indices: list[int] = []
    for out_idx, track in enumerate(selected_audio):
        if not is_mp4_safe_audio(track.codec):
            transcode_audio_indices.append(out_idx)
            warnings.append(
                f"MP4 does not support {friendly_codec_name(track.codec)} audio (track {track.index}); "
                "transcoding that track to 320 kbps AAC. Use --container auto or mkv to stream-copy."
            )

    kept_subs: list[TrackInfo] = []
    dropped_subs: list[TrackInfo] = []
    convert_sub_indices: list[int] = []
    for track in selected_subs:
        if is_mp4_copy_subtitle(track.codec):
            kept_subs.append(track)
        elif is_mp4_convertible_subtitle(track.codec):
            convert_sub_indices.append(len(kept_subs))
            kept_subs.append(track)
        else:
            dropped_subs.append(track)
            warnings.append(
                f"MP4 does not support {friendly_codec_name(track.codec)} subtitles (track {track.index}); "
                "dropping that track. Use --container auto or mkv to preserve it."
            )

    return ContainerDecision(
        ext=".mp4",
        reason=None,
        warnings=tuple(warnings),
        selected_audio=selected_audio,
        selected_subtitles=tuple(kept_subs),
        transcode_audio_indices=tuple(transcode_audio_indices),
        convert_subtitle_indices=tuple(convert_sub_indices),
        dropped_subtitles=tuple(dropped_subs),
    )


def build_ffmpeg_mux_command(
    ffmpeg_exe: str,
    video_path: Path,
    source_path: Path,
    output_path: Path,
    decision: ContainerDecision,
    *,
    tracks: SourceTracks | None = None,
    passthrough_tracks: str = "all",
    keep_subtitles: bool = True,
    audio_start: float | None = None,
    audio_end: float | None = None,
) -> list[str]:
    """Construct the FFmpeg command to mux stereo video with source tracks."""
    trim = audio_start is not None or audio_end is not None
    start = 0.0 if audio_start is None else max(0.0, float(audio_start))
    duration: float | None = None
    if audio_end is not None:
        duration = max(0.05, float(audio_end) - start)

    cmd = [ffmpeg_exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-nostats",
           "-progress", "pipe:1", "-y"]
    cmd.extend(["-i", str(video_path)])

    need_source = bool(decision.selected_audio or decision.selected_subtitles) or (
        not trim and tracks is not None and tracks.chapters > 0 and passthrough_tracks != "none"
    )
    if need_source:
        cmd.append("-vn")
        if trim and start > 0.0:
            cmd.extend(["-ss", f"{start:.6f}"])
        if trim and duration is not None:
            cmd.extend(["-t", f"{duration:.6f}"])
        cmd.extend(["-i", str(source_path)])

    # Always copy the newly rendered stereo video stream.
    cmd.extend(["-map", "0:v:0", "-c:v", "copy"])

    if not need_source:
        cmd.extend(["-an", "-sn", "-map_chapters", "-1"])
    else:
        # Audio streams
        if not decision.selected_audio:
            cmd.append("-an")
        elif passthrough_tracks == "all" and not decision.transcode_audio_indices:
            cmd.extend(["-map", "1:a?", "-c:a", "copy"])
        else:
            transcode_set = set(decision.transcode_audio_indices)
            for out_idx, track in enumerate(decision.selected_audio):
                cmd.extend(["-map", f"1:a:{track.index}"])
                if out_idx in transcode_set:
                    cmd.extend([f"-c:a:{out_idx}", "aac", f"-b:a:{out_idx}", "320k"])
                else:
                    cmd.extend([f"-c:a:{out_idx}", "copy"])

        # Subtitle streams
        if not decision.selected_subtitles:
            cmd.append("-sn")
        elif decision.ext == ".mkv" and passthrough_tracks == "all" and keep_subtitles:
            cmd.extend(["-map", "1:s?", "-c:s", "copy"])
        else:
            convert_set = set(decision.convert_subtitle_indices)
            for out_idx, track in enumerate(decision.selected_subtitles):
                cmd.extend(["-map", f"1:s:{track.index}"])
                if out_idx in convert_set:
                    cmd.extend([f"-c:s:{out_idx}", "mov_text"])
                else:
                    cmd.extend([f"-c:s:{out_idx}", "copy"])

        # Chapters: preserve for full encodes when present, omit for trimmed previews.
        if not trim and tracks is not None and tracks.chapters > 0:
            cmd.extend(["-map_chapters", "1"])
        else:
            cmd.extend(["-map_chapters", "-1"])

    # Drop negative audio preroll only. Output -ss 0 also drops the negative-DTS HEVC keyframe.
    if trim and start > 0 and decision.selected_audio:
        cmd.extend(["-bsf:a", "noise=drop='lt(pts,0)'"])
    if trim and duration is not None:
        cmd.extend(["-t", f"{duration:.6f}"])
    if output_path.suffix.lower() in {".mp4", ".m4v", ".mov"}:
        cmd.extend(["-movflags", "+faststart"])

    cmd.append(str(output_path))
    return cmd


def audio_payloads(path: Path) -> list[bytes]:
    payloads: list[bytes] = []
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return payloads
        for packet in container.demux(container.streams.audio):
            if packet.size:
                payloads.append(bytes(packet))
    return payloads


def audio_duration_seconds(path: Path) -> float:
    """Presentation span of the audio packets, in seconds."""
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return 0.0
        return _packet_span(container, container.streams.audio[0])


def video_duration_seconds(path: Path) -> float:
    """Duration of the video stream that was written, in seconds.

    The container duration is not used. iw3 may have muxed a longer audio
    track into the same file, and that length is what a preview must not keep.
    """
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        rate = float(stream.average_rate) if stream.average_rate else 0.0
        if stream.frames and rate:
            return float(stream.frames) / rate
        if stream.duration is not None and stream.time_base is not None and stream.duration > 0:
            return float(stream.duration * stream.time_base)
        count = sum(1 for packet in container.demux(stream) if packet.dts is not None)
        if count and rate:
            return count / rate
        return 0.0


def encoded_origin_seconds(source: Path, start_time: float | None) -> float:
    """Source time of the first frame iw3 encodes.

    iw3 seeks backward to a keyframe and does not drop the frames between
    that keyframe and ``start_time``. The audio has to start at the same place.
    """
    if start_time is None or float(start_time) <= 0:
        return 0.0
    with av.open(str(source)) as container:
        container.seek(int(float(start_time) * av.time_base), backward=True, any_frame=False)
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            if frame.pts is None or stream.time_base is None:
                return 0.0
            return max(0.0, float(frame.pts * stream.time_base))
    return 0.0


def aligned_audio_span(origin_seconds: float, video_duration: float) -> tuple[float, float]:
    """Source-time window of audio that matches the frames written."""
    if video_duration <= 0:
        raise ValueError("The written video has no duration to match.")
    origin = max(0.0, float(origin_seconds))
    return origin, origin + float(video_duration)


def remux_with_source_audio(
    video_path: Path,
    audio_source: Path,
    output_path: Path,
    scratch: Path,
    audio_start: float | None = None,
    audio_end: float | None = None,
    *,
    container: str = "auto",
    keep_subtitles: bool = True,
    passthrough_tracks: str = "all",
    decision: ContainerDecision | None = None,
    tracks: SourceTracks | None = None,
    stop_event=None,
    phase=None,
) -> str:
    """Copy video packets from ``video_path`` and audio/subtitle/chapter tracks from ``audio_source``.

    Returns ``"copied"`` when tracks were muxed, ``"stripped"`` when passthrough was
    disabled, or ``"no-audio"`` when the source had no audio/subtitle tracks to copy.
    The write goes to ``scratch`` first.
    """
    scratch = Path(scratch)
    output_path = Path(output_path)
    video_path = Path(video_path)
    audio_source = Path(audio_source)
    if scratch.suffix.lower() != output_path.suffix.lower():
        scratch = scratch.with_suffix(output_path.suffix)
    scratch.parent.mkdir(parents=True, exist_ok=True)

    if tracks is None:
        tracks = probe_tracks(audio_source)
    if decision is None:
        target_mode = container
        if output_path.suffix.lower() == ".mkv" and target_mode == "auto":
            target_mode = "mkv"
        elif output_path.suffix.lower() == ".mp4" and target_mode == "auto":
            target_mode = "mp4"
        decision = choose_container(
            tracks,
            container_mode=target_mode,
            keep_subtitles=keep_subtitles,
            passthrough_tracks=passthrough_tracks,
        )

    for warning in decision.warnings:
        logger.warning("%s", warning)

    has_tracks = bool(decision.selected_audio or decision.selected_subtitles)
    has_chapters = (
        audio_start is None
        and audio_end is None
        and tracks.chapters > 0
        and passthrough_tracks != "none"
    )

    if not has_tracks and not has_chapters:
        if passthrough_tracks == "none":
            ffmpeg_exe = shutil.which("ffmpeg")
            if ffmpeg_exe:
                cmd = build_ffmpeg_mux_command(
                    ffmpeg_exe,
                    video_path,
                    audio_source,
                    scratch,
                    decision,
                    tracks=tracks,
                    passthrough_tracks=passthrough_tracks,
                    keep_subtitles=keep_subtitles,
                    audio_start=audio_start,
                    audio_end=audio_end,
                )
                _run_ffmpeg(cmd, stop_event, phase)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(scratch), str(output_path))
                return "stripped"
        if video_path.resolve() != output_path.resolve():
            if video_path.suffix.lower() != output_path.suffix.lower() and shutil.which("ffmpeg"):
                cmd = build_ffmpeg_mux_command(
                    shutil.which("ffmpeg") or "ffmpeg",
                    video_path,
                    audio_source,
                    scratch,
                    decision,
                    tracks=tracks,
                    passthrough_tracks="none",
                    keep_subtitles=False,
                )
                _run_ffmpeg(cmd, stop_event, phase)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(scratch), str(output_path))
            else:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(video_path, output_path)
        return "no-audio"

    ffmpeg_exe = shutil.which("ffmpeg")
    if ffmpeg_exe:
        cmd = build_ffmpeg_mux_command(
            ffmpeg_exe,
            video_path,
            audio_source,
            scratch,
            decision,
            tracks=tracks,
            passthrough_tracks=passthrough_tracks,
            keep_subtitles=keep_subtitles,
            audio_start=audio_start,
            audio_end=audio_end,
        )
        _run_ffmpeg(cmd, stop_event, phase)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(scratch), str(output_path))
        return "copied"

    # Fallback to PyAV audio-only copy if ffmpeg CLI is not installed.
    return _remux_pyav_fallback(
        video_path,
        audio_source,
        output_path,
        scratch,
        audio_start=audio_start,
        audio_end=audio_end,
    )


_MUX_IDLE_SECONDS = 120


def _mux_once(cmd: list[str], stop_event) -> None:
    # The desktop bridge is itself reading commands from a pipe. Never let
    # FFmpeg poll or read that pipe, even during shutdown.
    errors = deque(maxlen=8)
    last_progress = time.monotonic()
    with subprocess.Popen(
        cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as proc:
        def drain():
            nonlocal last_progress
            previous = {}
            for line in proc.stdout:
                key, sep, value = line.strip().partition("=")
                if key in {"out_time_us", "total_size", "frame"} and previous.get(key) != value:
                    previous[key] = value
                    last_progress = time.monotonic()
                elif not sep or not key.isidentifier():
                    errors.append(line.strip())

        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        try:
            while proc.poll() is None:
                if stop_event is not None and stop_event.is_set():
                    raise InterruptedError("Canceled during finalization")
                if time.monotonic() - last_progress >= _MUX_IDLE_SECONDS:
                    raise TimeoutError("FFmpeg stopped advancing while finalizing the video")
                try:
                    proc.wait(timeout=0.3)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            reader.join()
        if proc.returncode:
            detail = " ".join(errors).strip() or f"exit code {proc.returncode}"
            raise RuntimeError(f"ffmpeg mux failed: {detail}")


def _run_ffmpeg(cmd: list[str], stop_event=None, phase=None) -> None:
    try:
        _mux_once(cmd, stop_event)
    except TimeoutError:
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("Canceled during finalization")
        retry = cmd.copy()
        # The MP4 faststart pass rewrites the entire file without reporting
        # frame progress. Omit that optional pass on the single retry.
        if "-movflags" in retry:
            i = retry.index("-movflags")
            del retry[i:i + 2]
        logger.warning("FFmpeg stalled. Retrying finalization without rendering again.")
        if phase:
            phase("Retrying finalization")
        _mux_once(retry, stop_event)


def _remux_pyav_fallback(
    video_path: Path,
    audio_source: Path,
    output_path: Path,
    scratch: Path,
    audio_start: float | None = None,
    audio_end: float | None = None,
) -> str:
    trim = audio_start is not None or audio_end is not None
    start = 0.0 if audio_start is None else float(audio_start)
    end = float("inf") if audio_end is None else float(audio_end)
    with av.open(str(audio_source)) as source:
        audio_streams = list(source.streams.audio)
        if not audio_streams:
            if video_path.resolve() != output_path.resolve():
                output_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(video_path, output_path)
            return "no-audio"

    with av.open(str(video_path)) as video, av.open(str(audio_source)) as source, av.open(
        str(scratch), mode="w"
    ) as out:
        video_stream = video.streams.video[0]
        out_video = out.add_stream_from_template(video_stream)
        out_audio = [out.add_stream_from_template(stream) for stream in source.streams.audio]
        for packet in video.demux(video_stream):
            if packet.dts is None:
                continue
            packet.stream = out_video
            out.mux(packet)
        for index, stream in enumerate(source.streams.audio):
            for packet in source.demux(stream):
                if packet.dts is None:
                    continue
                if trim and not _packet_overlaps(packet, start, end):
                    continue
                if trim:
                    _shift_packet(packet, start)
                packet.stream = out_audio[index]
                out.mux(packet)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(scratch), str(output_path))
    return "copied"


def _packet_span(container, stream) -> float:
    start = None
    end = None
    for packet in container.demux(stream):
        begin = _packet_begin(packet)
        if begin is None:
            continue
        duration = 0.0
        if packet.duration and packet.time_base is not None:
            duration = float(packet.duration * packet.time_base)
        if start is None or begin < start:
            start = begin
        finish = begin + duration
        if end is None or finish > end:
            end = finish
    if start is None or end is None:
        return 0.0
    return max(0.0, end - start)


def _packet_begin(packet) -> float | None:
    if packet.pts is None or packet.time_base is None:
        return None
    return float(packet.pts * packet.time_base)


def _packet_overlaps(packet, start: float, end: float) -> bool:
    """True when the packet meets ``[start, end]``, including encoder priming before 0."""
    begin = _packet_begin(packet)
    if begin is None:
        return False
    duration = 0.0
    if packet.duration and packet.time_base is not None:
        duration = float(packet.duration * packet.time_base)
    finish = begin + max(duration, 0.0)
    if finish <= start - 1e-4:
        return False
    if begin >= end + _TRIM_SLACK_S:
        return False
    return True


def _shift_packet(packet, origin_seconds: float) -> None:
    if packet.time_base is None or origin_seconds <= 0:
        return
    ticks = int(round(float(origin_seconds) / float(packet.time_base)))
    if ticks == 0:
        return
    if packet.pts is not None:
        packet.pts -= ticks
    if packet.dts is not None:
        packet.dts -= ticks
