"""Copy the source audio packets onto a finished stereo video.

iw3 may re-encode the audio when a stream copy fails. This second pass puts
the original audio packets back, unchanged, and keeps the stereo video packets.

A preview used to keep the whole source soundtrack (a 5 s picture with 16 s
of audio). Packets are limited to the frames actually written. iw3 seeks to
the keyframe at or before ``--start-time`` and encodes from there, so the
audio origin is that keyframe, not the requested start.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import av

# One AAC frame is about 21–23 ms. Keep a packet that starts just inside the window.
_TRIM_SLACK_S = 0.03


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
) -> str:
    """Copy video packets from ``video_path`` and audio packets from ``audio_source``.

    Returns ``"copied"`` when audio was copied, or ``"no-audio"`` when the
    source has no audio stream. The write goes to ``scratch`` first.

    ``audio_start`` and ``audio_end`` are source-timeline seconds. When both
    are omitted the whole soundtrack is copied, timestamps included.
    """
    scratch.parent.mkdir(parents=True, exist_ok=True)
    trim = audio_start is not None or audio_end is not None
    start = 0.0 if audio_start is None else float(audio_start)
    end = float("inf") if audio_end is None else float(audio_end)
    with av.open(str(audio_source)) as source:
        audio_streams = list(source.streams.audio)
        if not audio_streams:
            if Path(video_path).resolve() != Path(output_path).resolve():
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
