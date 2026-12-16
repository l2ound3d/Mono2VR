"""Copy the source audio packets onto a finished stereo video.

iw3 may re-encode the audio when a stream copy fails. This second pass puts
the original audio packets back, unchanged, and keeps the stereo video packets.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import av


def audio_payloads(path: Path) -> list[bytes]:
    payloads: list[bytes] = []
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return payloads
        for packet in container.demux(container.streams.audio):
            if packet.size:
                payloads.append(bytes(packet))
    return payloads


def remux_with_source_audio(
    video_path: Path,
    audio_source: Path,
    output_path: Path,
    scratch: Path,
) -> str:
    """Copy video packets from ``video_path`` and audio packets from ``audio_source``.

    Returns ``"copied"`` when audio was copied, or ``"no-audio"`` when the
    source has no audio stream. The write goes to ``scratch`` first.
    """
    scratch.parent.mkdir(parents=True, exist_ok=True)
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
                packet.stream = out_audio[index]
                out.mux(packet)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(scratch), str(output_path))
    return "copied"
