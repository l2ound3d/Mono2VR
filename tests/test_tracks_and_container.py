"""Unit and integration tests for multi-track audio, subtitle, chapter passthrough, and container selection."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from mono2vr.audio import (
    SourceTracks,
    TrackInfo,
    build_ffmpeg_mux_command,
    choose_container,
    format_tracks_summary,
    friendly_codec_name,
    is_mp4_compatible_subtitle,
    is_mp4_copy_subtitle,
    is_mp4_convertible_subtitle,
    is_mp4_safe_audio,
    probe_tracks,
)
from mono2vr.bridge import Bridge, job_from_message
from mono2vr.cli import build_parser
from mono2vr.engine import convert
from mono2vr.job import Job, resolve_job
from mono2vr.mock_render import write_synthetic_video


def _frame():
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    image[:, 20, :] = 255
    return image


def test_codec_compatibility_helpers():
    for codec in ("aac", "ac3", "eac3", "mp3", "opus", "alac", "AAC"):
        assert is_mp4_safe_audio(codec)
    for codec in ("truehd", "dts", "dca", "flac", "pcm_s24le", "pcm_s16le", "vorbis"):
        assert not is_mp4_safe_audio(codec)

    assert is_mp4_copy_subtitle("mov_text")
    assert not is_mp4_copy_subtitle("subrip")
    assert is_mp4_convertible_subtitle("subrip")
    assert is_mp4_convertible_subtitle("srt")
    assert is_mp4_convertible_subtitle("webvtt")
    assert is_mp4_compatible_subtitle("mov_text")
    assert is_mp4_compatible_subtitle("subrip")
    for codec in ("hdmv_pgs_subtitle", "dvd_subtitle", "ass", "ssa", "dvb_subtitle"):
        assert not is_mp4_compatible_subtitle(codec)

    assert friendly_codec_name("truehd") == "TrueHD"
    assert friendly_codec_name("dca") == "DTS"
    assert friendly_codec_name("hdmv_pgs_subtitle") == "PGS"
    assert friendly_codec_name("pcm_s24le") == "PCM"


def test_choose_container_auto_mp4_for_compatible_tracks():
    tracks = SourceTracks(
        audio=(
            TrackInfo(0, "audio", "ac3", language="eng", channels=6, channel_layout="5.1(side)", default=True),
            TrackInfo(1, "audio", "aac", language="jpn", channels=2, channel_layout="stereo"),
        ),
        subtitles=(
            TrackInfo(0, "subtitle", "subrip", language="eng", default=True),
            TrackInfo(1, "subtitle", "mov_text", language="spa"),
        ),
        chapters=3,
    )
    decision = choose_container(tracks, container_mode="auto")
    assert decision.ext == ".mp4"
    assert decision.reason is None
    assert decision.warnings == ()
    assert len(decision.selected_audio) == 2
    assert len(decision.selected_subtitles) == 2
    assert decision.transcode_audio_indices == ()
    assert decision.convert_subtitle_indices == (0,)
    assert format_tracks_summary(tracks) == "2 audio · 2 subs · 3 chapters"


def test_choose_container_auto_switches_to_mkv_for_truehd_and_pgs():
    tracks = SourceTracks(
        audio=(TrackInfo(0, "audio", "truehd", language="eng", channels=8, default=True),),
        subtitles=(TrackInfo(0, "subtitle", "hdmv_pgs_subtitle", language="eng"),),
    )
    decision = choose_container(tracks, container_mode="auto")
    assert decision.ext == ".mkv"
    assert decision.reason == "Switched output to .mkv to preserve TrueHD audio / PGS subtitles"
    assert decision.warnings == ()
    assert len(decision.selected_audio) == 1
    assert len(decision.selected_subtitles) == 1


def test_choose_container_auto_switches_to_mkv_for_flac_and_ass():
    tracks = SourceTracks(
        audio=(TrackInfo(0, "audio", "flac", language="jpn", channels=2),),
        subtitles=(TrackInfo(0, "subtitle", "ass", language="eng"),),
    )
    decision = choose_container(tracks, container_mode="auto")
    assert decision.ext == ".mkv"
    assert "FLAC audio" in (decision.reason or "")
    assert "ASS subtitles" in (decision.reason or "")


def test_choose_container_auto_stays_mp4_when_incompatible_subs_disabled():
    tracks = SourceTracks(
        audio=(TrackInfo(0, "audio", "ac3", language="eng", channels=6),),
        subtitles=(TrackInfo(0, "subtitle", "hdmv_pgs_subtitle", language="eng"),),
    )
    decision = choose_container(tracks, container_mode="auto", keep_subtitles=False)
    assert decision.ext == ".mp4"
    assert decision.selected_subtitles == ()


def test_choose_container_forced_mp4_transcodes_audio_and_drops_bitmap_subs():
    tracks = SourceTracks(
        audio=(
            TrackInfo(0, "audio", "dts", language="eng", channels=6),
            TrackInfo(1, "audio", "aac", language="jpn", channels=2),
        ),
        subtitles=(
            TrackInfo(0, "subtitle", "hdmv_pgs_subtitle", language="eng"),
            TrackInfo(1, "subtitle", "subrip", language="spa"),
        ),
    )
    decision = choose_container(tracks, container_mode="mp4")
    assert decision.ext == ".mp4"
    assert decision.transcode_audio_indices == (0,)
    assert len(decision.selected_subtitles) == 1
    assert decision.selected_subtitles[0].index == 1
    assert decision.convert_subtitle_indices == (0,)
    assert len(decision.dropped_subtitles) == 1
    assert len(decision.warnings) == 2


def test_choose_container_default_and_none_passthrough_modes():
    tracks = SourceTracks(
        audio=(
            TrackInfo(0, "audio", "ac3", language="eng", default=False),
            TrackInfo(1, "audio", "truehd", language="eng", default=True),
        ),
        subtitles=(
            TrackInfo(0, "subtitle", "subrip", language="eng", default=True),
            TrackInfo(1, "subtitle", "ass", language="jpn", default=False),
        ),
    )
    default_decision = choose_container(tracks, container_mode="auto", passthrough_tracks="default")
    assert default_decision.ext == ".mkv"  # default audio is TrueHD
    assert [t.index for t in default_decision.selected_audio] == [1]
    assert [t.index for t in default_decision.selected_subtitles] == [0]

    none_decision = choose_container(tracks, container_mode="auto", passthrough_tracks="none")
    assert none_decision.ext == ".mp4"
    assert none_decision.selected_audio == ()
    assert none_decision.selected_subtitles == ()


def test_build_ffmpeg_mux_command_variants():
    tracks = SourceTracks(
        audio=(
            TrackInfo(0, "audio", "ac3", language="eng"),
            TrackInfo(1, "audio", "aac", language="jpn"),
        ),
        subtitles=(TrackInfo(0, "subtitle", "subrip", language="eng"),),
        chapters=2,
    )
    decision = choose_container(tracks, container_mode="auto")
    cmd = build_ffmpeg_mux_command(
        "ffmpeg",
        Path("vid.mp4"),
        Path("src.mkv"),
        Path("out.mp4"),
        decision,
        tracks=tracks,
    )
    assert "-nostdin" in cmd
    assert "-map" in cmd
    assert "0:v:0" in cmd
    assert "1:a?" in cmd
    assert "-c:a" in cmd
    assert "1:s:0" in cmd
    assert "-c:s:0" in cmd
    assert "mov_text" in cmd
    assert "-map_chapters" in cmd
    assert cmd[cmd.index("-map_chapters") + 1] == "1"
    assert "+faststart" in cmd

    # Trimmed preview omits chapters and adds -ss/-t before input 1
    trim_cmd = build_ffmpeg_mux_command(
        "ffmpeg",
        Path("vid.mp4"),
        Path("src.mkv"),
        Path("out.mp4"),
        decision,
        tracks=tracks,
        audio_start=1.5,
        audio_end=4.0,
    )
    ss_idx = trim_cmd.index("-ss")
    t_idx = trim_cmd.index("-t")
    src_idx = trim_cmd.index("src.mkv")
    assert ss_idx < src_idx and t_idx < src_idx
    assert trim_cmd[trim_cmd.index("-map_chapters") + 1] == "-1"

    # MKV streams copy directly without faststart
    mkv_tracks = SourceTracks(
        audio=(TrackInfo(0, "audio", "flac"),),
        subtitles=(TrackInfo(0, "subtitle", "ass"),),
        chapters=1,
    )
    mkv_decision = choose_container(mkv_tracks, container_mode="auto")
    mkv_cmd = build_ffmpeg_mux_command(
        "ffmpeg",
        Path("vid.mp4"),
        Path("src.mkv"),
        Path("out.mkv"),
        mkv_decision,
        tracks=mkv_tracks,
    )
    assert "1:a?" in mkv_cmd
    assert "1:s?" in mkv_cmd
    assert "+faststart" not in mkv_cmd


def test_cli_job_and_bridge_wiring(tmp_path):
    parser = build_parser()
    args = parser.parse_args(["-i", "in.mkv", "-o", "out", "--container", "mkv", "--no-subtitles", "--passthrough-tracks", "default"])
    assert args.container == "mkv"
    assert args.keep_subtitles is False
    assert args.passthrough_tracks == "default"

    defaults = parser.parse_args(["-i", "in.mkv", "-o", "out"])
    assert defaults.container == "auto"
    assert defaults.keep_subtitles is True
    assert defaults.passthrough_tracks == "all"

    with pytest.raises(ValueError, match="Container"):
        resolve_job(Job(inputs=(tmp_path / "a.mp4",), output_dir=tmp_path, container="avi"))
    with pytest.raises(ValueError, match="Passthrough"):
        resolve_job(Job(inputs=(tmp_path / "a.mp4",), output_dir=tmp_path, passthrough_tracks="invalid"))

    messages = []
    bridge = Bridge(emit=messages.append)
    bridge.handle({"id": 1, "cmd": "defaults"})
    res = messages[-1]
    assert res["container"] == "auto"
    assert res["containers"] == ["auto", "mp4", "mkv"]
    assert res["keep_subtitles"] is True
    assert res["passthrough_tracks"] == "all"

    job = job_from_message(
        {
            "path": str(tmp_path / "a.mkv"),
            "output_dir": str(tmp_path),
            "container": "mkv",
            "keep_subtitles": False,
            "passthrough_tracks": "default",
        },
        preview=False,
    )
    assert job.container == "mkv"
    assert job.keep_subtitles is False
    assert job.passthrough_tracks == "default"


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg/ffprobe required")
def test_mock_multitrack_mp4_and_auto_mkv_passthrough(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None

    base = tmp_path / "base.mp4"
    write_synthetic_video(base, [_frame() for _ in range(20)], fps=10, audio=False)

    srt_en = tmp_path / "en.srt"
    srt_en.write_text("1\n00:00:00,000 --> 00:00:01,500\nHello VR\n", encoding="utf-8")
    srt_es = tmp_path / "es.srt"
    srt_es.write_text("1\n00:00:00,000 --> 00:00:01,500\nHola VR\n", encoding="utf-8")
    chap_file = tmp_path / "chapters.txt"
    chap_file.write_text(
        ";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=1000\ntitle=Intro\n"
        "[CHAPTER]\nTIMEBASE=1/1000\nSTART=1000\nEND=2000\ntitle=Main\n",
        encoding="utf-8",
    )

    # 1) MP4-compatible multi-track source: AC3 5.1 (eng) + AAC stereo (jpn) + 2 SRT subs + 2 chapters
    src_mp4 = tmp_path / "multi.mkv"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(base),
            "-f", "lavfi", "-t", "2", "-i", "sine=frequency=440:sample_rate=48000",
            "-f", "lavfi", "-t", "2", "-i", "sine=frequency=660:sample_rate=48000",
            "-i", str(srt_en),
            "-i", str(srt_es),
            "-i", str(chap_file),
            "-map", "0:v:0",
            "-map", "1:a:0", "-map", "2:a:0",
            "-map", "3:s:0", "-map", "4:s:0",
            "-map_chapters", "5",
            "-c:v", "copy",
            "-c:a:0", "ac3", "-ac:a:0", "6", "-b:a:0", "384k", "-metadata:s:a:0", "language=eng",
            "-c:a:1", "aac", "-ac:a:1", "2", "-b:a:1", "128k", "-metadata:s:a:1", "language=jpn",
            "-c:s", "srt",
            "-metadata:s:s:0", "language=eng",
            "-metadata:s:s:1", "language=spa",
            str(src_mp4),
        ],
        check=True,
    )

    out_mp4 = convert(
        Job(
            inputs=(src_mp4,),
            output_dir=tmp_path / "out_mp4",
            backend="mock",
            focal_px=64.0,
            max_disparity_fraction=0.2,
            container="auto",
        )
    )[0]
    assert out_mp4.suffix == ".mp4"
    probed_mp4 = probe_tracks(out_mp4)
    assert [t.codec for t in probed_mp4.audio] == ["ac3", "aac"]
    assert [t.language for t in probed_mp4.audio] == ["eng", "jpn"]
    assert probed_mp4.audio[0].channels == 6
    assert [t.codec for t in probed_mp4.subtitles] == ["mov_text", "mov_text"]
    assert [t.language for t in probed_mp4.subtitles] == ["eng", "spa"]
    assert probed_mp4.chapters == 2

    # 2) MKV auto-switch source: FLAC audio + ASS subtitle
    ass_sub = tmp_path / "styled.ass"
    ass_sub.write_text(
        "[Script Info]\nScriptType: v4.00+\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,2,2,10,10,10,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:00.00,0:00:01.50,Default,,0,0,0,,Styled ASS line\n",
        encoding="utf-8",
    )
    src_mkv = tmp_path / "lossless.mkv"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(base),
            "-f", "lavfi", "-t", "2", "-i", "sine=frequency=520:sample_rate=48000",
            "-i", str(ass_sub),
            "-map", "0:v:0", "-map", "1:a:0", "-map", "2:s:0",
            "-c:v", "copy",
            "-c:a:0", "flac", "-metadata:s:a:0", "language=jpn",
            "-c:s:0", "ass", "-metadata:s:s:0", "language=eng",
            str(src_mkv),
        ],
        check=True,
    )

    out_mkv = convert(
        Job(
            inputs=(src_mkv,),
            output_dir=tmp_path / "out_mkv",
            backend="mock",
            focal_px=64.0,
            max_disparity_fraction=0.2,
            container="auto",
        )
    )[0]
    assert out_mkv.suffix == ".mkv"
    probed_mkv = probe_tracks(out_mkv)
    assert [t.codec for t in probed_mkv.audio] == ["flac"]
    assert [t.language for t in probed_mkv.audio] == ["jpn"]
    assert [t.codec for t in probed_mkv.subtitles] == ["ass"]
    assert [t.language for t in probed_mkv.subtitles] == ["eng"]
