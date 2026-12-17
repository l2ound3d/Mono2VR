"""Default encoder, the libx264 fallback, and the 8-bit / 10-bit pixel formats."""

import logging
from pathlib import Path
from types import SimpleNamespace

from mono2vr.cli import build_parser
from mono2vr.disparity import BaselineSettings
from mono2vr.engine import _fill_args
from mono2vr.gui import _CODECS, _PIX_FMTS
from mono2vr.job import DEFAULT_CODEC, DEFAULT_PIX_FMT, FALLBACK_CODEC, Job, resolve_job


def _job(**overrides) -> Job:
    fields = {"inputs": (Path("a.mp4"),), "output_dir": Path("out")}
    fields.update(overrides)
    return Job(**fields)


def test_default_encoder_is_hevc_nvenc_and_color_is_eight_bit():
    assert DEFAULT_CODEC == "hevc_nvenc"
    assert DEFAULT_PIX_FMT == "yuv420p"
    job = _job()
    assert job.codec == "hevc_nvenc"
    assert job.pix_fmt == "yuv420p"

    defaults = build_parser().parse_args(["-i", "a.mp4", "-o", "out"])
    assert defaults.codec == "hevc_nvenc"
    assert defaults.pix_fmt == "yuv420p"
    help_text = build_parser().format_help()
    assert "Default: hevc_nvenc" in help_text
    assert "Default: yuv420p" in help_text
    assert "yuv420p10le" in help_text

    assert _CODECS[0] == "hevc_nvenc"
    assert "libx264" in _CODECS
    assert "libx265" in _CODECS
    assert "h264_nvenc" not in _CODECS
    assert _PIX_FMTS == ("yuv420p", "yuv420p10le")


def test_hevc_nvenc_falls_back_when_the_encoder_is_missing(monkeypatch, caplog):
    monkeypatch.setattr("mono2vr.job.hevc_nvenc_available", lambda: False)
    with caplog.at_level(logging.WARNING, logger="mono2vr"):
        fallen = resolve_job(_job())
    assert fallen.codec == FALLBACK_CODEC == "libx264"
    assert "hevc_nvenc" in caplog.text
    assert "libx264" in caplog.text

    explicit = resolve_job(_job(codec="libx265"))
    assert explicit.codec == "libx265"
    assert resolve_job(_job(codec="libx264")).codec == "libx264"
    assert resolve_job(_job(codec="h264_nvenc")).codec == "h264_nvenc"


def test_hevc_nvenc_stays_when_ffmpeg_has_it(monkeypatch, caplog):
    monkeypatch.setattr("mono2vr.job.hevc_nvenc_available", lambda: True)
    with caplog.at_level(logging.WARNING, logger="mono2vr"):
        kept = resolve_job(_job())
    assert kept.codec == "hevc_nvenc"
    assert "Using libx264" not in caplog.text


def test_fill_args_keeps_nvenc_preset_and_ten_bit(tmp_path, monkeypatch):
    monkeypatch.setattr("mono2vr.job.hevc_nvenc_available", lambda: True)
    job = resolve_job(_job(output_dir=tmp_path, pix_fmt="yuv420p10le"))
    settings = BaselineSettings(method=job.method, divergence=5.0, frame_height=32, frame_width=32)
    args = SimpleNamespace()
    _fill_args(args, job, settings, Path("a.mp4"), tmp_path / "out.mp4", 30.0)
    assert args.video_codec == "hevc_nvenc"
    assert args.preset == "p5"
    assert args.pix_fmt == "yuv420p10le"
    assert not hasattr(args, "batch_size")
    assert not hasattr(args, "compile")

    monkeypatch.setattr("mono2vr.job.hevc_nvenc_available", lambda: False)
    software = resolve_job(_job(output_dir=tmp_path))
    soft_args = SimpleNamespace()
    _fill_args(soft_args, software, settings, Path("a.mp4"), tmp_path / "soft.mp4", 30.0)
    assert soft_args.video_codec == "libx264"
    assert soft_args.preset == "medium"
    assert soft_args.pix_fmt == "yuv420p"


def test_gui_encoder_and_color_defaults():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    from mono2vr.gui import App

    root = tk.Tk()
    try:
        app = App(root, tk, ttk, filedialog, messagebox)
        assert app.codec_var.get() == "hevc_nvenc"
        assert app.pix_fmt_var.get() == "yuv420p"
        labels = []
        values = []

        def walk(widget):
            kind = widget.winfo_class()
            if kind == "TLabel":
                labels.append(widget.cget("text"))
            if kind == "TCombobox":
                values.append(tuple(widget.cget("values")))
            for child in widget.winfo_children():
                walk(child)

        walk(root)
        assert "Encoder" in labels
        assert "Color depth" in labels
        assert _CODECS in values
        assert _PIX_FMTS in values
        app.input_var.set("clip.mp4")
        app.output_var.set("out")
        app.codec_var.set("libx265")
        app.pix_fmt_var.set("yuv420p10le")
        job = app._job(None, False)
        assert job.codec == "libx265"
        assert job.pix_fmt == "yuv420p10le"
    finally:
        root.destroy()
