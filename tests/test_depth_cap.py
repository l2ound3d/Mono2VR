"""Depth Pro 2 inference cap: full-frame disparity, smaller network input."""

import logging
from pathlib import Path

import pytest

from mono2vr.cli import build_parser
from mono2vr.depth_limit import full_focal_px, inference_focal_px, inference_size
from mono2vr.disparity import BaselineSettings, full_disparity, warp_depth_from_z
from mono2vr.gui import _DEPTH_CAP_HEIGHT, _DEPTH_CAPS
from mono2vr.job import DEFAULT_DEPTH_MAX_HEIGHT, Job


def test_inference_size_leaves_1080_and_shorter_frames_alone():
    assert inference_size(800, 1920, 1080) is None
    assert inference_size(1080, 1920, 1080) is None
    assert inference_size(2160, 3840, None) is None
    assert inference_size(2160, 3840, 0) is None
    assert inference_size(2160, 3840, 1080) == (1080, 1920)
    # 1000 * (1080 / 2000) / 2 = 270, then times 2.
    assert inference_size(2000, 1000, 1080) == (1080, 540)


def test_focal_scales_with_width_and_disparity_fraction_is_unchanged():
    full_w, infer_w = 3840, 1920
    full_focal = 8000.0
    inverse = 0.05
    small_focal = inference_focal_px(full_focal, full_w, infer_w)
    assert small_focal == pytest.approx(4000.0)
    assert full_focal_px(small_focal, full_w, infer_w) == pytest.approx(full_focal)
    # Z = f / (width * inverse) is the same at both sizes when f scales with width.
    meters = full_focal / (full_w * inverse)
    assert small_focal / (infer_w * inverse) == pytest.approx(meters)
    baseline = 0.065
    screen = 12.0
    native = full_disparity(meters, full_focal, baseline, screen) / full_w
    capped = full_disparity(meters, full_focal, baseline, screen) / full_w
    assert capped == pytest.approx(native)
    settings = BaselineSettings(
        focal_px=full_focal,
        convergence_m=screen,
        divergence=5.0,
        frame_height=2160,
        frame_width=full_w,
        strength=1.0,
    )
    assert float(warp_depth_from_z(meters, settings)) == pytest.approx(
        float(warp_depth_from_z(small_focal / (infer_w * inverse), settings))
    )


def test_cli_depth_cap_defaults_to_1080_and_zero_is_native():
    assert DEFAULT_DEPTH_MAX_HEIGHT == 1080
    assert Job(inputs=(Path("a.mp4"),), output_dir=Path("out")).depth_max_height == 1080
    defaults = build_parser().parse_args(["-i", "a.mp4", "-o", "out"])
    assert defaults.depth_max_height == 1080
    native = build_parser().parse_args(["-i", "a.mp4", "-o", "out", "--depth-max-height", "0"])
    assert native.depth_max_height == 0
    help_text = " ".join(build_parser().format_help().split())
    assert "Default: 1080" in help_text
    assert "0 uses the source resolution" in help_text


def test_gui_depth_cap_defaults_to_1080p():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    from mono2vr.gui import App

    root = tk.Tk()
    try:
        app = App(root, tk, ttk, filedialog, messagebox)
        assert app.depth_cap_var.get() == "1080p"
        assert _DEPTH_CAPS == ("1080p", "720p", "Native")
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
        assert "Depth cap" in labels
        assert _DEPTH_CAPS in values
        app.input_var.set("clip.mp4")
        app.output_var.set("out")
        job = app._job(None, False)
        assert job.depth_max_height == 1080
        app.depth_cap_var.set("Native")
        assert app._job(None, False).depth_max_height == _DEPTH_CAP_HEIGHT["Native"] == 0
        app.depth_cap_var.set("720p")
        assert app._job(None, False).depth_max_height == 720
    finally:
        root.destroy()


def test_depth_pro_cap_resizes_4k_and_keeps_full_frame_meters(caplog, monkeypatch):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from mono2vr.depth_limit import pack_meters, predict_depth_clip

    def _plain(frame):
        image = frame.float()
        if image.shape[0] == 4:
            image = image[:3]
        return image

    class _Net:
        def __init__(self):
            self.calls = []

        def infer(self, batch, f_px=None):
            self.calls.append((tuple(batch.shape), None if f_px is None else float(f_px)))
            _count, _channels, _height, width = batch.shape
            inverse = torch.full((batch.shape[0], batch.shape[-2], batch.shape[-1]), 0.05)
            # A fixed field of view: focal length in pixels grows with the image width.
            focal = torch.tensor(float(width) * 2.0)
            return {"inverse_depth": inverse, "focallength_px": focal}

    def run(height, width, cap, focal):
        net = _Net()
        settings = BaselineSettings(
            focal_px=focal,
            convergence_m=12.0,
            divergence=5.0,
            frame_height=height,
            frame_width=width,
            strength=1.0,
        )
        model = SimpleNamespace(
            nn=net,
            device=torch.device("cpu"),
            _locked_focal=focal,
            _user_focal=focal,
            _fov_deg=55.0,
            _settings=settings,
            _depth_max_height=None if cap is None or int(cap) <= 0 else int(cap),
            _logged_caps=set(),
            _emit_positive=True,
        )
        frame = torch.zeros(3, height, width)
        with caplog.at_level(logging.INFO, logger="mono2vr"):
            depth = pack_meters(model, predict_depth_clip(model, [frame], _plain))
        return net, settings, depth

    # Shorter than the cap, exactly 1080, and an explicit native cap: no resize.
    for height, width, cap in ((800, 1920, 1080), (1080, 1920, 1080), (2160, 3840, 0), (2160, 3840, None)):
        calls = {"n": 0}

        def _boom(*_args, **_kwargs):
            calls["n"] += 1
            raise AssertionError("a frame at or under the cap was resized")

        monkey = pytest.MonkeyPatch()
        monkey.setattr("torch.nn.functional.interpolate", _boom)
        try:
            net, _settings, depth = run(height, width, cap, 8000.0)
        finally:
            monkey.undo()
        assert calls["n"] == 0
        assert net.calls[0][0] == (1, 3, height, width)
        assert net.calls[0][1] == pytest.approx(8000.0)
        assert tuple(depth.shape[-2:]) == (height, width)

    caplog.clear()
    net, settings, depth = run(2160, 3840, 1080, None)
    assert net.calls[0][0] == (1, 3, 1080, 1920)
    assert net.calls[0][1] is None
    assert tuple(depth.shape[-2:]) == (2160, 3840)
    # 2 px of focal per inference pixel, then scaled back onto the 3840-wide frame.
    assert settings.focal_px == pytest.approx(2.0 * 1920 * (3840 / 1920))
    expected = settings.focal_px / (3840 * 0.05)
    assert float(depth.mean()) == pytest.approx(expected)
    native = warp_depth_from_z(expected, settings)
    assert float(warp_depth_from_z(depth.detach().float().cpu().numpy(), settings).mean()) == pytest.approx(
        float(native)
    )
    assert "Depth Pro 2 capped at 1920x1080 (source 3840x2160)" in caplog.text

    net, settings, depth = run(2160, 3840, 1080, 8000.0)
    assert net.calls[0][0] == (1, 3, 1080, 1920)
    assert net.calls[0][1] == pytest.approx(inference_focal_px(8000.0, 3840, 1920))
    assert settings.focal_px == pytest.approx(8000.0)
    assert tuple(depth.shape[-2:]) == (2160, 3840)
    assert float(depth.mean()) == pytest.approx(8000.0 / (3840 * 0.05))
