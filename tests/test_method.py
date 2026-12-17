"""Default stereo method and the inpaint options passed through to iw3."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from mono2vr.cli import build_parser
from mono2vr.disparity import BaselineSettings
from mono2vr.engine import _fill_args
from mono2vr.gui import _METHODS
from mono2vr.inpaint_cache import INPAINT_WEIGHTS, ensure_inpaint_weights, inpaint_checkpoint_dir
from mono2vr.job import DEFAULT_METHOD, Job, resolve_job
from mono2vr.paths import SystemDriveError, is_system_drive, local_root


def test_default_method_is_forward_inpaint(tmp_path):
    assert DEFAULT_METHOD == "forward_inpaint"
    job = resolve_job(Job(inputs=(Path("a.mp4"),), output_dir=tmp_path))
    assert job.method == "forward_inpaint"
    assert job.inpaint_model is None
    assert job.mask_inner_dilation == 0
    assert job.mask_outer_dilation == 0
    assert job.inpaint_mask_dilation == 2
    assert job.inpaint_mask_feather == 2
    assert job.synthetic_view == "both"
    assert job.pix_fmt == "yuv420p"

    defaults = build_parser().parse_args(["-i", "a.mp4", "-o", "out"])
    assert defaults.method == "forward_inpaint"
    assert defaults.inpaint_model is None
    assert defaults.mask_inner_dilation == 0
    assert defaults.mask_outer_dilation == 0
    assert defaults.inpaint_mask_dilation == 2
    assert defaults.inpaint_mask_feather == 2
    assert defaults.synthetic_view == "both"
    assert defaults.pix_fmt == "yuv420p"
    help_text = build_parser().format_help()
    assert "Default: forward_inpaint" in help_text

    assert _METHODS[0] == "forward_inpaint"
    assert "mlbw_l2_inpaint" not in _METHODS

    overridden = resolve_job(
        Job(
            inputs=(Path("a.mp4"),),
            output_dir=tmp_path,
            inpaint_model="light_inpaint_v1",
            mask_inner_dilation=1,
            mask_outer_dilation=7,
            inpaint_mask_dilation=4,
            inpaint_mask_feather=1,
            synthetic_view="right",
            pix_fmt="yuv444p",
        )
    )
    settings = BaselineSettings(method=overridden.method, divergence=5.0, frame_height=32, frame_width=32)
    args = SimpleNamespace()
    _fill_args(args, overridden, settings, Path("a.mp4"), tmp_path / "out.mp4", 30.0)
    assert args.method == "forward_inpaint"
    assert args.inpaint_model == "light_inpaint_v1"
    assert args.mask_inner_dilation == 1
    assert args.mask_outer_dilation == 4
    assert args.synthetic_view == "right"
    assert args.pix_fmt == "yuv444p"

    plain = SimpleNamespace()
    _fill_args(
        plain,
        job,
        BaselineSettings(method=job.method, divergence=5.0),
        Path("a.mp4"),
        tmp_path / "plain.mp4",
        30.0,
    )
    assert plain.inpaint_model is None
    assert plain.mask_inner_dilation == 0
    assert plain.mask_outer_dilation == 2
    assert plain.synthetic_view == "both"
    assert plain.pix_fmt == "yuv420p"
    assert plain.method == "forward_inpaint"


def test_inpaint_weights_download_into_nunif_home(tmp_path, monkeypatch):
    folder = inpaint_checkpoint_dir()
    assert folder == local_root() / "nunif" / "iw3" / "pretrained_models" / "hub" / "checkpoints"
    assert not is_system_drive(folder)

    letter = "C"
    with pytest.raises(SystemDriveError):
        inpaint_checkpoint_dir(Path(letter + ":/" + "nope"))

    payload = b"weight-bytes"
    calls = {"n": 0}

    class _Body:
        def __init__(self):
            self._left = payload

        def read(self, size=-1):
            if size is None or size < 0 or size >= len(self._left):
                data, self._left = self._left, b""
                return data
            data, self._left = self._left[:size], self._left[size:]
            return data

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout=0):
        calls["n"] += 1
        assert request.full_url.endswith(".pth")
        return _Body()

    monkeypatch.setattr("mono2vr.inpaint_cache.urllib.request.urlopen", fake_urlopen)
    written = ensure_inpaint_weights(tmp_path)
    assert calls["n"] == len(INPAINT_WEIGHTS)
    assert [path.name for path in written] == list(INPAINT_WEIGHTS)
    for path in written:
        assert path.is_file()
        assert path.read_bytes() == payload
        assert path.is_relative_to(tmp_path / "nunif")
        assert not is_system_drive(path)
        assert not path.with_name(path.name + ".partial").exists()

    calls["n"] = 0
    again = ensure_inpaint_weights(tmp_path)
    assert calls["n"] == 0
    assert again == written
