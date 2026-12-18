"""TensorRT 11.5 cache keys, CLI parsing, graceful fallback, and progress telemetry."""

from pathlib import Path
import threading

import pytest

from mono2vr.bridge import Bridge, defaults_payload, job_from_message
from mono2vr.cli import build_parser
from mono2vr.job import DEFAULT_TENSORRT, Job, resolve_job
from mono2vr.paths import SystemDriveError, project_root
from mono2vr.trt import (
    engine_cache_key,
    engine_cache_path,
    resolve_tensorrt_mode,
    trt_cache_dir,
    validate_tensorrt_mode,
)


def test_engine_cache_key_is_deterministic_and_distinguishes_all_dimensions():
    k1 = engine_cache_key("depthpro2-s", "bf16_fp16_fp32", 16, 800, 1920, trt_ver="11.5.0.63", gpu="sm120_rtx_5090")
    k2 = engine_cache_key("depthpro2-s", "bf16_fp16_fp32", 16, 800, 1920, trt_ver="11.5.0.63", gpu="sm120_rtx_5090")
    assert k1 == k2
    assert "depthpro2_s" in k1
    assert "bf16_fp16_fp32" in k1
    assert "b16_h800_w1920" in k1
    assert "11_5_0_63" in k1
    assert "sm120_rtx_5090" in k1

    assert k1 != engine_cache_key("depthpro2-h", "bf16_fp16_fp32", 16, 800, 1920, trt_ver="11.5.0.63", gpu="sm120_rtx_5090")
    assert k1 != engine_cache_key("depthpro2-s", "fp16", 16, 800, 1920, trt_ver="11.5.0.63", gpu="sm120_rtx_5090")
    assert k1 != engine_cache_key("depthpro2-s", "bf16_fp16_fp32", 12, 800, 1920, trt_ver="11.5.0.63", gpu="sm120_rtx_5090")
    assert k1 != engine_cache_key("depthpro2-s", "bf16_fp16_fp32", 16, 1088, 1920, trt_ver="11.5.0.63", gpu="sm120_rtx_5090")
    assert k1 != engine_cache_key("depthpro2-s", "bf16_fp16_fp32", 16, 800, 1920, trt_ver="11.6.0.0", gpu="sm120_rtx_5090")
    assert k1 != engine_cache_key("depthpro2-s", "bf16_fp16_fp32", 16, 800, 1920, trt_ver="11.5.0.63", gpu="sm89_rtx_4090")


def test_trt_cache_dir_uses_local_root_and_rejects_system_drive(tmp_path):
    folder = trt_cache_dir(tmp_path)
    assert folder == tmp_path / "cache" / "trt"
    assert folder.is_dir()

    path = engine_cache_path(
        "depthpro2-s",
        "bf16_fp16_fp32",
        16,
        800,
        1920,
        root=tmp_path,
        trt_ver="11.5.0.63",
        gpu="sm120_rtx_5090",
    )
    assert path.parent == folder
    assert path.suffix == ".engine"

    with pytest.raises(SystemDriveError):
        trt_cache_dir(Path("C" + ":/mono2vr-bad"))


def test_cli_tensorrt_flag_and_job_validation():
    parser = build_parser()
    defaults = parser.parse_args(["-i", "clip.mp4", "-o", "out"])
    assert defaults.tensorrt == DEFAULT_TENSORRT == "auto"

    for mode in ("auto", "on", "off"):
        parsed = parser.parse_args(["-i", "clip.mp4", "-o", "out", "--tensorrt", mode])
        assert parsed.tensorrt == mode

    with pytest.raises(SystemExit):
        parser.parse_args(["-i", "clip.mp4", "-o", "out", "--tensorrt", "bogus"])

    job = resolve_job(Job(inputs=(Path("a.mp4"),), output_dir=Path("out"), backend="mock", tensorrt="OFF"))
    assert job.tensorrt == "off"

    with pytest.raises(ValueError):
        resolve_job(Job(inputs=(Path("a.mp4"),), output_dir=Path("out"), backend="mock", tensorrt="invalid"))

    with pytest.raises(ValueError):
        validate_tensorrt_mode("maybe")


def test_resolve_tensorrt_mode_fallback_and_errors(monkeypatch):
    assert resolve_tensorrt_mode("off") is False

    monkeypatch.setattr("mono2vr.trt.trt_version", lambda: None)
    assert resolve_tensorrt_mode("auto") is False
    with pytest.raises(RuntimeError, match="tensorrt"):
        resolve_tensorrt_mode("on")

    monkeypatch.setattr("mono2vr.trt.trt_version", lambda: "11.5.0.63")
    assert resolve_tensorrt_mode("auto", device="cpu") is False
    with pytest.raises(RuntimeError, match="CPU"):
        resolve_tensorrt_mode("on", device="cpu")


def test_bridge_defaults_and_progress_include_tensorrt_and_elapsed(tmp_path, monkeypatch):
    monkeypatch.setattr("mono2vr.bridge.detect_gpu_name", lambda: "NVIDIA GeForce RTX 5090")
    defaults = defaults_payload()
    assert defaults["tensorrt"] == "auto"
    assert defaults["tensorrt_modes"] == ["auto", "on", "off"]
    assert isinstance(defaults["tensorrt_available"], bool)

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    job = job_from_message({"path": str(video), "output_dir": str(tmp_path), "tensorrt": "on"}, preview=False)
    assert job.tensorrt == "on"

    messages = []
    done_ev = threading.Event()

    def fake_convert(job_arg, progress=None, stop_event=None):
        if progress is not None:
            progress(0, None, "Compiling TensorRT engine for 1920×800 (one-time)...")
            progress(10, 100, "Converting")
            progress(50, 100, "Converting")
        done_ev.set()
        return [tmp_path / "out.mp4"]

    bridge = Bridge(convert=fake_convert, emit=messages.append)
    bridge.handle({"id": 11, "cmd": "convert", "path": str(video), "output_dir": str(tmp_path), "tensorrt": "auto"})
    assert done_ev.wait(2)
    bridge._worker.join(2)

    progs = [m for m in messages if m.get("type") == "progress"]
    assert len(progs) == 3
    assert "Compiling TensorRT" in progs[0]["stage"]
    assert progs[0]["percent"] is None
    assert "elapsed_s" in progs[0]
    assert progs[-1]["done"] == 50
    assert progs[-1]["total"] == 100
    assert progs[-1]["percent"] == 50.0
    assert progs[-1]["elapsed_s"] >= 0.0


def test_desktop_ui_wires_tensorrt_and_progress_readout():
    html = (project_root() / "desktop" / "ui" / "index.html").read_text(encoding="utf-8")
    js = (project_root() / "desktop" / "ui" / "app.js").read_text(encoding="utf-8")
    assert 'id="tensorrt"' in html
    assert "Compiling TRT" in js
    assert "elapsed" in js
    assert "frames" in js
    assert "left" in js


def test_cli_main_passes_tensorrt_flag_to_convert(monkeypatch, tmp_path):
    from mono2vr import cli

    captured = []

    def fake_convert(job):
        captured.append(job)
        return [tmp_path / "out.mp4"]

    monkeypatch.setattr("mono2vr.engine.convert", fake_convert)
    rc = cli.main(["-i", str(tmp_path / "in.mp4"), "-o", str(tmp_path), "--tensorrt", "off"])
    assert rc == 0
    assert len(captured) == 1
    assert captured[0].tensorrt == "off"
