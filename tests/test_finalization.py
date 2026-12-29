"""Regression checks for the desktop bridge and long file finalization."""

import subprocess
import sys
import threading

import pytest

from mono2vr import audio, cadence, engine
from mono2vr.bridge import Bridge
from mono2vr.job import Job


def test_mux_has_no_access_to_bridge_stdin(monkeypatch):
    launch = subprocess.Popen

    def checked(*args, **kwargs):
        assert kwargs["stdin"] == subprocess.DEVNULL
        return launch(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", checked)
    audio._mux_once([sys.executable, "-c", "import sys; assert not sys.stdin.read()"], None)


def test_idle_mux_is_terminated_and_cancel_is_distinct(monkeypatch):
    monkeypatch.setattr(audio, "_MUX_IDLE_SECONDS", 0.1)
    cmd = [sys.executable, "-c", "import time; time.sleep(10)"]
    with pytest.raises(TimeoutError):
        audio._mux_once(cmd, None)
    stop = threading.Event()
    stop.set()
    with pytest.raises(InterruptedError):
        audio._run_ffmpeg(cmd, stop)


def test_stall_retries_once_without_faststart(monkeypatch):
    calls, stages = [], []

    def stall(cmd, stop):
        calls.append(cmd)
        raise TimeoutError

    monkeypatch.setattr(audio, "_mux_once", stall)
    cmd = ["ffmpeg", "-movflags", "+faststart", "video.mp4"]
    with pytest.raises(TimeoutError):
        audio._run_ffmpeg(cmd, phase=stages.append)
    assert calls == [cmd, ["ffmpeg", "video.mp4"]]
    assert stages == ["Retrying finalization"]


def test_failed_mux_keeps_completed_video(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("failed mux")

    monkeypatch.setattr(engine, "work_dir", lambda: tmp_path)
    monkeypatch.setattr(audio, "remux_with_source_audio", fail)
    source = tmp_path / "movie.mp4"
    job = Job(inputs=(source,), output_dir=tmp_path)
    with pytest.raises(RuntimeError, match="Render saved at"):
        with cadence.scratch(tmp_path) as folder:
            rendered = folder / "stereo.mp4"
            rendered.write_bytes(b"render")
            engine._remux_audio(rendered, tmp_path / "final.mp4", source, job)
    assert not folder.exists()
    assert next(tmp_path.glob("*-render.mp4")).read_bytes() == b"render"


def test_progress_distinguishes_finalization_from_completion(tmp_path):
    events = []
    video = tmp_path / "movie.mp4"
    video.touch()

    def convert(job, progress, stop_event):
        progress(9999, 10000, "Converting")
        progress(10000, 10000, "Converting")
        progress(0, None, "Finalizing video and audio")
        progress(1, 10000, "Checking frame cadence")
        return [tmp_path / "output.mp4"]

    bridge = Bridge(convert=convert, emit=events.append)
    bridge._run_job({"cmd": "convert", "id": 1, "path": str(video), "output_dir": str(tmp_path)})
    assert events[0]["percent"] == events[1]["percent"] == 99
    assert events[1]["eta_s"] is None
    assert events[2]["percent"] is None and events[2]["fps"] is None
    assert events[3]["stage"] == "Checking frame cadence"
    assert events[4]["type"] == "result" and events[4]["ok"]
