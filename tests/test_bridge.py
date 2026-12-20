"""JSON-lines bridge used by the desktop app."""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from PIL import Image

from mono2vr.bridge import Bridge, dispatch_line, job_from_message
from mono2vr.preview_media import MediaInfo
from mono2vr.paths import project_root


def _bridge():
    messages = []
    bridge = Bridge(emit=messages.append)
    return bridge, messages


def test_defaults_match_the_converter(monkeypatch):
    monkeypatch.setattr("mono2vr.bridge.detect_gpu_name", lambda: "NVIDIA GeForce RTX 5090")
    bridge, messages = _bridge()
    bridge.handle({"id": 1, "cmd": "defaults"})
    result = messages[-1]
    assert result["ok"] is True
    assert result["backend"] == "DP2_S"
    assert result["method"] == "forward_inpaint"
    assert result["inpaint_mask_dilation"] == 2
    assert result["inpaint_mask_feather"] == 2
    assert result["gpu_text"] == "RTX 5090 · Ready"
    assert result["gpu_name"] == "RTX 5090"
    assert "mlbw_l2_inpaint" not in result["methods"]
    assert Path(result["output_dir"]) == project_root() / "output"
    assert "mock" not in {item["id"] for item in result["backends"]}


def test_gpu_probe_reports_cpu_when_no_driver(monkeypatch):
    monkeypatch.setattr("mono2vr.bridge.detect_gpu_name", lambda: None)
    bridge, messages = _bridge()
    bridge.handle({"id": 2, "cmd": "gpu", "busy": True})
    assert messages[-1]["gpu_text"] == "CPU fallback · Converting"
    bridge.handle({"id": 3, "cmd": "gpu", "busy": False})
    assert messages[-1]["gpu_text"] == "CPU fallback"


def test_scan_walks_folders_and_skips_other_files(tmp_path):
    folder = tmp_path / "drop"
    nested = folder / "nested"
    nested.mkdir(parents=True)
    (folder / "a.mp4").write_bytes(b"a")
    (folder / "note.txt").write_text("skip", encoding="utf-8")
    (nested / "b.MKV").write_bytes(b"b")
    (nested / "c.avi").write_bytes(b"c")
    bridge, messages = _bridge()
    bridge.handle({"id": 4, "cmd": "scan", "paths": [str(folder), str(folder / "a.mp4")]})
    names = [Path(item).name for item in messages[-1]["files"]]
    assert names == ["a.mp4", "b.MKV", "c.avi"]


def test_desktop_bridge_startup_and_video_probe(tmp_path):
    import numpy as np

    from mono2vr.mock_render import write_synthetic_video

    video = tmp_path / "clip · 雪.mp4"
    write_synthetic_video(video, [np.zeros((48, 64, 3), dtype=np.uint8)] * 4)
    requests = [{"id": 1, "cmd": "defaults"}, {"id": 2, "cmd": "probe", "path": str(video)}]
    process = subprocess.run(
        [sys.executable, "-u", "-m", "mono2vr.bridge"],
        cwd=project_root(),
        env={**os.environ, "MONO2VR_LOCAL": str(tmp_path), "PYTHONIOENCODING": "cp1252"},
        input="".join(json.dumps(request, ensure_ascii=False) + "\n" for request in requests),
        encoding="utf-8",
        capture_output=True,
        timeout=30,
        check=True,
    )
    defaults, probe = [json.loads(line) for line in process.stdout.splitlines()]
    assert defaults["ok"] and probe["ok"], process.stdout
    assert isinstance(defaults["tensorrt_available"], bool)
    assert probe["audio_tracks"] == 1
    assert Path(probe["thumb"]).is_file()


def test_probe_writes_a_thumbnail(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    monkeypatch.setattr(
        "mono2vr.bridge.probe_media",
        lambda path: MediaInfo(3840, 2160, 24.0, 16.0),
    )
    monkeypatch.setattr(
        "mono2vr.bridge.read_frame",
        lambda path, seconds: Image.new("RGB", (64, 36), (12, 40, 80)),
    )
    monkeypatch.setattr("mono2vr.bridge.thumb_dir", lambda: tmp_path)
    bridge, messages = _bridge()
    bridge.handle({"id": 5, "cmd": "probe", "path": str(video)})
    result = messages[-1]
    assert result["ok"] is True
    assert result["width"] == 3840
    assert result["height"] == 2160
    assert result["fps"] == 24.0
    thumb = Path(result["thumb"])
    assert thumb.is_file()
    assert thumb.parent == tmp_path
    assert thumb.suffix == ".jpg"


def test_job_message_uses_the_cleaner_mask_and_a_five_second_preview(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    job = job_from_message(
        {
            "path": str(video),
            "output_dir": str(tmp_path),
            "backend": "DP2_H",
            "strength": 1.5,
            "inpaint_mask_dilation": 0,
            "inpaint_mask_feather": 3,
        },
        preview=True,
    )
    assert job.backend == "DP2_H"
    assert job.strength == 1.5
    assert job.preview_seconds == 5.0
    assert job.inpaint_mask_dilation == 0
    assert job.inpaint_mask_feather == 3
    assert job.method == "forward_inpaint"


def test_invalid_json_and_unknown_commands_return_errors():
    bridge, messages = _bridge()
    dispatch_line("not-json", bridge)
    assert messages[-1]["ok"] is False
    assert messages[-1]["error"] == "Invalid JSON"
    dispatch_line(json.dumps({"id": 9, "cmd": "nope"}), bridge)
    assert messages[-1]["id"] == 9
    assert messages[-1]["ok"] is False


def test_cancel_stops_the_running_job(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    started = threading.Event()

    def fake_convert(job, progress=None, stop_event=None):
        started.set()
        step = 0
        while not stop_event.is_set():
            step += 1
            if progress is not None:
                progress(step, 10, "Converting")
            time.sleep(0.01)
        return []

    messages = []
    bridge = Bridge(convert=fake_convert, emit=messages.append)
    bridge.handle(
        {"id": 7, "cmd": "convert", "path": str(video), "output_dir": str(tmp_path), "strength": 1}
    )
    assert started.wait(2)
    bridge.handle({"id": 8, "cmd": "cancel"})
    assert bridge._worker is not None
    bridge._worker.join(2)
    cancel = next(item for item in messages if item.get("id") == 8)
    assert cancel["ok"] is True
    finished = [item for item in messages if item.get("id") == 7 and item.get("type") == "result"]
    assert finished[-1]["canceled"] is True
    assert any(item.get("type") == "progress" and item.get("id") == 7 for item in messages)


def test_a_second_job_is_rejected_while_one_is_running(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    release = threading.Event()

    def fake_convert(job, progress=None, stop_event=None):
        release.wait(2)
        return []

    messages = []
    bridge = Bridge(convert=fake_convert, emit=messages.append)
    bridge.handle({"id": 1, "cmd": "preview", "path": str(video), "output_dir": str(tmp_path)})
    bridge.handle({"id": 2, "cmd": "convert", "path": str(video), "output_dir": str(tmp_path)})
    busy = next(item for item in messages if item.get("id") == 2)
    assert busy["ok"] is False
    release.set()
    bridge._worker.join(2)


def test_draft_views_share_depth_and_preview_uses_playhead(tmp_path, monkeypatch):
    import numpy as np

    from mono2vr.mock_render import write_synthetic_video

    monkeypatch.setattr("mono2vr.frame_preview.preview_dir", lambda: tmp_path)
    video = tmp_path / "draft.mp4"
    write_synthetic_video(video, [np.zeros((48, 64, 3), dtype=np.uint8)] * 10)
    bridge, messages = _bridge()
    for index, view in enumerate(("depth", "sbs", "anaglyph")):
        bridge.handle({
            "id": index, "cmd": "preview_frame", "view": view, "backend": "mock",
            "path": str(video), "seconds": 0.2, "strength": 1 + index / 10,
        })
        result = messages[-1]
        assert result["ok"], result
        assert result["cached"] == (index != 0)
        with Image.open(result["image_path"]) as image:
            assert image.size == (128 if view == "sbs" else 64, 48)
    job = job_from_message({"path": str(video), "start_time": 0.2}, preview=True)
    assert float(job.start_time) == 0.2
    assert job.preview_seconds == 5
