"""CPU-only preview regression checks."""
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image

from mono2vr import frame_preview as preview
from mono2vr import preview_media
from mono2vr.engine import _preview_end, _timestamp
from mono2vr.bridge import job_from_message
from mono2vr.mock_render import write_synthetic_video


def test_drag_and_release_share_depth_and_scale_focal(tmp_path, monkeypatch):
    path = tmp_path / "video.mp4"
    path.touch()
    monkeypatch.setattr(preview, "preview_dir", lambda: tmp_path)
    monkeypatch.setattr(preview_media, "probe_media", lambda p: preview_media.MediaInfo(1280, 720, 24, 60))
    monkeypatch.setattr(preview_media, "read_frame", lambda p, t: Image.new("RGB", (1280, 720)))
    player = preview.FramePreviewer()
    request = dict(path=path, backend="mock", seconds=4, view="anaglyph", display_width=960, display_height=540)
    drag = player.preview(dict(request, dragging=True))
    still = player.preview(request)
    pair = player.preview(dict(request, view="sbs"))
    assert player.depth_runs == 1
    assert (drag["image_width"], drag["image_height"]) == (640, 360)
    assert (still["image_width"], still["image_height"]) == (960, 540)
    assert (pair["image_width"], pair["image_height"]) == (960, 270)
    assert abs(still["focal_px"] - drag["focal_px"] * 1.5) < .01
    assert abs(still["max_disparity_px"] - drag["max_disparity_px"] * 1.5) < .01
    monkeypatch.setattr(preview, "warp_cached", lambda *a, **kw: 1 / 0)
    assert player.preview(dict(request, view="depth"))["cached"]


def test_long_gop_seek_and_fractional_preview_end(tmp_path):
    path = tmp_path / "seek.mp4"
    frames = [np.full((48, 64, 3), n * 4, dtype=np.uint8) for n in range(50)]
    write_synthetic_video(path, frames, fps=10, audio=False, gop=50)
    assert abs(np.asarray(preview_media.read_frame(path, 3.76)).mean() - 148) < 4
    job = job_from_message(dict(path=path, start_time=3.76), preview=True)
    assert float(_timestamp(_preview_end(job, 10))) == 8.76


def test_vram_reserve(monkeypatch):
    estimator = preview.DepthEstimator()
    estimator._models[("test", "")] = object()
    released = []
    cuda = SimpleNamespace(is_initialized=lambda: True, mem_get_info=lambda _: (1024**3, 8 * 1024**3),
                           empty_cache=lambda: released.append(True))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setenv("MONO2VR_PREVIEW_RESERVE_MB", "512")
    estimator.trim()
    assert estimator._models
    monkeypatch.setenv("MONO2VR_PREVIEW_RESERVE_MB", "2048")
    estimator.trim()
    assert not estimator._models and released
