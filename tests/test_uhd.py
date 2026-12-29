"""Check accelerated warping against the pinned iw3 implementation."""
from types import SimpleNamespace

import pytest
import torch

from mono2vr import trt, warp
from mono2vr.engine import _ensure_nunif


@pytest.mark.parametrize("sign", [-1, 1])
def test_directional_warp_matches_iw3(sign):
    _ensure_nunif()
    import iw3.forward_warp as fw

    rng = torch.Generator().manual_seed(78)
    for width in (7, 256):
        data = torch.randint(-2, 5, (2, 1, 3, width), generator=rng).float()
        data[:, :, 0, :] = -1
        data[:, :, 1, :] = torch.arange(width - 1, -1, -1)
        for limit in (1, 7, 100):
            a, b = data.clone(), data.clone()
            assert torch.equal(fw.shift_fill(a, sign, max_tries=limit), warp.shift_fill(b, sign, limit))
            a, b = data.clone(), data.clone()
            c = torch.ones(2, 3, 3, width)
            d = c.clone()
            fw.fix_layered_holes(c, a, sign, limit)
            warp.fix_layered_holes(d, b, sign, limit)
            assert torch.equal(c, d) and torch.equal(a, b)


def test_ordered_copy_and_cleanup():
    _ensure_nunif()
    import iw3.forward_warp as fw

    original = fw.ordered_index_copy
    data = torch.arange(24).view(1, 3, 2, 4).float()
    args = data, torch.arange(8), torch.tensor([2, 2, 0, 1, 4, 4, 4, 6]), torch.arange(7, -1, -1)
    with warp.accelerate(True):
        assert torch.equal(original(*args), fw.ordered_index_copy(*args))
    assert fw.ordered_index_copy is original


@pytest.mark.parametrize("height,calls", [(6, 4), (10, 2)])
def test_tile_stitch_discards_context(height, calls):
    shapes = []

    def infer(x, mask):
        shapes.append(x.shape)
        out = x + mask
        out[..., 0, :] = -1
        out[..., -1, :] = -1
        out[..., :, 0] = -1
        out[..., :, -1] = -1
        return out

    runner = SimpleNamespace(h_pad=height, w_pad=8, infer=infer)
    x = torch.arange(12 * 3 * 10 * 12).view(12, 3, 10, 12).float()
    mask = torch.arange(12 * 10 * 12).view(12, 1, 10, 12).float()
    out = trt._infer_tiles(runner, x, mask)
    assert shapes == [(12, 3, height, 8)] * calls
    assert torch.equal(out, infer(x, mask))


@pytest.mark.parametrize("mode,frame,cached,expected", [
    ("on", (1472, 2624), False, (1472, 1472)),
    ("on", (2176, 3904), False, (1216, 2112)),
    ("on", (1088, 1984), False, (1088, 1984)),
    ("auto", (1088, 1984), False, (1088, 1984)),
    ("auto", (1472, 2624), False, None),
    ("auto", (1472, 2624), True, (1472, 2624)),
    ("auto", (2176, 3904), False, None),
])
def test_inpaint_engine_selection(monkeypatch, mode, frame, cached, expected):
    _ensure_nunif()
    import iw3.models.light_video_inpaint_v1 as video

    class FakeModel:
        def _forward(self, x, mask, micro_batch_size):
            return None

    calls = []

    def build(**kwargs):
        calls.append((kwargs["batch_size"], kwargs["h_pad"], kwargs["w_pad"]))
        return SimpleNamespace(infer=lambda x, mask: x)

    monkeypatch.setattr(video, "LightVideoInpaintV1", FakeModel)
    monkeypatch.setattr(trt, "_INPAINT_HOOK_INSTALLED", False)
    monkeypatch.setattr(trt, "_INPAINT_RUNNERS", {})
    monkeypatch.setattr(trt, "_INPAINT_FAILED_KEYS", set())
    monkeypatch.setattr(trt, "_INPAINT_TRT_MODE", mode)
    monkeypatch.setattr(trt, "resolve_tensorrt_mode", lambda mode, device: True)
    monkeypatch.setattr(trt, "gpu_tag", lambda index: "sm120_rtx_5090")
    monkeypatch.setattr(trt, "trt_version", lambda: "11.5.0.63")
    monkeypatch.setattr(trt, "engine_cache_path", lambda *a, **kw: SimpleNamespace(is_file=lambda: cached))
    monkeypatch.setattr(trt, "build_or_load_inpaint_runner", build)
    monkeypatch.setattr(trt, "_infer_tiles", lambda runner, x, mask: x)
    trt._install_inpaint_trt_hook()
    x = SimpleNamespace(is_cuda=True, device=torch.device("cuda:0"), shape=(12, 3, *frame), dtype=torch.float16)
    result = FakeModel()._forward(x, None)
    if expected is None:
        assert result is None and not calls
    else:
        assert result is x
        assert calls == [(12, *expected)]


@pytest.mark.parametrize("free,limit", [(1, 0), (6, 4), (16, 8)])
def test_workspace_reserve(monkeypatch, free, limit):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (free << 30, 32 << 30))
    assert trt._workspace_limit_bytes(8) == limit << 30
