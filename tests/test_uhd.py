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


def test_tile_stitch_discards_context():
    def infer(x, mask):
        out = x + mask
        out[..., 0, :] = -1
        out[..., -1, :] = -1
        out[..., :, 0] = -1
        out[..., :, -1] = -1
        return out

    runner = SimpleNamespace(h_pad=6, w_pad=8, infer=infer)
    x = torch.arange(12 * 3 * 10 * 12).view(12, 3, 10, 12).float()
    mask = torch.ones(12, 1, 10, 12)
    assert torch.equal(trt._infer_quadrants(runner, x, mask), infer(x, mask))


@pytest.mark.parametrize("free,limit", [(1, 0), (6, 4), (16, 8)])
def test_workspace_reserve(monkeypatch, free, limit):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (free << 30, 32 << 30))
    assert trt._workspace_limit_bytes(8) == limit << 30
