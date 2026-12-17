"""Cleaner feathered mask: defaults, and the dilation plus soft blend."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from mono2vr.cli import build_parser
from mono2vr.disparity import BaselineSettings
from mono2vr.engine import _fill_args
from mono2vr.inpaint_mask import (
    _patch_flush,
    _patch_inpaint_single,
    apply_cleaner_mask,
    dilate_outer_mask,
    set_forward_inpaint_feather,
)
from mono2vr.job import DEFAULT_BACKEND, Job, resolve_job


def test_cleaner_mask_defaults_and_cli_flags(tmp_path):
    job = resolve_job(Job(inputs=(Path("a.mp4"),), output_dir=tmp_path))
    assert job.backend == DEFAULT_BACKEND == "DP2_S"
    assert job.method == "forward_inpaint"
    assert job.inpaint_mask_dilation == 2
    assert job.inpaint_mask_feather == 2

    defaults = build_parser().parse_args(["-i", "a.mp4", "-o", "out"])
    assert defaults.inpaint_mask_dilation == 2
    assert defaults.inpaint_mask_feather == 2
    help_text = " ".join(build_parser().format_help().split())
    assert "--inpaint-mask-dilation" in help_text
    assert "--inpaint-mask-feather" in help_text
    assert "0 disables" in help_text

    disabled = build_parser().parse_args(
        ["-i", "a.mp4", "-o", "out", "--inpaint-mask-dilation", "0", "--inpaint-mask-feather", "0"]
    )
    assert disabled.inpaint_mask_dilation == 0
    assert disabled.inpaint_mask_feather == 0
    off = resolve_job(
        Job(
            inputs=(Path("a.mp4"),),
            output_dir=tmp_path,
            inpaint_mask_dilation=disabled.inpaint_mask_dilation,
            inpaint_mask_feather=disabled.inpaint_mask_feather,
        )
    )
    assert off.inpaint_mask_dilation == 0
    assert off.inpaint_mask_feather == 0

    wider = build_parser().parse_args(
        ["-i", "a.mp4", "-o", "out", "--inpaint-mask-dilation", "5", "--inpaint-mask-feather", "3"]
    )
    assert wider.inpaint_mask_dilation == 5
    assert wider.inpaint_mask_feather == 3

    with pytest.raises(ValueError):
        resolve_job(Job(inputs=(Path("a.mp4"),), output_dir=tmp_path, inpaint_mask_dilation=-1))
    with pytest.raises(ValueError):
        resolve_job(Job(inputs=(Path("a.mp4"),), output_dir=tmp_path, inpaint_mask_feather=-1))


def test_forward_inpaint_outer_dilation_comes_from_the_cleaner_mask(tmp_path):
    def fill(job):
        args = SimpleNamespace()
        _fill_args(
            args,
            resolve_job(job),
            BaselineSettings(method=job.method, divergence=5.0, frame_height=32, frame_width=32),
            Path("a.mp4"),
            tmp_path / "out.mp4",
            30.0,
        )
        return args

    default = fill(Job(inputs=(Path("a.mp4"),), output_dir=tmp_path))
    assert default.method == "forward_inpaint"
    assert default.mask_outer_dilation == 2

    disabled = fill(
        Job(inputs=(Path("a.mp4"),), output_dir=tmp_path, inpaint_mask_dilation=0, inpaint_mask_feather=0)
    )
    assert disabled.mask_outer_dilation == 0

    # The legacy flag does not replace the cleaner-mask dilation on forward_inpaint.
    legacy = fill(
        Job(
            inputs=(Path("a.mp4"),),
            output_dir=tmp_path,
            mask_outer_dilation=9,
            inpaint_mask_dilation=4,
        )
    )
    assert legacy.mask_outer_dilation == 4

    other = fill(
        Job(
            inputs=(Path("a.mp4"),),
            output_dir=tmp_path,
            method="row_flow_v3",
            mask_outer_dilation=3,
            inpaint_mask_dilation=2,
        )
    )
    assert other.mask_outer_dilation == 3


def test_outer_dilation_grows_the_hole_toward_larger_x():
    mask = torch.zeros(1, 1, 8, 8)
    mask[:, :, 3:5, 3:5] = 1
    grown = dilate_outer_mask(mask, 2)
    assert grown.shape == mask.shape
    assert torch.equal(grown[:, :, 3:5, 3:7], torch.ones(1, 1, 2, 4))
    assert torch.equal(grown[:, :, 3:5, :3], torch.zeros(1, 1, 2, 3))
    assert torch.equal(grown[:, :, :3], torch.zeros(1, 1, 3, 8))
    assert torch.equal(dilate_outer_mask(mask, 0), mask)


def test_zero_dilation_and_feather_is_a_noop():
    warped = torch.full((1, 3, 12, 12), 0.15)
    inpainted = torch.full((1, 3, 12, 12), 0.85)
    mask = torch.zeros(1, 1, 12, 12)
    mask[:, :, 4:8, 4:8] = 1
    result = apply_cleaner_mask(warped, inpainted, mask, dilation=0, feather=0)
    assert result is inpainted
    assert torch.equal(result, inpainted)


def test_two_pixel_dilation_and_feather_blend():
    warped = torch.full((2, 3, 24, 24), 0.2)
    inpainted = torch.full((2, 3, 24, 24), 0.8)
    mask = torch.zeros(2, 1, 24, 24)
    mask[:, :, 8:14, 8:14] = 1

    result = apply_cleaner_mask(warped, inpainted, mask, dilation=2, feather=2)

    assert torch.isfinite(result).all()
    assert result.min() >= 0
    assert result.max() <= 1
    # The blend must not mutate the caller's frames.
    assert torch.equal(warped, torch.full_like(warped, 0.2))
    assert torch.equal(inpainted, torch.full_like(inpainted, 0.8))

    hole = dilate_outer_mask(mask, 2) > 0
    reached = F.max_pool2d(hole.float(), kernel_size=5, stride=1, padding=2) > 0
    inside = hole.expand_as(result)
    outside = ~reached.expand_as(result)
    border = (reached & ~hole).expand_as(result)

    assert inside.any() and outside.any() and border.any()
    assert torch.equal(result[inside], inpainted[inside])
    assert torch.equal(result[outside], warped[outside])
    border_values = result[border]
    assert torch.all(border_values > warped[border])
    assert torch.all(border_values < inpainted[border])

    # Horizontal outer dilation, then a soft falloff past that edge.
    row = 10
    assert torch.equal(result[:, :, row, 8:16], inpainted[:, :, row, 8:16])
    assert result[0, 0, row, 16] > result[0, 0, row, 17]
    assert result[0, 0, row, 17] > warped[0, 0, row, 17]
    assert result[0, 0, row, 18] == warped[0, 0, row, 18]
    # The unexpanded side is feathered, not a second hard dilation.
    assert warped[0, 0, row, 6] < result[0, 0, row, 6] < inpainted[0, 0, row, 6]
    assert result[0, 0, row, 5] == warped[0, 0, row, 5]


def test_feather_zero_is_a_hard_edge_and_dilation_zero_only_feathers():
    warped = torch.zeros(1, 3, 16, 16)
    inpainted = torch.ones(1, 3, 16, 16)
    mask = torch.zeros(1, 1, 16, 16)
    mask[:, :, 6:10, 6:10] = 1

    hard = apply_cleaner_mask(warped, inpainted, mask, dilation=2, feather=0)
    assert torch.equal(hard[:, :, 6:10, 6:12], torch.ones(1, 3, 4, 6))
    assert hard[0, 0, 8, 12] == 0
    assert hard[0, 0, 5, 8] == 0

    soft = apply_cleaner_mask(warped, inpainted, mask, dilation=0, feather=2)
    assert torch.equal(soft[:, :, 6:10, 6:10], torch.ones(1, 3, 4, 4))
    assert 0 < soft[0, 0, 8, 10] < 1
    assert soft[0, 0, 8, 12] == 0


def test_cleaner_mask_accepts_hw_masks_and_chw_frames():
    warped = torch.zeros(3, 10, 10)
    inpainted = torch.ones(3, 10, 10)
    mask = torch.zeros(10, 10)
    mask[4:7, 4:7] = 1
    result = apply_cleaner_mask(warped, inpainted, mask, dilation=2, feather=2)
    assert result.shape == warped.shape
    assert torch.isfinite(result).all()
    assert result[0, 5, 5] == 1
    assert result[0, 0, 0] == 0
    assert 0 < result[0, 5, 9] < 1


def test_inpaint_hook_feathers_and_restores_infer():
    class Model:
        def __init__(self):
            self.calls = 0

        def infer(self, frame, mask):
            self.calls += 1
            return torch.ones_like(frame)

    class Inpaint:
        def __init__(self):
            self.model = Model()

        def _inpaint_single(self, eye, mask, is_left, inner_dilation=0, outer_dilation=0, base_width=None):
            return self.model.infer(eye, mask)

    import mono2vr.inpaint_mask as inpaint_mask

    _patch_inpaint_single(Inpaint)
    component = Inpaint()
    eye = torch.zeros(1, 3, 16, 16)
    mask = torch.zeros(1, 1, 16, 16)
    mask[:, :, 6:10, 6:10] = 1
    inpaint_mask._FEATHER = 2
    try:
        result = component._inpaint_single(eye, mask, False)
    finally:
        inpaint_mask._FEATHER = 0
    assert component.model.calls == 1
    direct = component.model.infer(eye, mask)
    assert torch.equal(direct, torch.ones_like(eye))
    assert result.shape == eye.shape
    assert torch.equal(result[:, :, 6:10, 6:10], torch.ones(1, 3, 4, 4))
    assert result[0, 0, 0, 0] == 0
    assert 0 < result[0, 0, 8, 10] < 1
    set_forward_inpaint_feather(0)
    untouched = component._inpaint_single(eye, mask, False)
    assert torch.equal(untouched, torch.ones_like(eye))


def test_flush_keeps_the_cleaner_dilation_on_the_tail():
    class SideModel:
        def flush(self, inner_dilation=0, outer_dilation=0, enable_amp=True):
            return outer_dilation

    import mono2vr.inpaint_mask as inpaint_mask

    _patch_flush(SideModel)
    inpaint_mask._DILATION = 2
    try:
        assert SideModel().flush(enable_amp=True) == 2
        assert SideModel().flush(outer_dilation=5) == 5
        inpaint_mask._DILATION = 0
        assert SideModel().flush(enable_amp=True) == 0
    finally:
        inpaint_mask._DILATION = 0
