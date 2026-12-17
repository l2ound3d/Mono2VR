"""Replace iw3's min/max normalization with the true-baseline warp depth.

iw3 always min/max-normalizes a depth model, and a metric model whose mapper
is left unset is then passed through ``div_6``. True baseline has already
turned meters into the 0..1 depth the warp was trained on, so this adapter
returns that depth and the engine sets the mapper to ``none``. ``flush`` returns
nothing extra: an extra frame would desynchronize iw3's frame queue.

When the screen distance is automatic, the first depth of a scene sets ``Z_c``
from that scene's nearer content and holds it. iw3 calls ``reset`` or
``reset_ema`` on a scene cut, and the next scene picks a new distance.
"""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np

from mono2vr.disparity import (
    BaselineSettings,
    effective_focal_px,
    implied_fov_deg,
    meters_from_model_depth,
    nearer_convergence_m,
    prepare_metric_depth,
)

logger = logging.getLogger("mono2vr")


def install_true_baseline(model, settings: BaselineSettings, polarity: str, dilate: bool) -> None:
    model._mono2vr_settings = settings
    model._mono2vr_polarity = polarity
    model._mono2vr_dilate = dilate
    model._mono2vr_scene_open = False
    model._mono2vr_scene_index = 0
    model._mono2vr_active_zc = None
    if not hasattr(model, "_mono2vr_reset_state"):
        model._mono2vr_reset_state = model.reset_state
        model._mono2vr_reset_ema = model.reset_ema

    def minmax_normalize_chw(depth, return_minmax=False):
        if not model._mono2vr_scene_open:
            _open_scene(model, depth)
        converted = _convert(model, depth)
        if return_minmax:
            return converted, None, None
        return converted

    def minmax_normalize(depth, reset_ema=None):
        if depth is None:
            return []
        batch = _as_batch(depth)
        count = int(batch.shape[0])
        resets = _reset_flags(reset_ema, count)
        converted = []
        index = 0
        while index < count:
            if not model._mono2vr_scene_open:
                _open_scene(model, _through_cut(batch, resets, index))
            converted.append(minmax_normalize_chw(batch[index]))
            if resets[index]:
                converted.extend(flush_minmax_normalize())
                model.reset_ema()
            index += 1
        return converted

    def flush_minmax_normalize(return_minmax=False):
        return []

    def enable_ema(decay, buffer_size=None):
        return None

    def reset_state():
        model._mono2vr_reset_state()
        _close_scene(model)

    def reset_ema(decay=None, buffer_size=None):
        model._mono2vr_reset_ema(decay=decay, buffer_size=buffer_size)
        _close_scene(model)

    model.minmax_normalize_chw = minmax_normalize_chw
    model.minmax_normalize = minmax_normalize
    model.flush_minmax_normalize = flush_minmax_normalize
    model.enable_ema = enable_ema
    model.reset_state = reset_state
    model.reset_ema = reset_ema


def _as_batch(depth):
    import torch

    if not torch.is_tensor(depth):
        depth = torch.as_tensor(depth)
    if depth.ndim == 2:
        return depth.unsqueeze(0).unsqueeze(0)
    if depth.ndim == 3:
        return depth.unsqueeze(0)
    if depth.ndim == 4:
        return depth
    raise ValueError(f"Depth must be HW, CHW, or BCHW, got shape {tuple(depth.shape)}.")


def _reset_flags(reset_ema, count: int) -> list[bool]:
    if reset_ema is None:
        return [False] * count
    flags = [bool(flag) for flag in reset_ema]
    if len(flags) != count:
        raise ValueError(f"Scene-cut flags ({len(flags)}) do not match the depth batch ({count}).")
    return flags


def _through_cut(batch, resets: list[bool], start: int):
    """Frames from ``start`` through the frame that ends this scene."""
    end = start
    while end + 1 < len(resets) and not resets[end]:
        end += 1
    return batch[start : end + 1]


def _open_scene(model, depth) -> None:
    if model._mono2vr_scene_open:
        return
    settings: BaselineSettings = model._mono2vr_settings
    if settings.convergence_m is None:
        zc = nearer_convergence_m(_meters(model, depth))
        kind = "auto"
    else:
        zc = float(settings.convergence_m)
        kind = "fixed"
    model._mono2vr_active_zc = zc
    model._mono2vr_scene_index += 1
    model._mono2vr_scene_open = True
    focal = effective_focal_px(settings)
    width = int(settings.frame_width or 0)
    if width > 0:
        logger.info(
            "Scene %d: f_px=%.1f (%.0f deg), Z_c=%.2f m (%s)",
            model._mono2vr_scene_index,
            focal,
            implied_fov_deg(focal, width),
            zc,
            kind,
        )
    else:
        logger.info(
            "Scene %d: f_px=%.1f, Z_c=%.2f m (%s)",
            model._mono2vr_scene_index,
            focal,
            zc,
            kind,
        )


def _close_scene(model) -> None:
    model._mono2vr_scene_open = False
    model._mono2vr_active_zc = None


def _meters(model, depth) -> np.ndarray:
    batch = _as_batch(depth)
    pieces = []
    for index in range(batch.shape[0]):
        array = batch[index].detach().float().cpu().numpy()
        pieces.append(np.asarray(meters_from_model_depth(array, model._mono2vr_polarity), dtype=np.float64))
    if len(pieces) == 1:
        return pieces[0]
    return np.stack(pieces)


def _convert(model, depth):
    import torch

    settings: BaselineSettings = model._mono2vr_settings
    zc = model._mono2vr_active_zc if model._mono2vr_active_zc is not None else settings.convergence_m
    applied = replace(settings, convergence_m=None if zc is None else float(zc))
    array = depth.detach().float().cpu().numpy()
    converted = prepare_metric_depth(array, applied, model._mono2vr_polarity)
    out = torch.from_numpy(converted.copy()).to(device=depth.device, dtype=torch.float32)
    if model._mono2vr_dilate:
        out = _maybe_dilate(out, getattr(model, "_mono2vr_edge", 0))
    return out


def _maybe_dilate(depth, edge):
    from iw3.dilation import dilate_edge, edge_dilation_is_enabled

    if not edge_dilation_is_enabled(edge):
        return depth
    squeezed = depth.ndim == 3
    if squeezed:
        depth = depth.unsqueeze(0)
    depth = dilate_edge(depth, edge)
    if squeezed:
        depth = depth.squeeze(0)
    return depth
