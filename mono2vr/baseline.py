"""Replace iw3's min/max normalization with the true-baseline warp depth.

iw3 always min/max-normalizes a depth model, and a metric model whose mapper
is left unset is then passed through ``div_6``. True baseline has already
turned meters into the 0..1 depth the warp was trained on, so this adapter
returns that depth and the engine sets the mapper to ``none``. ``flush`` returns
nothing extra: an extra frame would desynchronize iw3's frame queue.
"""

from __future__ import annotations

from mono2vr.disparity import BaselineSettings, prepare_metric_depth


def install_true_baseline(model, settings: BaselineSettings, polarity: str, dilate: bool) -> None:
    model._mono2vr_settings = settings
    model._mono2vr_polarity = polarity
    model._mono2vr_dilate = dilate

    def minmax_normalize_chw(depth, return_minmax=False):
        converted = _convert(model, depth)
        if return_minmax:
            return converted, None, None
        return converted

    def minmax_normalize(depth, reset_ema=None):
        if depth is None:
            return []
        batch = _as_batch(depth)
        return [minmax_normalize_chw(batch[index]) for index in range(batch.shape[0])]

    def flush_minmax_normalize(return_minmax=False):
        return []

    def enable_ema(decay, buffer_size=None):
        return None

    model.minmax_normalize_chw = minmax_normalize_chw
    model.minmax_normalize = minmax_normalize
    model.flush_minmax_normalize = flush_minmax_normalize
    model.enable_ema = enable_ema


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


def _convert(model, depth):
    import torch

    array = depth.detach().float().cpu().numpy()
    converted = prepare_metric_depth(array, model._mono2vr_settings, model._mono2vr_polarity)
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
