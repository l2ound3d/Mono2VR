"""Hold the original left and right boundaries while retaining full central disparity."""
from contextlib import contextmanager
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=64)
def weights(width, max_shift):
    # Ease parallax in over at least four times the largest eye shift.
    edge = min(width * .22, max(width * .06, 4 * abs(max_shift)))
    pos = np.arange(width, dtype=np.float32)
    t = np.clip(np.minimum(pos, width - 1 - pos) / max(edge, 1), 0, 1)
    return t * t * (3 - 2 * t)


@contextmanager
def protect(enabled):
    if not enabled:
        yield
        return
    import torch
    import iw3.forward_warp as fw

    original = fw.depth_order_bilinear_forward_warp
    cache = {}

    def guarded(c, depth, divergence, convergence, *args, **kwargs):
        w = depth.shape[-1]
        base = w if kwargs.get("width_base", True) else max(depth.shape[-2:])
        shift = float(divergence) * .005 * base
        if kwargs.get("synthetic_view", "both") != "both":
            shift *= 2
        key = (w, shift, depth.device, depth.dtype)
        if key not in cache:
            cache[key] = torch.as_tensor(weights(w, shift), dtype=depth.dtype, device=depth.device)
        adjusted = convergence + (depth - convergence) * cache[key]
        return original(c, adjusted, divergence, convergence, *args, **kwargs)

    fw.depth_order_bilinear_forward_warp = guarded
    try:
        yield
    finally:
        fw.depth_order_bilinear_forward_warp = original
