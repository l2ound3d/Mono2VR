"""GPU equivalents of the iw3 forward-warp helpers used on UHD frames."""
from contextlib import contextmanager

import torch
import torch.nn.functional as F


def _steps(limit):
    # Each pass can extend the previous covered interval by its own length.
    reach = 0
    while reach < limit:
        step = min(reach + 1, limit - reach)
        yield step
        reach += step


def shift_fill(x, sign, max_tries=100):
    """Propagate the nearest nonnegative value up to the original search limit."""
    y = x
    for step in _steps(max_tries):
        if step >= y.shape[-1]:
            y = y.clamp_min(0)
            break
        if sign > 0:
            neighbor = F.pad(y[..., step:], (0, step))
        else:
            neighbor = F.pad(y[..., :-step], (step, 0))
        y = torch.where(y < 0, neighbor, y)
    return x.copy_(y)


def fix_layered_holes(side_image, index_image, sign, max_tries=100):
    """Each single-column pass is a directional min or max over two neighbors."""
    y = index_image
    for step in _steps(min(max_tries, y.shape[-1] - 1)):
        z = y.clone()
        if sign > 0:
            torch.minimum(y[..., :-step], y[..., step:], out=z[..., :-step])
        else:
            torch.maximum(y[..., step:], y[..., :-step], out=z[..., step:])
        y = z
    side_image.masked_fill_(y != index_image, -2)
    index_image.copy_(y)


def ordered_index_copy(c, src_index, dest_index, index_order, undefined_value=-1):
    """Gather the last writer per destination without variable-size GPU reads."""
    batch, channels, height, width = c.shape
    positions = torch.arange(index_order.numel(), device=c.device)
    best = torch.full_like(positions, -1)
    best.scatter_reduce_(0, dest_index.index_select(0, index_order), positions, reduce="amax")
    ordered = index_order.index_select(0, best.clamp_min(0))
    indices = src_index.index_select(0, ordered)
    data = c.permute(0, 2, 3, 1).reshape(-1, channels).index_select(0, indices)
    out = torch.where((best >= 0)[:, None], data, undefined_value)
    return out.view(batch, height, width, channels).permute(0, 3, 1, 2)


@contextmanager
def accelerate(enabled):
    if not enabled:
        yield
        return
    import iw3.forward_warp as fw

    fill, holes, copy = fw.shift_fill, fw.fix_layered_holes, fw.ordered_index_copy

    def directional(x, sign, flip_sign=False, max_tries=100):
        if flip_sign:
            return fill(x, sign, flip_sign, max_tries)
        return shift_fill(x, sign, max_tries)

    try:
        fw.shift_fill = directional
        fw.fix_layered_holes = fix_layered_holes
        fw.ordered_index_copy = ordered_index_copy
        yield
    finally:
        fw.shift_fill, fw.fix_layered_holes, fw.ordered_index_copy = fill, holes, copy
