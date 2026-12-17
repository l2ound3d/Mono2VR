"""Cleaner mask for ``forward_inpaint``.

iw3 dilates the disocclusion hole, then composites the fill with a hard edge.
This module keeps that dilation (the ``outer_dilation`` iw3 already applies)
and blends the fill back over the warped frame with a short soft edge.

The nunif tree is not modified. The blend is installed by wrapping
``_inpaint_single`` on iw3's inpaint base classes, which both the 5 second
preview and a full convert call.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_FEATHER = 0
_DILATION = 0
_INSTALLED = False


def dilate_outer_mask(mask: torch.Tensor, pixels: int) -> torch.Tensor:
    """Expand a disocclusion mask horizontally, the way iw3's outer dilation does.

    A hit grows toward larger x by ``pixels``. ``pixels`` of 0 leaves the mask
    unchanged. The result is float ``NCHW`` with a single channel.
    """
    hole = _as_nchw_mask(mask).to(dtype=torch.float32)
    if pixels <= 0:
        return hole
    padded = F.pad(hole, (pixels, 0, 0, 0), mode="constant", value=0)
    return F.max_pool2d(padded, kernel_size=(1, pixels + 1), stride=1)


def feather_alpha(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Alpha that is 1 inside the hole and falls off across ``radius`` pixels.

    ``max(hole, blur(hole))`` restores the interior that a blur would darken,
    so the soft band sits outside the hole. ``radius`` of 0 is the hard hole.
    """
    hole = (_as_nchw_mask(mask) > 0).to(dtype=torch.float32)
    if radius <= 0:
        return hole
    blurred = _gaussian_blur(hole, radius)
    return torch.maximum(hole, blurred).clamp(0, 1)


def apply_cleaner_mask(
    warped: torch.Tensor,
    inpainted: torch.Tensor,
    mask: torch.Tensor,
    dilation: int,
    feather: int,
    inplace: bool = False,
) -> torch.Tensor:
    """Blend ``inpainted`` over ``warped`` with the cleaner mask.

    ``dilation`` 0 and ``feather`` 0 return ``inpainted`` unchanged. A positive
    dilation expands the hole first. A positive feather softens the boundary
    outward. Feather 0 with a positive dilation is a hard expanded hole.
    """
    dilation = int(dilation)
    feather = int(feather)
    if dilation <= 0 and feather <= 0:
        return inpainted
    if dilation > 0:
        expanded = dilate_outer_mask(mask, dilation)
    else:
        expanded = _as_nchw_mask(mask)
    alpha = feather_alpha(expanded, feather)
    return _blend(warped, inpainted, alpha, inplace=inplace)


def configure_cleaner_mask(dilation: int, feather: int) -> None:
    """Apply these mask settings on the next ``forward_inpaint`` pass.

    Zero disables that half. The iw3 wrap is installed only when one of them
    is on, and importing iw3 is deferred until then.
    """
    global _DILATION, _FEATHER
    _DILATION = max(0, int(dilation))
    _FEATHER = max(0, int(feather))
    if _DILATION > 0 or _FEATHER > 0:
        _install_cleaner_hook()


def set_forward_inpaint_feather(pixels: int) -> None:
    """Use this feather on the next ``forward_inpaint`` pass. 0 disables it."""
    global _FEATHER
    _FEATHER = max(0, int(pixels))
    if _FEATHER > 0:
        _install_cleaner_hook()


def _install_cleaner_hook() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from iw3.base_inpaint import BaseImageInpaint, BaseInpaint, BaseVideoInpaint

    _patch_inpaint_single(BaseImageInpaint)
    _patch_inpaint_single(BaseVideoInpaint)
    # iw3's video flush omits outer_dilation, so the tail of a clip would
    # otherwise be filled with a hard undilated hole. Same wrap for preview.
    _patch_flush(BaseInpaint)
    _INSTALLED = True


def _patch_inpaint_single(cls) -> None:
    original = cls._inpaint_single

    def _inpaint_single(self, eye, mask, is_left, inner_dilation=0, outer_dilation=0, base_width=None):
        feather = _FEATHER
        model = getattr(self, "model", None)
        if feather <= 0 or model is None:
            return original(
                self,
                eye,
                mask,
                is_left,
                inner_dilation,
                outer_dilation,
                base_width,
            )
        real_infer = model.infer

        def infer(x, hole, *args, **kwargs):
            painted = real_infer(x, hole, *args, **kwargs)
            return apply_cleaner_mask(x, painted, hole, dilation=0, feather=feather, inplace=True)

        model.infer = infer
        try:
            return original(
                self,
                eye,
                mask,
                is_left,
                inner_dilation,
                outer_dilation,
                base_width,
            )
        finally:
            model.infer = real_infer

    cls._inpaint_single = _inpaint_single


def _patch_flush(cls) -> None:
    original = cls.flush

    def flush(self, inner_dilation=0, outer_dilation=0, enable_amp=True):
        if outer_dilation == 0 and _DILATION > 0:
            outer_dilation = _DILATION
        return original(
            self,
            inner_dilation=inner_dilation,
            outer_dilation=outer_dilation,
            enable_amp=enable_amp,
        )

    cls.flush = flush


def _as_nchw_mask(mask: torch.Tensor) -> torch.Tensor:
    if mask.ndim == 2:
        mask = mask[None, None]
    elif mask.ndim == 3:
        mask = mask[:, None]
    elif mask.ndim != 4:
        raise ValueError(f"A mask must be HW, NHW, or NCHW, not shape {tuple(mask.shape)}.")
    if mask.shape[1] != 1:
        mask = mask.amax(dim=1, keepdim=True)
    return mask


def _as_nchw_image(image: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if image.ndim == 3:
        return image[None], True
    if image.ndim != 4:
        raise ValueError(f"A frame must be CHW or NCHW, not shape {tuple(image.shape)}.")
    return image, False


def _gaussian_blur(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Separable Gaussian whose support is exactly ``radius`` pixels."""
    kernel = _gaussian_kernel(radius, mask.device)
    channels = mask.shape[1]
    width = kernel.numel()
    horizontal = kernel.view(1, 1, 1, width).repeat(channels, 1, 1, 1)
    vertical = kernel.view(1, 1, width, 1).repeat(channels, 1, 1, 1)
    blurred = F.pad(mask, (radius, radius, 0, 0), mode="replicate")
    blurred = F.conv2d(blurred, horizontal, groups=channels)
    blurred = F.pad(blurred, (0, 0, radius, radius), mode="replicate")
    return F.conv2d(blurred, vertical, groups=channels)


def _gaussian_kernel(radius: int, device: torch.device) -> torch.Tensor:
    sigma = max(radius / 2.0, 0.5)
    coords = torch.arange(radius * 2 + 1, device=device, dtype=torch.float32) - radius
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    return kernel / kernel.sum()


def _blend(warped: torch.Tensor, inpainted: torch.Tensor, alpha: torch.Tensor, inplace: bool) -> torch.Tensor:
    image, squeezed = _as_nchw_image(inpainted)
    source, _ = _as_nchw_image(warped)
    if source.shape != image.shape:
        raise ValueError(
            f"Warped shape {tuple(source.shape)} does not match inpainted shape {tuple(image.shape)}."
        )
    weight = _as_nchw_mask(alpha).to(dtype=image.dtype, device=image.device)
    if weight.shape[0] not in (1, image.shape[0]) or weight.shape[-2:] != image.shape[-2:]:
        raise ValueError(f"Alpha shape {tuple(weight.shape)} does not match frame shape {tuple(image.shape)}.")
    # out = warped + (inpainted - warped) * alpha. In place when the fill does
    # not alias the warped frame, so the blend does not keep a second copy.
    if inplace and image.data_ptr() == source.data_ptr():
        inplace = False
    if inplace:
        image.sub_(source).mul_(weight).add_(source)
        out = image
    else:
        out = image.sub(source).mul_(weight).add_(source)
    out.clamp_(0, 1)
    if squeezed:
        return out[0]
    return out
