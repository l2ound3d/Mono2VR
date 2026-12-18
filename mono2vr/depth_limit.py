"""Cap the image Depth Pro 2 sees. The warp still uses the full frame.

Meters from Depth Pro 2 are ``Z = f_px / (width * inverse_depth)`` for the image
that was inferred. A uniform downscale multiplies both ``f_px`` and ``width``
by the same factor, so the inverse depth is unchanged and the meters match the
full frame once the focal length is put back in full-frame pixels.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("mono2vr")


def inference_size(height: int, width: int, max_height: int | None) -> tuple[int, int] | None:
    """``(height, width)`` to give Depth Pro 2, or None when the frame stays as it is.

    ``max_height`` of None or 0 leaves the frame at its source size. The width
    stays even because Depth Pro 2 pads to its input multiple internally.
    """
    if max_height is None or max_height <= 0 or height <= 0 or width <= 0:
        return None
    if height <= max_height:
        return None
    limited = int(max_height)
    even_width = max(2, int(round(width * (limited / height) / 2)) * 2)
    if limited == height and even_width == width:
        return None
    return limited, even_width


def full_focal_px(focal_px: float, full_width: int, infer_width: int) -> float:
    """Focal length in pixels of the full frame, from the image Depth Pro 2 saw."""
    if infer_width <= 0 or full_width <= 0:
        raise ValueError("Frame width must be positive.")
    return float(focal_px) * float(full_width) / float(infer_width)


def inference_focal_px(focal_px: float, full_width: int, infer_width: int) -> float:
    """Focal length in pixels of the downscaled image, from the full frame."""
    if infer_width <= 0 or full_width <= 0:
        raise ValueError("Frame width must be positive.")
    return float(focal_px) * float(infer_width) / float(full_width)


def predict_depth_clip(model, frames: list, normalize) -> list:
    """Run one Depth Pro 2 clip and return inverse depth at the source size.

    ``model`` is the ``DepthPro2Model``. Frames taller than the cap are
    downscaled only for ``model.nn.infer``. The stored focal length stays in
    full-frame pixels, and the inverse depth is bilinearly upsampled before
    it is returned.
    """
    import torch

    if model.nn is None and getattr(model, "_trt_runner", None) is None:
        raise RuntimeError("Depth Pro 2 is not loaded yet.")
    source_h = int(frames[0].shape[-2])
    source_w = int(frames[0].shape[-1])
    capped = inference_size(source_h, source_w, model._depth_max_height)
    if capped is None:
        infer_h, infer_w = source_h, source_w
        prepared = frames
    else:
        infer_h, infer_w = capped
        prepared = [_resize_chw(frame, infer_h, infer_w) for frame in frames]
        key = (source_w, source_h, infer_w, infer_h)
        if key not in model._logged_caps:
            logger.info(
                "Depth Pro 2 capped at %dx%d (source %dx%d)",
                infer_w,
                infer_h,
                source_w,
                source_h,
            )
            model._logged_caps.add(key)
    batch = torch.stack([normalize(frame.to(model.device)) for frame in prepared])
    inverse = _predict_inverse_trt_or_none(model, batch, source_w, infer_h, infer_w)
    if inverse is None:
        if model.nn is None and hasattr(model, "_ensure_pytorch_model"):
            model._ensure_pytorch_model()
        if model._locked_focal is None:
            result = model.nn.infer(batch)
            focal = result.get("focallength_px")
            if focal is None:
                from mono2vr.disparity import focal_px_from_fov

                estimated = float(focal_px_from_fov(infer_w, model._fov_deg))
            else:
                estimated = float(focal.detach().float().cpu())
            # The estimate belongs to the image the network saw. Baseline math
            # uses the full frame width, so the stored focal is scaled to match.
            model._locked_focal = full_focal_px(estimated, source_w, infer_w)
            if model._settings is not None and model._user_focal is None:
                model._settings.focal_px = model._locked_focal
        else:
            result = model.nn.infer(batch, f_px=inference_focal_px(model._locked_focal, source_w, infer_w))
        inverse = result["inverse_depth"].clamp_min(1e-8)
    if capped is not None:
        inverse = _upsample_maps(inverse, source_h, source_w)
    return [inverse[index] for index in range(inverse.shape[0])]


def pack_meters(model, inverses: list):
    """Inverse depth at the source size to meters, using the full-frame focal length."""
    import torch

    if not inverses:
        return None
    if model._locked_focal is None:
        from mono2vr.disparity import focal_px_from_fov

        width = int(inverses[0].shape[-1])
        model._locked_focal = float(focal_px_from_fov(width, model._fov_deg))
    meters = []
    for inverse in inverses:
        inverse = inverse.clamp_min(1e-8)
        depth = float(model._locked_focal) / (float(inverse.shape[-1]) * inverse)
        if not model._emit_positive:
            depth = -depth
        if depth.ndim == 2:
            depth = depth.unsqueeze(0)
        meters.append(depth)
    batch = torch.stack(meters)
    if batch.shape[0] == 1:
        return batch[0]
    return batch


def _resize_chw(frame, height: int, width: int):
    import torch.nn.functional as F

    image = frame.detach().float().unsqueeze(0)
    scaled = F.interpolate(image, size=(height, width), mode="bilinear", align_corners=False)
    return scaled[0]


def _upsample_maps(maps, height: int, width: int):
    """Bilinear upsample ``(T, H, W)`` inverse depth to the source frame."""
    import torch.nn.functional as F

    scaled = F.interpolate(maps.float().unsqueeze(1), size=(height, width), mode="bilinear", align_corners=False)
    return scaled[:, 0]


def _predict_inverse_trt_or_none(model, batch, source_w: int, infer_h: int, infer_w: int):
    """Run Depth Pro 2 through TensorRT when enabled, or return None for PyTorch."""
    trt_mode = getattr(model, "_tensorrt", "off")
    if trt_mode == "off" or getattr(model, "_trt_failed", False):
        return None
    if not hasattr(model, "get_trt_runner"):
        return None

    from mono2vr.trt import resolve_tensorrt_mode

    if not resolve_tensorrt_mode(trt_mode, device=model.device):
        return None

    import torch.nn.functional as F
    from depth_pro_2.model import INPUT_MULTIPLE

    try:
        if model._locked_focal is None:
            estimated = model.estimate_focal_px(batch) if hasattr(model, "estimate_focal_px") else None
            if estimated is None:
                from mono2vr.disparity import focal_px_from_fov

                estimated = float(focal_px_from_fov(infer_w, model._fov_deg))
            model._locked_focal = full_focal_px(estimated, source_w, infer_w)
            if model._settings is not None and model._user_focal is None:
                model._settings.focal_px = model._locked_focal

        pad_h = -infer_h % INPUT_MULTIPLE
        pad_w = -infer_w % INPUT_MULTIPLE
        h_pad = infer_h + pad_h
        w_pad = infer_w + pad_w
        x_pad = F.pad(batch, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else batch
        clip_t = int(getattr(getattr(model, "_blender", None), "window", batch.shape[0]))
        runner = model.get_trt_runner(
            clip_t=clip_t,
            infer_h=infer_h,
            infer_w=infer_w,
            h_pad=h_pad,
            w_pad=w_pad,
        )
        raw = runner.infer_padded(x_pad)
        return raw[:, 0, :infer_h, :infer_w].clamp_min(1e-8)
    except Exception as exc:
        if trt_mode == "on":
            raise
        logger.warning("TensorRT Depth Pro 2 failed (%s); falling back to PyTorch.", exc)
        model._trt_failed = True
        return None
