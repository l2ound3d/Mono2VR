"""TensorRT 11.5 engine cache and runtime for Depth Pro 2 and video infill.

Static per-resolution engines are compiled once on first use and cached under
``<local_root>/cache/trt/`` (never on the Windows system drive).

Depth Pro 2 uses a hybrid precision graph verified on TensorRT 11.5:
  BF16 ViT encoder -> FP16 reassemble + DPTDecoder -> FP32 head.
Pure FP16 overflows to NaN in the ViT encoder, and pure BF16 fails on
ConvTranspose2d in TRT 11.5; the hybrid graph matches PyTorch closely with
zero NaNs and ~1.75x-2.15x speedup.

``light_video_inpaint_v1`` uses an FP16 static engine on a dedicated CUDA
stream. Tiled inference can differ slightly from the full-frame result.
"""

from __future__ import annotations

import copy
import gc
import logging
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Callable

from mono2vr.paths import SystemDriveError, apply_local_env, is_system_drive, local_root

logger = logging.getLogger("mono2vr")

TENSORRT_MODES = ("auto", "on", "off")
DEFAULT_TENSORRT = "auto"

_DP2_PRECISION_TAG = "bf16_fp16_fp32"
_INPAINT_PRECISION_TAG = "fp16"

_WARNED_UNAVAILABLE = False
_TRT_LOGGER = None


def _get_trt_logger():
    global _TRT_LOGGER
    if _TRT_LOGGER is None:
        import tensorrt as trt

        _TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    return _TRT_LOGGER

StatusCallback = Callable[[str], None]


def _slug(text: str, max_len: int = 40) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    if not cleaned:
        return "unknown"
    return cleaned[:max_len].rstrip("_") or "unknown"


def trt_version() -> str | None:
    """Return installed TensorRT version string, or None when unavailable."""
    try:
        import tensorrt as trt
    except Exception:
        return None
    return str(getattr(trt, "__version__", "unknown"))


def trt_available() -> bool:
    """True when TensorRT is importable and CUDA is available in PyTorch."""
    if trt_version() is None:
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def gpu_tag(device_index: int = 0) -> str:
    """Short, filesystem-safe GPU identifier including SM capability and name."""
    try:
        import torch

        if not torch.cuda.is_available():
            return "cpu"
        major, minor = torch.cuda.get_device_capability(device_index)
        name = torch.cuda.get_device_name(device_index)
        # Compact common NVIDIA prefix so filenames stay tidy.
        compact = re.sub(r"^nvidia\s+(geforce\s+)?", "", name, flags=re.IGNORECASE)
        return f"sm{major}{minor}_{_slug(compact, max_len=28)}"
    except Exception:
        return "gpu"


def trt_cache_dir(root: Path | None = None) -> Path:
    """Folder holding compiled TensorRT ``.engine`` files under ``.local/cache/trt``."""
    if root is None:
        apply_local_env()
        base = local_root()
    else:
        base = Path(root)
    folder = base / "cache" / "trt"
    if is_system_drive(base) or is_system_drive(folder):
        raise SystemDriveError(
            "Mono2VR will not store TensorRT engines on the Windows system drive. "
            "Set MONO2VR_LOCAL to a folder on another drive."
        )
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _onnx_temp_root(root: Path | None = None) -> Path:
    base = local_root() if root is None else Path(root)
    folder = base / "tmp" / "trt_onnx"
    if is_system_drive(base) or is_system_drive(folder):
        raise SystemDriveError(
            "Mono2VR will not write temporary ONNX exports on the Windows system drive."
        )
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def engine_cache_key(
    model_id: str,
    precision_tag: str,
    batch_or_t: int,
    h_pad: int,
    w_pad: int,
    trt_ver: str | None = None,
    gpu: str | None = None,
) -> str:
    """Deterministic cache key for a static TensorRT engine."""
    ver = trt_ver if trt_ver is not None else (trt_version() or "notrt")
    gpu_id = gpu if gpu is not None else gpu_tag()
    return (
        f"{_slug(model_id)}__{_slug(precision_tag)}"
        f"__b{int(batch_or_t)}_h{int(h_pad)}_w{int(w_pad)}"
        f"__trt{_slug(ver)}__{_slug(gpu_id)}"
    )


def engine_cache_path(
    model_id: str,
    precision_tag: str,
    batch_or_t: int,
    h_pad: int,
    w_pad: int,
    *,
    root: Path | None = None,
    trt_ver: str | None = None,
    gpu: str | None = None,
) -> Path:
    """Full path to the cached ``.engine`` file for the given static shape."""
    key = engine_cache_key(
        model_id=model_id,
        precision_tag=precision_tag,
        batch_or_t=batch_or_t,
        h_pad=h_pad,
        w_pad=w_pad,
        trt_ver=trt_ver,
        gpu=gpu,
    )
    return trt_cache_dir(root) / f"{key}.engine"


def validate_tensorrt_mode(mode: str | None) -> str:
    normalized = DEFAULT_TENSORRT if mode is None else str(mode).strip().lower()
    if normalized not in TENSORRT_MODES:
        raise ValueError(
            f"TensorRT mode must be one of {', '.join(TENSORRT_MODES)}, got {mode!r}."
        )
    return normalized


def resolve_tensorrt_mode(mode: str | None, device=None) -> bool:
    """Return True if TensorRT should be used for this run.

    ``auto`` enables TensorRT when ``tensorrt`` is importable and CUDA is active,
    otherwise falls back to PyTorch. ``on`` raises if TensorRT or CUDA is missing.
    ``off`` always returns False.
    """
    global _WARNED_UNAVAILABLE
    normalized = validate_tensorrt_mode(mode)
    if normalized == "off":
        return False

    is_cpu = False
    if device is not None:
        dev_str = str(device).lower()
        is_cpu = dev_str == "cpu" or dev_str.startswith("cpu:")

    if is_cpu:
        if normalized == "on":
            raise RuntimeError("TensorRT requires a CUDA GPU, but the job is targeting CPU.")
        return False

    ver = trt_version()
    if ver is None:
        if normalized == "on":
            raise RuntimeError(
                "TensorRT was requested (--tensorrt on) but 'tensorrt' is not installed in this environment. "
                "Install tensorrt-cu12, onnx, and onnxscript or pass --tensorrt off."
            )
        if not _WARNED_UNAVAILABLE:
            logger.info("TensorRT is not installed; using PyTorch.")
            _WARNED_UNAVAILABLE = True
        return False

    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
    except Exception:
        cuda_ok = False

    if not cuda_ok:
        if normalized == "on":
            raise RuntimeError("TensorRT was requested (--tensorrt on) but CUDA is not available.")
        return False

    return True


def _device_index(device) -> int:
    if device is None:
        return 0
    idx = getattr(device, "index", None)
    return 0 if idx is None else int(idx)


def _workspace_limit_bytes(default_gib: int = 10) -> int:
    try:
        import torch

        free_b, _total_b = torch.cuda.mem_get_info()
        # Leave at least 2 GiB headroom so the builder does not OOM on smaller cards.
        headroom = max(0, int(free_b) - (2 << 30))
        return min(default_gib << 30, headroom)
    except Exception:
        return min(default_gib, 4) << 30


def _write_engine_atomic(engine_path: Path, serialized) -> None:
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = engine_path.with_name(f"{engine_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp_path.open("wb") as handle:
            handle.write(serialized)
        tmp_path.replace(engine_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _build_engine_from_onnx(
    onnx_path: Path,
    engine_path: Path,
    *,
    workspace_gib: int = 10,
) -> float:
    import tensorrt as trt

    trt_logger = _get_trt_logger()
    builder = trt.Builder(trt_logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, trt_logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("TensorRT ONNX parse failed: " + "; ".join(errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, _workspace_limit_bytes(workspace_gib))

    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    elapsed = time.perf_counter() - t0
    if serialized is None:
        raise RuntimeError(f"TensorRT failed to build serialized engine for {engine_path.name}.")

    _write_engine_atomic(engine_path, serialized)
    del serialized, config, parser, network, builder
    gc.collect()
    return elapsed


class _DP2HybridWrapper:
    """Factory wrapper producing the TRT 11.5 hybrid-precision nn.Module for Depth Pro 2."""

    @staticmethod
    def create(model_nn):
        import torch
        import torch.nn as nn

        class DP2HybridModule(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.encoder = m.encoder.to(torch.bfloat16)
                self.encoder.reassemble = self.encoder.reassemble.to(torch.float16)
                self.decoder = m.decoder.to(torch.float16)
                self.head = m.head.to(torch.float32)

            def forward(self, x):
                features, grid_size = self.encoder.encode(x, None)
                features_fp16 = [f.to(torch.float16) for f in features]
                inv = []
                for frame in range(x.shape[0]):
                    tokens = [f[frame : frame + 1] for f in features_fp16]
                    decoded = self.decoder(self.encoder.reassemble_tokens(tokens, grid_size))
                    inv.append(self.head(decoded.float()))
                return torch.cat(inv, dim=0)

        return DP2HybridModule(model_nn).eval()


class DepthPro2TRTRunner:
    """Runs a compiled static TensorRT 11.5 engine for Depth Pro 2."""

    def __init__(
        self,
        engine_path: Path,
        *,
        clip_t: int,
        h_pad: int,
        w_pad: int,
        device,
    ):
        import tensorrt as trt
        import torch

        self.engine_path = Path(engine_path)
        self.clip_t = int(clip_t)
        self.h_pad = int(h_pad)
        self.w_pad = int(w_pad)
        self.device = torch.device(device)
        self._trt_logger = _get_trt_logger()
        self._runtime = trt.Runtime(self._trt_logger)
        with self.engine_path.open("rb") as handle:
            self._engine = self._runtime.deserialize_cuda_engine(handle.read())
        if self._engine is None:
            raise RuntimeError(f"Could not deserialize TensorRT engine {self.engine_path}")
        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError(f"Could not create TensorRT execution context for {self.engine_path}")
        self._stream = torch.cuda.Stream(device=self.device)
        self._out_buf = torch.empty(
            (self.clip_t, 1, self.h_pad, self.w_pad),
            dtype=torch.float32,
            device=self.device,
        )

    def _execute_full_clip(self, x_bf16):
        import torch

        cur = torch.cuda.current_stream(self.device)
        self._stream.wait_stream(cur)
        with torch.cuda.stream(self._stream):
            self._context.set_tensor_address("x", int(x_bf16.data_ptr()))
            self._context.set_tensor_address("inverse_depth", int(self._out_buf.data_ptr()))
            ok = self._context.execute_async_v3(int(self._stream.cuda_stream))
            if not ok:
                raise RuntimeError("TensorRT execute_async_v3 failed for Depth Pro 2.")
            out = self._out_buf.clone()
        cur.wait_stream(self._stream)
        return out

    def infer_padded(self, x_padded):
        """Run inverse depth on ``(T, 3, H_pad, W_pad)`` CUDA tensor.

        Trailing partial clips (``T < clip_t``) are padded with repeat-last-frame
        to ``clip_t`` and sliced back to ``T`` so only one static engine is needed.
        """
        import torch

        t_frames = int(x_padded.shape[0])
        if t_frames == self.clip_t:
            x_bf16 = x_padded.to(device=self.device, dtype=torch.bfloat16).contiguous()
            return self._execute_full_clip(x_bf16)

        if t_frames < self.clip_t:
            pad_t = self.clip_t - t_frames
            tail = x_padded[-1:].expand(pad_t, -1, -1, -1)
            padded = torch.cat([x_padded, tail], dim=0)
            x_bf16 = padded.to(device=self.device, dtype=torch.bfloat16).contiguous()
            return self._execute_full_clip(x_bf16)[:t_frames]

        # Longer than clip_t: process in chunks of clip_t.
        chunks = []
        for start in range(0, t_frames, self.clip_t):
            chunk = x_padded[start : start + self.clip_t]
            chunks.append(self.infer_padded(chunk))
        return torch.cat(chunks, dim=0)

    def close(self) -> None:
        self._out_buf = None
        self._context = None
        self._engine = None
        self._runtime = None


def build_or_load_dp2_runner(
    *,
    preset: str,
    model_nn,
    clip_t: int,
    infer_h: int,
    infer_w: int,
    h_pad: int,
    w_pad: int,
    device,
    release_model_cb: Callable[[], None] | None = None,
    status_callback: StatusCallback | None = None,
    root: Path | None = None,
) -> DepthPro2TRTRunner:
    """Load a cached Depth Pro 2 TRT engine, or export & build it once."""
    import torch

    dev = torch.device(device)
    gpu_id = gpu_tag(_device_index(dev))
    engine_path = engine_cache_path(
        model_id=preset,
        precision_tag=_DP2_PRECISION_TAG,
        batch_or_t=clip_t,
        h_pad=h_pad,
        w_pad=w_pad,
        root=root,
        gpu=gpu_id,
    )

    if engine_path.is_file() and engine_path.stat().st_size > 0:
        logger.info("Loaded cached TensorRT engine: %s", engine_path.name)
        if release_model_cb is not None:
            release_model_cb()
        gc.collect()
        torch.cuda.empty_cache()
        try:
            return DepthPro2TRTRunner(engine_path, clip_t=clip_t, h_pad=h_pad, w_pad=w_pad, device=dev)
        except Exception as exc:
            logger.warning("Cached TensorRT engine %s failed to load (%s); rebuilding.", engine_path.name, exc)
            engine_path.unlink(missing_ok=True)
            if model_nn is None:
                raise

    if model_nn is None:
        raise RuntimeError("PyTorch Depth Pro 2 model is required to build a new TensorRT engine.")

    msg = f"Compiling TensorRT engine for {infer_w}×{infer_h} (one-time)..."
    logger.info(msg)
    if status_callback is not None:
        status_callback(msg)

    tmp_dir = _onnx_temp_root(root) / f"dp2_{_slug(preset)}_{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = tmp_dir / f"{_slug(preset)}.onnx"
    try:
        t_exp0 = time.perf_counter()
        wrap = _DP2HybridWrapper.create(model_nn).to(dev)
        dummy = torch.zeros((clip_t, 3, h_pad, w_pad), dtype=torch.bfloat16, device=dev)
        with torch.no_grad():
            torch.onnx.export(
                wrap,
                (dummy,),
                str(onnx_path),
                input_names=["x"],
                output_names=["inverse_depth"],
                opset_version=18,
                dynamo=False,
            )
        t_exp = time.perf_counter() - t_exp0
        logger.info("Exported Depth Pro 2 ONNX in %.1fs; building TensorRT 11.5 engine...", t_exp)
        del wrap, dummy
        if release_model_cb is not None:
            release_model_cb()
        gc.collect()
        torch.cuda.empty_cache()

        t_build = _build_engine_from_onnx(onnx_path, engine_path, workspace_gib=10)
        size_mb = engine_path.stat().st_size / (1024 * 1024)
        logger.info(
            "Built TensorRT engine %s (%.1f MB) in %.1fs.",
            engine_path.name,
            size_mb,
            t_build,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        gc.collect()
        torch.cuda.empty_cache()

    return DepthPro2TRTRunner(engine_path, clip_t=clip_t, h_pad=h_pad, w_pad=w_pad, device=dev)


class InpaintTRTRunner:
    """Runs a compiled static FP16 TensorRT 11.5 engine for ``light_video_inpaint_v1``."""

    def __init__(
        self,
        engine_path: Path,
        *,
        batch_size: int,
        h_pad: int,
        w_pad: int,
        device,
    ):
        import tensorrt as trt
        import torch

        self.engine_path = Path(engine_path)
        self.batch_size = int(batch_size)
        self.h_pad = int(h_pad)
        self.w_pad = int(w_pad)
        self.device = torch.device(device)
        self._trt_logger = _get_trt_logger()
        self._runtime = trt.Runtime(self._trt_logger)
        with self.engine_path.open("rb") as handle:
            self._engine = self._runtime.deserialize_cuda_engine(handle.read())
        if self._engine is None:
            raise RuntimeError(f"Could not deserialize TensorRT infill engine {self.engine_path}")
        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError(f"Could not create TensorRT infill context for {self.engine_path}")
        self._stream = torch.cuda.Stream(device=self.device)
        self._out_buf = torch.empty(
            (self.batch_size, 3, self.h_pad, self.w_pad),
            dtype=torch.float16,
            device=self.device,
        )

    def _execute_full_batch(self, x_fp16, mask_fp16):
        import torch

        cur = torch.cuda.current_stream(self.device)
        self._stream.wait_stream(cur)
        with torch.cuda.stream(self._stream):
            self._context.set_tensor_address("x", int(x_fp16.data_ptr()))
            self._context.set_tensor_address("mask", int(mask_fp16.data_ptr()))
            self._context.set_tensor_address("out", int(self._out_buf.data_ptr()))
            ok = self._context.execute_async_v3(int(self._stream.cuda_stream))
            if not ok:
                raise RuntimeError("TensorRT execute_async_v3 failed for light_video_inpaint_v1.")
            out = self._out_buf.clone()
        cur.wait_stream(self._stream)
        return out

    def infer(self, x, mask):
        import torch

        b = int(x.shape[0])
        if b == self.batch_size:
            x16 = x.to(device=self.device, dtype=torch.float16).contiguous()
            m16 = mask.to(device=self.device, dtype=torch.float16).contiguous()
            return self._execute_full_batch(x16, m16)

        if b < self.batch_size:
            pad_b = self.batch_size - b
            x_pad = torch.cat([x, x[-1:].expand(pad_b, -1, -1, -1)], dim=0)
            m_pad = torch.cat([mask, mask[-1:].expand(pad_b, -1, -1, -1)], dim=0)
            x16 = x_pad.to(device=self.device, dtype=torch.float16).contiguous()
            m16 = m_pad.to(device=self.device, dtype=torch.float16).contiguous()
            return self._execute_full_batch(x16, m16)[:b]

        chunks = []
        for start in range(0, b, self.batch_size):
            chunks.append(self.infer(x[start : start + self.batch_size], mask[start : start + self.batch_size]))
        return torch.cat(chunks, dim=0)

    def close(self) -> None:
        self._out_buf = None
        self._context = None
        self._engine = None
        self._runtime = None


def build_or_load_inpaint_runner(
    *,
    model_nn,
    batch_size: int,
    h_pad: int,
    w_pad: int,
    device,
    status_callback: StatusCallback | None = None,
    root: Path | None = None,
) -> InpaintTRTRunner:
    """Load or build the FP16 static TensorRT engine for ``light_video_inpaint_v1``."""
    import torch
    import torch.nn as nn

    dev = torch.device(device)
    gpu_id = gpu_tag(_device_index(dev))
    engine_path = engine_cache_path(
        model_id="light_video_inpaint_v1",
        precision_tag=_INPAINT_PRECISION_TAG,
        batch_or_t=batch_size,
        h_pad=h_pad,
        w_pad=w_pad,
        root=root,
        gpu=gpu_id,
    )

    if engine_path.is_file() and engine_path.stat().st_size > 0:
        logger.info("Loaded cached TensorRT infill engine: %s", engine_path.name)
        try:
            return InpaintTRTRunner(engine_path, batch_size=batch_size, h_pad=h_pad, w_pad=w_pad, device=dev)
        except Exception as exc:
            logger.warning("Cached TensorRT infill engine %s failed to load (%s); rebuilding.", engine_path.name, exc)
            engine_path.unlink(missing_ok=True)

    msg = f"Compiling TensorRT infill engine for {w_pad}×{h_pad} (one-time)..."
    logger.info(msg)
    if status_callback is not None:
        status_callback(msg)

    class _InpaintCore(nn.Module):
        def __init__(self, m, mb):
            super().__init__()
            self.m = m
            self.mb = int(mb)

        def forward(self, x, mask):
            return self.m._forward_orig(x, mask, micro_batch_size=self.mb)

    tmp_dir = _onnx_temp_root(root) / f"inpaint_v1_{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = tmp_dir / "light_video_inpaint_v1.onnx"
    try:
        model_copy = copy.deepcopy(model_nn).eval().to(device=dev, dtype=torch.float16)
        core = _InpaintCore(model_copy, batch_size).eval().to(dev)
        dummy_x = torch.zeros((batch_size, 3, h_pad, w_pad), dtype=torch.float16, device=dev)
        dummy_m = torch.zeros((batch_size, 1, h_pad, w_pad), dtype=torch.float16, device=dev)
        with torch.no_grad():
            torch.onnx.export(
                core,
                (dummy_x, dummy_m),
                str(onnx_path),
                input_names=["x", "mask"],
                output_names=["out"],
                opset_version=18,
                dynamo=False,
            )
        del core, model_copy, dummy_x, dummy_m
        gc.collect()
        torch.cuda.empty_cache()

        with torch.cuda.device(dev):
            t_build = _build_engine_from_onnx(onnx_path, engine_path, workspace_gib=8)
        size_mb = engine_path.stat().st_size / (1024 * 1024)
        logger.info(
            "Built TensorRT infill engine %s (%.1f MB) in %.1fs.",
            engine_path.name,
            size_mb,
            t_build,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        gc.collect()
        torch.cuda.empty_cache()

    return InpaintTRTRunner(engine_path, batch_size=batch_size, h_pad=h_pad, w_pad=w_pad, device=dev)


# ---- Hook for iw3's LightVideoInpaintV1 without modifying third_party/nunif ----

_INPAINT_TRT_MODE: str = "off"
_INPAINT_STATUS_CB: StatusCallback | None = None
_INPAINT_HOOK_INSTALLED: bool = False
_INPAINT_RUNNERS: dict[tuple[int, int, int, int], InpaintTRTRunner] = {}
_INPAINT_FAILED_KEYS: set[tuple[int, int, int, int]] = set()


def configure_inpaint_trt(mode: str, status_callback: StatusCallback | None = None) -> None:
    """Configure TensorRT acceleration for iw3's ``light_video_inpaint_v1``."""
    global _INPAINT_TRT_MODE, _INPAINT_STATUS_CB
    normalized = validate_tensorrt_mode(mode)
    _INPAINT_TRT_MODE = normalized
    _INPAINT_STATUS_CB = status_callback
    if normalized != "off":
        _install_inpaint_trt_hook()


# Padded (height, width) -> engine shape. Keep all 12 frames in each tile.
# At 1440p a full-height tile avoids a horizontal join and redundant work.
_INPAINT_TILES = {
    (1472, 2624): (1472, 1472),
    (2176, 3904): (1216, 2112),
}


def _infer_tiles(runner, image, mask):
    import torch

    h, w = image.shape[-2:]
    th, tw = runner.h_pad, runner.w_pad
    result = torch.empty_like(image)
    # Cut each overlap at its midpoint, discarding predictions at internal edges.
    rows = ((0, 0, h),) if th == h else ((0, 0, h // 2), (h - th, h // 2, h))
    for y, y0, y1 in rows:
        for x, x0, x1 in ((0, 0, w // 2), (w - tw, w // 2, w)):
            region = (..., slice(y, y + th), slice(x, x + tw))
            tile = runner.infer(image[region], mask[region])
            result[..., y0:y1, x0:x1] = tile[..., y0-y:y1-y, x0-x:x1-x]
    return result


def _install_inpaint_trt_hook() -> None:
    global _INPAINT_HOOK_INSTALLED
    if _INPAINT_HOOK_INSTALLED:
        return
    try:
        from iw3.models.light_video_inpaint_v1 import LightVideoInpaintV1, SEQ_LEN
    except ImportError:
        return

    original_forward = LightVideoInpaintV1._forward
    LightVideoInpaintV1._forward_orig = original_forward

    def _forward_trt(self, x, mask, micro_batch_size=SEQ_LEN):
        mode = _INPAINT_TRT_MODE
        if mode == "off" or not getattr(x, "is_cuda", False):
            return original_forward(self, x, mask, micro_batch_size=micro_batch_size)
        if not resolve_tensorrt_mode(mode, device=x.device):
            return original_forward(self, x, mask, micro_batch_size=micro_batch_size)

        h_pad, w_pad = int(x.shape[2]), int(x.shape[3])
        batch_size = int(SEQ_LEN)
        device_id = _device_index(x.device)
        tile_shape = _INPAINT_TILES.get((h_pad, w_pad))
        tiled = mode == "on" and tile_shape is not None
        if tiled:
            h_pad, w_pad = tile_shape
        key = (device_id, batch_size, h_pad, w_pad)
        if key in _INPAINT_FAILED_KEYS and mode == "auto":
            return original_forward(self, x, mask, micro_batch_size=micro_batch_size)

        try:
            runner = _INPAINT_RUNNERS.get(key)
            if runner is None:
                # Skip known failed full-frame builds on this GPU/runtime only.
                if (
                    tile_shape is not None
                    and mode == "auto"
                    and (trt_version() or "").startswith("11.5.")
                    and gpu_tag(device_id) == "sm120_rtx_5090"
                ):
                    cached = engine_cache_path(
                        "light_video_inpaint_v1", _INPAINT_PRECISION_TAG, batch_size, h_pad, w_pad,
                        gpu=gpu_tag(device_id),
                    )
                    if not cached.is_file():
                        _INPAINT_FAILED_KEYS.add(key)
                        logger.info(
                            "Using full-frame PyTorch inpainting for %dx%d. TensorRT On enables tiles.",
                            w_pad, h_pad,
                        )
                        return original_forward(self, x, mask, micro_batch_size=micro_batch_size)
                runner = build_or_load_inpaint_runner(
                    model_nn=self,
                    batch_size=batch_size,
                    h_pad=h_pad,
                    w_pad=w_pad,
                    device=x.device,
                    status_callback=_INPAINT_STATUS_CB,
                )
                _INPAINT_RUNNERS[key] = runner
            out = _infer_tiles(runner, x, mask) if tiled else runner.infer(x, mask)
            return out.to(dtype=x.dtype) if out.dtype != x.dtype else out
        except Exception as exc:
            if mode == "on":
                raise
            logger.warning("TensorRT infill failed (%s); falling back to PyTorch.", exc)
            _INPAINT_FAILED_KEYS.add(key)
            return original_forward(self, x, mask, micro_batch_size=micro_batch_size)

    LightVideoInpaintV1._forward = _forward_trt
    _INPAINT_HOOK_INSTALLED = True
