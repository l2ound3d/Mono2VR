"""Live single-frame 3D preview with cached depth.

The desktop player asks for one frame at the scrub position. Depth is computed
once per ``(path, seconds, backend, depth cap, TensorRT mode)`` and kept in
memory. Changing depth strength, convergence, or the view mode only re-warps
the cached frame and depth map, which takes milliseconds.

The stereo pair uses the same disparity math as the full encode: true-baseline
meters for metric models, and iw3's min/max normalized depth with divergence
and convergence for relative models. The warp is a backward sampling of each
eye with a small stretch fill at disocclusions, so it is fast enough to follow
a slider.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from mono2vr.backends import get_backend, resolve_baseline_mode
from mono2vr.disparity import (
    BASELINE_M,
    DEFAULT_FOV_DEG,
    DEFAULT_MAX_DISPARITY_FRACTION,
    WARP_CONVERGENCE,
    BaselineSettings,
    divergence_for_frame,
    focal_px_from_fov,
    full_disparity,
    nearer_convergence_m,
    pixels_to_warp_depth,
)
from mono2vr.job import DEFAULT_DEPTH_MAX_HEIGHT, DEFAULT_METHOD, DEFAULT_TENSORRT, parse_convergence
from mono2vr.paths import local_root

logger = logging.getLogger("mono2vr")

VIEW_MODES = ("anaglyph", "sbs", "depth")
MAX_CACHED_FRAMES = 6
MAX_FRAME_BYTES = 192 * 1024**2
DRAG_SIDE = 640
MAX_PREVIEW_FILES = 48
# Longest preview side written to disk. Larger frames are downscaled for the stage.
MAX_PREVIEW_SIDE = 2560


def preview_dir() -> Path:
    folder = local_root() / "tmp" / "previews"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


@dataclass
class CachedFrame:
    rgb: np.ndarray  # H x W x 3 uint8
    depth: np.ndarray  # H x W float32, meters (metric) or raw model depth (relative)
    focal_px: float | None
    auto_convergence: float  # meters (metric) or normalized 0..1 (relative)
    metric: bool
    seconds: float


class DepthEstimator:
    """Depth for one backend. Models stay loaded between preview requests."""

    def __init__(self) -> None:
        self._models: dict[tuple[str, str], object] = {}

    def trim(self):
        """Keep at most one model warm, and return VRAM under pressure."""
        if not self._models:
            return
        import torch
        try:
            reserve = max(0, int(os.getenv("MONO2VR_PREVIEW_RESERVE_MB", "2048")))
        except ValueError:
            reserve = 2048
        if torch.cuda.is_initialized() and torch.cuda.mem_get_info(0)[0] < reserve * 1024**2:
            self._models.clear()
            torch.cuda.empty_cache()

    # -- mock ---------------------------------------------------------------
    @staticmethod
    def _mock(rgb: np.ndarray) -> tuple[np.ndarray, float | None]:
        height, width = rgb.shape[:2]
        # A nearer band across the middle over a far top, so parallax is visible.
        ramp = np.linspace(12.0, 3.0, height, dtype=np.float32)[:, None]
        depth = np.repeat(ramp, width, axis=1)
        depth[height // 3 : 2 * height // 3, width // 3 : 2 * width // 3] = 1.5
        return depth, float(focal_px_from_fov(width, DEFAULT_FOV_DEG))

    # -- Depth Pro 2 --------------------------------------------------------
    def _dp2(self, backend: str, rgb: np.ndarray, depth_max_height: int | None, tensorrt: str):
        import torch

        from mono2vr.engine import _ensure_nunif

        _ensure_nunif()
        import mono2vr.depth_pro2  # noqa: F401  (registers DP2_* with iw3)
        from iw3.depth_model_factory import create_depth_model

        key = (backend, tensorrt)
        model = self._models.get(key)
        if model is None:
            self._models.clear()
            model = create_depth_model(backend)
            model.load(gpu=0)
            self._models[key] = model
        height, width = rgb.shape[:2]
        settings = BaselineSettings(
            convergence_m=None,
            focal_px=None,
            frame_height=height,
            frame_width=width,
        )
        model.configure_baseline(
            settings,
            emit_positive=True,
            depth_max_height=depth_max_height,
            tensorrt=tensorrt,
        )
        frame = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
        with torch.inference_mode():
            out = model.infer(frame, streaming=False)
        if isinstance(out, (list, tuple)):
            out = out[0]
        depth = out.detach().float().cpu().numpy()
        depth = np.squeeze(depth).astype(np.float32)
        focal = model._locked_focal or settings.focal_px
        return depth, None if focal is None else float(focal)

    # -- other iw3 models ---------------------------------------------------
    def _iw3(self, backend: str, rgb: np.ndarray):
        import torch

        from mono2vr.engine import _ensure_nunif

        _ensure_nunif()
        from iw3.depth_model_factory import create_depth_model

        model = self._models.get((backend, ""))
        if model is None:
            self._models.clear()
            model = create_depth_model(backend)
            model.load(gpu=0)
            self._models[(backend, "")] = model
        device = model.device
        frame = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().to(device) / 255.0
        with torch.inference_mode():
            out = model.infer(frame, tta=False, low_vram=False, enable_amp=True)
        if isinstance(out, (list, tuple)):
            out = out[0]
        depth = np.squeeze(out.detach().float().cpu().numpy()).astype(np.float32)
        return depth, None

    def estimate(self, backend: str, rgb: np.ndarray, depth_max_height: int | None, tensorrt: str):
        if backend == "mock":
            return self._mock(rgb)
        if backend.startswith("DP2_"):
            return self._dp2(backend, rgb, depth_max_height, tensorrt)
        return self._iw3(backend, rgb)


def _fit_depth(depth: np.ndarray, height: int, width: int) -> np.ndarray:
    if depth.shape == (height, width):
        return depth
    from PIL import Image

    image = Image.fromarray(np.asarray(depth, dtype=np.float32))
    return np.asarray(image.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32)


def normalize_relative(depth: np.ndarray) -> np.ndarray:
    """iw3 min/max normalization: 0 is far, 1 is near."""
    values = np.asarray(depth, dtype=np.float32)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.zeros_like(values)
    low, high = float(finite.min()), float(finite.max())
    if high - low < 1e-8:
        return np.full_like(values, 0.5)
    return np.clip((values - low) / (high - low), 0.0, 1.0)


def _sample_eye(rgb: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Backward-sample one eye. ``shift`` is where each output column came from, in pixels."""
    height, width = shift.shape
    xs = np.arange(width, dtype=np.float32)[None, :] - shift
    x0 = np.floor(xs)
    frac = (xs - x0).astype(np.float32)[..., None]
    x0i = np.clip(x0, 0, width - 1).astype(np.intp)
    x1i = np.clip(x0 + 1, 0, width - 1).astype(np.intp)
    rows = np.arange(height, dtype=np.intp)[:, None]
    src = rgb.astype(np.float32)
    out = src[rows, x0i] * (1.0 - frac) + src[rows, x1i] * frac
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def stereo_from_eye_shift(rgb: np.ndarray, eye_shift: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Left and right eyes. Positive ``eye_shift`` moves content right in the left eye (nearer than screen)."""
    # Forward warp puts a source pixel at x + eye_shift in the left eye, so the
    # left eye at x reads the source at x - eye_shift.
    left = _sample_eye(rgb, eye_shift)
    right = _sample_eye(rgb, -eye_shift)
    return left, right


def anaglyph_pair(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    out = np.empty_like(left)
    out[..., 0] = left[..., 0]
    out[..., 1] = right[..., 1]
    out[..., 2] = right[..., 2]
    return out


# Turbo-style colormap control points (matplotlib turbo), interpolated to 256 entries.
_TURBO = np.array(
    [
        [48, 18, 59], [65, 69, 171], [70, 117, 237], [57, 162, 252], [27, 207, 212],
        [36, 236, 166], [97, 252, 108], [164, 252, 60], [209, 232, 52], [243, 198, 58],
        [254, 155, 45], [243, 99, 21], [217, 56, 6], [177, 25, 2], [122, 4, 3],
    ],
    dtype=np.float32,
)


def colormap_lut() -> np.ndarray:
    positions = np.linspace(0.0, 1.0, len(_TURBO))
    grid = np.linspace(0.0, 1.0, 256)
    lut = np.stack([np.interp(grid, positions, _TURBO[:, c]) for c in range(3)], axis=1)
    return np.clip(lut + 0.5, 0, 255).astype(np.uint8)


_LUT = colormap_lut()


def colorize_nearness(near: np.ndarray) -> np.ndarray:
    """0 (far) to 1 (near) mapped onto a turbo-style LUT. Near is warm."""
    index = np.clip(np.nan_to_num(near) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return _LUT[index]


def depth_view(frame: CachedFrame) -> np.ndarray:
    if frame.metric:
        inv = 1.0 / np.clip(np.where(np.isfinite(frame.depth) & (frame.depth > 0), frame.depth, 1e4), 0.05, 1e4)
    else:
        inv = normalize_relative(frame.depth)
    finite = inv[np.isfinite(inv)]
    if finite.size == 0:
        return np.zeros((*inv.shape, 3), dtype=np.uint8)
    low, high = np.percentile(finite, 2.0), np.percentile(finite, 98.0)
    near = np.clip((inv - low) / max(float(high - low), 1e-8), 0.0, 1.0)
    return colorize_nearness(near)


@dataclass
class WarpResult:
    left: np.ndarray
    right: np.ndarray
    auto_convergence: float
    used_convergence: float
    max_disparity_px: float


def warp_cached(
    frame: CachedFrame,
    *,
    strength: float | None,
    convergence: float | None,
    method: str = DEFAULT_METHOD,
    max_disparity_fraction: float = DEFAULT_MAX_DISPARITY_FRACTION,
    protect_borders: bool = True,
) -> WarpResult:
    height, width = frame.rgb.shape[:2]
    base = float(max(height, width))
    if frame.metric:
        boost = 1.0 if strength is None else float(strength)
        if boost <= 0:
            raise ValueError("Strength must be positive.")
        zc = frame.auto_convergence if convergence is None else float(convergence)
        if zc <= 0:
            raise ValueError("Convergence distance must be positive meters, or 'auto'.")
        focal = frame.focal_px if frame.focal_px else focal_px_from_fov(width, DEFAULT_FOV_DEG)
        disparity = full_disparity(frame.depth, float(focal), BASELINE_M * boost, zc)
        divergence = divergence_for_frame(height, width, max_disparity_fraction, method)
        warp_depth = pixels_to_warp_depth(disparity, divergence, int(base))
        eye_shift = divergence * 0.01 * base * 0.5 * (warp_depth - WARP_CONVERGENCE)
        auto = frame.auto_convergence
    else:
        divergence = 2.0 if strength is None else float(strength)
        if divergence <= 0:
            raise ValueError("Strength must be positive.")
        conv = 0.5 if convergence is None else float(convergence)
        if not 0.0 <= conv <= 1.0:
            raise ValueError("Relative convergence must be between 0 and 1.")
        depth_norm = normalize_relative(frame.depth)
        eye_shift = divergence * 0.01 * base * 0.5 * (depth_norm - conv)
        zc = conv
        auto = 0.5
    if protect_borders and method in {"forward", "forward_fill", "forward_inpaint"}:
        from mono2vr.borders import weights
        eye_shift = eye_shift * weights(width, divergence * .005 * base)
    left, right = stereo_from_eye_shift(frame.rgb, np.asarray(eye_shift, dtype=np.float32))
    return WarpResult(left, right, float(auto), float(zc), float(np.max(np.abs(eye_shift)) * 2.0))


class FramePreviewer:
    """Owns the depth cache and the loaded depth models for the bridge worker."""

    def __init__(self, estimator: DepthEstimator | None = None) -> None:
        self.estimator = estimator or DepthEstimator()
        self._frames: OrderedDict[tuple, CachedFrame] = OrderedDict()
        self._lock = threading.Lock()
        self._counter = 0
        self.depth_runs = 0
        self._scaled = None

    def _display_frame(self, frame, message, view):
        """Resample before warping. Keep the original convergence and scale pixel focal length."""
        from PIL import Image

        h, w = frame.rgb.shape[:2]
        eyes = 2 if view == "sbs" else 1
        max_w = min(MAX_PREVIEW_SIDE, max(1, int(message.get("display_width") or MAX_PREVIEW_SIDE)))
        max_h = min(MAX_PREVIEW_SIDE, max(1, int(message.get("display_height") or MAX_PREVIEW_SIDE)))
        scale = min(1., max_w / (eyes * w), max_h / h)
        if message.get("dragging"):
            scale = min(scale, DRAG_SIDE / max(w, h))
        size = max(1, round(w * scale)), max(1, round(h * scale))
        if size == (w, h):
            return frame
        if self._scaled and self._scaled[0] is frame and self._scaled[1] == size:
            return self._scaled[2]
        rgb = Image.fromarray(frame.rgb).resize(size, Image.Resampling.BILINEAR, reducing_gap=2)
        focal = None if frame.focal_px is None else frame.focal_px * size[0] / w
        scaled = replace(frame, rgb=np.asarray(rgb), depth=_fit_depth(frame.depth, size[1], size[0]), focal_px=focal)
        self._scaled = (frame, size, scaled)
        return scaled

    def _cached_frame(self, path: Path, seconds: float, backend: str, cap: int | None, tensorrt: str):
        key = (str(path.resolve()), path.stat().st_mtime_ns, round(float(seconds), 5), backend, cap, tensorrt)
        with self._lock:
            hit = self._frames.get(key)
            if hit is not None:
                self._frames.move_to_end(key)
                return hit, True
        from mono2vr.preview_media import probe_media, read_frame

        info = probe_media(path)
        target = max(0.0, float(seconds))
        if info.duration_s and target > max(0.0, info.duration_s - 0.000001):
            target = max(0.0, info.duration_s - 0.000001)
        image = read_frame(path, target).convert("RGB")
        rgb = np.array(image, dtype=np.uint8, copy=True)
        depth, focal = self.estimator.estimate(backend, rgb, cap, tensorrt)
        if isinstance(self.estimator, DepthEstimator):
            self.estimator.trim()
        self.depth_runs += 1
        height, width = rgb.shape[:2]
        # Bound cached RGB and depth even for 8K sources. Inference remains independent of slider size.
        if max(width, height) > MAX_PREVIEW_SIDE:
            from PIL import Image
            image.thumbnail((MAX_PREVIEW_SIDE, MAX_PREVIEW_SIDE), Image.Resampling.BILINEAR)
            if focal is not None:
                focal *= image.width / width
            width, height = image.size
            rgb = np.asarray(image)
        depth = _fit_depth(np.asarray(depth, dtype=np.float32), height, width)
        spec = get_backend(backend)
        metric = resolve_baseline_mode(spec, "auto") == "true"
        if metric:
            from mono2vr.disparity import meters_from_model_depth

            if not backend.startswith("DP2_") and backend != "mock":
                depth = np.asarray(meters_from_model_depth(depth, spec.polarity), dtype=np.float32)
            auto = float(nearer_convergence_m(depth))
        else:
            auto = 0.5
        entry = CachedFrame(rgb=rgb, depth=depth, focal_px=focal, auto_convergence=auto, metric=metric, seconds=target)
        with self._lock:
            self._frames[key] = entry
            self._scaled = None
            while (len(self._frames) > MAX_CACHED_FRAMES or
                   sum(f.rgb.nbytes + f.depth.nbytes for f in self._frames.values()) > MAX_FRAME_BYTES):
                self._frames.popitem(last=False)
        return entry, False

    def preview(self, message: dict) -> dict:
        started = time.perf_counter()
        raw_path = message.get("path")
        if not raw_path:
            raise ValueError("A video path is required.")
        path = Path(str(raw_path))
        if not path.is_file():
            raise FileNotFoundError(path)
        seconds = float(message.get("seconds") or 0.0)
        backend = str(message.get("backend") or "DP2_S")
        cap_raw = message.get("depth_max_height", DEFAULT_DEPTH_MAX_HEIGHT)
        cap = None if cap_raw is None else int(cap_raw)
        if cap is not None and cap <= 0:
            cap = 0
        tensorrt = str(message.get("tensorrt") or DEFAULT_TENSORRT).strip().lower()
        view = str(message.get("view") or "anaglyph").strip().lower()
        if view not in VIEW_MODES:
            raise ValueError(f"Preview view must be one of {', '.join(VIEW_MODES)}, got {view!r}.")
        strength = message.get("strength")
        strength = None if strength is None else float(strength)
        convergence = parse_convergence(None if message.get("convergence") is None else str(message.get("convergence")))
        method = str(message.get("method") or DEFAULT_METHOD)

        depth_started = time.perf_counter()
        frame, cached = self._cached_frame(path, seconds, backend, cap, tensorrt)
        depth_ms = (time.perf_counter() - depth_started) * 1000.0

        warp_started = time.perf_counter()
        frame = self._display_frame(frame, message, view)
        if view == "depth":
            image = depth_view(frame)
            used = frame.auto_convergence if convergence is None else convergence
            disparity = None
        else:
            result = warp_cached(frame, strength=strength, convergence=convergence, method=method,
                                 protect_borders=message.get("protect_borders", True))
            used = result.used_convergence
            disparity = round(result.max_disparity_px, 2)
            if view == "anaglyph":
                image = anaglyph_pair(result.left, result.right)
            else:
                image = np.concatenate([result.left, result.right], axis=1)
        warp_ms = (time.perf_counter() - warp_started) * 1000.0

        from PIL import Image

        picture = Image.fromarray(image)
        if max(picture.size) > MAX_PREVIEW_SIDE:
            picture.thumbnail((MAX_PREVIEW_SIDE, MAX_PREVIEW_SIDE), Image.Resampling.LANCZOS)
        folder = preview_dir()
        self._counter += 1
        digest = hashlib.sha1(f"{path}|{seconds}|{view}|{self._counter}|{time.time()}".encode()).hexdigest()[:12]
        dest = folder / f"preview_{self._counter:05d}_{view}_{digest}.jpg"
        picture.save(dest, "JPEG", quality=82 if message.get("dragging") else 92)
        _prune(folder)
        height, width = frame.rgb.shape[:2]
        return {
            "image_path": str(dest),
            "view": view,
            "backend": backend,
            "metric": frame.metric,
            "seconds": round(frame.seconds, 3),
            "auto_convergence_m": round(frame.auto_convergence, 4),
            "used_convergence_m": round(used, 4),
            "auto_convergence": convergence is None,
            "cached": cached,
            "depth_ms": round(depth_ms, 1),
            "warp_ms": round(warp_ms, 1),
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 1),
            "width": width,
            "height": height,
            "image_width": picture.size[0],
            "image_height": picture.size[1],
            "max_disparity_px": disparity,
            "focal_px": None if frame.focal_px is None else round(float(frame.focal_px), 2),
        }


def _prune(folder: Path) -> None:
    try:
        files = sorted(folder.glob("preview_*.jpg"), key=lambda p: p.stat().st_mtime)
        for old in files[:-MAX_PREVIEW_FILES]:
            old.unlink(missing_ok=True)
    except OSError:
        pass
