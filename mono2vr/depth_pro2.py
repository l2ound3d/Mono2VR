"""Depth Pro 2 as an iw3 depth model, registered from outside the nunif tree.

Importing this module subclasses ``BaseDepthModel``. iw3 then offers
``DP2_S``, ``DP2_B``, ``DP2_L``, and ``DP2_H`` without any edit under
``third_party/nunif``. The network is loaded by the Depth Pro 2 package,
which downloads weights into ``TORCH_HOME`` (pointed at the project-local
cache before this module is imported).
"""

from __future__ import annotations

import gc
import logging

import torch

from iw3.base_depth_model import BaseDepthModel

from mono2vr.clips import OverlapClipBlender
from mono2vr.depth_limit import pack_meters, predict_depth_clip

logger = logging.getLogger("mono2vr")

_PRESET = {
    "DP2_S": "depthpro2-s",
    "DP2_B": "depthpro2-b",
    "DP2_L": "depthpro2-l",
    "DP2_H": "depthpro2-h",
}


class DepthPro2Model(BaseDepthModel):
    """Depth Pro 2 depth model.

    ``infer`` and ``flush`` accept ``depth_aa`` because that is the iw3 call
    signature. The flag is ignored. Overlapping clips are blended in inverse
    depth instead.
    """

    order = 0

    def __init__(self, model_type: str):
        super().__init__(model_type)
        self.nn = None
        self._blender = OverlapClipBlender()
        self._settings = None
        self._user_focal: float | None = None
        self._locked_focal: float | None = None
        self._fov_deg = 60.0
        self._emit_positive = True
        self._mono2vr_edge = (0, 0)
        self._depth_max_height: int | None = 1080
        self._logged_caps: set[tuple[int, int, int, int]] = set()
        self._tensorrt: str = "auto"
        self._trt_status_cb = None
        self._trt_runner = None
        self._trt_key: tuple[int, int, int] | None = None
        self._trt_failed: bool = False
        self._fov_module = None
        self._loaded_device = None

    def configure_baseline(
        self,
        settings,
        window: int = 16,
        overlap: int = 4,
        emit_positive: bool = True,
        depth_max_height: int | None = 1080,
        tensorrt: str = "auto",
        status_callback=None,
    ) -> None:
        self._settings = settings
        self._user_focal = settings.focal_px
        self._locked_focal = settings.focal_px
        self._fov_deg = settings.fov_deg
        self._emit_positive = emit_positive
        self._depth_max_height = None if depth_max_height is None or depth_max_height <= 0 else int(depth_max_height)
        self._logged_caps = set()
        self._blender = OverlapClipBlender(window, overlap)
        self._tensorrt = str(tensorrt or "auto").strip().lower()
        self._trt_status_cb = status_callback
        self._trt_failed = False

    @classmethod
    def get_name(cls):
        return "DepthPro2"

    @classmethod
    def supported(cls, model_type):
        return model_type in _PRESET

    @classmethod
    def get_model_types(cls) -> list[str]:
        return list(_PRESET)

    @classmethod
    def has_checkpoint_file(cls, model_type):
        # The Depth Pro 2 package downloads its own checkpoints on load.
        return True

    @classmethod
    def get_model_path(cls, model_type):
        from mono2vr.paths import local_root

        return str(local_root() / "cache" / "depthpro2" / f"{_PRESET[model_type]}.placeholder")

    @classmethod
    def force_update(cls):
        return None

    @classmethod
    def multi_gpu_supported(cls, name):
        return False

    def is_metric(self):
        # The adapter consumes meters and hands iw3 a warp depth. Leaving this
        # False, and setting the mapper to "none", keeps ``div_6`` off that depth.
        return False

    def is_streaming(self):
        return True

    def is_buffered(self) -> bool:
        return True

    def get_ema_buffer_size(self):
        return 1

    def is_image_supported(self):
        return True

    def is_video_supported(self):
        return True

    def loaded(self):
        return self.model is not None or self._trt_runner is not None

    def compile(self):
        return None

    def clear_compiled_model(self):
        if self._trt_runner is not None:
            self._trt_runner.close()
            self._trt_runner = None
            self._trt_key = None
        return None

    def load_model(self, model_type, resolution=None, device=None):
        from mono2vr.paths import local_root
        import depth_pro_2.model as dp2_model
        from depth_pro_2 import create_model_and_transforms

        cache = local_root() / "cache" / "depthpro2"
        cache.mkdir(parents=True, exist_ok=True)
        # An empty directory does not count as a downloaded file. It only stops
        # the package from creating ./checkpoints in the working directory.
        dp2_model.CHECKPOINT_DIR = cache
        try:
            model, _transform = create_model_and_transforms(_PRESET[model_type], device=device)
        except Exception as exc:
            raise RuntimeError(
                "Depth Pro 2 failed to load. Upstream documents Linux and Apple silicon. "
                "On Windows, confirm `pip install -e third_party/ml-depth-pro-2` and a short "
                f"DP2_S forward before using a larger preset. ({exc})"
            ) from exc
        self.nn = model
        self._loaded_device = device
        return model

    def _release_pytorch_model(self) -> None:
        """Drop PyTorch Depth Pro 2 weights from GPU VRAM after TRT is ready."""
        if self.nn is not None and getattr(self.nn, "fov", None) is not None and self._fov_module is None:
            try:
                self._fov_module = self.nn.fov.to("cpu").eval()
            except Exception:
                self._fov_module = None
        self.nn = None
        self.model = None

    def _ensure_pytorch_model(self):
        if self.nn is None:
            dev = self._loaded_device if self._loaded_device is not None else self.device
            self.model = self.load_model(self.model_type, device=dev).to(dev).eval()
        return self.nn

    def estimate_focal_px(self, batch: torch.Tensor) -> float | None:
        """Estimate focal length in pixels for ``batch`` using Depth Pro 2's FoV head."""
        if self.nn is not None and getattr(self.nn, "fov", None) is not None:
            with torch.no_grad():
                focal = self.nn.fov.focal_length_px(batch)
            return None if focal is None else float(focal.detach().float().cpu())
        if self._fov_module is not None:
            try:
                self._fov_module.to(batch.device)
                with torch.no_grad():
                    focal = self._fov_module.focal_length_px(batch)
                return None if focal is None else float(focal.detach().float().cpu())
            finally:
                self._fov_module.to("cpu")
                torch.cuda.empty_cache()
        return None

    def get_trt_runner(self, *, clip_t: int, infer_h: int, infer_w: int, h_pad: int, w_pad: int):
        from mono2vr.trt import build_or_load_dp2_runner

        key = (int(clip_t), int(h_pad), int(w_pad))
        if self._trt_runner is not None and self._trt_key == key:
            return self._trt_runner

        if self._trt_runner is not None:
            self._trt_runner.close()
            self._trt_runner = None
            self._trt_key = None
            gc.collect()
            torch.cuda.empty_cache()

        preset = _PRESET[self.model_type]
        from mono2vr.trt import _DP2_PRECISION_TAG, _device_index, engine_cache_path, gpu_tag

        engine_path = engine_cache_path(
            model_id=preset,
            precision_tag=_DP2_PRECISION_TAG,
            batch_or_t=clip_t,
            h_pad=h_pad,
            w_pad=w_pad,
            gpu=gpu_tag(_device_index(self.device)),
        )
        if not (engine_path.is_file() and engine_path.stat().st_size > 0):
            self._ensure_pytorch_model()

        runner = build_or_load_dp2_runner(
            preset=preset,
            model_nn=self.nn,
            clip_t=clip_t,
            infer_h=infer_h,
            infer_w=infer_w,
            h_pad=h_pad,
            w_pad=w_pad,
            device=self.device,
            release_model_cb=self._release_pytorch_model,
            status_callback=self._trt_status_cb,
        )
        self._trt_runner = runner
        self._trt_key = key
        return runner

    def reset_state(self):
        self._blender.reset()
        if self._user_focal is None:
            self._locked_focal = None
            if self._settings is not None:
                self._settings.focal_px = None
        else:
            self._locked_focal = self._user_focal

    def infer(
        self,
        x,
        tta: bool = False,
        low_vram: bool = False,
        enable_amp: bool = True,
        edge_dilation=0,
        depth_aa: bool = False,
        alpha=None,
        streaming: bool = False,
        **kwargs,
    ):
        # depth_aa is part of the iw3 signature. Depth Pro 2 ignores it.
        self._mono2vr_edge = edge_dilation
        if not streaming:
            self.reset_state()
        emitted: list = []
        for frame in _as_frames(x):
            emitted.extend(self._blender.push(frame, self._predict_clip))
        if not streaming:
            emitted.extend(self._blender.flush(self._predict_clip))
        return self._pack(emitted)

    def flush(self, enable_amp: bool = True, edge_dilation=0, depth_aa: bool = False, **kwargs):
        # depth_aa is part of the iw3 signature. Depth Pro 2 ignores it.
        self._mono2vr_edge = edge_dilation
        return self._pack(self._blender.flush(self._predict_clip))

    def _predict_clip(self, frames: list) -> list:
        return predict_depth_clip(self, frames, _normalize)

    def _pack(self, inverses: list):
        return pack_meters(self, inverses)


def _as_frames(x) -> list:
    if not torch.is_tensor(x):
        from torchvision.transforms.functional import to_tensor

        x = to_tensor(x)
    if x.ndim == 3:
        return [x.detach().to("cpu").clone()]
    if x.ndim == 4:
        return [x[index].detach().to("cpu").clone() for index in range(x.shape[0])]
    raise ValueError(f"Expected a CHW image or a BCHW batch, got shape {tuple(x.shape)}.")


def _normalize(frame: torch.Tensor) -> torch.Tensor:
    from depth_pro_2.model import IMAGENET_MEAN, IMAGENET_STD

    image = frame.float()
    if image.shape[0] == 4:
        image = image[:3]
    if float(image.detach().max()) > 1.5:
        image = image / 255.0
    mean = image.new_tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = image.new_tensor(IMAGENET_STD).view(3, 1, 1)
    return (image - mean) / std
