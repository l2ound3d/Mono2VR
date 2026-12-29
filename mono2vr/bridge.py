"""JSON-lines bridge between the desktop app and the conversion engine.

The desktop process starts ``python -m mono2vr.bridge`` and writes one JSON
object per line on stdin. Results and progress events are JSON lines on
stdout. Logs stay on stderr so they never break the protocol.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from mono2vr.backends import BACKENDS, DEFAULT_BACKEND
from mono2vr.job import (
    DEFAULT_CODEC,
    DEFAULT_DEPTH_MAX_HEIGHT,
    DEFAULT_INPAINT_MASK_DILATION,
    DEFAULT_INPAINT_MASK_FEATHER,
    DEFAULT_METHOD,
    DEFAULT_PIX_FMT,
    CONTAINER_MODES,
    DEFAULT_CONTAINER,
    DEFAULT_PASSTHROUGH_TRACKS,
    DEFAULT_TENSORRT,
    PASSTHROUGH_MODES,
    TENSORRT_MODES,
    Job,
    parse_convergence,
)
from mono2vr.naming import LAYOUTS
from mono2vr.paths import apply_local_env, local_root
from mono2vr.preview_media import probe_media, read_frame
from mono2vr.studio import (
    DROP_EXTENSIONS,
    QUALITY_BACKENDS,
    collect_videos,
    default_output_dir,
    detect_gpu_name,
    gpu_status_text,
    short_gpu_name,
)

logger = logging.getLogger("mono2vr.bridge")

# Same list the Tk window offers. mlbw_l2_inpaint draws vertical stripes.
METHODS = ("forward_inpaint", "row_flow_v3", "mlbw_l2", "forward_fill")
CODECS = ("hevc_nvenc", "libx264", "libx265")
PIX_FMTS = ("yuv420p", "yuv420p10le")

Emit = Callable[[dict], None]


def thumb_dir() -> Path:
    folder = local_root() / "tmp" / "thumbs"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def default_emit(payload: dict) -> None:
    line = json.dumps(payload, ensure_ascii=False)
    with _STDOUT:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


_STDOUT = threading.Lock()


class Bridge:
    """Handles one command at a time, except cancel, which stops the job."""

    def __init__(self, convert: Callable | None = None, emit: Emit | None = None):
        self._convert = convert
        self._emit = emit or default_emit
        self.stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._lock = threading.Lock()
        self._previewer = None
        self._preview_lock = threading.Lock()

    def handle(self, message: dict) -> None:
        command = str(message.get("cmd") or "")
        ident = message.get("id")
        try:
            if command == "cancel":
                self.stop.set()
                self._emit({"id": ident, "type": "result", "ok": True, "canceled": True})
                return
            if command in {"preview", "convert"}:
                self._start_job(message)
                return
            if command == "defaults":
                payload = defaults_payload()
            elif command == "gpu":
                payload = gpu_payload(bool(message.get("busy")))
            elif command == "scan":
                files = collect_videos(message.get("paths") or [])
                payload = {"files": [str(path.resolve()) for path in files]}
            elif command == "probe":
                payload = probe_payload(Path(str(message.get("path") or "")))
            elif command == "preview_frame":
                payload = self._preview_frame(message)
            else:
                raise ValueError(f"Unknown command {command!r}.")
        except Exception as exc:
            logger.exception("Bridge command failed")
            self._emit({"id": ident, "type": "result", "ok": False, "error": str(exc)})
            return
        self._emit({"id": ident, "type": "result", "ok": True, **payload})

    def _preview_frame(self, message: dict) -> dict:
        """One live stereo frame. Depth is cached, so slider moves only re-warp."""
        from mono2vr.frame_preview import FramePreviewer

        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                raise RuntimeError("A conversion is running. The live preview is available when it finishes.")
        with self._preview_lock:
            if self._previewer is None:
                self._previewer = FramePreviewer()
            return self._previewer.preview(message)

    def _start_job(self, message: dict) -> None:
        ident = message.get("id")
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                self._emit(
                    {
                        "id": ident,
                        "type": "result",
                        "ok": False,
                        "error": "A conversion is already running.",
                    }
                )
                return
            self.stop.clear()
            worker = threading.Thread(target=self._run_job, args=(message,), daemon=True)
            self._worker = worker
            worker.start()

    def _run_job(self, message: dict) -> None:
        ident = message.get("id")
        preview = message.get("cmd") == "preview"
        started = time.monotonic()
        render_started: float | None = None
        render_base_done: int = 0
        last_stage = None
        try:
            job = job_from_message(message, preview=preview)
            # The encoder loads its own model. Drop the draft model before allocating it.
            with self._preview_lock:
                if self._previewer is not None:
                    self._previewer = None
                    import gc

                    gc.collect()
                    torch = sys.modules.get("torch")
                    if torch is not None and torch.cuda.is_initialized():
                        torch.cuda.empty_cache()
            convert = self._convert or _engine_convert

            def on_progress(done: int, total: int | None, stage: str) -> None:
                nonlocal render_started, render_base_done, last_stage
                now = time.monotonic()
                elapsed = max(now - started, 1e-6)
                rate = 0.0
                if stage != last_stage:
                    render_started = None
                    last_stage = stage
                if done > 0:
                    if render_started is None:
                        render_started = now
                        render_base_done = done
                        # First tick after any compile pause: use total elapsed only if short,
                        # otherwise wait for subsequent frames to establish true render fps.
                        if elapsed < 15.0:
                            rate = done / elapsed
                    else:
                        render_elapsed = max(now - render_started, 1e-6)
                        rate = max(done - render_base_done, 0) / render_elapsed
                percent = None
                eta = None
                if total:
                    # Only the final result signals completion of the whole job.
                    percent = min(99.0, round(100.0 * done / total, 2))
                    if rate > 0 and total > done:
                        eta = max(1.0, (total - done) / rate)
                self._emit(
                    {
                        "id": ident,
                        "type": "progress",
                        "percent": percent,
                        "fps": round(rate, 2) if rate else None,
                        "eta_s": None if eta is None else round(eta, 1),
                        "elapsed_s": round(elapsed, 1),
                        "stage": stage,
                        "done": done,
                        "total": total,
                    }
                )

            written = convert(job, progress=on_progress, stop_event=self.stop)
        except Exception as exc:
            logger.exception("Conversion failed")
            self._emit({"id": ident, "type": "result", "ok": False, "error": str(exc), "canceled": False})
            return
        if self.stop.is_set():
            self._emit(
                {
                    "id": ident,
                    "type": "result",
                    "ok": False,
                    "canceled": True,
                    "error": "Canceled",
                    "output_path": str(written[-1]) if written else None,
                }
            )
            return
        output = str(written[-1]) if written else None
        self._emit({"id": ident, "type": "result", "ok": True, "canceled": False, "output_path": output})


def dispatch_line(line: str, bridge: Bridge) -> None:
    text = line.strip()
    if not text:
        return
    try:
        message = json.loads(text)
    except json.JSONDecodeError:
        bridge._emit({"id": None, "type": "result", "ok": False, "error": "Invalid JSON"})
        return
    if not isinstance(message, dict):
        bridge._emit({"id": None, "type": "result", "ok": False, "error": "Expected a JSON object"})
        return
    bridge.handle(message)


def defaults_payload() -> dict:
    gpu = detect_gpu_name()
    return {
        "output_dir": str(default_output_dir()),
        "gpu_name": None if gpu is None else short_gpu_name(gpu),
        "gpu_text": gpu_status_text(gpu, busy=False),
        "backend": DEFAULT_BACKEND,
        "method": DEFAULT_METHOD,
        "codec": DEFAULT_CODEC,
        "pix_fmt": DEFAULT_PIX_FMT,
        "layout": "full_sbs",
        "depth_max_height": DEFAULT_DEPTH_MAX_HEIGHT,
        "strength": 1.0,
        "convergence": "auto",
        "inpaint_mask_dilation": DEFAULT_INPAINT_MASK_DILATION,
        "inpaint_mask_feather": DEFAULT_INPAINT_MASK_FEATHER,
        "tensorrt": DEFAULT_TENSORRT,
        "tensorrt_modes": list(TENSORRT_MODES),
        "tensorrt_available": _tensorrt_available(),
        "container": DEFAULT_CONTAINER,
        "containers": list(CONTAINER_MODES),
        "keep_subtitles": True,
        "passthrough_tracks": DEFAULT_PASSTHROUGH_TRACKS,
        "passthrough_modes": list(PASSTHROUGH_MODES),
        "qualities": dict(QUALITY_BACKENDS),
        "backends": [
            {"id": item.id, "label": item.label, "metric": item.metric, "license_note": item.license_note}
            for item in BACKENDS
            if item.id != "mock"
        ],
        "methods": list(METHODS),
        "codecs": list(CODECS),
        "pix_fmts": list(PIX_FMTS),
        "layouts": list(LAYOUTS),
        "extensions": sorted(DROP_EXTENSIONS),
    }


def gpu_payload(busy: bool) -> dict:
    name = detect_gpu_name()
    return {
        "gpu_name": None if name is None else short_gpu_name(name),
        "gpu_text": gpu_status_text(name, busy=busy),
        "busy": busy,
    }


def probe_payload(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    info = probe_media(path)
    tracks = _safe_probe_tracks(path)
    from mono2vr.audio import format_tracks_summary

    return {
        "path": str(path.resolve()),
        "name": path.name,
        "width": info.width,
        "height": info.height,
        "fps": info.fps,
        "duration_s": info.duration_s,
        "thumb": write_thumbnail(path, info.duration_s),
        "audio_tracks": len(tracks.audio),
        "subtitle_tracks": len(tracks.subtitles),
        "chapters": tracks.chapters,
        "tracks_summary": format_tracks_summary(tracks),
    }


def write_thumbnail(path: Path, duration_s: float) -> str | None:
    try:
        seconds = 0.5 if duration_s > 1.0 else 0.0
        image = read_frame(path, seconds)
    except Exception:
        logger.warning("Could not thumbnail %s", path, exc_info=True)
        return None
    image.thumbnail((336, 192))
    digest = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:20]
    dest = thumb_dir() / f"{digest}.jpg"
    image.convert("RGB").save(dest, "JPEG", quality=85)
    return str(dest)


def job_from_message(message: dict, preview: bool) -> Job:
    raw_path = message.get("path")
    if not raw_path:
        raise ValueError("A video path is required.")
    output = message.get("output_dir") or default_output_dir()
    convergence = message.get("convergence", "auto")
    cap = message.get("depth_max_height", DEFAULT_DEPTH_MAX_HEIGHT)
    strength = message.get("strength")
    return Job(
        inputs=(Path(str(raw_path)),),
        output_dir=Path(str(output)),
        backend=str(message.get("backend") or DEFAULT_BACKEND),
        layout=str(message.get("layout") or "full_sbs"),
        method=str(message.get("method") or DEFAULT_METHOD),
        protect_borders=bool(message.get("protect_borders", True)),
        upscale_4k=bool(message.get("upscale_4k", False)),
        interpolate_60=bool(message.get("interpolate_60", False)),
        codec=str(message.get("codec") or DEFAULT_CODEC),
        pix_fmt=str(message.get("pix_fmt") or DEFAULT_PIX_FMT),
        strength=None if strength is None else float(strength),
        convergence=parse_convergence(None if convergence is None else str(convergence)),
        depth_max_height=None if cap is None else int(cap),
        inpaint_mask_dilation=int(message.get("inpaint_mask_dilation", DEFAULT_INPAINT_MASK_DILATION)),
        inpaint_mask_feather=int(message.get("inpaint_mask_feather", DEFAULT_INPAINT_MASK_FEATHER)),
        preview_seconds=5.0 if preview else None,
        start_time=_start_time_from_message(message),
        tensorrt=str(message.get("tensorrt") or DEFAULT_TENSORRT),
        container=str(message.get("container") or DEFAULT_CONTAINER),
        keep_subtitles=bool(message.get("keep_subtitles", True)),
        passthrough_tracks=str(message.get("passthrough_tracks") or DEFAULT_PASSTHROUGH_TRACKS),
    )


def _start_time_from_message(message: dict) -> str | None:
    """``start_time`` in seconds (or ``h:mm:ss``) for previews and partial converts."""
    raw = message.get("start_time")
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    from mono2vr.engine import _parse_timestamp

    seconds = _parse_timestamp(text)
    if seconds < 0:
        raise ValueError("Start time must be zero or later.")
    if seconds <= 0:
        return None
    return f"{seconds:.3f}"


def _engine_convert(job: Job, progress=None, stop_event=None):
    from mono2vr.engine import convert

    return convert(job, progress=progress, stop_event=stop_event)


def main() -> int:
    # Rust reads UTF-8 JSON lines even when Windows pipes default to a legacy code page.
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    apply_local_env()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    bridge = Bridge()
    for line in sys.stdin:
        dispatch_line(line, bridge)
    return 0


def _tensorrt_available() -> bool:
    from mono2vr.trt import trt_available

    return trt_available()


def _safe_probe_tracks(path: Path):
    from mono2vr.audio import SourceTracks, probe_tracks

    try:
        return probe_tracks(path)
    except Exception:
        return SourceTracks()


if __name__ == "__main__":
    raise SystemExit(main())
