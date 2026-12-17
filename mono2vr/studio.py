"""Queue, drop targets, and the labels on the studio window.

The window is a thin shell over these helpers, so the queue rules can be
tested without opening a display.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

# Folders dropped on the window are scanned for these, including nested folders.
DROP_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}

QUALITY_ORDER = ("Fast", "Balanced", "Max")
QUALITY_BACKENDS = {
    "Fast": "VDA_S",
    "Balanced": "DP2_S",
    "Max": "DP2_H",
}

_CODEC_PHRASE = {
    "hevc_nvenc": "HEVC NVENC",
    "libx264": "H.264",
    "libx265": "HEVC",
    "h264_nvenc": "H.264 NVENC",
}
_CODEC_SHORT = {
    "hevc_nvenc": "HEVC",
    "libx265": "HEVC",
    "libx264": "H.264",
    "h264_nvenc": "H.264",
}
_LAYOUT_PHRASE = {
    "full_sbs": "Full SBS",
    "half_sbs": "Half SBS",
    "full_tb": "Full top-bottom",
    "half_tb": "Half top-bottom",
}
_METHOD_PHRASE = {
    "forward_inpaint": "AI Inpaint",
    "row_flow_v3": "Row flow",
    "mlbw_l2": "MLBW",
    "forward_fill": "Forward fill",
}
_STATUS_TEXT = {
    "queued": "Queued",
    "converting": "Converting",
    "done": "Done",
    "error": "Error",
    "canceled": "Canceled",
}


@dataclass
class QueueItem:
    item_id: int
    path: Path
    status: str = "queued"
    progress: float = 0.0
    output: Path | None = None
    preview_path: Path | None = None
    output_bytes: int | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    duration_s: float | None = None
    rate_fps: float | None = None
    eta_s: float | None = None
    error: str = ""


@dataclass
class BatchQueue:
    """The clips waiting, running, and finished.

    ``claim_next`` is the only method the worker thread calls. Everything else
    runs on the UI thread. The lock covers the list and status changes.
    """

    items: list[QueueItem] = field(default_factory=list)
    selected: int | None = None
    _next: int = 1
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def add_paths(self, paths) -> list[QueueItem]:
        collected = collect_videos(paths)
        added: list[QueueItem] = []
        with self._lock:
            known = {item.path.resolve() for item in self.items if item.path.exists()}
            known.update(item.path for item in self.items)
            for path in collected:
                key = path.resolve() if path.exists() else path
                if key in known or path in known:
                    continue
                item = QueueItem(item_id=self._next, path=path)
                self._next += 1
                self.items.append(item)
                known.add(key)
                known.add(path)
                added.append(item)
            if self.selected is None and self.items:
                self.selected = self.items[0].item_id
        return added

    def get(self, item_id: int) -> QueueItem | None:
        with self._lock:
            return self._find(item_id)

    def select(self, item_id: int) -> QueueItem | None:
        with self._lock:
            item = self._find(item_id)
            if item is not None:
                self.selected = item_id
            return item

    def selected_item(self) -> QueueItem | None:
        with self._lock:
            if self.selected is None:
                return None
            return self._find(self.selected)

    def remove(self, item_id: int) -> bool:
        with self._lock:
            item = self._find(item_id)
            if item is None or item.status == "converting":
                return False
            self.items = [other for other in self.items if other.item_id != item_id]
            if self.selected == item_id:
                self.selected = self.items[0].item_id if self.items else None
            return True

    def clear_completed(self) -> int:
        with self._lock:
            before = len(self.items)
            self.items = [item for item in self.items if item.status not in {"done", "canceled"}]
            if self.selected is not None and self._find(self.selected) is None:
                self.selected = self.items[0].item_id if self.items else None
            return before - len(self.items)

    def update(self, item_id: int, **fields) -> QueueItem | None:
        with self._lock:
            item = self._find(item_id)
            if item is None:
                return None
            for key, value in fields.items():
                setattr(item, key, value)
            return item

    def claim_next(self) -> tuple[int, Path] | None:
        """Mark the next queued clip as converting and return it."""
        with self._lock:
            for item in self.items:
                if item.status == "queued":
                    item.status = "converting"
                    item.progress = 0.0
                    item.error = ""
                    item.rate_fps = None
                    item.eta_s = None
                    return item.item_id, Path(item.path)
            return None

    def contains(self, item_id: int) -> bool:
        with self._lock:
            return self._find(item_id) is not None

    def snapshot(self) -> list[QueueItem]:
        with self._lock:
            return list(self.items)

    def _find(self, item_id: int) -> QueueItem | None:
        for item in self.items:
            if item.item_id == item_id:
                return item
        return None


def collect_videos(paths) -> list[Path]:
    """Videos in the dropped files and folders, in a stable order.

    Folders are scanned recursively. Anything that is not a supported video
    is skipped. The same file is returned once.
    """
    found: list[Path] = []
    seen: set[str] = set()
    for raw in paths:
        path = Path(raw)
        candidates: list[Path] = []
        if path.is_dir():
            for dirpath, dirnames, filenames in os.walk(path):
                dirnames.sort()
                for name in sorted(filenames):
                    if Path(name).suffix.lower() in DROP_EXTENSIONS:
                        candidates.append(Path(dirpath) / name)
        elif path.is_file() and path.suffix.lower() in DROP_EXTENSIONS:
            candidates.append(path)
        for item in candidates:
            key = str(item.resolve()) if item.exists() else str(item)
            if key in seen:
                continue
            seen.add(key)
            found.append(item)
    return found


def split_dnd_paths(data: str) -> list[str]:
    """Split a Tk drop payload, including paths wrapped in braces."""
    paths: list[str] = []
    token: list[str] = []
    brace = False
    for char in data.strip():
        if char == "{" and not brace and not token:
            brace = True
            continue
        if char == "}" and brace:
            brace = False
            paths.append("".join(token))
            token = []
            continue
        if char == " " and not brace:
            if token:
                paths.append("".join(token))
                token = []
            continue
        token.append(char)
    if token:
        paths.append("".join(token))
    return [item for item in paths if item]


def paths_from_drop(data: str, splitlist=None) -> list[str]:
    if splitlist is not None:
        try:
            parts = [str(part) for part in splitlist(data)]
        except Exception:
            parts = []
        cleaned = [part.strip("{}") for part in parts if str(part).strip()]
        if cleaned:
            return cleaned
    return split_dnd_paths(data)


def quality_for_backend(backend: str) -> str | None:
    for name, ident in QUALITY_BACKENDS.items():
        if ident == backend:
            return name
    return None


def backend_for_quality(name: str) -> str:
    try:
        return QUALITY_BACKENDS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown quality {name!r}.") from exc


def format_multiplier(value: float) -> str:
    number = float(value)
    text = f"{number:.2f}".rstrip("0").rstrip(".")
    if "." not in text:
        text = text + ".0"
    return text + "×"


def format_boost(value: float, metric: bool = True) -> str:
    """Live depth-boost readout. 1.0× is a 65 mm baseline on metric models."""
    prefix = format_multiplier(value)
    if metric:
        return f"{prefix} · 65 mm true IPD"
    return f"{prefix} · divergence"


def bit_phrase(pix_fmt: str) -> str:
    return "10-bit" if "10" in str(pix_fmt) else "8-bit"


def depth_cap_phrase(cap: str) -> str:
    text = str(cap).strip()
    if text.lower() in {"native", "0", "none"}:
        return "native depth"
    if text.endswith(" cap"):
        return text
    return f"{text} cap"


def advanced_summary(codec: str, pix_fmt: str, depth_cap: str, layout: str, method: str) -> str:
    """One line for the collapsed advanced-settings bar."""
    parts = [
        _CODEC_PHRASE.get(codec, codec),
        bit_phrase(pix_fmt),
        depth_cap_phrase(depth_cap),
        _LAYOUT_PHRASE.get(layout, layout),
        _METHOD_PHRASE.get(method, method),
    ]
    return " · ".join(parts)


def codec_short(codec: str) -> str:
    return _CODEC_SHORT.get(codec, codec)


def layout_phrase(layout: str) -> str:
    return _LAYOUT_PHRASE.get(layout, layout)


def status_text(status: str) -> str:
    return _STATUS_TEXT.get(status, status.title())


def queue_counts(items) -> dict[str, int]:
    return {
        "videos": len(items),
        "converting": sum(item.status == "converting" for item in items),
        "done": sum(item.status == "done" for item in items),
        "queued": sum(item.status == "queued" for item in items),
        "error": sum(item.status == "error" for item in items),
        "canceled": sum(item.status == "canceled" for item in items),
    }


def queue_headline(items) -> str:
    """``3 videos · 1 converting · 1 done · 1 queued``."""
    counts = queue_counts(items)
    videos = counts["videos"]
    parts = [f"{videos} video" if videos == 1 else f"{videos} videos"]
    for key in ("converting", "done", "queued"):
        if counts[key]:
            parts.append(f"{counts[key]} {key}")
    if counts["error"]:
        parts.append("1 error" if counts["error"] == 1 else f"{counts['error']} errors")
    if counts["canceled"]:
        parts.append(f"{counts['canceled']} canceled")
    return " · ".join(parts)


def pending_count(items) -> int:
    return sum(item.status == "queued" for item in items)


def resolution_label(width: int | None, height: int | None) -> str:
    if not width or not height:
        return ""
    if min(width, height) >= 2000 or max(width, height) >= 3800:
        return "4K"
    for nominal, label in ((1440, "1440p"), (1080, "1080p"), (720, "720p"), (480, "480p")):
        if abs(int(height) - nominal) <= nominal * 0.08:
            return label
    return f"{int(width)}×{int(height)}"


def output_frame_size(width: int | None, height: int | None, layout: str) -> tuple[int, int] | None:
    """Pixel size of the stereo file. Full SBS is the source frame placed twice across."""
    if not width or not height:
        return None
    width = int(width)
    height = int(height)
    if layout == "full_sbs":
        return width * 2, height
    if layout == "full_tb":
        return width, height * 2
    return width, height


def format_output_chip(width: int | None, height: int | None, layout: str) -> str:
    size = output_frame_size(width, height, layout)
    if size is None:
        return ""
    return f"{size[0]} × {size[1]} output"


def format_clock(seconds: float | None) -> str:
    if seconds is None:
        return ""
    total = max(0, int(round(float(seconds))))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def format_bytes(size: int | None) -> str:
    if size is None:
        return ""
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.0f} KB"
    if size < 1024**3:
        return f"{max(1, round(size / 1024 / 1024))} MB"
    return f"{size / 1024**3:.1f} GB"


def format_fps(fps: float | None) -> str:
    if not fps:
        return ""
    text = f"{float(fps):.3f}".rstrip("0").rstrip(".")
    return f"{text} fps"


def format_clip_meta(item: QueueItem) -> str:
    parts = [item.path.name]
    label = resolution_label(item.width, item.height)
    if label:
        parts.append(label)
    fps = format_fps(item.fps)
    if fps:
        parts.append(fps)
    if item.duration_s:
        parts.append(format_clock(item.duration_s))
    return " · ".join(parts)


def format_item_detail(item: QueueItem, layout: str, codec: str) -> str:
    label = resolution_label(item.width, item.height) or "Video"
    target = f"{label} → {layout_phrase(layout)} {codec_short(codec)}".strip()
    if item.status == "converting":
        extras = []
        if item.rate_fps:
            extras.append(f"{item.rate_fps:.1f} fps")
        if item.eta_s is not None:
            extras.append(f"{format_clock(item.eta_s)} left")
        return " · ".join([target, *extras])
    if item.status == "done":
        size = format_bytes(item.output_bytes)
        return " · ".join(part for part in (target, size) if part)
    if item.status == "error":
        return item.error or "Something went wrong"
    if item.status == "canceled":
        return "Canceled"
    return f"{target} · Waiting"


def default_output_dir() -> Path:
    """Folder converted videos are written to.

    The default is ``output`` next to the app (the repo root in a checkout).
    ``MONO2VR_OUTPUT_DIR`` replaces that folder. The user profile is not used.
    """
    override = os.environ.get("MONO2VR_OUTPUT_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parent.parent / "output"


def short_gpu_name(name: str) -> str:
    text = " ".join(name.split())
    for prefix in ("NVIDIA GeForce ", "NVIDIA ", "GeForce "):
        if text.startswith(prefix):
            text = text[len(prefix) :]
    return text


def gpu_status_text(name: str | None, busy: bool) -> str:
    if not name:
        return "CPU fallback · Converting" if busy else "CPU fallback"
    state = "Converting" if busy else "Ready"
    return f"{short_gpu_name(name)} · {state}"


def detect_gpu_name() -> str | None:
    """GPU name from nvidia-smi, or None when the machine has no NVIDIA driver."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        completed = subprocess.run(
            [exe, "--query-gpu=name", "--format=csv,noheader"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    return lines[0] if lines else None


def reveal_target(path: Path) -> Path:
    """Folder to open for Show in Folder."""
    path = Path(path)
    return path if path.is_dir() else path.parent


def reveal_in_folder(path: Path) -> None:
    folder = reveal_target(path)
    if os.name == "nt":
        os.startfile(folder)  # type: ignore[attr-defined]
        return
    command = ["open", str(folder)] if sys_platform_is_mac() else ["xdg-open", str(folder)]
    subprocess.Popen(command)


def sys_platform_is_mac() -> bool:
    import sys

    return sys.platform == "darwin"
