"""Project-local caches. Nothing here is allowed to land on the Windows system drive."""

from __future__ import annotations

import os
from pathlib import Path

_CACHE_DIRS = {
    "HF_HOME": ("cache", "huggingface"),
    "HUGGINGFACE_HUB_CACHE": ("cache", "huggingface", "hub"),
    "HF_HUB_CACHE": ("cache", "huggingface", "hub"),
    "TRANSFORMERS_CACHE": ("cache", "huggingface", "transformers"),
    "TORCH_HOME": ("cache", "torch"),
    "XDG_CACHE_HOME": ("cache", "xdg"),
    "PIP_CACHE_DIR": ("cache", "pip"),
    "UV_CACHE_DIR": ("cache", "uv"),
    "NUNIF_HOME": ("nunif",),
    "MPLCONFIGDIR": ("cache", "matplotlib"),
    "TRITON_CACHE_DIR": ("cache", "triton"),
    "TORCHINDUCTOR_CACHE_DIR": ("cache", "inductor"),
    "NUMBA_CACHE_DIR": ("cache", "numba"),
    "KERAS_HOME": ("cache", "keras"),
    "CUDA_CACHE_PATH": ("cache", "cuda"),
    "TMP": ("tmp",),
    "TEMP": ("tmp",),
    "TMPDIR": ("tmp",),
    "APPDATA": ("appdata",),
    "LOCALAPPDATA": ("localappdata",),
}


class SystemDriveError(RuntimeError):
    """Raised when a cache root would sit on the Windows system drive."""


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def is_system_drive(path: Path | str) -> bool:
    """True for a path whose drive letter is the Windows system drive."""
    return _on_system_drive(path)


def _on_system_drive(path: Path | str) -> bool:
    candidate = Path(path)
    if candidate.drive.upper() == "C:":
        return True
    # pathlib on Linux does not parse a Windows drive letter, so check the text too.
    text = str(path).replace("/", "\\").lstrip("\\")
    return len(text) >= 2 and text[0].upper() == "C" and text[1] == ":"


def local_root() -> Path:
    """Folder that holds the venv, weights, and caches. Honors MONO2VR_LOCAL."""
    env = os.environ.get("MONO2VR_LOCAL")
    if env:
        return Path(env).expanduser().resolve()
    pointer = project_root() / ".mono2vr-local-root"
    if pointer.is_file():
        text = pointer.read_text(encoding="utf-8").strip()
        if text:
            return Path(text).expanduser().resolve()
    return (project_root() / ".local").resolve()


def work_dir() -> Path:
    path = local_root() / "tmp" / "work"
    path.mkdir(parents=True, exist_ok=True)
    return path


def apply_local_env(root: Path | None = None) -> Path:
    """Point download and temp environment variables at the project-local folder.

    Call this before importing torch, huggingface_hub, or iw3. iw3 creates its
    checkpoint directory on import, and it follows NUNIF_HOME.
    """
    chosen = local_root() if root is None else Path(root)
    if _on_system_drive(chosen):
        raise SystemDriveError(
            "Mono2VR will not put the venv, model weights, or temp files on the "
            "Windows system drive. Move the project, or set MONO2VR_LOCAL to a "
            "folder on another drive."
        )
    root = chosen.expanduser().resolve()
    if _on_system_drive(root):
        raise SystemDriveError(
            "Mono2VR will not put the venv, model weights, or temp files on the "
            "Windows system drive. Move the project, or set MONO2VR_LOCAL to a "
            "folder on another drive."
        )
    for key, parts in _CACHE_DIRS.items():
        path = root.joinpath(*parts)
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ["MONO2VR_LOCAL"] = str(root)
    return root
