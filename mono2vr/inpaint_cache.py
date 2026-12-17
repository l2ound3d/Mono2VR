"""Download iw3's light inpaint weights into the local nunif cache.

``forward_inpaint`` loads ``light_inpaint_v1`` through torch hub. iw3 points
that hub at ``$NUNIF_HOME/iw3/pretrained_models/hub`` and stores each file
under ``checkpoints``. Setup and the first inpaint convert both call
``ensure_inpaint_weights`` so those files are fetched there, after
``NUNIF_HOME`` has been pointed at the project-local folder.
"""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

from mono2vr.paths import SystemDriveError, apply_local_env, is_system_drive, local_root

logger = logging.getLogger("mono2vr")

# Same release files iw3.inpaint_utils uses for light_inpaint_v1.
_RELEASE = "https://github.com/nagadomi/nunif/releases/download/0.0.0/"
INPAINT_WEIGHTS = (
    "iw3_light_inpaint_v1_20250919.pth",
    "iw3_light_video_inpaint_v1_20250919.pth",
)


def inpaint_checkpoint_dir(root: Path | None = None) -> Path:
    """Hub checkpoint folder iw3 reads when it loads an inpaint model."""
    if root is None:
        apply_local_env()
        base = local_root()
    else:
        base = Path(root)
    folder = base / "nunif" / "iw3" / "pretrained_models" / "hub" / "checkpoints"
    if is_system_drive(base) or is_system_drive(folder):
        raise SystemDriveError(
            "Mono2VR will not download inpaint weights onto the Windows system drive. "
            "Set MONO2VR_LOCAL to a folder on another drive."
        )
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def ensure_inpaint_weights(root: Path | None = None) -> list[Path]:
    """Download missing light_inpaint_v1 weights. Files already present are kept."""
    folder = inpaint_checkpoint_dir(root)
    written: list[Path] = []
    for name in INPAINT_WEIGHTS:
        dest = folder / name
        if dest.is_file() and dest.stat().st_size > 0:
            logger.info("Inpaint weights already in %s", dest)
            written.append(dest)
            continue
        _download(_RELEASE + name, dest)
        logger.info("Downloaded inpaint weights to %s", dest)
        written.append(dest)
    return written


def _download(url: str, dest: Path) -> None:
    partial = dest.with_name(dest.name + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "mono2vr"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    if not partial.is_file() or partial.stat().st_size <= 0:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"Download of {url} was empty.")
    partial.replace(dest)
