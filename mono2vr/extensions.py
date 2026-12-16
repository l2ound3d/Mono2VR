"""Extension points that later phases can register. Nothing here runs yet."""

from __future__ import annotations

from typing import Callable

Inpainter = Callable[..., object]
Exporter = Callable[..., object]

_INPAINTERS: dict[str, Inpainter] = {}
_EXPORTERS: dict[str, Exporter] = {}


class NotBuiltYet(NotImplementedError):
    """A later phase owns this. The hook is here so the call site does not move."""


def register_inpainter(name: str, fn: Inpainter) -> None:
    _INPAINTERS[name] = fn


def register_exporter(name: str, fn: Exporter) -> None:
    _EXPORTERS[name] = fn


def apply_disocclusion(frames, mode: str | None = None, **kwargs):
    """Optional disocclusion fill after the stereo warp.

    iw3 already inpaints holes inside its own warp. This hook is for a
    replacement inpainter such as M2SVid. It is not called by the current
    pipeline, because wiring it into iw3's warp would mean editing iw3.
    """
    if not mode or mode == "iw3":
        return frames
    fn = _INPAINTERS.get(mode)
    if fn is None:
        raise NotBuiltYet(f"No disocclusion inpainter named {mode!r} is registered.")
    return fn(frames, **kwargs)


class _M2SVid:
    """Google M2SVid (Apache-2.0). Not wired up in this version."""

    name = "m2svid"

    def run(self, *args, **kwargs):
        raise NotBuiltYet(
            "M2SVid disocclusion inpainting is a later phase. "
            "Register an inpainter with register_inpainter('m2svid', fn)."
        )


class _MvHevc:
    """MV-HEVC export for Apple Vision Pro. Not wired up in this version."""

    name = "mv-hevc"

    def run(self, *args, **kwargs):
        raise NotBuiltYet(
            "MV-HEVC export is a later phase. "
            "Register an exporter with register_exporter('mv-hevc', fn)."
        )


m2svid = _M2SVid()
mv_hevc = _MvHevc()
register_inpainter(m2svid.name, m2svid.run)
register_exporter(mv_hevc.name, mv_hevc.run)
