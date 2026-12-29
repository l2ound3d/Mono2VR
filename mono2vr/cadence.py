"""Video timing checks and optional stereo-aware motion interpolation."""
from __future__ import annotations

import logging
from contextlib import contextmanager
from uuid import uuid4
import re
import shutil
import subprocess
import time
from itertools import islice
from pathlib import Path

import av
import numpy as np

log = logging.getLogger("mono2vr")


@contextmanager
def scratch(root):
    folder = root.resolve() / ("encode-" + uuid4().hex)
    folder.mkdir()
    try:
        yield folder
    finally:
        if folder.resolve().parent == root.resolve():
            shutil.rmtree(folder)


def needs_unpack(path: Path) -> bool:
    if path.suffix.lower() != ".avi":
        return False
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        ctx = stream.codec_context
        if ctx.name != "mpeg4":
            return False
        if re.search(rb"DivX[0-9.]+b[0-9]+p", ctx.extradata or b"", re.I):
            return True
        return backwards(container, stream) > 0


def backwards(container, stream):
    stamps = [f.pts for f in islice(container.decode(stream), 300) if f.pts is not None]
    return sum(b < a for a, b in zip(stamps, stamps[1:]))


def run_ffmpeg(args, folder, stop):
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("FFmpeg is required for AVI repair and 60 fps interpolation.")
    with (folder / "ffmpeg.log").open("w+b") as errors:
        with subprocess.Popen([exe, "-nostdin", "-v", "error", "-n", *args],
                              stderr=errors, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
            while proc.poll() is None:
                if stop and stop.is_set():
                    proc.terminate()
                    proc.wait()
                    return False
                try:
                    proc.wait(timeout=0.3)
                except subprocess.TimeoutExpired:
                    pass
            if proc.returncode:
                errors.seek(0)
                raise RuntimeError("FFmpeg failed: " + errors.read(1600).decode(errors="replace"))
    return True


def repair_avi(source, folder, stop=None):
    """Unpack legacy MPEG-4 B frames in a temporary container, never alter the source."""
    fixed = folder / (source.stem + "-unpacked.avi")
    if not run_ffmpeg(["-i", str(source), "-map", "0:v:0", "-c:v", "copy",
                       "-bsf:v", "mpeg4_unpack_bframes", str(fixed)], folder, stop):
        return None
    with av.open(str(fixed)) as c:
        if backwards(c, c.streams.video[0]):
            raise RuntimeError("AVI timestamps still run backwards after unpacking.")
    log.info("Repaired legacy AVI timing without re-encoding. Source tracks remain untouched.")
    return fixed


def interpolate(source, folder, job, stop=None):
    """Split the stereo pair so motion vectors never cross the eye seam."""
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        rate = float(stream.average_rate or stream.guessed_rate)
        duration = float(stream.duration * stream.time_base) if stream.duration else stream.frames / rate
        if rate >= 60 or stream.frames < 3:
            return source
        tb = job.layout.endswith("tb")
        width, height = stream.width // (1 if tb else 2), stream.height // (2 if tb else 1)
    # Tail padding supplies lookahead for the last displayed frame.
    filt = "tpad=stop_mode=clone:stop=3,minterpolate=fps=60:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:scd=fdiff"
    graph = (f"[0:v]split=2[a][b];[a]crop={width}:{height}:0:0:exact=1,{filt}[l];"
             f"[b]crop={width}:{height}:{0 if tb else width}:{height if tb else 0}:exact=1,{filt}[r];"
             f"[l][r]{'vstack' if tb else 'hstack'}[v]")
    dest = folder / "motion.mp4"
    opts = ["-preset", "p5", "-cq", str(job.crf)] if "nvenc" in job.codec else ["-crf", str(job.crf)]
    ok = run_ffmpeg(["-i", str(source), "-filter_complex", graph, "-map", "[v]",
                     "-frames:v", str(round(duration * 60)), "-c:v", job.codec, *opts,
                     "-pix_fmt", job.pix_fmt, str(dest)], folder, stop)
    return dest if ok else None


def validate(path, stop=None, progress=None):
    """Measure timing and isolated near-holds surrounded by motion, excluding static shots."""
    previous = None
    previous_pts = None
    count = irregular = holds = 0
    next_update = 0.0
    a = b = None
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        # Decode independent frames in parallel, retaining presentation order.
        if s.width * s.height >= 3840 * 2160:
            s.thread_count = 8
            s.thread_type = "AUTO"
        rate = float(s.average_rate or s.guessed_rate)
        for f in c.decode(s):
            if stop and stop.is_set():
                return None
            if previous_pts is not None and f.pts is not None:
                irregular += int(abs((f.pts - previous_pts) * float(s.time_base) * rate - 1) > 0.15)
            previous_pts = f.pts
            count += 1
            if progress and time.monotonic() >= next_update:
                progress(count, s.frames or None, "Checking frame cadence")
                next_update = time.monotonic() + 1
            y = f.planes[0]
            deep = f.format.components[0].bits > 8
            plane = np.frombuffer(y, dtype=np.uint16 if deep else np.uint8).reshape(y.height, -1)[:, :y.width]
            pixels = plane[::max(1, y.height // 100), ::max(1, y.width // 320)].astype(np.float32)
            if deep:
                pixels /= 2 ** (f.format.components[0].bits - 8)
            if previous is not None:
                delta = float(np.abs(pixels - previous).mean())
                if a is not None and min(a, delta) > 1.5 and b < 0.1 * min(a, delta):
                    holds += 1
                a, b = b, delta
            previous = pixels
    if not count:
        raise RuntimeError("The encoder produced no video frames.")
    result = dict(frames=count, fps=round(rate, 4), irregular=irregular, possible_repeats=holds)
    log.info("Cadence check %s", result)
    return result
