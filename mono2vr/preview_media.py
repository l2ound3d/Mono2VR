"""Frames for the studio preview. PyAV and Pillow are imported when a clip is opened."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

VIEW_ORIGINAL = "Original"
VIEW_SBS = "Full SBS"
VIEW_ANAGLYPH = "Anaglyph 3D"
VIEWS = (VIEW_ORIGINAL, VIEW_SBS, VIEW_ANAGLYPH)
# Letterbox color behind a frame that does not fill the stage.
STAGE_HEX = "#0C0C0E"
STAGE_RGB = (0x0C, 0x0C, 0x0E)


@dataclass(frozen=True)
class MediaInfo:
    width: int
    height: int
    fps: float
    duration_s: float


def probe_media(path: Path) -> MediaInfo:
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        context = stream.codec_context
        width = int(context.width or 0)
        height = int(context.height or 0)
        fps = float(stream.average_rate) if stream.average_rate else 0.0
        duration = 0.0
        if stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration = float(container.duration) / 1_000_000.0
        if width <= 0 or height <= 0:
            frame = next(container.decode(stream), None)
            if frame is not None:
                width = int(frame.width)
                height = int(frame.height)
        return MediaInfo(width=width, height=height, fps=fps, duration_s=duration)


def read_frame(path: Path, seconds: float):
    """One RGB frame. ``seconds`` of 0 is the first frame."""
    import av
    from PIL import Image

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if seconds > 0.05:
            container.seek(int(float(seconds) * av.time_base), backward=True, any_frame=False)
        frame = next(container.decode(stream), None)
        if frame is None:
            raise RuntimeError(f"No video frames in {path}")
        target = max(0.0, float(seconds))
        best = frame
        for _ in range(24):
            stamp = 0.0
            if frame.pts is not None and stream.time_base is not None:
                stamp = float(frame.pts * stream.time_base)
            best = frame
            if stamp + 0.02 >= target:
                break
            nxt = next(container.decode(stream), None)
            if nxt is None:
                break
            frame = nxt
        return Image.fromarray(best.to_ndarray(format="rgb24"))


def anaglyph(image):
    """Red-cyan anaglyph from a side-by-side frame. The result is one eye wide."""
    from PIL import Image

    rgb = image.convert("RGB")
    width, height = rgb.size
    eye = max(1, width // 2)
    left = rgb.crop((0, 0, eye, height))
    right = rgb.crop((width - eye, 0, width, height))
    if right.size != left.size:
        right = right.resize(left.size, Image.Resampling.BILINEAR)
    red, _, _ = left.split()
    _, green, blue = right.split()
    return Image.merge("RGB", (red, green, blue))


def contain(image, width: int, height: int, background=STAGE_RGB):
    """Scale the whole frame so it fits inside the box, centered.

    Nothing is cropped. Bars in ``background`` fill the unused sides.
    """
    from PIL import Image

    width = max(2, int(width))
    height = max(2, int(height))
    scale = min(width / image.width, height / image.height)
    fitted_w = max(1, min(width, int(round(image.width * scale))))
    fitted_h = max(1, min(height, int(round(image.height * scale))))
    resized = image.resize((fitted_w, fitted_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (width, height), background)
    left = (width - fitted_w) // 2
    top = (height - fitted_h) // 2
    canvas.paste(resized, (left, top))
    return canvas


def with_rounded_corners(image, radius: int):
    from PIL import Image, ImageDraw

    image = image.convert("RGBA")
    mask = Image.new("L", image.size, 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle((0, 0, image.size[0], image.size[1]), radius=radius, fill=255)
    image.putalpha(mask)
    return image


def prepare_preview_frame(path: Path, seconds: float, view: str, box: tuple[int, int], stereo: bool):
    frame = read_frame(path, seconds)
    if view == VIEW_ANAGLYPH and stereo:
        frame = anaglyph(frame)
    image = contain(frame, box[0], box[1])
    return with_rounded_corners(image, 18)
