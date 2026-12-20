"""Command line entry point. ``python -m mono2vr.cli --help``"""

from __future__ import annotations

import argparse
import logging
import sys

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
from mono2vr.paths import apply_local_env


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mono2vr",
        description="Convert one 2D video into side-by-side stereo for a VR headset.",
    )
    parser.add_argument("-i", "--input", action="append", help="Input video or a folder of videos. Repeatable.")
    parser.add_argument("-o", "--output", help="Output folder.")
    parser.add_argument(
        "--backend",
        default=DEFAULT_BACKEND,
        help=f"Depth model. Default: {DEFAULT_BACKEND}. Use --list-backends.",
    )
    parser.add_argument("--list-backends", action="store_true", help="Print the built-in depth backends and exit.")
    parser.add_argument("--layout", default="full_sbs", choices=LAYOUTS, help="Stereo layout. Default: full_sbs.")
    parser.add_argument(
        "--method",
        default=DEFAULT_METHOD,
        help=f"iw3 stereo method. Default: {DEFAULT_METHOD}.",
    )
    parser.add_argument(
        "--inpaint-model",
        default=None,
        help="Inpaint checkpoint name. Unset uses iw3's light_inpaint_v1.",
    )
    parser.add_argument(
        "--mask-inner-dilation",
        type=int,
        default=0,
        help="Pixels to dilate the inpaint mask inward. Default: 0.",
    )
    parser.add_argument(
        "--mask-outer-dilation",
        type=int,
        default=0,
        help="Pixels to dilate the inpaint mask outward. Default: 0.",
    )
    parser.add_argument(
        "--inpaint-mask-dilation",
        type=int,
        default=DEFAULT_INPAINT_MASK_DILATION,
        help=(
            "Pixels to expand the forward_inpaint disocclusion mask before filling. "
            f"Default: {DEFAULT_INPAINT_MASK_DILATION}. 0 disables."
        ),
    )
    parser.add_argument(
        "--inpaint-mask-feather",
        type=int,
        default=DEFAULT_INPAINT_MASK_FEATHER,
        help=(
            "Soft blend width, in pixels, around the dilated forward_inpaint mask. "
            f"Default: {DEFAULT_INPAINT_MASK_FEATHER}. 0 disables."
        ),
    )
    parser.add_argument(
        "--synthetic-view",
        default="both",
        choices=("both", "right", "left"),
        help="Which eye to synthesize. Default: both.",
    )
    parser.add_argument(
        "--pix-fmt",
        default=DEFAULT_PIX_FMT,
        help=f"Pixel format. Default: {DEFAULT_PIX_FMT} (8-bit). yuv420p10le is 10-bit HEVC Main 10.",
    )
    parser.add_argument(
        "--baseline-mode",
        default="auto",
        choices=("auto", "true", "relative"),
        help="auto uses true baseline for metric depth and iw3 divergence for relative depth.",
    )
    parser.add_argument(
        "--strength",
        "--depth-boost",
        type=float,
        default=None,
        help=(
            "Metric mode: depth boost on the 65 mm baseline. "
            "1.0 is a real 65 mm; higher adds pop on wide shots. "
            "Relative mode: iw3 divergence."
        ),
    )
    parser.add_argument(
        "--convergence",
        type=parse_convergence,
        default=None,
        help=(
            "Metric mode: 'auto' (default) sets the screen distance from each scene's nearer depth, "
            "or pass meters for a fixed distance. Relative mode: iw3 convergence, 0 to 1 (default 0.5)."
        ),
    )
    parser.add_argument("--fov-deg", type=float, default=60.0, help="Horizontal field of view when a model has no focal length.")
    parser.add_argument("--focal-px", type=float, default=None, help="Override the focal length in pixels.")
    parser.add_argument(
        "--max-disparity",
        type=float,
        default=0.025,
        help="Comfort clamp as a fraction of the frame width. Default: 0.025.",
    )
    parser.add_argument("--baseline-m", type=float, default=0.065, help="Interpupillary baseline in meters. Default: 0.065.")
    parser.add_argument("--window", type=int, default=16, help="Depth Pro 2 clip length. Default: 16.")
    parser.add_argument("--overlap", type=int, default=4, help="Frames shared by consecutive Depth Pro 2 clips. Default: 4.")
    parser.add_argument(
        "--depth-max-height",
        type=int,
        default=DEFAULT_DEPTH_MAX_HEIGHT,
        help=(
            f"Maximum height for Depth Pro 2 inference. Default: {DEFAULT_DEPTH_MAX_HEIGHT}. "
            "0 uses the source resolution. Warping and output stay at full resolution."
        ),
    )
    parser.add_argument("--scene-detect", action=argparse.BooleanOptionalAction, default=True)
    ema = parser.add_mutually_exclusive_group()
    ema.add_argument("--ema", dest="ema", action="store_true")
    ema.add_argument("--no-ema", dest="ema", action="store_false")
    parser.set_defaults(ema=None)
    parser.add_argument(
        "--codec",
        default=DEFAULT_CODEC,
        help=(
            f"Video encoder. Default: {DEFAULT_CODEC}. "
            "Falls back to libx264 when hevc_nvenc is missing. "
            "nvenc presets use p5."
        ),
    )
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--max-fps", type=float, default=120.0, help="Do not drop 60 fps sources. Default: 120.")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index. -1 is the CPU.")
    parser.add_argument("--low-vram", action="store_true")
    parser.add_argument(
        "--tensorrt",
        default=DEFAULT_TENSORRT,
        choices=TENSORRT_MODES,
        help="TensorRT 11.5 acceleration for Depth Pro 2 and infill: auto (default), on, or off.",
    )
    parser.add_argument(
        "--container",
        default=DEFAULT_CONTAINER,
        choices=CONTAINER_MODES,
        help=(
            "Output container: auto (default; MP4 when compatible, MKV for TrueHD/DTS/FLAC/ASS/PGS), "
            "mp4, or mkv."
        ),
    )
    subs = parser.add_mutually_exclusive_group()
    subs.add_argument(
        "--keep-subtitles",
        dest="keep_subtitles",
        action="store_true",
        help="Preserve subtitle tracks from the source video (default).",
    )
    subs.add_argument(
        "--no-subtitles",
        dest="keep_subtitles",
        action="store_false",
        help="Drop subtitle tracks from the output.",
    )
    parser.set_defaults(keep_subtitles=True)
    parser.add_argument(
        "--passthrough-tracks",
        default=DEFAULT_PASSTHROUGH_TRACKS,
        choices=PASSTHROUGH_MODES,
        help="Source audio/subtitle tracks to preserve: all (default), default, or none.",
    )
    parser.add_argument("--preview-seconds", type=float, default=None, help="Encode only this many seconds.")
    parser.add_argument("--preview-frame", action="store_true", help="Encode a short preview and save a PNG of the first frame.")
    parser.add_argument("--start-time", default=None, help="Start at this offset. Seconds, or hh:mm:ss.")
    parser.add_argument("--gui", action="store_true", help="Open the window instead of converting.")
    parser.add_argument("--protect-borders", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--upscale-4k", action="store_true", help="Lanczos upscale smaller sources to fit 4K before stereo packing")
    parser.add_argument("--interpolate-60", action="store_true", help="Motion-compensated 60 fps export")
    return parser


def main(argv: list[str] | None = None) -> int:
    apply_local_env()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_backends:
        for backend in BACKENDS:
            kind = "metric" if backend.metric else "relative"
            print(f"{backend.id}\t{kind}\t{backend.label}")
        return 0
    if args.gui:
        try:
            from mono2vr.gui import main as gui_main
        except ImportError as exc:
            print(f"The window needs tkinter. {exc}", file=sys.stderr)
            return 1
        gui_main()
        return 0
    if not args.input or not args.output:
        parser.error("-i and -o are required")
    from mono2vr.engine import convert

    job = Job(
        inputs=tuple(args.input),
        output_dir=args.output,
        backend=args.backend,
        layout=args.layout,
        method=args.method,
        inpaint_model=args.inpaint_model,
        mask_inner_dilation=args.mask_inner_dilation,
        mask_outer_dilation=args.mask_outer_dilation,
        inpaint_mask_dilation=args.inpaint_mask_dilation,
        inpaint_mask_feather=args.inpaint_mask_feather,
        synthetic_view=args.synthetic_view,
        pix_fmt=args.pix_fmt,
        baseline_mode=args.baseline_mode,
        strength=args.strength,
        convergence=args.convergence,
        fov_deg=args.fov_deg,
        focal_px=args.focal_px,
        max_disparity_fraction=args.max_disparity,
        baseline_m=args.baseline_m,
        window=args.window,
        overlap=args.overlap,
        depth_max_height=args.depth_max_height,
        scene_detect=args.scene_detect,
        ema=args.ema,
        codec=args.codec,
        crf=args.crf,
        max_fps=args.max_fps,
        gpu=args.gpu,
        low_vram=args.low_vram,
        preview_seconds=args.preview_seconds,
        preview_frame=args.preview_frame,
        start_time=_as_timestamp(args.start_time) if args.start_time else None,
        protect_borders=args.protect_borders,
        upscale_4k=args.upscale_4k,
        interpolate_60=args.interpolate_60,
        tensorrt=args.tensorrt,
        container=args.container,
        keep_subtitles=args.keep_subtitles,
        passthrough_tracks=args.passthrough_tracks,
    )
    try:
        written = convert(job)
    except Exception as exc:
        print(exc, file=sys.stderr)
        return 1
    for path in written:
        print(path)
    return 0


def _as_timestamp(text: str) -> str:
    if ":" in text:
        return text
    from mono2vr.engine import _timestamp

    return _timestamp(float(text))


if __name__ == "__main__":
    raise SystemExit(main())

