"""Run a conversion. The mock backend stays on CPU. Everything else goes through iw3."""

from __future__ import annotations

import logging
import mimetypes
import sys
from pathlib import Path

from mono2vr.backends import get_backend
from mono2vr.disparity import BaselineSettings, divergence_for_frame, focal_px_from_fov
from mono2vr.job import Job, expand_inputs, resolve_job, upscale_size
from mono2vr.mock_render import convert_mock
from mono2vr.naming import make_output_name
from mono2vr.paths import apply_local_env, local_root, project_root, work_dir
from mono2vr.progress import make_tqdm

logger = logging.getLogger("mono2vr")

_MIME = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
    ".ts": "video/mp2t",
    ".m2ts": "video/mp2t",
    ".mpg": "video/mpeg",
    ".mpeg": "video/mpeg",
    ".wmv": "video/x-ms-wmv",
}


def convert(job: Job, progress=None, stop_event=None) -> list[Path]:
    """Convert each input video. Returns the stereo files that were written."""
    apply_local_env()
    job = resolve_job(job)
    files = expand_inputs(tuple(Path(item) for item in job.inputs))
    job.output_dir = Path(job.output_dir)
    job.output_dir.mkdir(parents=True, exist_ok=True)
    _log_job(job)
    if job.backend == "mock":
        written: list[Path] = []
        for video in files:
            if stop_event is not None and stop_event.is_set():
                logger.info("Stopped.")
                break
            output = convert_mock(job, video, progress=progress, stop_event=stop_event)
            logger.info("Wrote %s", output)
            written.append(output)
        return written
    return _convert_iw3(job, files, progress, stop_event)


def _log_job(job: Job) -> None:
    logger.info(
        "Backend %s, %s mode, layout %s, method %s, encoder %s, %s, tensorrt %s, container %s, tracks %s (subs %s)",
        job.backend,
        job.baseline_mode,
        job.layout,
        job.method,
        job.codec,
        job.pix_fmt,
        job.tensorrt,
        job.container,
        job.passthrough_tracks,
        "on" if job.keep_subtitles else "off",
    )
    if job.baseline_mode == "true":
        screen = "auto" if job.convergence is None else f"{job.convergence:.2f} m"
        logger.info(
            "True baseline %.0f mm, depth boost %.2f, screen %s, comfort clamp %.1f%% of width",
            job.baseline_m * 1000.0,
            job.strength,
            screen,
            job.max_disparity_fraction * 100.0,
        )
    else:
        logger.info("Relative depth: divergence %.2f, convergence %.2f", job.strength, job.convergence)
    if job.method == "forward_inpaint":
        logger.info(
            "Cleaner mask: outer dilation %d px, feather %d px",
            job.inpaint_mask_dilation,
            job.inpaint_mask_feather,
        )


def _convert_iw3(job: Job, files: list[Path], progress, stop_event) -> list[Path]:
    if "inpaint" in job.method:
        from mono2vr.inpaint_cache import ensure_inpaint_weights

        ensure_inpaint_weights()
    _ensure_nunif()
    _register_mime()
    try:
        import mono2vr.depth_pro2  # noqa: F401  (registers DP2_* with iw3)
        from iw3.depth_model_factory import create_depth_model
        from iw3.utils import create_parser, iw3_main, set_state_args

        _install_cleaner_mask(job)
        status_cb = (lambda stage: progress(0, None, stage)) if progress is not None else None
        _install_inpaint_trt(job, status_cb)
    except ImportError as exc:
        raise RuntimeError(
            "iw3 could not be imported. Run scripts/setup.ps1 so the nunif submodule, "
            f"the CUDA build of PyTorch, and Depth Pro 2 are installed. ({exc})"
        ) from exc

    spec = get_backend(job.backend)
    try:
        model = create_depth_model(spec.id)
    except ValueError as exc:
        raise RuntimeError(
            f"iw3 has no depth model named {spec.id}. Names are case-sensitive. ({exc})"
        ) from exc

    parser = create_parser(required_true=False)
    written: list[Path] = []
    for video in files:
        if stop_event is not None and stop_event.is_set():
            logger.info("Stopped.")
            break
        height, width, fps = _probe(video)
        native = (width, height)
        if job.upscale_4k:
            width, height = upscale_size(width, height)
        enlarged = (width, height) != native
        settings = _settings_for(job, height, width)
        if enlarged and job.focal_px is not None:
            settings.focal_px *= width / native[0]
        _prepare_model(model, spec, job, settings, status_callback=status_cb)
        from mono2vr.audio import choose_container, probe_tracks

        tracks = probe_tracks(video)
        decision = choose_container(
            tracks,
            container_mode=job.container,
            keep_subtitles=job.keep_subtitles,
            passthrough_tracks=job.passthrough_tracks,
        )
        if decision.reason:
            logger.info("%s", decision.reason)
        preview = job.preview_seconds is not None or job.preview_frame
        suffix = ("_4K" if enlarged else "") + ("_60fps" if job.interpolate_60 else "")
        output = job.output_dir / make_output_name(video.stem + suffix + video.suffix,
                                                    job.layout, preview=preview, ext=decision.ext)
        from mono2vr import borders, cadence, warp

        def phase(name):
            logger.info(name)
            if progress:
                progress(0, None, name)

        with cadence.scratch(work_dir()) as folder:
            source = video
            if cadence.needs_unpack(video):
                phase("Repairing AVI timestamps")
                source = cadence.repair_avi(video, folder, stop_event)
                if source is None:
                    break
            # An AVI seek starts at a keyframe, and packet cutoffs can drop buffered B frames.
            # Feed iw3 a complete, lossless short clip so its decoder drains at EOF.
            exact_clip = source.suffix.lower() == ".avi" and job.preview_seconds is not None
            if exact_clip:
                phase("Preparing frame-accurate AVI sample")
                start = _parse_timestamp(job.start_time or "0")
                clip = folder / "sample.mkv"
                if not cadence.run_ffmpeg(["-ss", str(start), "-i", str(source), "-map", "0:v:0",
                                           "-t", str(job.preview_seconds), "-c:v", "ffv1", str(clip)], folder, stop_event):
                    break
                source = clip
            render_target = folder / "stereo.mp4"
            args = parser.parse_args([])
            _fill_args(args, job, settings, source, render_target, fps)
            if enlarged:
                args.vf = f"scale={width}:{height}:flags=lanczos"
                phase(f"Lanczos upscale to {width} Ã— {height}")
            if exact_clip:
                args.start_time = args.end_time = None
            set_state_args(args, stop_event=stop_event, tqdm_fn=make_tqdm(progress), depth_model=model)
            forward = job.method in {"forward", "forward_fill", "forward_inpaint"}
            args.preserve_screen_border = job.protect_borders and not forward
            logger.info("%s: %dx%d, divergence %.3f, protected borders %s",
                        video.name, width, height, args.divergence, job.protect_borders)
            large_warp = job.method == "forward_inpaint" and width * height >= 3840 * 2100
            with borders.protect(job.protect_borders and forward), warp.accelerate(large_warp):
                iw3_main(args)
            if stop_event is not None and stop_event.is_set():
                break
            if not render_target.is_file():
                raise RuntimeError(f"iw3 did not write {render_target}")
            if job.interpolate_60 and not job.preview_frame:
                phase("Interpolating stereo to 60 fps")
                render_target = cadence.interpolate(render_target, folder, job, stop_event)
                if render_target is None:
                    break
            phase("Finalizing video and audio")
            try:
                _remux_audio(render_target, output, video, job, tracks=tracks, decision=decision,
                             exact_start=start if exact_clip else None, stop_event=stop_event, phase=phase)
            except InterruptedError:
                if stop_event is not None and stop_event.is_set():
                    break
                raise
            phase("Checking frame cadence")
            report = cadence.validate(output, stop_event, progress=progress)
            if report is None:
                break
            if report["irregular"] or report["possible_repeats"] >= max(3, report["frames"] * .01):
                phase(f'Cadence warning Â· {report["irregular"]} timing gaps Â· {report["possible_repeats"]} possible repeats')
            else:
                phase(f'Cadence checked Â· {report["frames"]} frames Â· {report["fps"]:g} fps')
        if not output.is_file():
            raise RuntimeError(f"Muxing did not write {output}")
        if preview:
            png = output.with_suffix(".png")
            _save_first_frame(output, png)
            logger.info("Wrote %s", png)
        logger.info("Wrote %s", output)
        written.append(output)
    return written


def _prepare_model(model, spec, job: Job, settings: BaselineSettings, status_callback=None) -> None:
    if spec.id.startswith("DP2_"):
        model.configure_baseline(
            settings,
            window=job.window,
            overlap=job.overlap,
            emit_positive=job.baseline_mode == "true",
            depth_max_height=job.depth_max_height,
            tensorrt=job.tensorrt,
            status_callback=status_callback,
        )
    if job.baseline_mode != "true":
        return
    if spec.metric and not spec.id.startswith("DP2_") and hasattr(model, "force_disparity"):
        # iw3's metric video models default to a disparity output. Meters are
        # what the baseline formula needs, and those meters come back negated.
        model.force_disparity = False
    from mono2vr.baseline import install_true_baseline

    install_true_baseline(model, settings, polarity=spec.polarity, dilate=spec.id.startswith("DP2_"))


def _settings_for(job: Job, height: int, width: int) -> BaselineSettings:
    spec = get_backend(job.backend)
    focal = job.focal_px
    if job.baseline_mode == "true" and spec.focal == "fov" and focal is None:
        focal = focal_px_from_fov(width, job.fov_deg)
    divergence = None
    if job.baseline_mode == "true":
        divergence = divergence_for_frame(height, width, job.max_disparity_fraction, job.method)
    return BaselineSettings(
        baseline_m=job.baseline_m,
        strength=float(job.strength),
        convergence_m=None if job.convergence is None else float(job.convergence),
        max_disparity_fraction=job.max_disparity_fraction,
        fov_deg=job.fov_deg,
        focal_px=focal,
        method=job.method,
        divergence=divergence,
        frame_height=height,
        frame_width=width,
    )


def _fill_args(args, job: Job, settings: BaselineSettings, video: Path, output: Path, fps: float) -> None:
    args.input = str(video)
    args.output = str(output)
    args.yes = True
    args.method = job.method
    args.depth_model = job.backend
    args.gpu = [job.gpu]
    args.max_fps = job.max_fps
    args.crf = job.crf
    args.video_codec = job.codec
    # NVENC preset p5. Software encoders keep the medium x264/x265 preset.
    # batch_size and compile stay at iw3's parser defaults (batch size 2,
    # compile off). DP2_S, VDA_S, and forward_inpaint do not use a larger
    # batch, and Depth Pro 2's compile() does nothing on Windows without Triton.
    args.preset = "p5" if "nvenc" in job.codec else "medium"
    args.inpaint_model = job.inpaint_model
    args.mask_inner_dilation = job.mask_inner_dilation
    # forward_inpaint owns its outer dilation. Other methods keep the legacy knob.
    if job.method == "forward_inpaint":
        args.mask_outer_dilation = int(job.inpaint_mask_dilation)
    else:
        args.mask_outer_dilation = job.mask_outer_dilation
    args.synthetic_view = job.synthetic_view
    args.pix_fmt = job.pix_fmt
    args.video_format = "mp4"
    args.low_vram = job.low_vram
    args.max_workers = 0
    args.metadata = None
    args.edge_dilation = list(job.edge_dilation)
    args.half_sbs = job.layout == "half_sbs"
    args.tb = job.layout == "full_tb"
    args.half_tb = job.layout == "half_tb"
    args.scene_detect = job.scene_detect
    args.scene_cache_dir = str(local_root() / "cache" / "scenes")
    Path(args.scene_cache_dir).mkdir(parents=True, exist_ok=True)
    if job.baseline_mode == "true":
        # "none" is preserved by iw3. Leaving the mapper unset would select
        # div_6 for a metric model and bend the linear disparity.
        args.mapper = "none"
        args.foreground_scale = 0
        args.ema_normalize = False
        args.divergence = settings.divergence
        args.convergence = 0.5
    else:
        args.ema_normalize = bool(job.ema)
        args.divergence = job.strength
        args.convergence = job.convergence
    if job.start_time:
        args.start_time = job.start_time
    end = _preview_end(job, fps)
    if end is not None:
        args.end_time = _timestamp(end)


def _preview_end(job: Job, fps: float) -> float | None:
    start = _parse_timestamp(job.start_time) if job.start_time else 0.0
    if job.preview_seconds is not None:
        return start + float(job.preview_seconds)
    if job.preview_frame:
        # A still needs enough frames for one Depth Pro 2 clip, then the flush.
        return start + max(1.0, job.window / max(fps, 1.0))
    return None


def _remux_audio(
    video_path: Path,
    output: Path,
    source: Path,
    job: Job,
    *,
    tracks=None,
    decision=None,
    exact_start=None,
    stop_event=None,
    phase=None,
) -> None:
    from mono2vr.audio import aligned_audio_span, encoded_origin_seconds, remux_with_source_audio, video_duration_seconds

    scratch = video_path.parent / f"tracks.mux{output.suffix}"
    audio_start = None
    audio_end = None
    partial = job.preview_seconds is not None or job.preview_frame or bool(job.start_time)
    if partial:
        duration = video_duration_seconds(video_path)
        if duration > 0:
            origin = exact_start if exact_start is not None else encoded_origin_seconds(
                source, _parse_timestamp(job.start_time) if job.start_time else None)
            audio_start, audio_end = aligned_audio_span(origin, duration)
            logger.info("Audio/subtitles %.2f s to %.2f s of the source, matching the frames written.", audio_start, audio_end)
        else:
            logger.warning("The written video duration could not be read, so the full source tracks were copied.")
    try:
        status = remux_with_source_audio(
            video_path,
            source,
            output,
            scratch,
            audio_start=audio_start,
            audio_end=audio_end,
            container=job.container,
            keep_subtitles=job.keep_subtitles,
            passthrough_tracks=job.passthrough_tracks,
            decision=decision,
            tracks=tracks,
            stop_event=stop_event,
            phase=phase,
        )
    except Exception as exc:
        if isinstance(exc, InterruptedError) and stop_event is not None and stop_event.is_set():
            raise
        if video_path != output:
            # Keep the finished render outside the job's disposable folder.
            if video_path.is_file() and video_path.parent.parent == work_dir():
                saved = work_dir() / f"{video_path.parent.name}-render{video_path.suffix}"
                video_path.rename(saved)
                raise RuntimeError(f"Finalization failed. Render saved at {saved}. {exc}") from exc
            raise
        logger.warning("Could not copy the source tracks (%s). The file keeps what iw3 wrote.", exc)
        return
    if status == "copied":
        n_audio = len(decision.selected_audio) if decision is not None else 0
        n_subs = len(decision.selected_subtitles) if decision is not None else 0
        n_chap = (tracks.chapters if tracks is not None and audio_start is None else 0)
        if audio_start is not None:
            logger.info(
                "Copied %d audio track(s) and %d subtitle track(s) for the frames written.",
                n_audio,
                n_subs,
            )
        else:
            logger.info(
                "Preserved %d audio track(s), %d subtitle track(s), %d chapter(s) in %s.",
                n_audio,
                n_subs,
                n_chap,
                output.suffix,
            )
    elif status == "stripped":
        logger.info("Passthrough disabled; wrote video-only %s.", output.suffix)
    else:
        logger.info("The source has no audio or subtitle tracks.")


def _save_first_frame(video: Path, png: Path) -> None:
    import av
    from PIL import Image

    with av.open(str(video)) as container:
        for frame in container.decode(container.streams.video[0]):
            Image.fromarray(frame.to_ndarray(format="rgb24")).save(png)
            return


def _probe(video: Path) -> tuple[int, int, float]:
    import av

    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        frame = next(container.decode(stream), None)
        if frame is None:
            raise RuntimeError(f"No video frames in {video}")
        rate = float(stream.average_rate) if stream.average_rate else 30.0
        return int(frame.height), int(frame.width), rate


def _install_cleaner_mask(job: Job) -> None:
    """Dilation and feather for forward_inpaint. Preview and full converts share this path."""
    from mono2vr.inpaint_mask import configure_cleaner_mask

    if job.method == "forward_inpaint":
        configure_cleaner_mask(job.inpaint_mask_dilation, job.inpaint_mask_feather)
    else:
        configure_cleaner_mask(0, 0)


def _install_inpaint_trt(job: Job, status_callback=None) -> None:
    """Wire TensorRT 11.5 acceleration into light_video_inpaint_v1 when enabled."""
    from mono2vr.trt import configure_inpaint_trt

    if "inpaint" in job.method:
        configure_inpaint_trt(job.tensorrt, status_callback=status_callback)
    else:
        configure_inpaint_trt("off")


def _ensure_nunif() -> None:
    root = project_root() / "third_party" / "nunif"
    if not (root / "iw3" / "utils.py").is_file():
        raise RuntimeError("nunif is not checked out. From the project folder run: git submodule update --init")
    entry = str(root)
    if entry not in sys.path:
        sys.path.insert(0, entry)


def _register_mime() -> None:
    for suffix, mime in _MIME.items():
        mimetypes.add_type(mime, suffix)


def _timestamp(seconds: float) -> str:
    # iw3 accepts fractional seconds. Preserve the same precision as the preview start.
    return f"{max(0.0, seconds):.3f}"


def _parse_timestamp(text: str) -> float:
    parts = [float(part) for part in str(text).split(":")]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 1:
        return parts[0]
    raise ValueError(f"Could not read a timestamp from {text!r}.")

