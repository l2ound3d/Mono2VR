import os
import subprocess
import sys

import av
import numpy as np
import pytest
from PIL import Image

from mono2vr.audio import audio_payloads
from mono2vr.cli import build_parser
from mono2vr.disparity import BaselineSettings, full_disparity
from mono2vr.engine import convert
from mono2vr.job import Job
from mono2vr.mock_render import render_sbs_frame, write_synthetic_video
from mono2vr.paths import project_root


def _frame():
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    image[:, 20, :] = 255
    return image


def _settings():
    return BaselineSettings(
        focal_px=64.0,
        convergence_m=2.0,
        max_disparity_fraction=0.2,
        frame_height=48,
        frame_width=64,
        strength=1.0,
    )


def test_layout_shapes_and_near_shift():
    frame = _frame()
    settings = _settings()
    disparity = float(full_disparity(1.0, 64.0, 0.065, 2.0))
    assert disparity == pytest.approx(2.08)
    shift = int(np.round(disparity / 2.0))
    assert shift == 1
    full = render_sbs_frame(frame, settings, "full_sbs")
    assert full.shape == (48, 128, 3)
    assert int(full[10, 20 + shift, 0]) == 255
    assert int(full[10, 20, 0]) == 0
    assert int(full[10, 64 + (20 - shift), 0]) == 255
    assert render_sbs_frame(frame, settings, "half_sbs").shape == (48, 64, 3)
    assert render_sbs_frame(frame, settings, "full_tb").shape == (96, 64, 3)
    assert render_sbs_frame(frame, settings, "half_tb").shape == (48, 64, 3)


def test_mock_file_keeps_audio_and_the_player_name(tmp_path):
    source = tmp_path / "scene.mp4"
    frames = [_frame() for _index in range(4)]
    write_synthetic_video(source, frames, fps=10, audio=True)
    output_dir = tmp_path / "out"
    written = convert(
        Job(
            inputs=(source,),
            output_dir=output_dir,
            backend="mock",
            layout="full_sbs",
            focal_px=64.0,
            max_disparity_fraction=0.2,
            convergence=2.0,
            strength=1.0,
            preview_frame=True,
        )
    )
    assert len(written) == 1
    output = written[0]
    assert output.name == "scene_preview_LRF_Full_SBS.mp4"
    assert output.is_file()
    png = output.with_suffix(".png")
    assert png.is_file()
    still = np.array(Image.open(png))
    assert still.shape[1] == 128
    assert int(still[10, 21, 0]) == 255
    with av.open(str(output)) as container:
        frame = next(container.decode(container.streams.video[0]))
        assert frame.width == 128
        assert frame.height == 48
    source_audio = audio_payloads(source)
    assert source_audio
    assert audio_payloads(output) == source_audio


def test_half_and_top_bottom_files(tmp_path):
    source = tmp_path / "scene.mp4"
    write_synthetic_video(source, [_frame(), _frame()], fps=10, audio=False)
    for layout, width, height in (("half_sbs", 64, 48), ("full_tb", 64, 96), ("half_tb", 64, 48)):
        folder = tmp_path / layout
        output = convert(
            Job(
                inputs=(source,),
                output_dir=folder,
                backend="mock",
                layout=layout,
                focal_px=64.0,
                max_disparity_fraction=0.2,
            )
        )[0]
        with av.open(str(output)) as container:
            frame = next(container.decode(container.streams.video[0]))
            assert (frame.width, frame.height) == (width, height)


def test_cli_help_and_mock_convert(tmp_path):
    args = build_parser().parse_args(["-i", "a.mp4", "-o", "out", "--backend", "mock"])
    assert args.ema is None
    env = os.environ.copy()
    env["MONO2VR_LOCAL"] = str(project_root() / ".local")
    help_run = subprocess.run(
        [sys.executable, "-m", "mono2vr.cli", "--help"],
        cwd=project_root(),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_run.returncode == 0
    assert "baseline" in help_run.stdout.lower()
    bare = subprocess.run(
        [sys.executable, "-m", "mono2vr.cli"],
        cwd=project_root(),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bare.returncode != 0
    source = tmp_path / "scene.mp4"
    write_synthetic_video(source, [_frame(), _frame()], fps=10, audio=True)
    folder = tmp_path / "cli-out"
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "mono2vr.cli",
            "-i",
            str(source),
            "-o",
            str(folder),
            "--backend",
            "mock",
            "--focal-px",
            "64",
            "--max-disparity",
            "0.2",
        ],
        cwd=project_root(),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert "scene_LRF_Full_SBS.mp4" in run.stdout
    output = folder / "scene_LRF_Full_SBS.mp4"
    assert audio_payloads(output) == audio_payloads(source)
