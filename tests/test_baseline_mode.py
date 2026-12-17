from pathlib import Path

import pytest

from mono2vr.backends import DEFAULT_BACKEND, get_backend, resolve_baseline_mode
from mono2vr.job import Job, parse_convergence, resolve_job


def test_auto_mode_follows_the_backend():
    metric = resolve_job(Job(inputs=(Path("a.mp4"),), output_dir=Path("out"), backend="DP2_H"))
    assert metric.baseline_mode == "true"
    assert metric.strength == 1.0
    assert metric.convergence is None
    assert metric.ema is False

    relative = resolve_job(Job(inputs=(Path("a.mp4"),), output_dir=Path("out"), backend="VDA_S"))
    assert relative.baseline_mode == "relative"
    assert relative.strength == 2.0
    assert relative.convergence == 0.5
    assert relative.ema is True

    da3 = get_backend("Any_V3_Mono")
    assert da3.metric is False
    assert resolve_baseline_mode(da3, "auto") == "relative"


def test_true_baseline_is_refused_for_relative_models():
    with pytest.raises(ValueError):
        resolve_job(Job(inputs=(Path("a.mp4"),), output_dir=Path("out"), backend="VDA_S", baseline_mode="true"))
    with pytest.raises(ValueError):
        resolve_job(Job(inputs=(Path("a.mp4"),), output_dir=Path("out"), backend="Any_V3_Mono", baseline_mode="true"))


def test_relative_convergence_is_not_a_distance():
    with pytest.raises(ValueError):
        resolve_job(Job(inputs=(Path("a.mp4"),), output_dir=Path("out"), backend="VDA_S", convergence=2.0))


def test_default_backend_is_the_small_depth_pro_and_screen_distance_is_auto():
    job = resolve_job(Job(inputs=(Path("a.mp4"),), output_dir=Path("out")))
    assert job.backend == DEFAULT_BACKEND == "DP2_S"
    assert job.convergence is None
    assert job.strength == 1.0
    fixed = resolve_job(Job(inputs=(Path("a.mp4"),), output_dir=Path("out"), convergence=3.5))
    assert fixed.convergence == 3.5
    assert parse_convergence("auto") is None
    assert parse_convergence("  ") is None
    assert parse_convergence("4") == 4.0
    with pytest.raises(ValueError):
        parse_convergence("near")
