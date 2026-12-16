import numpy as np
import pytest

from mono2vr.disparity import (
    BaselineSettings,
    divergence_for_frame,
    focal_px_from_fov,
    full_disparity,
    meters_from_model_depth,
    prepare_metric_depth,
    warp_depth_from_z,
)


def test_zero_parallax_and_signed_disparity():
    assert float(full_disparity(2.0, 1000.0, 0.065, 2.0)) == pytest.approx(0.0)
    assert float(full_disparity(1.0, 1000.0, 0.065, 2.0)) == pytest.approx(32.5)
    assert float(full_disparity(4.0, 1000.0, 0.065, 2.0)) == pytest.approx(-16.25)
    assert float(full_disparity(1.0, 1000.0, 0.130, 2.0)) == pytest.approx(65.0)


def test_warp_depth_clamps_to_the_comfort_range():
    settings = BaselineSettings(
        focal_px=1000.0,
        convergence_m=2.0,
        divergence=5.0,
        frame_height=500,
        frame_width=1000,
        strength=1.0,
    )
    assert float(warp_depth_from_z(2.0, settings)) == pytest.approx(0.5)
    assert float(warp_depth_from_z(1.0, settings)) == pytest.approx(1.0)
    assert float(warp_depth_from_z(4.0, settings)) == pytest.approx(0.175)


def test_divergence_matches_the_row_flow_training_range():
    assert divergence_for_frame(1080, 1920, 0.025, "row_flow_v3") == pytest.approx(5.0)
    assert divergence_for_frame(1920, 1080, 0.025, "row_flow_v3") == pytest.approx(2.8125)


def test_bad_inputs_are_rejected():
    with pytest.raises(ValueError):
        full_disparity(1.0, 1000.0, 0.065, 0.0)
    with pytest.raises(ValueError):
        full_disparity(1.0, 0.0, 0.065, 2.0)
    far = float(full_disparity(float("nan"), 1000.0, 0.065, 2.0))
    assert far < -30.0


def test_polarity():
    flipped = meters_from_model_depth([-2.0, -4.0], "negated")
    assert flipped.tolist() == pytest.approx([2.0, 4.0])
    auto = meters_from_model_depth([-2.0, -8.0, -3.0], "auto")
    assert float(auto[0]) == pytest.approx(2.0)
    kept = meters_from_model_depth([2.0, 4.0], "auto")
    assert float(kept[0]) == pytest.approx(2.0)
    settings = BaselineSettings(
        focal_px=1000.0,
        convergence_m=2.0,
        divergence=5.0,
        frame_height=500,
        frame_width=1000,
    )
    from_meters = prepare_metric_depth(-1.0, settings, polarity="negated")
    assert float(from_meters) == pytest.approx(1.0)


def test_focal_length_from_field_of_view():
    assert focal_px_from_fov(1920, 60) == pytest.approx(960.0 / np.tan(np.deg2rad(30.0)))
