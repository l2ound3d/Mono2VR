import numpy as np
import pytest

from mono2vr.disparity import (
    BaselineSettings,
    SceneConvergence,
    divergence_for_frame,
    focal_px_from_fov,
    full_disparity,
    implied_fov_deg,
    meters_from_model_depth,
    nearer_convergence_m,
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
    assert implied_fov_deg(focal_px_from_fov(1920, 60), 1920) == pytest.approx(60.0)
    # A 7750 px estimate on a 1920-wide frame is a long lens, about 14 degrees.
    assert implied_fov_deg(7750, 1920) == pytest.approx(14.1, abs=0.2)


def test_depth_boost_scales_the_65_mm_baseline():
    settings = BaselineSettings(baseline_m=0.065, strength=2.0)
    assert settings.effective_baseline_m == pytest.approx(0.130)
    plain = float(full_disparity(1.0, 1000.0, 0.065, 2.0))
    boosted = float(full_disparity(1.0, 1000.0, settings.effective_baseline_m, 2.0))
    assert boosted == pytest.approx(plain * 2.0)


def _bridge_scene():
    """People at 12 m across the near half, the bridge at 40 m across the far half."""
    depth = np.empty((64, 64), dtype=np.float64)
    depth[:, :32] = 12.0
    depth[:, 32:] = 40.0
    return depth


def _bridge_settings(convergence):
    return BaselineSettings(
        focal_px=7750.0,
        convergence_m=convergence,
        max_disparity_fraction=0.025,
        frame_height=800,
        frame_width=1920,
        strength=1.0,
        method="row_flow_v3",
        divergence=divergence_for_frame(800, 1920, 0.025, "row_flow_v3"),
    )


def test_fixed_screen_distance_flattens_a_far_subject():
    depth = _bridge_scene()
    assert nearer_convergence_m(depth) == pytest.approx(12.0)
    flat = warp_depth_from_z(depth, _bridge_settings(2.0))
    assert float(flat.max()) == pytest.approx(0.0, abs=1e-6)
    assert float(flat.min()) == pytest.approx(0.0, abs=1e-6)
    held = warp_depth_from_z(depth, _bridge_settings(nearer_convergence_m(depth)))
    assert float(held[0, 0]) == pytest.approx(0.5, abs=1e-3)
    assert float(held[0, 63]) < 0.35
    assert float(held[0, 63]) > 0.05


def test_auto_screen_distance_holds_until_the_next_scene():
    state = SceneConvergence()
    opening = np.full((32, 32), 12.0)
    later = np.full((32, 32), 3.0)
    assert state.resolve(opening) == pytest.approx(12.0)
    assert state.resolve(later) == pytest.approx(12.0)
    state.reset()
    assert state.resolve(later) == pytest.approx(3.0)
