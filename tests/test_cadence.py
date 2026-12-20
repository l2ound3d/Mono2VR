"""Border anchoring and timing regression tests."""
from types import SimpleNamespace

import numpy as np

from mono2vr.borders import weights
from mono2vr.cadence import backwards, validate
from mono2vr.bridge import job_from_message
from mono2vr.mock_render import write_synthetic_video


def test_adaptive_preserves_central_disparity_and_extents():
    for w in (832, 1920, 3840):
        shift = w * .0125
        blend = weights(w, shift * 2)
        assert blend[0] == blend[-1] == 0
        assert np.all(blend[w//5:-w//5] == 1)
        np.testing.assert_allclose(blend, blend[::-1])
        for sign in [-1, 1]:
            coords = np.arange(w) + sign * shift * blend
            assert coords.min() == 0 and coords.max() == w - 1
            assert np.all(np.diff(coords) > 0)


def test_legacy_timestamp_detection():
    c = SimpleNamespace(decode=lambda _: (SimpleNamespace(pts=x) for x in (1,2,4,3,5,None,7,6)))
    assert backwards(c, None) == 2


def test_cadence_distinguishes_freezes_from_motion(tmp_path):
    frame = lambda n: np.full((64, 128, 3), n, np.uint8)
    path = tmp_path / "motion.mp4"
    write_synthetic_video(path, [frame(n) for n in [10,60,60,130,170,210,210,210,210]], audio=False)
    r = validate(path)
    assert r["irregular"] == 0 and r["possible_repeats"] == 1


def test_desktop_timing_defaults(tmp_path):
    msg = {"path":str(tmp_path / "video.avi"), "strength":1.0}
    job = job_from_message(msg, preview=True)
    assert job.strength == 1 and job.protect_borders and not job.interpolate_60
    job = job_from_message(dict(msg, protect_borders=False, interpolate_60=True), preview=False)
    assert job.interpolate_60 and not job.protect_borders
