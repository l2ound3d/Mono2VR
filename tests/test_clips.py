import numpy as np

from mono2vr.clips import OverlapClipBlender, blend_ramp


def _identity(frames):
    return list(frames)


def test_blend_ramp_matches_depth_pro_2():
    np.testing.assert_allclose(blend_ramp(4), [0.8, 0.6, 0.4, 0.2])
    np.testing.assert_allclose(blend_ramp(2), [2.0 / 3.0, 1.0 / 3.0])


def test_identity_roundtrip_of_a_long_clip():
    frames = [float(index) for index in range(40)]
    blender = OverlapClipBlender(16, 4)
    emitted = []
    for frame in frames:
        emitted.extend(blender.push(frame, _identity))
    emitted.extend(blender.flush(_identity))
    assert emitted == frames


def test_second_prediction_is_crossfaded():
    calls = {"n": 0}

    def predict(frames):
        calls["n"] += 1
        value = 10.0 if calls["n"] == 1 else 0.0
        return [value for _frame in frames]

    blender = OverlapClipBlender(4, 2)
    first = []
    for index in range(4):
        first.extend(blender.push(index, predict))
    assert first == [10.0, 10.0]
    second = []
    for index in range(2):
        second.extend(blender.push(index, predict))
    np.testing.assert_allclose(second[0], 20.0 / 3.0)
    np.testing.assert_allclose(second[1], 10.0 / 3.0)


def test_short_video_flushes_every_frame():
    blender = OverlapClipBlender(16, 4)
    emitted = []
    for frame in (1, 2, 3):
        emitted.extend(blender.push(frame, _identity))
    assert emitted == []
    emitted.extend(blender.flush(_identity))
    assert emitted == [1, 2, 3]


def test_scene_reset_drops_the_previous_overlap():
    calls = {"n": 0}

    def predict(frames):
        calls["n"] += 1
        return [float(calls["n"]) for _frame in frames]

    blender = OverlapClipBlender(4, 2)
    emitted = []
    for _index in range(4):
        emitted.extend(blender.push(0, predict))
    emitted.extend(blender.flush(predict))
    blender.reset()
    calls["n"] = 100
    for _index in range(4):
        emitted.extend(blender.push(0, predict))
    emitted.extend(blender.flush(predict))
    assert all(value < 10.0 or value > 90.0 for value in emitted)
    assert len(emitted) == 8
