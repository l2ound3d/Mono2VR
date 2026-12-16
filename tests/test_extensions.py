import pytest

from mono2vr.extensions import apply_disocclusion, m2svid, mv_hevc


def test_later_phases_are_explicit_hooks():
    assert apply_disocclusion(["frame"], mode=None) == ["frame"]
    assert apply_disocclusion(["frame"], mode="iw3") == ["frame"]
    with pytest.raises(NotImplementedError):
        m2svid.run()
    with pytest.raises(NotImplementedError):
        mv_hevc.run()
