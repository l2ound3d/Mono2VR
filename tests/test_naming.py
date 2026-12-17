import pytest

from mono2vr.naming import make_output_name


def test_player_suffixes():
    assert make_output_name("clip.mp4", "full_sbs") == "clip_LRF_Full_SBS.mp4"
    assert make_output_name("clip.mkv", "half_sbs") == "clip_Half_SBS.mp4"
    assert make_output_name("clip.mov", "full_tb") == "clip_Full_TB.mp4"
    assert make_output_name("clip.avi", "half_tb") == "clip_Half_TB.mp4"
    assert "LRF" not in make_output_name("clip.mp4", "half_sbs")


def test_preview_and_still_names():
    assert make_output_name("clip.mp4", "full_sbs", preview=True) == "clip_preview_LRF_Full_SBS.mp4"
    assert make_output_name("clip.mp4", "full_sbs", preview=True, ext=".png") == "clip_preview_LRF_Full_SBS.png"
    assert make_output_name("clip.mp4", "half_tb", preview=True) == "clip_preview_Half_TB.mp4"


def test_smb_characters_are_replaced():
    assert make_output_name('a:b*c?.mp4', "full_sbs") == "a_b_c__LRF_Full_SBS.mp4"


def test_colon_in_the_title_is_kept():
    # On Windows, Path("a:b.mp4").stem is "b" because "a:" is read as a drive.
    assert make_output_name("a:b.mp4", "full_sbs") == "a_b_LRF_Full_SBS.mp4"
    assert make_output_name(r"D:\clips\a:b.mp4", "half_sbs") == "a_b_Half_SBS.mp4"
    assert make_output_name("D:/clips/film.mp4", "full_sbs") == "film_LRF_Full_SBS.mp4"


def test_unknown_layout():
    with pytest.raises(ValueError):
        make_output_name("clip.mp4", "anaglyph")
