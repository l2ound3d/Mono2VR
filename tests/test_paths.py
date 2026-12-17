import os
from pathlib import Path

from mono2vr.paths import SystemDriveError, _CACHE_DIRS, apply_local_env, is_system_drive, project_root


def test_system_drive_guard():
    letter = "C"
    assert is_system_drive(letter + ":\\" + "Users" + "\\" + "x")
    assert is_system_drive(letter + ":/" + "Users/x")
    assert is_system_drive(letter.lower() + ":/" + "temp")
    assert not is_system_drive("/work/.local")
    assert not is_system_drive("D" + ":\\" + "videos")
    try:
        apply_local_env(letter + ":/" + "nope")
    except SystemDriveError:
        return
    raise AssertionError("a system-drive cache root was accepted")


def test_caches_stay_under_the_local_root(tmp_path, monkeypatch):
    for key in list(_CACHE_DIRS) + ["MONO2VR_LOCAL"]:
        monkeypatch.setenv(key, os.environ.get(key, "previous"))
    root = tmp_path / "cache-root"
    apply_local_env(root)
    resolved = root.resolve()
    assert Path(os.environ["TEMP"]) == resolved / "tmp"
    assert Path(os.environ["TMP"]) == resolved / "tmp"
    assert Path(os.environ["HF_HOME"]) == resolved / "cache" / "huggingface"
    assert Path(os.environ["TORCH_HOME"]) == resolved / "cache" / "torch"
    assert Path(os.environ["NUNIF_HOME"]) == resolved / "nunif"
    assert Path(os.environ["MONO2VR_LOCAL"]) == resolved
    assert not str(Path(os.environ["TEMP"])).startswith("/tmp")


def test_pytest_tmp_is_project_local(tmp_path):
    root = (project_root() / ".local").resolve()
    assert Path(tmp_path).resolve().is_relative_to(root)
    assert not str(tmp_path).startswith("/tmp")


def test_run_cli_forwards_short_options_verbatim():
    text = (project_root() / "scripts" / "run-cli.ps1").read_text(encoding="utf-8")
    lowered = text.lower()
    assert "param(" not in lowered
    assert "$args" in text
    assert "@cliargs" in lowered


def test_sources_do_not_hardcode_system_locations():
    letter = "C"
    forbidden = (letter + ":\\", letter + ":/")
    root = project_root()
    offenders = []
    for folder in ("mono2vr", "tests", "scripts"):
        for path in (root / folder).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            banned = ("temp" + "file", "gettemp" + "dir")
            if any(needle in text for needle in forbidden + banned):
                offenders.append(str(path.relative_to(root)))
    assert offenders == []
