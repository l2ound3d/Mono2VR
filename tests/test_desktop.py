"""The native window build stays off the system drive and keeps the Tk fallback."""

from mono2vr.paths import project_root


def test_build_script_keeps_cargo_in_the_project_local_folder():
    text = (project_root() / "scripts" / "build-desktop.ps1").read_text(encoding="utf-8")
    assert "CARGO_TARGET_DIR" in text
    assert "CARGO_HOME" in text
    assert "cargo-target" in text
    assert "cargo-home" in text
    assert '$env:TEMP' in text
    assert '$env:TMP' in text
    assert "cargo build --release" in text
    assert "Mono2VR.exe" in text
    assert ".local" in text
    letter = "C"
    assert letter + ":\\" not in text
    assert letter + ":/" not in text


def test_launcher_prefers_the_native_window_and_falls_back_to_tk():
    text = (project_root() / "Mono2VR.bat").read_text(encoding="utf-8")
    assert "Mono2VR.exe" in text
    assert "run-gui.ps1" in text
    lowered = text.lower()
    assert lowered.index("mono2vr.exe") < lowered.index("run-gui.ps1")
