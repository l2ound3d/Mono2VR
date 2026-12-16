import os
from pathlib import Path

from mono2vr.paths import apply_local_env, project_root


def pytest_configure(config):
    local = project_root() / ".local"
    os.environ["MONO2VR_LOCAL"] = str(local)
    apply_local_env(local)
    Path(config.inipath).parent.joinpath(".local", "tmp", "pytest").mkdir(parents=True, exist_ok=True)
