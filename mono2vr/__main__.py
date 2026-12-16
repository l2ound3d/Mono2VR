"""Open the window. ``python -m mono2vr``"""

from mono2vr.paths import apply_local_env


def main() -> None:
    apply_local_env()
    from mono2vr.gui import main as gui_main

    gui_main()


if __name__ == "__main__":
    main()
