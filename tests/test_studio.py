"""Queue, drop scanning, and the studio window states."""

from pathlib import Path

import pytest

from mono2vr.paths import project_root
from mono2vr.preview_media import STAGE_RGB, anaglyph
from mono2vr.studio import (
    QUALITY_BACKENDS,
    BatchQueue,
    QueueItem,
    advanced_summary,
    collect_videos,
    default_output_dir,
    format_boost,
    format_item_detail,
    format_output_chip,
    gpu_status_text,
    output_frame_size,
    pending_count,
    queue_headline,
    resolution_label,
    reveal_target,
    short_gpu_name,
    split_dnd_paths,
)


def test_folder_scan_is_recursive_and_keeps_supported_videos_only(tmp_path):
    nested = tmp_path / "day" / "morning"
    nested.mkdir(parents=True)
    keep = [
        tmp_path / "one.mp4",
        tmp_path / "Two.MOV",
        nested / "clip.mkv",
        nested / "tape.avi",
        nested / "web.webm",
        tmp_path / "phone.m4v",
    ]
    for path in keep:
        path.write_bytes(b"")
    (tmp_path / "notes.txt").write_text("nope", encoding="utf-8")
    (nested / "still.jpg").write_bytes(b"")
    (nested / "stream.ts").write_bytes(b"")
    (tmp_path / "skip.wmv").write_bytes(b"")

    found = collect_videos([tmp_path])
    assert [path.name for path in found] == [
        "Two.MOV",
        "one.mp4",
        "phone.m4v",
        "clip.mkv",
        "tape.avi",
        "web.webm",
    ]
    assert collect_videos([tmp_path / "one.mp4"]) == [tmp_path / "one.mp4"]
    assert collect_videos([tmp_path / "notes.txt"]) == []
    assert collect_videos([tmp_path / "missing.mp4"]) == []


def test_drop_payload_keeps_paths_that_contain_spaces():
    drive = "C"
    payload = "{" + drive + ":/My Videos/a.mp4} D:/b.mkv {E:/clip name.mov}"
    assert split_dnd_paths(payload) == [drive + ":/My Videos/a.mp4", "D:/b.mkv", "E:/clip name.mov"]


def test_queue_add_select_remove_and_counts(tmp_path):
    first = tmp_path / "a.mp4"
    second = tmp_path / "nested" / "b.mov"
    second.parent.mkdir()
    first.write_bytes(b"")
    second.write_bytes(b"")
    queue = BatchQueue()
    added = queue.add_paths([tmp_path])
    assert [item.path.name for item in added] == ["a.mp4", "b.mov"]
    assert queue.add_paths([first]) == []
    assert queue.selected_item().path == first

    queue.select(added[1].item_id)
    assert queue.selected_item().path == second
    assert queue.remove(added[0].item_id) is True
    assert [item.path.name for item in queue.snapshot()] == ["b.mov"]

    claimed = queue.claim_next()
    assert claimed[0] == added[1].item_id
    assert queue.remove(added[1].item_id) is False
    queue.update(added[1].item_id, status="done", output=tmp_path / "out.mp4")
    extra = tmp_path / "c.mkv"
    extra.write_bytes(b"")
    queue.add_paths([extra])
    assert queue.claim_next()[1] == extra
    queue.update(queue.snapshot()[-1].item_id, status="canceled")
    assert queue.clear_completed() == 2
    assert queue.snapshot() == []
    assert queue.selected is None


def test_queue_headline_and_pending_count():
    items = [
        QueueItem(item_id=1, path=Path("vacation_kyoto_4k.mp4"), status="converting", progress=0.64),
        QueueItem(item_id=2, path=Path("tos_cut_16s.mp4"), status="done"),
        QueueItem(item_id=3, path=Path("concert_clip_4k.mov"), status="queued"),
    ]
    assert queue_headline(items) == "3 videos · 1 converting · 1 done · 1 queued"
    assert pending_count(items) == 1
    assert queue_headline(items[:1]) == "1 video · 1 converting"
    items.append(QueueItem(item_id=4, path=Path("bad.mp4"), status="error"))
    assert queue_headline(items).endswith("1 error")


def test_quality_summary_boost_and_output_size():
    assert QUALITY_BACKENDS == {"Fast": "VDA_S", "Balanced": "DP2_S", "Max": "DP2_H"}
    assert format_boost(1.0, True) == "1.0× · 65 mm true IPD"
    assert format_boost(0.25, False) == "0.25× · divergence"
    assert (
        advanced_summary("hevc_nvenc", "yuv420p", "1080p", "full_sbs", "forward_inpaint")
        == "HEVC NVENC · 8-bit · 1080p cap · Full SBS · AI Inpaint"
    )
    assert advanced_summary("libx265", "yuv420p10le", "Native", "half_sbs", "row_flow_v3") == (
        "HEVC · 10-bit · native depth · Half SBS · Row flow"
    )
    assert advanced_summary("libx264", "yuv420p", "720p", "full_tb", "forward_fill") == (
        "H.264 · 8-bit · 720p cap · Full top-bottom · Forward fill"
    )
    assert output_frame_size(3840, 2160, "full_sbs") == (7680, 2160)
    assert format_output_chip(3840, 2160, "full_sbs") == "7680 × 2160 output"
    assert output_frame_size(1920, 1080, "full_tb") == (1920, 2160)
    assert resolution_label(3840, 2160) == "4K"
    assert resolution_label(1920, 1080) == "1080p"
    assert resolution_label(1920, 800) == "1920×800"
    item = QueueItem(item_id=1, path=Path("tos_cut_16s.mp4"), width=1920, height=1080, status="done", output_bytes=48 * 1024 * 1024)
    assert format_item_detail(item, "full_sbs", "hevc_nvenc") == "1080p → Full SBS HEVC · 48 MB"
    running = QueueItem(item_id=2, path=Path("a.mp4"), width=3840, height=2160, status="converting", rate_fps=14.2, eta_s=42)
    assert format_item_detail(running, "full_sbs", "hevc_nvenc") == "4K → Full SBS HEVC · 14.2 fps · 0:42 left"
    waiting = QueueItem(item_id=3, path=Path("c.mov"), width=3840, height=2160, status="queued")
    assert format_item_detail(waiting, "full_sbs", "hevc_nvenc") == "4K → Full SBS HEVC · Waiting"


def test_default_output_dir_is_beside_the_app(monkeypatch, tmp_path):
    monkeypatch.delenv("MONO2VR_OUTPUT_DIR", raising=False)
    folder = default_output_dir()
    assert folder == project_root() / "output"
    assert "Users" not in folder.parts
    custom = tmp_path / "renders"
    monkeypatch.setenv("MONO2VR_OUTPUT_DIR", str(custom))
    assert default_output_dir() == custom
    monkeypatch.setenv("MONO2VR_OUTPUT_DIR", "  ")
    assert default_output_dir() == project_root() / "output"


def test_preview_contains_the_whole_frame_instead_of_cropping_it():
    from PIL import Image

    from mono2vr.preview_media import contain

    wide = Image.new("RGB", (100, 40), (240, 10, 10))
    fitted = contain(wide, 50, 50)
    assert fitted.size == (50, 50)
    # 100×40 into 50×50 scales by 0.5, so the frame is 50×20 with bars above and below.
    assert fitted.getpixel((25, 0)) == STAGE_RGB
    assert fitted.getpixel((25, 49)) == STAGE_RGB
    assert fitted.getpixel((0, 25)) == (240, 10, 10)
    assert fitted.getpixel((49, 25)) == (240, 10, 10)

    tall = Image.new("RGB", (40, 100), (10, 180, 20))
    fitted = contain(tall, 80, 50)
    assert fitted.size == (80, 50)
    assert fitted.getpixel((0, 25)) == STAGE_RGB
    assert fitted.getpixel((79, 25)) == STAGE_RGB
    assert fitted.getpixel((40, 0)) == (10, 180, 20)
    assert fitted.getpixel((40, 49)) == (10, 180, 20)


def test_gpu_label_and_reveal_target(tmp_path):
    assert short_gpu_name("NVIDIA GeForce RTX 5090") == "RTX 5090"
    assert gpu_status_text("NVIDIA GeForce RTX 5090", False) == "RTX 5090 · Ready"
    assert gpu_status_text("NVIDIA GeForce RTX 5090", True) == "RTX 5090 · Converting"
    assert gpu_status_text(None, False) == "CPU fallback"
    assert gpu_status_text(None, True) == "CPU fallback · Converting"
    video = tmp_path / "out" / "clip_LRF_Full_SBS.mp4"
    assert reveal_target(video) == video.parent


def test_anaglyph_takes_red_from_the_left_eye_and_cyan_from_the_right():
    from PIL import Image

    image = Image.new("RGB", (4, 2))
    image.paste((255, 0, 0), (0, 0, 2, 2))
    image.paste((0, 255, 255), (2, 0, 4, 2))
    merged = anaglyph(image)
    assert merged.size == (2, 2)
    assert merged.getpixel((0, 0)) == (255, 255, 255)


def test_read_frame_returns_the_requested_moment(tmp_path):
    av = pytest.importorskip("av")
    import numpy as np

    path = tmp_path / "clip.mp4"
    container = av.open(str(path), "w")
    stream = container.add_stream("mpeg4", rate=4)
    stream.codec_context.width = 32
    stream.codec_context.height = 16
    stream.codec_context.pix_fmt = "yuv420p"
    for index in range(4):
        array = np.zeros((16, 32, 3), dtype=np.uint8)
        array[:, :, 0] = index * 40
        frame = av.VideoFrame.from_ndarray(array, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode(None):
        container.mux(packet)
    container.close()

    from mono2vr.preview_media import probe_media, read_frame

    info = probe_media(path)
    assert info.width == 32
    assert info.height == 16
    assert info.fps == pytest.approx(4)
    assert info.duration_s > 0
    image = read_frame(path, 0)
    assert image.size == (32, 16)
    assert image.getpixel((0, 0))[0] < 30

    from mono2vr.preview_media import prepare_preview_frame

    # 32×16 inside a square stage keeps the whole frame and letterboxes it.
    preview = prepare_preview_frame(path, 0, "Original", (64, 64), False)
    assert preview.size == (64, 64)
    assert preview.getpixel((32, 1))[:3] == STAGE_RGB
    assert preview.getpixel((32, 32))[3] == 255
    assert preview.getpixel((32, 32))[:3] != STAGE_RGB


def test_window_switches_between_empty_and_active_states(tmp_path):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    from mono2vr.gui import App

    root = tk.Tk()
    try:
        app = App(root, tk, ttk, filedialog, messagebox)
        root.update_idletasks()
        assert app.summary_var.get() == "HEVC NVENC · 8-bit · 1080p cap · Full SBS · AI Inpaint"
        assert app.quality_name() == "Balanced"
        assert app.backend_var.get() == "DP2_S"
        assert str(app.preview_button["state"]) == "disabled"
        assert str(app.convert_button["state"]) == "disabled"
        assert app.convert_button["text"] == "Convert to VR"
        assert app.drop.winfo_manager() == "pack"
        assert app.queue_panel.winfo_manager() == ""
        assert app.advanced_open is False
        app._paint_drop()
        texts = [app.drop_canvas.itemcget(item, "text") for item in app.drop_canvas.find_withtag("art") if app.drop_canvas.type(item) == "text"]
        assert "Drop 2D videos or folders to convert to VR" in texts
        assert "MP4, MOV, MKV · up to 8K · converted locally on your GPU" in texts

        clip = tmp_path / "tos_cut_16s.mp4"
        other = tmp_path / "rolls" / "concert.mkv"
        other.parent.mkdir()
        clip.write_bytes(b"")
        other.write_bytes(b"")
        added = app.add_paths([tmp_path])
        root.update_idletasks()
        assert [item.path.name for item in added] == ["tos_cut_16s.mp4", "concert.mkv"]
        assert app.stage.winfo_manager() == "pack"
        assert app.drop.winfo_manager() == ""
        assert app.queue_panel.winfo_manager() == "grid"
        assert str(app.preview_button["state"]) == "normal"
        assert app.convert_button["text"] == "Convert Queue (2)"
        assert "2 videos · 2 queued" in app.queue_count["text"]
        assert app.input_var.get() == str(clip)

        app._select(added[1].item_id)
        assert app.batch.selected_item().path == other
        assert "Previewing" in _label_texts(root)

        app.set_quality("Fast")
        assert app.backend_var.get() == "VDA_S"
        assert app.quality_name() == "Fast"
        app.set_quality("Max")
        assert app.backend_var.get() == "DP2_H"
        assert app.quality_name() == "Max"
        app.set_quality("Balanced")
        assert app.backend_var.get() == "DP2_S"
        app.backend_var.set("VDA_S")
        assert app.quality_name() == "Fast"
        app.custom_var.set("mock")
        assert app.quality_name() is None
        app.custom_var.set("")
        app.set_quality("Balanced")

        app.pix_fmt_var.set("yuv420p10le")
        app.depth_cap_var.set("720p")
        app.layout_var.set("half_sbs")
        app.method_var.set("row_flow_v3")
        app.codec_var.set("libx264")
        assert app.summary_var.get() == "H.264 · 10-bit · 720p cap · Half SBS · Row flow"
        app.codec_var.set("hevc_nvenc")
        app.pix_fmt_var.set("yuv420p")
        app.depth_cap_var.set("1080p")
        app.layout_var.set("full_sbs")
        app.method_var.set("forward_inpaint")

        app.toggle_advanced()
        root.update_idletasks()
        assert app.advanced_open is True
        assert app.advanced_body.winfo_manager() == "grid"
        assert app.advanced_body.winfo_ismapped()
        app.toggle_advanced()
        assert app.advanced_open is False

        app.remove_item(added[0].item_id)
        assert pending_count(app.batch.snapshot()) == 1
        app.remove_item(added[1].item_id)
        root.update_idletasks()
        assert app.batch.snapshot() == []
        assert app.drop.winfo_manager() == "pack"
        assert app.queue_panel.winfo_manager() == ""
        assert app.convert_button["text"] == "Convert to VR"
        assert str(app.convert_button["state"]) == "disabled"
    finally:
        root.destroy()


def test_expanded_settings_fit_and_the_queue_scrolls_by_whole_rows(tmp_path, monkeypatch):
    av = pytest.importorskip("av")
    import numpy as np
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    from mono2vr.gui import App

    monkeypatch.delenv("MONO2VR_OUTPUT_DIR", raising=False)
    for index in range(6):
        _write_color_clip(av, np, tmp_path / f"clip_{index}.mp4", index)

    root = tk.Tk()
    try:
        root.geometry("1180x960")
        app = App(root, tk, ttk, filedialog, messagebox)
        assert Path(app.output_var.get()) == project_root() / "output"
        app.add_paths([tmp_path])
        root.update()
        assert len(app.batch.snapshot()) == 6
        assert app.log.winfo_manager() == ""

        for geometry in ("1180x960", "1040x760"):
            for opened in (False, True):
                root.geometry(geometry)
                root.update()
                if app.advanced_open != opened:
                    app.toggle_advanced()
                else:
                    app._fit_layout()
                root.update()
                assert app.advanced_open is opened
                assert root.winfo_width() == int(geometry.split("x")[0])
                assert root.winfo_height() == int(geometry.split("x")[1])
                _assert_window_contains(root, app.bottom)
                _assert_window_contains(root, app.controls)
                _assert_window_contains(root, app.queue_panel)
                _assert_window_contains(root, app.stage_slot)
                if opened:
                    _assert_tree_contains(root, app.advanced_body)
                    _assert_text_fits(app.advanced_body)
                    _assert_text_fits(app.advanced)
                    _assert_text_fits(app.folder)
                    assert app.note.winfo_ismapped()
                    assert app.log.winfo_manager() == ""
                    assert "Depth backend" in _label_texts(app.advanced_body)
                    assert "Focal px" in _label_texts(app.advanced_body)
                    assert "Other iw3 model" in _label_texts(app.advanced_body)
                _assert_queue_rows_are_whole(app)

        assert float(app.queue_canvas.yview()[1]) < 0.999
        assert app.queue_scroll.winfo_ismapped()
        start = app.queue_canvas.yview()[0]
        app._scroll_queue(1)
        root.update_idletasks()
        assert app.queue_canvas.yview()[0] > start
        _assert_queue_rows_are_whole(app)
        app._scroll_queue(-1)
        root.update_idletasks()
        assert app.queue_canvas.yview()[0] == pytest.approx(0, abs=0.02)
        _assert_queue_rows_are_whole(app)

        app._append("depth model loaded")
        root.update()
        assert int(app.log.cget("height")) == 2
        assert app.log.winfo_ismapped()
        _assert_tree_contains(root, app.advanced_body)
        _assert_window_contains(root, app.log)
        _assert_queue_rows_are_whole(app)
    finally:
        root.destroy()


def _write_color_clip(av, np, path, index):
    container = av.open(str(path), "w")
    stream = container.add_stream("mpeg4", rate=4)
    stream.codec_context.width = 64
    stream.codec_context.height = 32
    stream.codec_context.pix_fmt = "yuv420p"
    array = np.zeros((32, 64, 3), dtype=np.uint8)
    array[:4, :, 0] = 255
    array[4:, :, 1] = 40 + index * 20
    frame = av.VideoFrame.from_ndarray(array, format="rgb24")
    for packet in stream.encode(frame):
        container.mux(packet)
    for packet in stream.encode(None):
        container.mux(packet)
    container.close()


def _assert_window_contains(root, widget, slack=2):
    root.update_idletasks()
    assert widget.winfo_ismapped()
    top = widget.winfo_rooty()
    bottom = top + widget.winfo_height()
    left = widget.winfo_rootx()
    right = left + widget.winfo_width()
    limit_top = root.winfo_rooty()
    limit_bottom = limit_top + root.winfo_height()
    limit_left = root.winfo_rootx()
    limit_right = limit_left + root.winfo_width()
    assert bottom <= limit_bottom + slack, (widget, bottom, limit_bottom)
    assert top >= limit_top - slack, (widget, top, limit_top)
    assert right <= limit_right + slack, (widget, right, limit_right)
    assert left >= limit_left - slack


def _assert_tree_contains(root, widget):
    if not widget.winfo_ismapped():
        return
    if widget.winfo_width() > 1 and widget.winfo_height() > 1:
        _assert_window_contains(root, widget)
    for child in widget.winfo_children():
        _assert_tree_contains(root, child)


def _assert_text_fits(widget):
    if not widget.winfo_ismapped():
        return
    kind = widget.winfo_class()
    if kind in {"Label", "TLabel", "Checkbutton", "TCheckbutton"}:
        text = str(widget.cget("text") or "")
        wrap = 0
        try:
            wrap = int(widget.cget("wraplength"))
        except Exception:
            wrap = 0
        if text and wrap <= 0:
            # A parent that is too narrow shrinks the widget below the size it asked for.
            assert widget.winfo_width() + 2 >= widget.winfo_reqwidth(), (
                text,
                widget.winfo_width(),
                widget.winfo_reqwidth(),
            )
    for child in widget.winfo_children():
        _assert_text_fits(child)


def _assert_queue_rows_are_whole(app):
    canvas = app.queue_canvas
    canvas.update_idletasks()
    view_top = canvas.winfo_rooty()
    view_bottom = view_top + canvas.winfo_height()
    visible = 0
    for child in app.queue_inner.winfo_children():
        top = child.winfo_rooty()
        bottom = top + child.winfo_height()
        if bottom <= view_top + 3 or top >= view_bottom - 3:
            continue
        visible += 1
        assert top >= view_top - 3, (top, view_top)
        assert bottom <= view_bottom + 3, (bottom, view_bottom, child.winfo_height())
    assert visible >= 1


def _label_texts(widget):
    texts = []
    kind = widget.winfo_class()
    if kind in {"Label", "TLabel"}:
        try:
            texts.append(widget.cget("text"))
        except Exception:
            pass
    for child in widget.winfo_children():
        texts.extend(_label_texts(child))
    return texts
