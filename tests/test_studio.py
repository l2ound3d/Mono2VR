"""Queue, drop scanning, and the studio window states."""

from pathlib import Path

import pytest

from mono2vr.preview_media import anaglyph
from mono2vr.studio import (
    QUALITY_BACKENDS,
    BatchQueue,
    QueueItem,
    advanced_summary,
    collect_videos,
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
