"""Studio window. Drop videos in, preview them, and convert the queue one at a time."""

from __future__ import annotations

import logging
import queue
import threading
import time
import tkinter.font as tkfont
from pathlib import Path

from mono2vr.backends import BACKENDS, DEFAULT_BACKEND, get_backend
from mono2vr.job import DEFAULT_CODEC, DEFAULT_METHOD, DEFAULT_PIX_FMT, Job, parse_convergence
from mono2vr.naming import LAYOUTS
from mono2vr.preview_media import STAGE_HEX, VIEW_ORIGINAL, VIEW_SBS, VIEWS, prepare_preview_frame, probe_media
from mono2vr.studio import (
    BatchQueue,
    advanced_summary,
    backend_for_quality,
    collect_videos,
    default_output_dir,
    detect_gpu_name,
    format_boost,
    format_clip_meta,
    format_clock,
    format_item_detail,
    format_multiplier,
    format_output_chip,
    gpu_status_text,
    paths_from_drop,
    pending_count,
    quality_for_backend,
    queue_headline,
    reveal_in_folder,
    status_text,
)

logger = logging.getLogger("mono2vr")

_LAYOUT_LABELS = {
    "full_sbs": "Full SBS",
    "half_sbs": "Half SBS",
    "full_tb": "Full top-bottom",
    "half_tb": "Half top-bottom",
}
# mlbw_l2_inpaint is omitted: it draws vertical stripes in this setup.
_METHODS = ("forward_inpaint", "row_flow_v3", "mlbw_l2", "forward_fill")
_CODECS = ("hevc_nvenc", "libx264", "libx265")
_PIX_FMTS = ("yuv420p", "yuv420p10le")
_DEPTH_CAPS = ("1080p", "720p", "Native")
_DEPTH_CAP_HEIGHT = {"1080p": 1080, "720p": 720, "Native": 0}

# Vertical padding packed around each queue row. The viewport snaps to these edges.
_ROW_PAD = 3

_BG = "#121214"
_CARD = "#1c1c1f"
_CARD_RAISED = "#232328"
_FIELD = "#2a2a2e"
_LINE = "#34343a"
_TEXT = "#f5f5f7"
_MUTED = "#8e8e97"
_BLUE = "#0A84FF"
_BLUE_DIM = "#12345a"
_BLUE_TEXT = "#8eafd4"
_GREEN = "#30d158"
_WHITE = "#ffffff"
_SELECTED = "#15283f"
_STATUS_COLOR = {
    "queued": "#9a9aa3",
    "converting": "#4aa3ff",
    "done": _GREEN,
    "error": "#ff6b63",
    "canceled": "#9a9aa3",
}


def main() -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    try:
        from tkinterdnd2 import TkinterDnD

        root = TkinterDnD.Tk()
    except Exception:
        root = tk.Tk()
    root.title("Mono2VR")
    root.geometry("1180x960")
    root.minsize(1040, 760)
    root.configure(bg=_BG)
    App(root, tk, ttk, filedialog, messagebox)
    root.mainloop()


class App:
    def __init__(self, root, tk, ttk, filedialog, messagebox):
        self.root = root
        self.tk = tk
        self.ttk = ttk
        self.filedialog = filedialog
        self.messagebox = messagebox
        self.batch = BatchQueue()
        self._events: queue.Queue = queue.Queue()
        self._decode_q: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._decoder: threading.Thread | None = None
        self._alive = True
        self._busy = False
        self._gpu_name: str | None = None
        self._settings: dict = {}
        self._rows: dict[int, dict] = {}
        self._thumb_photos: dict[int, object] = {}
        self._thumbs: dict[int, object] = {}
        self._stage_photo = None
        self._frame_token = 0
        self._duration_token = 0
        self._display_path: Path | None = None
        self._display_stereo = False
        self._position = 0.0
        self._duration = 0.0
        self._playing = False
        self._dnd = None
        self._showing_active = False
        self._last_metric: bool | None = None
        self.advanced_open = False
        self._fit_pending = False
        self._fitting = False
        self._fitting_text = False
        self._syncing_scroll = False
        self._log_visible = False
        self.font_family = _pick_font(root)

        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar(value=str(default_output_dir()))
        self.backend_var = tk.StringVar(value=DEFAULT_BACKEND)
        self.custom_var = tk.StringVar()
        self.method_var = tk.StringVar(value=DEFAULT_METHOD)
        self.layout_var = tk.StringVar(value="full_sbs")
        self.codec_var = tk.StringVar(value=DEFAULT_CODEC)
        self.pix_fmt_var = tk.StringVar(value=DEFAULT_PIX_FMT)
        self.depth_cap_var = tk.StringVar(value="1080p")
        self.strength_var = tk.StringVar(value="1.00")
        self.convergence_var = tk.StringVar(value="auto")
        self.fov_var = tk.StringVar(value="60")
        self.focal_var = tk.StringVar()
        self.clamp_var = tk.StringVar(value="0.025")
        self.fps_var = tk.StringVar(value="120")
        self.scene_var = tk.BooleanVar(value=True)
        self.ema_var = tk.BooleanVar(value=False)
        self.low_vram_var = tk.BooleanVar(value=False)
        self.view_var = tk.StringVar(value=VIEW_ORIGINAL)
        self.summary_var = tk.StringVar()
        self.status_var = tk.StringVar(value="")
        self.gpu_var = tk.StringVar(value=gpu_status_text(None, False))

        self._apply_style()
        self._build()
        self._wire_traces()
        self._sync_backend()
        self._refresh_summary()
        self._paint_output()
        self._update_actions()
        self._enable_file_drop()
        self.root.after(40, self._poll)
        self.root.after(50, self._play_tick)
        self.root.bind("<Destroy>", self._on_destroy, add="+")
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        threading.Thread(target=self._detect_gpu, daemon=True).start()

    def _font(self, size: int, weight: str = "normal"):
        if weight == "bold":
            return (self.font_family, size, "bold")
        return (self.font_family, size)

    def _apply_style(self):
        style = self.ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure(".", background=_BG, foreground=_TEXT, font=self._font(11))
        style.configure("TFrame", background=_BG)
        style.configure("TLabel", background=_BG, foreground=_TEXT, font=self._font(11))
        style.configure("Muted.TLabel", background=_CARD, foreground=_MUTED, font=self._font(10))
        style.configure("Card.TLabel", background=_CARD, foreground=_TEXT, font=self._font(12, "bold"))
        style.configure(
            "TCombobox",
            fieldbackground=_FIELD,
            background=_FIELD,
            foreground=_TEXT,
            arrowcolor=_TEXT,
            borderwidth=0,
            lightcolor=_FIELD,
            darkcolor=_FIELD,
        )
        style.map("TCombobox", fieldbackground=[("readonly", _FIELD)], foreground=[("readonly", _TEXT)])
        style.configure(
            "TEntry",
            fieldbackground=_FIELD,
            foreground=_TEXT,
            borderwidth=0,
            lightcolor=_FIELD,
            darkcolor=_FIELD,
        )
        style.configure(
            "TSpinbox",
            fieldbackground=_FIELD,
            foreground=_TEXT,
            arrowcolor=_TEXT,
            borderwidth=0,
            lightcolor=_FIELD,
            darkcolor=_FIELD,
        )
        style.configure("TCheckbutton", background=_CARD, foreground=_TEXT, font=self._font(11))
        style.map("TCheckbutton", background=[("active", _CARD)])

    def _build(self):
        tk = self.tk
        self._build_header()
        body = tk.Frame(self.root, bg=_BG)
        body.pack(fill="both", expand=True, padx=28, pady=(16, 18))
        self.body = body

        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=0)
        body.rowconfigure(1, weight=0)
        body.rowconfigure(2, weight=0, minsize=0)
        body.rowconfigure(3, weight=0)
        body.bind("<Configure>", self._on_body_configure)
        self.stage_slot = tk.Frame(body, bg=_BG, height=360)
        self.stage_slot.grid(row=0, column=0, sticky="ew")
        self.stage_slot.pack_propagate(False)
        self._build_drop()
        self._build_stage()
        self.drop.pack(fill="both", expand=True)

        self._build_controls()
        self.controls.grid(row=1, column=0, sticky="ew", pady=(14, 0))
        self._build_queue()
        self.queue_panel.grid(row=2, column=0, sticky="nsew", pady=(14, 0))
        self.queue_panel.grid_remove()
        self._build_bottom()
        self.bottom.grid(row=3, column=0, sticky="ew", pady=(14, 0))
        self._add_menu = tk.Menu(self.root, tearoff=0, bg=_CARD, fg=_TEXT, activebackground=_BLUE, activeforeground=_WHITE, bd=0)
        self._add_menu.add_command(label="Videos…", command=self._pick_videos)
        self._add_menu.add_command(label="Folder…", command=self._pick_folder)

    def _build_header(self):
        tk = self.tk
        header = tk.Frame(self.root, bg=_BG, height=54, highlightthickness=1, highlightbackground="#222226")
        header.pack(fill="x")
        header.pack_propagate(False)
        title = tk.Frame(header, bg=_BG)
        title.place(relx=0.5, rely=0.5, anchor="center")
        logo = tk.Canvas(title, width=22, height=22, bg=_BG, highlightthickness=0)
        logo.pack(side="left", padx=(0, 8))
        logo.create_oval(1, 1, 21, 21, fill=_BLUE, outline="")
        logo.create_oval(5, 8, 10, 14, outline=_WHITE, width=1.2)
        logo.create_oval(12, 8, 17, 14, outline=_WHITE, width=1.2)
        tk.Label(title, text="Mono2VR", bg=_BG, fg=_TEXT, font=self._font(13, "bold")).pack(side="left")

        right = tk.Frame(header, bg=_BG)
        right.pack(side="right", padx=16)
        pill = tk.Frame(right, bg=_FIELD, highlightthickness=1, highlightbackground=_LINE)
        pill.pack(side="left", padx=(0, 8))
        self.gpu_dot = tk.Canvas(pill, width=16, height=16, bg=_FIELD, highlightthickness=0)
        self.gpu_dot.pack(side="left", padx=(8, 0))
        self.gpu_dot.create_oval(4, 4, 12, 12, fill=_MUTED, outline="", tags="dot")
        tk.Label(pill, textvariable=self.gpu_var, bg=_FIELD, fg="#c9c9d0", font=self._font(11)).pack(side="left", padx=(2, 10), pady=4)
        gear = tk.Label(right, text="⚙", bg=_BG, fg="#b5b5bd", font=self._font(14), cursor="hand2", padx=6)
        gear.pack(side="left")
        gear.bind("<Button-1>", lambda _event: self.toggle_advanced())

    def _build_drop(self):
        tk = self.tk
        self.drop = tk.Frame(self.stage_slot, bg=_BG)
        self.drop_canvas = tk.Canvas(self.drop, bg=_BG, highlightthickness=0, bd=0)
        self.drop_canvas.pack(fill="both", expand=True)
        self.drop_canvas.bind("<Configure>", lambda _event: self._paint_drop())
        self.add_button = self._make_button(self.drop, "+  Add Videos or Folder", lambda: self._post_add_menu(self.add_button), "secondary")
        self.drop_canvas.bind("<Button-1>", lambda _event: self._post_add_menu())

    def _paint_drop(self):
        canvas = self.drop_canvas
        canvas.delete("art")
        width = max(canvas.winfo_width(), 10)
        height = max(canvas.winfo_height(), 10)
        margin = 2
        _round_rect(canvas, margin, margin, width - margin, height - margin, 18, fill="#16161a", outline="#3a3a40", dash=(7, 6), tag="art")
        cx = width / 2
        cy = height / 2 - 18
        canvas.create_oval(cx - 28, cy - 58, cx + 28, cy - 2, fill="#16324f", outline="#3d7ec4", tags="art")
        canvas.create_text(cx, cy - 30, text="↑", fill="#8cc4ff", font=self._font(18, "bold"), tags="art")
        canvas.create_text(cx, cy + 18, text="Drop 2D videos or folders to convert to VR", fill=_TEXT, font=self._font(16, "bold"), tags="art")
        canvas.create_text(
            cx,
            cy + 46,
            text="MP4, MOV, MKV · up to 8K · converted locally on your GPU",
            fill=_MUTED,
            font=self._font(12),
            tags="art",
        )
        if canvas.find_withtag("add"):
            canvas.coords("add", cx, cy + 78)
        else:
            canvas.create_window(cx, cy + 78, window=self.add_button, tags="add")

    def _build_stage(self):
        tk = self.tk
        self.stage = tk.Frame(self.stage_slot, bg=STAGE_HEX)
        self.stage_canvas = tk.Canvas(self.stage, bg=STAGE_HEX, highlightthickness=0, bd=0)
        self.stage_canvas.pack(fill="both", expand=True)
        self.stage_canvas.bind("<Configure>", lambda _event: self._request_frame())
        self.meta_label = tk.Label(self.stage, text="", bg="#242428", fg=_TEXT, font=self._font(11), padx=10, pady=4)
        self.meta_label.place(x=14, y=14)
        self.chip_label = tk.Label(self.stage, text="", bg="#242428", fg=_TEXT, font=self._font(11), padx=10, pady=4)
        self.chip_label.place(relx=1.0, x=-14, y=14, anchor="ne")
        self.seam = tk.Frame(self.stage, bg="#ffffff", width=1)
        self.eye_l = tk.Label(self.stage, text="L", bg="#242428", fg=_WHITE, font=self._font(10, "bold"), padx=6, pady=1)
        self.eye_r = tk.Label(self.stage, text="R", bg="#242428", fg=_WHITE, font=self._font(10, "bold"), padx=6, pady=1)

        self.transport = tk.Frame(self.stage, bg=_BG)
        self.transport.place(relx=0.02, rely=0.96, relwidth=0.96, anchor="sw")
        cluster = tk.Frame(self.transport, bg="#242428")
        cluster.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.play_button = tk.Label(cluster, text="▶", bg="#3a3a40", fg=_WHITE, font=self._font(11), width=2, cursor="hand2")
        self.play_button.pack(side="left", padx=6, pady=6)
        self.play_button.bind("<Button-1>", lambda _event: self._toggle_play())
        self.scrub = ScrubBar(cluster, self._on_scrub, "#242428")
        self.scrub.pack(side="left", fill="x", expand=True, padx=4)
        self.time_label = tk.Label(cluster, text="0:00 / 0:00", bg="#242428", fg="#e3e3e8", font=self._font(10))
        self.time_label.pack(side="left", padx=(4, 10))

        switcher = tk.Frame(self.transport, bg="#242428")
        switcher.pack(side="right")
        self._view_buttons = {}
        for name in VIEWS:
            label = tk.Label(switcher, text=name, bg="#242428", fg="#cfcfd6", font=self._font(11), padx=12, pady=6, cursor="hand2")
            label.pack(side="left", padx=2, pady=3)
            label.bind("<Button-1>", lambda _event, choice=name: self.set_view(choice))
            self._view_buttons[name] = label
        self._paint_views()
        for widget in (self.meta_label, self.chip_label, self.transport):
            widget.lift()

    def _build_controls(self):
        tk = self.tk
        self.controls = tk.Frame(self.body, bg=_CARD, highlightthickness=1, highlightbackground=_LINE)
        self.controls.columnconfigure(0, weight=1)
        boost = tk.Frame(self.controls, bg=_CARD)
        boost.grid(row=0, column=0, sticky="ew", padx=16, pady=12)
        top = tk.Frame(boost, bg=_CARD)
        top.pack(fill="x")
        tk.Label(top, text="Depth Boost", bg=_CARD, fg=_TEXT, font=self._font(12, "bold")).pack(side="left")
        self.boost_value = tk.Label(top, text=format_boost(1.0, True), bg=_CARD, fg=_WHITE, font=self._font(12, "bold"))
        self.boost_value.pack(side="right")
        self.boost = BoostScale(boost, self.strength_var, self._on_boost, _CARD, _BLUE, self._font(9))
        self.boost.pack(fill="x", pady=(6, 0))

        tk.Frame(self.controls, bg=_LINE, width=1).grid(row=0, column=1, sticky="ns", pady=16)
        quality = tk.Frame(self.controls, bg=_CARD)
        quality.grid(row=0, column=2, padx=14, pady=12, sticky="n")
        tk.Label(quality, text="Quality", bg=_CARD, fg=_TEXT, font=self._font(12, "bold")).pack(anchor="w")
        segment = tk.Frame(quality, bg="#3a3a3e")
        segment.pack(anchor="w", pady=(8, 0))
        self._quality_buttons = {}
        for name in ("Fast", "Balanced", "Max"):
            label = tk.Label(segment, text=name, bg="#3a3a3e", fg="#c7c7cf", font=self._font(11), padx=14, pady=5, cursor="hand2")
            label.pack(side="left", padx=1, pady=2)
            label.bind("<Button-1>", lambda _event, choice=name: self.set_quality(choice))
            self._quality_buttons[name] = label

        tk.Frame(self.controls, bg=_LINE, width=1).grid(row=0, column=3, sticky="ns", pady=16)
        buttons = tk.Frame(self.controls, bg=_CARD)
        buttons.grid(row=0, column=4, padx=16, pady=12, sticky="se")
        self.preview_button = self._make_button(buttons, "Preview 5s", self._start_preview, "secondary")
        self.preview_button.pack(side="left", padx=(0, 8))
        self.convert_button = self._make_button(buttons, "Convert to VR", self._start_queue, "primary")
        self.convert_button.pack(side="left")

    def _build_queue(self):
        tk = self.tk
        self.queue_panel = tk.Frame(self.body, bg=_CARD, highlightthickness=1, highlightbackground=_LINE)
        self.queue_header = tk.Frame(self.queue_panel, bg=_CARD)
        self.queue_header.pack(fill="x", padx=12, pady=(10, 6))
        tk.Label(self.queue_header, text="Queue", bg=_CARD, fg=_TEXT, font=self._font(12, "bold")).pack(side="left")
        self.queue_count = tk.Label(self.queue_header, text="", bg=_CARD, fg=_MUTED, font=self._font(11))
        self.queue_count.pack(side="left", padx=(8, 0))
        self.add_queue_button = self._make_button(self.queue_header, "+  Drop or Add Files", lambda: self._post_add_menu(self.add_queue_button), "secondary")
        self.add_queue_button.pack(side="right")
        self.clear_button = self._make_button(self.queue_header, "Clear done", self.clear_completed, "secondary")
        self.clear_button.pack(side="right", padx=(0, 8))
        self.queue_view = tk.Frame(self.queue_panel, bg=_CARD)
        self.queue_view.pack(fill="x", anchor="n", padx=6, pady=(0, 8))
        self.queue_scroll = tk.Scrollbar(
            self.queue_view,
            orient="vertical",
            width=12,
            bg="#8d8d98",
            troughcolor="#101013",
            activebackground="#d0d0d6",
            highlightthickness=0,
            bd=0,
            relief="flat",
            elementborderwidth=1,
            jump=0,
        )
        self.queue_canvas = tk.Canvas(self.queue_view, bg=_CARD, highlightthickness=0, height=72, bd=0)
        self.queue_canvas.pack(side="left", fill="x", expand=True)
        self.queue_canvas.configure(yscrollcommand=self._on_queue_yview, yscrollincrement=1)
        self.queue_scroll.configure(command=self.queue_canvas.yview)
        self.queue_inner = tk.Frame(self.queue_canvas, bg=_CARD)
        self._queue_window = self.queue_canvas.create_window((0, 0), window=self.queue_inner, anchor="nw")
        self.queue_canvas.bind("<Configure>", self._on_canvas_configure)
        for widget in (self.queue_panel, self.queue_view, self.queue_canvas, self.queue_header):
            self._hook_wheel(widget)

    def _build_bottom(self):
        tk = self.tk
        self.bottom = tk.Frame(self.body, bg=_BG)
        self.bottom.columnconfigure(0, weight=1)
        self.advanced = tk.Frame(self.bottom, bg=_CARD, highlightthickness=1, highlightbackground=_LINE)
        self.advanced.grid(row=0, column=0, sticky="ew")
        self.advanced.columnconfigure(0, weight=1)
        adv_head = tk.Frame(self.advanced, bg=_CARD, cursor="hand2")
        adv_head.grid(row=0, column=0, sticky="ew")
        adv_head.bind("<Button-1>", lambda _event: self.toggle_advanced())
        self.chevron = tk.Label(adv_head, text="›", bg=_CARD, fg=_MUTED, font=self._font(14, "bold"))
        self.chevron.pack(side="left", padx=(14, 6), pady=10)
        self.adv_title = tk.Label(adv_head, text="Advanced Settings", bg=_CARD, fg=_TEXT, font=self._font(12, "bold"))
        self.adv_title.pack(side="left")
        self.summary_label = tk.Label(adv_head, text="", bg=_CARD, fg=_MUTED, font=self._font(11))
        self.summary_label.pack(side="left", padx=(10, 12))
        for widget in (self.chevron, self.adv_title, self.summary_label):
            widget.bind("<Button-1>", lambda _event: self.toggle_advanced())

        # Full width, so the four setting columns stay readable at 1040.
        self.advanced_body = tk.Frame(self.bottom, bg=_CARD, highlightthickness=1, highlightbackground=_LINE)
        self.advanced_body.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        for column in range(4):
            self.advanced_body.columnconfigure(column, weight=1)
        self._labeled_combo(self.advanced_body, 0, 0, "Depth backend", self.backend_var, [item.id for item in BACKENDS], 18)
        self._labeled_combo(self.advanced_body, 0, 1, "Stereo", self.method_var, _METHODS, 16)
        self._labeled_combo(self.advanced_body, 0, 2, "Layout", self.layout_var, list(LAYOUTS), 14)
        self._labeled_combo(self.advanced_body, 0, 3, "Encoder", self.codec_var, _CODECS, 14)
        self._labeled_combo(self.advanced_body, 1, 0, "Color depth", self.pix_fmt_var, _PIX_FMTS, 14)
        self._labeled_combo(self.advanced_body, 1, 1, "Depth cap", self.depth_cap_var, _DEPTH_CAPS, 12)
        self._labeled_entry(self.advanced_body, 1, 2, "Screen distance", self.convergence_var)
        self._labeled_spin(self.advanced_body, 1, 3, "Field of view", self.fov_var, 10, 170, 1)
        self._labeled_entry(self.advanced_body, 2, 0, "Focal px", self.focal_var)
        self._labeled_spin(self.advanced_body, 2, 1, "Clamp", self.clamp_var, 0.005, 0.1, 0.005)
        self._labeled_spin(self.advanced_body, 2, 2, "Max fps", self.fps_var, 1, 240, 1)
        self._labeled_entry(self.advanced_body, 2, 3, "Other iw3 model", self.custom_var)
        checks = tk.Frame(self.advanced_body, bg=_CARD)
        checks.grid(row=3, column=0, columnspan=4, sticky="w", padx=6, pady=(0, 2))
        self.ttk.Checkbutton(checks, text="Scene cuts", variable=self.scene_var).pack(side="left", padx=(0, 12))
        self.ema_check = self.ttk.Checkbutton(checks, text="Flicker smoothing (relative depth)", variable=self.ema_var)
        self.ema_check.pack(side="left", padx=(0, 12))
        self.ttk.Checkbutton(checks, text="Low VRAM", variable=self.low_vram_var).pack(side="left")
        self.note = self.ttk.Label(self.advanced_body, text="", style="Muted.TLabel", wraplength=560, justify="left")
        self.note.grid(row=4, column=0, columnspan=4, sticky="ew", padx=6, pady=(0, 2))
        self.advanced_body.bind("<Configure>", self._fit_note, add="+")
        # Hidden until a line is written, so an idle convert does not reserve a blank box.
        self.log = tk.Text(
            self.advanced_body,
            height=2,
            bg=_FIELD,
            fg=_TEXT,
            insertbackground=_TEXT,
            relief="flat",
            highlightthickness=0,
            font=self._font(10),
            wrap="word",
        )
        self.advanced_body.grid_remove()

        self.folder = tk.Frame(self.bottom, bg=_CARD, highlightthickness=1, highlightbackground=_LINE)
        self.folder.grid(row=0, column=1, sticky="ne", padx=(12, 0))
        folder = self.folder
        tk.Label(folder, text="Save to", bg=_CARD, fg=_MUTED, font=self._font(11)).pack(side="left", padx=(12, 6), pady=12)
        self.output_label = tk.Label(folder, text="", bg=_CARD, fg=_TEXT, font=self._font(11))
        self.output_label.pack(side="left", pady=12)
        change = tk.Label(folder, text="Change", bg=_CARD, fg="#4aa3ff", font=self._font(11, "bold"), cursor="hand2")
        change.pack(side="left", padx=(8, 12), pady=12)
        change.bind("<Button-1>", lambda _event: self._pick_output())

    def _labeled_combo(self, parent, row, column, title, variable, values, width):
        cell = self.tk.Frame(parent, bg=_CARD)
        cell.grid(row=row, column=column, sticky="ew", padx=6, pady=(2, 1))
        self.ttk.Label(cell, text=title, style="Muted.TLabel").pack(anchor="w")
        box = self.ttk.Combobox(cell, textvariable=variable, values=values, state="readonly", width=width)
        box.pack(fill="x", pady=(4, 0))
        return box

    def _labeled_entry(self, parent, row, column, title, variable):
        cell = self.tk.Frame(parent, bg=_CARD)
        cell.grid(row=row, column=column, sticky="ew", padx=6, pady=(2, 1))
        self.ttk.Label(cell, text=title, style="Muted.TLabel").pack(anchor="w")
        entry = self.ttk.Entry(cell, textvariable=variable)
        entry.pack(fill="x", pady=(4, 0))
        return entry

    def _labeled_spin(self, parent, row, column, title, variable, start, end, step):
        cell = self.tk.Frame(parent, bg=_CARD)
        cell.grid(row=row, column=column, sticky="ew", padx=6, pady=(2, 1))
        self.ttk.Label(cell, text=title, style="Muted.TLabel").pack(anchor="w")
        box = self.ttk.Spinbox(cell, textvariable=variable, from_=start, to=end, increment=step)
        box.pack(fill="x", pady=(4, 0))
        return box

    def _make_button(self, parent, text, command, kind):
        button = self.tk.Button(
            parent,
            text=text,
            command=command,
            relief="flat",
            bd=0,
            highlightthickness=0,
            padx=14,
            pady=8,
            font=self._font(11, "bold"),
            cursor="hand2",
        )
        button._kind = kind
        self._style_button(button, kind, True, text)
        return button

    def _style_button(self, button, kind, enabled, text):
        if not enabled and kind == "primary":
            bg, fg = _BLUE_DIM, _BLUE_TEXT
        elif not enabled:
            bg, fg = "#1a1a1e", "#6e6e76"
        elif kind == "primary":
            bg, fg = _BLUE, _WHITE
        elif kind == "cancel":
            bg, fg = "#3a3a3e", _WHITE
        else:
            bg, fg = "#2c2c31", "#f2f2f6"
        button.configure(
            text=text,
            state="normal" if enabled else "disabled",
            bg=bg,
            fg=fg,
            activebackground=bg,
            activeforeground=fg,
            disabledforeground=fg,
        )

    def _wire_traces(self):
        self.backend_var.trace_add("write", self._sync_backend)
        self.custom_var.trace_add("write", self._sync_backend)
        for variable in (self.codec_var, self.pix_fmt_var, self.depth_cap_var, self.layout_var, self.method_var):
            variable.trace_add("write", self._on_format_change)
        self.strength_var.trace_add("write", lambda *_args: self._paint_boost())
        for variable in (self.convergence_var, self.fov_var, self.focal_var, self.clamp_var, self.fps_var, self.scene_var, self.ema_var, self.low_vram_var):
            variable.trace_add("write", lambda *_args: self._refresh_settings())
        self.output_var.trace_add("write", lambda *_args: self._paint_output())

    def _backend_id(self) -> str:
        custom = self.custom_var.get().strip()
        return custom or self.backend_var.get().strip()

    def _sync_backend(self, *_args):
        spec = get_backend(self._backend_id())
        if hasattr(self, "note"):
            self.note.configure(text=spec.license_note)
        if hasattr(self, "ema_check"):
            if spec.metric:
                self.ema_var.set(False)
                self.ema_check.state(["disabled"])
            else:
                self.ema_check.state(["!disabled"])
                if self._last_metric is True:
                    self.ema_var.set(True)
        self._last_metric = spec.metric
        self._paint_quality()
        self._paint_boost()
        self._refresh_summary()
        self._refresh_row_details()
        self._refresh_settings()

    def _on_format_change(self, *_args):
        self._refresh_summary()
        self._paint_overlays()
        self._refresh_row_details()
        self._refresh_settings()

    def _on_boost(self):
        self._paint_boost()
        self._refresh_settings()

    def _paint_boost(self):
        if not hasattr(self, "boost_value"):
            return
        metric = get_backend(self._backend_id()).metric
        try:
            value = float(self.strength_var.get())
        except ValueError:
            value = 1.0
        self.boost_value.configure(text=format_boost(value, metric))
        if hasattr(self, "boost"):
            self.boost.redraw()

    def _paint_quality(self):
        if not hasattr(self, "_quality_buttons"):
            return
        current = None if self.custom_var.get().strip() else None
        if not self.custom_var.get().strip():
            current = self._quality_name()
        for name, widget in self._quality_buttons.items():
            on = name == current
            widget.configure(bg="#636366" if on else "#3a3a3e", fg=_WHITE if on else "#c7c7cf")

    def _quality_name(self) -> str | None:
        return quality_for_backend(self.backend_var.get().strip())

    def quality_name(self) -> str | None:
        if self.custom_var.get().strip():
            return None
        return self._quality_name()

    def set_quality(self, name: str):
        self.custom_var.set("")
        self.backend_var.set(backend_for_quality(name))

    def set_view(self, name: str):
        if name not in VIEWS:
            return
        self.view_var.set(name)
        self._paint_views()
        self._load_selection(reset_position=True)

    def _paint_views(self):
        current = self.view_var.get()
        for name, widget in self._view_buttons.items():
            on = name == current
            widget.configure(bg="#f2f2f6" if on else "#242428", fg="#111111" if on else "#cfcfd6")

    def _fit_note(self, _event=None):
        if not hasattr(self, "note"):
            return
        width = max(240, self.advanced_body.winfo_width() - 28)
        self.note.configure(wraplength=width)

    def toggle_advanced(self):
        self.advanced_open = not self.advanced_open
        if self.advanced_open:
            self.advanced_body.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
            if self._log_visible:
                self._show_log()
            self.chevron.configure(text="˅")
        else:
            self.advanced_body.grid_remove()
            self.chevron.configure(text="›")
        self._apply_gaps()
        self._fit_layout()

    def _refresh_summary(self, *_args):
        if not hasattr(self, "summary_var"):
            return
        self.summary_var.set(
            advanced_summary(
                self.codec_var.get(),
                self.pix_fmt_var.get(),
                self.depth_cap_var.get(),
                self.layout_var.get(),
                self.method_var.get(),
            )
        )
        self._fit_bottom_text()

    def _ellipsize(self, text: str, max_px: int, widget, tail: bool = False) -> str:
        if not text:
            return ""
        font = tkfont.Font(font=widget.cget("font"))
        if max_px < 16 or font.measure(text) <= max_px:
            return text
        ellipsis = "…"
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi) // 2
            if tail:
                candidate = ellipsis + text[len(text) - mid :]
            else:
                candidate = text[:mid].rstrip() + ellipsis
            if font.measure(candidate) <= max_px:
                lo = mid + 1
            else:
                hi = mid
        keep = max(0, lo - 1)
        if keep <= 0:
            return ellipsis
        if tail:
            return self._ellipsize_path_tail(text, max_px, font, ellipsis + text[len(text) - keep :])
        return text[:keep].rstrip() + ellipsis

    def _ellipsize_path_tail(self, text: str, max_px: int, font, fallback: str) -> str:
        """Cut a folder path on a slash so the tail stays recognizable."""
        best = None
        for index, char in enumerate(text):
            if char not in "\\/" or index == 0:
                continue
            candidate = "…" + text[index:]
            if font.measure(candidate) <= max_px:
                best = candidate
                break
        # A very short tail leaves the budget unused. Fill it instead.
        if best is not None and font.measure(best) >= max_px * 0.65:
            return best
        return fallback

    def _fit_bottom_text(self, *_args):
        """Keep the settings summary whole, and shorten the folder path first."""
        if self._fitting_text or not hasattr(self, "output_label") or not hasattr(self, "summary_label"):
            return
        self._fitting_text = True
        try:
            total = int(self.bottom.winfo_width())
            if total < 40:
                total = max(0, int(self.root.winfo_width()) - 56)
            summary = self.summary_var.get()
            path = self.output_var.get().strip()
            summary_px = tkfont.Font(font=self.summary_label.cget("font")).measure(summary) if summary else 0
            fixed = (
                int(self.chevron.winfo_reqwidth())
                + int(self.adv_title.winfo_reqwidth())
                + self._folder_chrome()
                + 80
            )
            path_budget = total - fixed - summary_px
            path_floor = 168
            if path_budget < path_floor:
                path_budget = path_floor
                summary_budget = max(24, total - fixed - path_floor)
            else:
                summary_budget = summary_px or 24
            self.output_label.configure(text=self._ellipsize(path, int(path_budget), self.output_label, tail=True))
            self.summary_label.configure(text=self._ellipsize(summary, int(summary_budget), self.summary_label))
            self._refresh_settings()
        finally:
            self._fitting_text = False

    def _folder_chrome(self) -> int:
        """Save-to pill width besides the path text itself."""
        folder = int(self.folder.winfo_reqwidth())
        label = int(self.output_label.winfo_reqwidth())
        return max(140, folder - label)

    def _paint_output(self, *_args):
        self._fit_bottom_text()

    def _clip_summary(self, *_args):
        self._fit_bottom_text()

    def _settings_dict(self) -> dict:
        try:
            strength = float(self.strength_var.get())
            fov = float(self.fov_var.get())
            clamp = float(self.clamp_var.get())
            fps = float(self.fps_var.get())
            focal_text = self.focal_var.get().strip()
            focal = float(focal_text) if focal_text else None
            parse_convergence(self.convergence_var.get())
        except ValueError as exc:
            raise ValueError(
                "Check depth boost, field of view, focal length, clamp, max fps, and screen distance."
            ) from exc
        cap = self.depth_cap_var.get()
        if cap not in _DEPTH_CAP_HEIGHT:
            raise ValueError("Choose a depth cap.")
        return {
            "output": self.output_var.get().strip(),
            "backend": self._backend_id(),
            "layout": self.layout_var.get(),
            "method": self.method_var.get(),
            "strength": strength,
            "convergence": self.convergence_var.get(),
            "fov": fov,
            "focal": focal,
            "clamp": clamp,
            "scene": bool(self.scene_var.get()),
            "ema": bool(self.ema_var.get()),
            "codec": self.codec_var.get(),
            "pix_fmt": self.pix_fmt_var.get(),
            "depth_cap": _DEPTH_CAP_HEIGHT[cap],
            "fps": fps,
            "low_vram": bool(self.low_vram_var.get()),
        }

    def _refresh_settings(self, *_args):
        try:
            self._settings = self._settings_dict()
        except ValueError:
            return

    def _job_from_settings(self, source, preview_seconds, preview_frame, settings: dict) -> Job:
        return Job(
            inputs=(Path(source),),
            output_dir=Path(settings["output"]),
            backend=settings["backend"],
            layout=settings["layout"],
            method=settings["method"],
            strength=settings["strength"],
            convergence=parse_convergence(settings["convergence"]),
            fov_deg=settings["fov"],
            focal_px=settings["focal"],
            max_disparity_fraction=settings["clamp"],
            scene_detect=settings["scene"],
            ema=settings["ema"],
            codec=settings["codec"],
            pix_fmt=settings["pix_fmt"],
            depth_max_height=settings["depth_cap"],
            max_fps=settings["fps"],
            low_vram=settings["low_vram"],
            preview_seconds=preview_seconds,
            preview_frame=preview_frame,
        )

    def _job(self, preview_seconds, preview_frame) -> Job:
        return self._job_from_settings(self.input_var.get().strip(), preview_seconds, preview_frame, self._settings_dict())

    def _validate(self) -> bool:
        if not self.output_var.get().strip():
            self.messagebox.showerror("Mono2VR", "Choose an output folder.")
            return False
        try:
            self._settings = self._settings_dict()
            self._job_from_settings("clip.mp4", None, False, self._settings)
        except ValueError as exc:
            self.messagebox.showerror("Mono2VR", str(exc))
            return False
        return True

    def _post_add_menu(self, anchor=None):
        button = anchor if anchor is not None else self.add_button
        try:
            self._add_menu.tk_popup(button.winfo_rootx(), button.winfo_rooty() + button.winfo_height())
        except self.tk.TclError:
            return

    def _pick_videos(self):
        paths = self.filedialog.askopenfilenames(
            title="Add videos",
            filetypes=[("Video", "*.mp4 *.mov *.mkv *.avi *.webm *.m4v"), ("All files", "*.*")],
        )
        if paths:
            self.add_paths(paths)

    def _pick_folder(self):
        path = self.filedialog.askdirectory(title="Add a folder of videos")
        if path:
            self.add_paths([path])

    def _pick_output(self):
        path = self.filedialog.askdirectory(title="Save converted videos")
        if path:
            self.output_var.set(path)

    def add_paths(self, paths):
        incoming = list(paths)
        found = collect_videos(incoming)
        added = self.batch.add_paths(incoming)
        if not added:
            if found:
                self.status_var.set("Already in the queue.")
            elif incoming:
                self.status_var.set("No supported videos. Use MP4, MOV, MKV, AVI, WEBM, or M4V.")
                self.messagebox.showinfo(
                    "Mono2VR",
                    "No supported videos. Use MP4, MOV, MKV, AVI, WEBM, or M4V.",
                )
            return []
        for item in added:
            self._probe_async(item.item_id, item.path)
        self._show_stage()
        self._rebuild_queue()
        self._load_selection(reset_position=True)
        self.status_var.set("")
        return added

    def accept_drop(self, paths):
        return self.add_paths(paths)

    def _select(self, item_id: int):
        self.batch.select(item_id)
        self._rebuild_queue()
        self._load_selection(reset_position=True)

    def remove_item(self, item_id: int):
        if not self.batch.remove(item_id):
            return
        self._thumb_photos.pop(item_id, None)
        self._thumbs.pop(item_id, None)
        self._show_stage()
        self._rebuild_queue()
        self._load_selection(reset_position=True)

    def clear_completed(self):
        self.batch.clear_completed()
        self._show_stage()
        self._rebuild_queue()
        self._load_selection(reset_position=True)

    def retry_item(self, item_id: int):
        self.batch.update(item_id, status="queued", progress=0.0, error="", rate_fps=None, eta_s=None)
        self._rebuild_queue()

    def _show_stage(self):
        active = bool(self.batch.snapshot())
        if active and not self._showing_active:
            self.drop.pack_forget()
            self.stage.pack(fill="both", expand=True)
            self.body.rowconfigure(2, weight=1, minsize=0)
            self.queue_panel.grid(row=2, column=0, sticky="nsew", pady=(self._gap(), 0))
            self.transport.lift()
            self.meta_label.lift()
            self.chip_label.lift()
        elif not active and self._showing_active:
            self.stage.pack_forget()
            self.queue_panel.grid_remove()
            self.body.rowconfigure(2, weight=0, minsize=0)
            self.drop.pack(fill="both", expand=True)
        self._showing_active = active
        self._update_actions()
        self._fit_layout()

    def _update_actions(self):
        items = self.batch.snapshot()
        has = bool(items)
        queued = pending_count(items)
        if self._busy:
            self._style_button(self.convert_button, "cancel", True, "Cancel")
            self._style_button(self.preview_button, "secondary", False, "Preview 5s")
        elif not has:
            self._style_button(self.preview_button, "secondary", False, "Preview 5s")
            self._style_button(self.convert_button, "primary", False, "Convert to VR")
        else:
            self._style_button(self.preview_button, "secondary", True, "Preview 5s")
            text = f"Convert Queue ({queued})" if queued else "Convert Queue"
            self._style_button(self.convert_button, "primary", queued > 0, text)
        if hasattr(self, "queue_count"):
            self.queue_count.configure(text=("·  " + queue_headline(items)) if has else "")

    def _rebuild_queue(self):
        if not hasattr(self, "queue_inner"):
            return
        view = self.queue_canvas.yview()
        for child in self.queue_inner.winfo_children():
            child.destroy()
        self._rows.clear()
        for item in self.batch.snapshot():
            self._build_row(item)
        self._update_actions()
        self._fit_layout()
        self._sync_scroll()
        if view and view != (0.0, 1.0):
            self.queue_canvas.yview_moveto(view[0])
        self._register_drop(self.queue_inner)

    def _build_row(self, item):
        tk = self.tk
        selected = item.item_id == self.batch.selected
        bg = _SELECTED if selected else _CARD_RAISED
        border = _BLUE if selected else _LINE
        row = tk.Frame(self.queue_inner, bg=bg, highlightthickness=1, highlightbackground=border)
        row.pack(fill="x", padx=6, pady=_ROW_PAD)
        thumb = tk.Canvas(row, width=84, height=48, bg="#101012", highlightthickness=0)
        thumb.pack(side="left", padx=8, pady=8)
        photo = self._thumb_photos.get(item.item_id)
        if photo is not None:
            thumb.create_image(42, 24, image=photo)
        else:
            thumb.create_rectangle(0, 0, 84, 48, fill="#16161a", outline="")
            thumb.create_polygon(36, 16, 36, 34, 52, 25, fill="#4a4a52", outline="")
        if item.duration_s:
            thumb.create_text(78, 42, text=format_clock(item.duration_s), fill=_WHITE, anchor="se", font=self._font(8))
        info = tk.Frame(row, bg=bg)
        info.pack(side="left", fill="both", expand=True, pady=8)
        name_row = tk.Frame(info, bg=bg)
        name_row.pack(fill="x")
        tk.Label(name_row, text=item.path.name, bg=bg, fg=_TEXT, font=self._font(12, "bold")).pack(side="left")
        if selected:
            tk.Label(name_row, text="Previewing", bg="#16324f", fg="#7fbcff", font=self._font(9, "bold"), padx=6).pack(side="left", padx=8)
        detail = tk.Label(
            info,
            text=format_item_detail(item, self.layout_var.get(), self.codec_var.get()),
            bg=bg,
            fg="#b3c8e6" if selected else _MUTED,
            font=self._font(10),
            anchor="w",
        )
        detail.pack(fill="x", pady=(2, 0))
        bar = tk.Canvas(info, height=8, bg=bg, highlightthickness=0)
        pct = tk.Label(info, text="", bg=bg, fg="#6db2ff", font=self._font(10, "bold"))
        if item.status == "converting":
            holder = tk.Frame(info, bg=bg)
            holder.pack(fill="x", pady=(4, 0))
            bar = tk.Canvas(holder, height=8, bg=bg, highlightthickness=0)
            bar.pack(side="left", fill="x", expand=True, padx=(0, 8))
            pct = tk.Label(holder, text=f"{int(round(item.progress * 100))}%", bg=bg, fg="#6db2ff", font=self._font(10, "bold"))
            pct.pack(side="right")
            bar.bind(
                "<Configure>",
                lambda _event, canvas=bar, item_id=item.item_id: self._paint_bar_for(canvas, item_id),
            )
            self._paint_bar(bar, item.progress)
        state = tk.Frame(row, bg=bg)
        state.pack(side="right", padx=10)
        if item.status == "done" and (item.output or item.preview_path):
            show = tk.Button(
                state,
                text="Show in Folder",
                command=lambda path=item.output or item.preview_path: self._reveal(path),
                relief="flat",
                bd=0,
                bg="#2c2c31",
                fg=_TEXT,
                activebackground="#2c2c31",
                activeforeground=_TEXT,
                font=self._font(10, "bold"),
                padx=8,
                pady=4,
            )
            show.pack(side="left", padx=(0, 8))
        if item.status in {"error", "canceled"}:
            retry = tk.Button(
                state,
                text="Retry",
                command=lambda item_id=item.item_id: self.retry_item(item_id),
                relief="flat",
                bd=0,
                bg="#2c2c31",
                fg=_TEXT,
                font=self._font(10, "bold"),
                padx=8,
                pady=4,
            )
            retry.pack(side="left", padx=(0, 8))
        if item.status != "converting":
            remove = tk.Button(
                state,
                text="✕",
                command=lambda item_id=item.item_id: self.remove_item(item_id),
                relief="flat",
                bd=0,
                bg=bg,
                fg=_MUTED,
                activebackground=bg,
                font=self._font(11),
                padx=4,
            )
            remove.pack(side="left")
        tk.Label(state, text=status_text(item.status), bg=bg, fg=_STATUS_COLOR.get(item.status, _MUTED), font=self._font(11, "bold")).pack(side="left", padx=(6, 0))
        self._rows[item.item_id] = {"detail": detail, "bar": bar, "pct": pct, "bg": bg}
        self._bind_select(row, item.item_id)

    def _bind_select(self, widget, item_id: int):
        self._hook_wheel(widget)
        if widget.winfo_class() in {"Button", "TButton"}:
            return
        widget.bind("<Button-1>", lambda _event, ident=item_id: self._select(ident))
        for child in widget.winfo_children():
            self._bind_select(child, item_id)

    def _paint_bar_for(self, canvas, item_id: int):
        item = self.batch.get(item_id)
        self._paint_bar(canvas, 0.0 if item is None else item.progress)

    def _paint_bar(self, canvas, fraction: float):
        canvas.delete("all")
        width = canvas.winfo_width()
        if width < 8:
            return
        canvas.create_rectangle(0, 2, width, 7, fill="#2e2e34", outline="")
        canvas.create_rectangle(0, 2, max(2, width * min(1.0, max(0.0, fraction))), 7, fill=_BLUE, outline="")

    def _refresh_row_details(self):
        for item in self.batch.snapshot():
            row = self._rows.get(item.item_id)
            if row is None:
                continue
            row["detail"].configure(text=format_item_detail(item, self.layout_var.get(), self.codec_var.get()))

    def _hook_wheel(self, widget):
        widget.bind("<MouseWheel>", self._on_wheel, add="+")
        widget.bind("<Button-4>", self._on_wheel, add="+")
        widget.bind("<Button-5>", self._on_wheel, add="+")

    def _on_canvas_configure(self, event):
        if event.widget is not self.queue_canvas or event.width < 2:
            return
        self.queue_canvas.itemconfigure(self._queue_window, width=event.width)
        self._sync_scroll()

    def _on_queue_yview(self, first, last):
        self.queue_scroll.set(first, last)
        overflows = float(last) - float(first) < 0.999
        if overflows:
            if not self.queue_scroll.winfo_manager():
                self.queue_scroll.pack(side="right", fill="y", padx=(4, 0))
        elif self.queue_scroll.winfo_manager():
            self.queue_scroll.pack_forget()

    def _sync_scroll(self):
        if not hasattr(self, "queue_canvas") or self._syncing_scroll:
            return
        self._syncing_scroll = True
        try:
            self.queue_inner.update_idletasks()
            width = max(int(self.queue_canvas.winfo_width() or 1), 1)
            self.queue_canvas.itemconfigure(self._queue_window, width=width)
            content = self._queue_content_height()
            self.queue_canvas.configure(scrollregion=(0, 0, width, max(content, 1)))
        finally:
            self._syncing_scroll = False

    def _queue_content_height(self) -> int:
        ends = self._row_ends()
        if ends:
            return ends[-1]
        return 0

    def _row_ends(self) -> list[int]:
        """Y positions just below each queued row, including its padding."""
        if not hasattr(self, "queue_inner"):
            return []
        children = self.queue_inner.winfo_children()
        if not children:
            return []
        self.queue_inner.update_idletasks()
        ends: list[int] = []
        y = 0
        for child in children:
            y += _ROW_PAD + max(1, int(child.winfo_reqheight())) + _ROW_PAD
            ends.append(y)
        return ends

    def _on_wheel(self, event):
        if self._queue_content_height() <= int(self.queue_canvas.cget("height")) + 1:
            return
        delta = getattr(event, "delta", 0)
        number = getattr(event, "num", None)
        direction = -1 if number == 4 or delta > 0 else 1
        self._scroll_queue(direction)
        return "break"

    def _scroll_queue(self, direction: int):
        ends = self._row_ends()
        if not ends:
            return
        total = ends[-1]
        current = self.queue_canvas.yview()[0] * total
        if direction < 0:
            previous = [0, *[end for end in ends if end < current - 1]]
            target = previous[-1]
        else:
            nxt = [end for end in ends if end > current + 1]
            target = nxt[0] if nxt else current
        self.queue_canvas.yview_moveto(0 if total <= 0 else target / total)

    def _gap(self) -> int:
        return 8 if self.advanced_open else 14

    def _apply_gaps(self):
        gap = self._gap()
        for widget in (self.controls, self.bottom):
            if widget.winfo_manager():
                widget.grid_configure(pady=(gap, 0))
        if self.queue_panel.winfo_manager():
            self.queue_panel.grid_configure(pady=(gap, 0))

    def _queue_chrome(self) -> int:
        """Queue card height that is not the scrolling list itself."""
        self.queue_header.update_idletasks()
        canvas_h = max(1, int(self.queue_canvas.cget("height")))
        return max(1, int(self.queue_panel.winfo_reqheight()) - canvas_h)

    def _on_body_configure(self, event):
        if event.widget is not self.body or self._fitting:
            return
        if self._fit_pending:
            return
        self._fit_pending = True
        self.root.after_idle(self._fit_layout)

    def _fit_layout(self):
        """Keep the settings on screen and clip the queue on row boundaries.

        The preview stage gives up height when Advanced Settings is open.
        The queue viewport is always an exact stack of whole rows, and the
        rest of the list scrolls.
        """
        if self._fitting or not self._alive or not hasattr(self, "body"):
            return
        try:
            if not self.root.winfo_exists():
                return
        except self.tk.TclError:
            return
        self._fitting = True
        self._fit_pending = False
        try:
            self._apply_gaps()
            self.root.update_idletasks()
            body_h = int(self.body.winfo_height())
            if body_h < 80:
                return
            controls_h = int(self.controls.winfo_reqheight())
            bottom_h = int(self.bottom.winfo_reqheight())
            gap = self._gap()
            sections = 3 if self._showing_active else 2
            # A few pixels of slack keep the bottom border inside the window.
            room = body_h - controls_h - bottom_h - gap * sections - 4
            if not self._showing_active:
                self.stage_slot.configure(height=max(160, room))
                return
            ends = self._row_ends()
            chrome = self._queue_chrome()
            min_stage = 96 if self.advanced_open else 200
            max_stage = 220 if self.advanced_open else 320
            stage, viewport = self._stage_and_viewport(room, chrome, ends, min_stage, max_stage)
            self.stage_slot.configure(height=int(stage))
            self.queue_canvas.configure(height=max(1, int(viewport)))
            self._sync_scroll()
            for _ in range(6):
                self.root.update_idletasks()
                overflow = self._bottom_overflow()
                if overflow <= 1:
                    break
                stage_h = int(self.stage_slot.cget("height"))
                if stage_h - overflow >= 48:
                    self.stage_slot.configure(height=stage_h - overflow)
                    continue
                current = int(self.queue_canvas.cget("height"))
                smaller = [end for end in self._row_ends() if end < current - 1]
                if not smaller:
                    self.stage_slot.configure(height=max(48, stage_h - overflow))
                    break
                self.queue_canvas.configure(height=int(smaller[-1]))
                self._sync_scroll()
        finally:
            try:
                self._fit_bottom_text()
            except self.tk.TclError:
                pass
            self._fitting = False

    def _stage_and_viewport(self, room: int, chrome: int, ends: list[int], min_stage: int, max_stage: int):
        content = ends[-1] if ends else 72
        if room - chrome - content >= min_stage:
            stage = min(max_stage, room - chrome - content)
            return stage, content
        budget = room - chrome - min_stage
        fitting = [end for end in ends if end <= budget] if ends else []
        if fitting:
            viewport = fitting[-1]
            stage = min(max_stage, room - chrome - viewport)
            return stage, viewport
        one = ends[0] if ends else 72
        stage = max(48, room - chrome - one)
        return stage, one

    def _bottom_overflow(self) -> int:
        limit = int(self.body.winfo_rooty()) + int(self.body.winfo_height())
        edge = int(self.bottom.winfo_rooty()) + int(self.bottom.winfo_height())
        return edge - limit

    def _show_log(self):
        self.log.grid(row=5, column=0, columnspan=4, sticky="ew", padx=6, pady=(2, 4))

    def _reveal(self, path: Path | None):
        if path is None:
            return
        try:
            reveal_in_folder(Path(path))
        except Exception as exc:
            self._append(str(exc))

    def _load_selection(self, reset_position: bool):
        item = self.batch.selected_item()
        if item is None:
            self._display_path = None
            self._display_stereo = False
            self._playing = False
            self.input_var.set("")
            return
        self.input_var.set(str(item.path))
        stereo_path = item.output or item.preview_path
        view = self.view_var.get()
        if view == VIEW_ORIGINAL or stereo_path is None:
            self._display_path = item.path
            self._display_stereo = False
            self._duration = float(item.duration_s or 0.0)
        else:
            self._display_path = Path(stereo_path)
            self._display_stereo = True
            self._duration_token += 1
            self._probe_duration(self._display_path, self._duration_token)
        if reset_position:
            self._position = 0.0
            self._playing = False
        self._paint_overlays()
        self._paint_time()
        self._paint_views()
        self._request_frame()

    def _paint_overlays(self):
        if not hasattr(self, "meta_label"):
            return
        item = self.batch.selected_item()
        if item is None:
            return
        self.meta_label.configure(text=format_clip_meta(item))
        chip = format_output_chip(item.width, item.height, self.layout_var.get())
        self.chip_label.configure(text=chip or "Output")
        show_eyes = self._display_stereo and self.view_var.get() == VIEW_SBS
        if show_eyes:
            self.seam.place(relx=0.5, rely=0.08, relheight=0.62, anchor="n")
            self.eye_l.place(relx=0.5, x=-36, y=56, anchor="n")
            self.eye_r.place(relx=0.5, x=14, y=56, anchor="n")
        else:
            self.seam.place_forget()
            self.eye_l.place_forget()
            self.eye_r.place_forget()

    def _paint_time(self):
        if not hasattr(self, "time_label"):
            return
        self.time_label.configure(text=f"{format_clock(self._position)} / {format_clock(self._duration)}")
        fraction = 0.0 if self._duration <= 0 else self._position / self._duration
        self.scrub.set_fraction(fraction)

    def _toggle_play(self):
        if self._display_path is None:
            return
        self._playing = not self._playing
        self.play_button.configure(text="II" if self._playing else "▶")
        if self._playing:
            self._request_frame()

    def _on_scrub(self, fraction: float):
        self._playing = False
        self.play_button.configure(text="▶")
        self._position = max(0.0, fraction * self._duration)
        self._paint_time()
        self._request_frame()

    def _request_frame(self):
        path = self._display_path
        if path is None or not self._alive:
            return
        width = self.stage_canvas.winfo_width()
        height = self.stage_canvas.winfo_height()
        if width < 20 or height < 20:
            return
        self._frame_token += 1
        self._ensure_decoder()
        self._decode_q.put(
            (self._frame_token, Path(path), self._position, self.view_var.get(), self._display_stereo, (width, height))
        )

    def _ensure_decoder(self):
        if self._decoder is not None and self._decoder.is_alive():
            return
        self._decoder = threading.Thread(target=self._decoder_loop, daemon=True)
        self._decoder.start()

    def _decoder_loop(self):
        while self._alive:
            try:
                job = self._decode_q.get(timeout=0.2)
            except queue.Empty:
                continue
            while True:
                try:
                    job = self._decode_q.get_nowait()
                except queue.Empty:
                    break
            if job is None or not self._alive:
                return
            token, path, seconds, view, stereo, box = job
            try:
                image = prepare_preview_frame(path, seconds, view, box, stereo)
            except Exception as exc:
                self._events.put(("frame_error", token, str(exc)))
                continue
            self._events.put(("frame", token, image))

    def _show_image(self, image):
        from PIL import ImageTk

        self._stage_photo = ImageTk.PhotoImage(image)
        canvas = self.stage_canvas
        canvas.delete("frame")
        canvas.create_image(0, 0, image=self._stage_photo, anchor="nw", tags="frame")

    def _probe_async(self, item_id: int, path: Path):
        def work():
            try:
                info = probe_media(path)
                frame = None
                try:
                    from mono2vr.preview_media import read_frame

                    frame = read_frame(path, min(0.2, info.duration_s / 2 if info.duration_s else 0.0))
                    frame.thumbnail((168, 96))
                except Exception:
                    frame = None
            except Exception:
                self._events.put(("media_failed", item_id))
                return
            self._events.put(("media", item_id, info, frame))

        threading.Thread(target=work, daemon=True).start()

    def _probe_duration(self, path: Path, token: int):
        def work():
            try:
                info = probe_media(path)
            except Exception:
                return
            self._events.put(("duration", token, info.duration_s))

        threading.Thread(target=work, daemon=True).start()

    def _detect_gpu(self):
        self._events.put(("gpu", detect_gpu_name()))

    def _paint_gpu(self):
        self.gpu_var.set(gpu_status_text(self._gpu_name, self._busy))
        if not hasattr(self, "gpu_dot"):
            return
        if self._busy:
            color = _BLUE
        elif self._gpu_name:
            color = _GREEN
        else:
            color = _MUTED
        self.gpu_dot.itemconfigure("dot", fill=color)

    def _start_preview(self):
        if self._busy:
            return
        item = self.batch.selected_item()
        if item is None or not self._validate():
            return
        previous = item.status
        self.batch.update(item.item_id, status="converting", progress=0.0, error="")
        self._rebuild_queue()
        self._stop.clear()
        self._set_busy(True)
        self._worker = threading.Thread(
            target=self._run_preview,
            args=(item.item_id, Path(item.path), previous),
            daemon=True,
        )
        self._worker.start()

    def _start_queue(self):
        if self._busy:
            self._stop_run()
            return
        if pending_count(self.batch.snapshot()) <= 0 or not self._validate():
            return
        self._stop.clear()
        self._set_busy(True)
        self._worker = threading.Thread(target=self._run_queue, daemon=True)
        self._worker.start()

    def _stop_run(self):
        self._stop.set()
        self.status_var.set("Stopping.")

    def _set_busy(self, busy: bool):
        self._busy = busy
        self._paint_gpu()
        self._update_actions()

    def _run_preview(self, item_id: int, path: Path, previous: str):
        self._convert_item(item_id, path, 5, previous)
        self._events.put(("idle",))

    def _run_queue(self):
        while not self._stop.is_set():
            claimed = self.batch.claim_next()
            if claimed is None:
                break
            item_id, path = claimed
            self._events.put(("refresh",))
            self._convert_item(item_id, path, None, None)
        self._events.put(("idle",))

    def _convert_item(self, item_id: int, path: Path, preview_seconds, previous):
        from mono2vr.engine import convert

        settings = dict(self._settings)
        try:
            job = self._job_from_settings(path, preview_seconds, False, settings)
        except ValueError as exc:
            self._events.put(("error", item_id, str(exc), previous))
            return
        started = time.monotonic()

        def on_progress(done, total, _desc):
            elapsed = max(time.monotonic() - started, 1e-6)
            fraction = (float(done) / float(total)) if total else 0.0
            rate = (float(done) / elapsed) if done else None
            eta = ((float(total) - float(done)) / rate) if rate and total else None
            self._events.put(("progress", item_id, min(1.0, max(0.0, fraction)), rate, eta))

        handler = _QueueLog(self._events)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        try:
            written = convert(job, progress=on_progress, stop_event=self._stop)
        except Exception as exc:
            self._events.put(("error", item_id, str(exc), previous))
            return
        finally:
            logger.removeHandler(handler)
        if not self.batch.contains(item_id):
            return
        if self._stop.is_set():
            self._events.put(("canceled", item_id, previous))
            return
        if not written:
            self._events.put(("error", item_id, "Nothing was written.", previous))
            return
        output = Path(written[-1])
        if preview_seconds:
            self._events.put(("preview_done", item_id, output, previous))
        else:
            self._events.put(("done", item_id, output))

    def _poll(self):
        if not self._alive:
            return
        try:
            if not self.root.winfo_exists():
                return
        except self.tk.TclError:
            return
        progress = {}
        structural = False
        try:
            while True:
                event = self._events.get_nowait()
                kind = event[0]
                if kind == "progress":
                    progress[event[1]] = event
                    continue
                self._apply_progress(progress)
                progress = {}
                structural = self._handle_event(event) or structural
        except queue.Empty:
            pass
        self._apply_progress(progress)
        try:
            self.root.after(40, self._poll)
        except self.tk.TclError:
            return

    def _apply_progress(self, progress: dict):
        for event in progress.values():
            _kind, item_id, fraction, rate, eta = event
            self.batch.update(item_id, progress=fraction, rate_fps=rate, eta_s=eta)
            row = self._rows.get(item_id)
            item = self.batch.get(item_id)
            if row is None or item is None:
                continue
            try:
                row["detail"].configure(text=format_item_detail(item, self.layout_var.get(), self.codec_var.get()))
                row["pct"].configure(text=f"{int(round(fraction * 100))}%")
                self._paint_bar(row["bar"], fraction)
            except self.tk.TclError:
                return

    def _handle_event(self, event) -> bool:
        kind = event[0]
        if kind == "log":
            self._append(event[1])
        elif kind == "gpu":
            self._gpu_name = event[1]
            self._paint_gpu()
        elif kind == "media":
            _kind, item_id, info, frame = event
            self.batch.update(item_id, width=info.width, height=info.height, fps=info.fps, duration_s=info.duration_s)
            if frame is not None:
                self._remember_thumb(item_id, frame)
            self._rebuild_queue()
            if self.batch.selected == item_id and self.view_var.get() == VIEW_ORIGINAL:
                self._duration = float(info.duration_s or 0.0)
                self._paint_overlays()
                self._paint_time()
                self._request_frame()
        elif kind == "media_failed":
            item = self.batch.get(event[1])
            name = item.path.name if item is not None else "that clip"
            self._append(f"Could not read {name}.")
        elif kind == "duration":
            _kind, token, duration = event
            if token == self._duration_token:
                self._duration = float(duration or 0.0)
                self._paint_time()
        elif kind == "frame":
            _kind, token, image = event
            if token == self._frame_token:
                self._show_image(image)
        elif kind == "frame_error":
            if event[1] == self._frame_token and event[2] != getattr(self, "_last_frame_error", None):
                self._last_frame_error = event[2]
                self._append("The preview frame could not be read.")
        elif kind == "refresh":
            self._rebuild_queue()
        elif kind == "preview_done":
            _kind, item_id, output, previous = event
            self.batch.update(item_id, status=previous or "queued", progress=1.0 if previous == "done" else 0.0, preview_path=output, error="")
            self.view_var.set(VIEW_SBS)
            self._rebuild_queue()
            if self.batch.selected == item_id:
                self._load_selection(reset_position=True)
        elif kind == "done":
            _kind, item_id, output = event
            size = output.stat().st_size if Path(output).is_file() else None
            self.batch.update(item_id, status="done", progress=1.0, output=output, output_bytes=size, error="")
            if self.batch.selected == item_id:
                self.view_var.set(VIEW_SBS)
            self._rebuild_queue()
            if self.batch.selected == item_id:
                self._load_selection(reset_position=True)
        elif kind == "error":
            _kind, item_id, message, previous = event
            if previous == "done":
                self.batch.update(item_id, status="done", error="")
            else:
                self.batch.update(item_id, status="error", error=message, progress=0.0)
            self._append(message)
            self._rebuild_queue()
        elif kind == "canceled":
            _kind, item_id, previous = event
            if previous is not None:
                self.batch.update(item_id, status=previous, progress=0.0)
            else:
                self.batch.update(item_id, status="canceled", progress=0.0)
            self._rebuild_queue()
        elif kind == "idle":
            self._set_busy(False)
            self._rebuild_queue()
            self.status_var.set("")
        return True

    def _remember_thumb(self, item_id: int, image):
        from PIL import ImageTk

        self._thumbs[item_id] = image
        self._thumb_photos[item_id] = ImageTk.PhotoImage(image)

    def _play_tick(self):
        if not self._alive:
            return
        try:
            if self._playing and self._display_path is not None and self._duration > 0:
                self._position += 0.05
                if self._position >= self._duration:
                    self._position = 0.0
                    self._playing = False
                    self.play_button.configure(text="▶")
                self._paint_time()
                self._request_frame()
            self.root.after(50, self._play_tick)
        except self.tk.TclError:
            return

    def _append(self, text: str):
        if not hasattr(self, "log"):
            return
        self.log.insert("end", text + "\n")
        self.log.see("end")
        if self._log_visible:
            return
        self._log_visible = True
        if self.advanced_open:
            self._show_log()
            self._fit_layout()

    def _enable_file_drop(self):
        try:
            from tkinterdnd2 import DND_FILES
        except Exception:
            self._dnd = None
            return
        if not hasattr(self.root, "drop_target_register"):
            self._dnd = None
            return
        self._dnd = DND_FILES
        for widget in (self.root, self.body, self.drop, self.drop_canvas, self.stage, self.stage_canvas, self.queue_panel, self.controls):
            self._register_drop(widget)

    def _register_drop(self, widget):
        if not self._dnd:
            return
        try:
            widget.drop_target_register(self._dnd)
            widget.dnd_bind("<<Drop>>", self._on_dnd_event)
        except Exception:
            return

    def _on_dnd_event(self, event):
        data = getattr(event, "data", "")
        self.accept_drop(paths_from_drop(data, splitlist=self.root.tk.splitlist))

    def _on_destroy(self, event):
        if event.widget is self.root:
            self._alive = False
            self._stop.set()

    def _close(self):
        self._alive = False
        self._stop.set()
        try:
            self.root.destroy()
        except self.tk.TclError:
            return


class BoostScale:
    def __init__(self, master, variable, command, bg, accent, font):
        import tkinter as tk

        self.canvas = tk.Canvas(master, height=52, bg=bg, highlightthickness=0, bd=0, cursor="hand2")
        self.variable = variable
        self.command = command
        self.accent = accent
        self.font = font
        self.minimum = 0.25
        self.maximum = 3.0
        self.ticks = (0.25, 1.0, 2.0, 3.0)
        self.canvas.bind("<Configure>", lambda _event: self.redraw())
        self.canvas.bind("<Button-1>", self._drag)
        self.canvas.bind("<B1-Motion>", self._drag)

    def pack(self, **kwargs):
        self.canvas.pack(**kwargs)

    def redraw(self):
        canvas = self.canvas
        canvas.delete("all")
        width = canvas.winfo_width()
        if width < 30:
            return
        y = 14
        x0 = self._x(self.minimum)
        x1 = self._x(self.maximum)
        knob = self._x(self._value())
        canvas.create_line(x0, y, x1, y, fill="#3a3a3e", width=6, capstyle="round")
        canvas.create_line(x0, y, knob, y, fill=self.accent, width=6, capstyle="round")
        canvas.create_oval(knob - 8, y - 8, knob + 8, y + 8, fill=_WHITE, outline="#d7d7dc")
        for tick in self.ticks:
            anchor = "n"
            if tick == self.ticks[0]:
                anchor = "nw"
            elif tick == self.ticks[-1]:
                anchor = "ne"
            canvas.create_text(self._x(tick), 30, text=format_multiplier(tick), fill="#7d7d86", font=self.font, anchor=anchor)

    def _value(self) -> float:
        try:
            value = float(self.variable.get())
        except ValueError:
            value = 1.0
        return min(self.maximum, max(self.minimum, value))

    def _x(self, value: float) -> float:
        width = max(self.canvas.winfo_width(), 2)
        pad = 12
        span = max(width - 2 * pad, 1)
        return pad + (value - self.minimum) / (self.maximum - self.minimum) * span

    def _drag(self, event):
        width = max(self.canvas.winfo_width(), 2)
        pad = 12
        fraction = (event.x - pad) / max(width - 2 * pad, 1)
        fraction = min(1.0, max(0.0, fraction))
        value = self.minimum + fraction * (self.maximum - self.minimum)
        value = round(value * 100) / 100
        value = min(self.maximum, max(self.minimum, value))
        self.variable.set(f"{value:.2f}")
        self.redraw()
        if self.command:
            self.command()


class ScrubBar:
    def __init__(self, master, command, bg):
        import tkinter as tk

        self.canvas = tk.Canvas(master, height=18, bg=bg, highlightthickness=0, bd=0, cursor="hand2")
        self.command = command
        self.fraction = 0.0
        self.canvas.bind("<Configure>", lambda _event: self.redraw())
        self.canvas.bind("<Button-1>", self._drag)
        self.canvas.bind("<B1-Motion>", self._drag)

    def pack(self, **kwargs):
        self.canvas.pack(**kwargs)

    def set_fraction(self, fraction: float):
        self.fraction = min(1.0, max(0.0, float(fraction)))
        self.redraw()

    def redraw(self):
        canvas = self.canvas
        canvas.delete("all")
        width = canvas.winfo_width()
        if width < 10:
            return
        y = 9
        pad = 6
        x1 = width - pad
        knob = pad + self.fraction * max(x1 - pad, 1)
        canvas.create_line(pad, y, x1, y, fill="#5a5a62", width=4, capstyle="round")
        canvas.create_line(pad, y, knob, y, fill=_WHITE, width=4, capstyle="round")
        canvas.create_oval(knob - 5, y - 5, knob + 5, y + 5, fill=_WHITE, outline="")

    def _drag(self, event):
        width = max(self.canvas.winfo_width(), 2)
        pad = 6
        fraction = (event.x - pad) / max(width - 2 * pad, 1)
        fraction = min(1.0, max(0.0, fraction))
        self.set_fraction(fraction)
        if self.command:
            self.command(fraction)


class _QueueLog(logging.Handler):
    def __init__(self, messages: queue.Queue):
        super().__init__()
        self._messages = messages

    def emit(self, record: logging.LogRecord) -> None:
        self._messages.put(("log", record.getMessage()))


def _pick_font(root) -> str:
    families = set(tkfont.families(root))
    for name in ("Segoe UI", "SF Pro Display", "Inter", "Ubuntu", "DejaVu Sans", "Helvetica"):
        if name in families:
            return name
    return "TkDefaultFont"


def _round_rect(canvas, x1, y1, x2, y2, radius, fill, outline, dash=None, tag="art"):
    radius = min(radius, (x2 - x1) / 2, (y2 - y1) / 2)
    points = [
        x1 + radius, y1,
        x2 - radius, y1,
        x2, y1,
        x2, y1 + radius,
        x2, y2 - radius,
        x2, y2,
        x2 - radius, y2,
        x1 + radius, y2,
        x1, y2,
        x1, y2 - radius,
        x1, y1 + radius,
        x1, y1,
    ]
    canvas.create_polygon(points, smooth=True, fill=fill, outline=outline, width=1.5, dash=dash or (), tags=tag)
