"""Desktop window. Tkinter ships with Python, which is the same toolkit iw3 uses."""

from __future__ import annotations

import logging
import queue
import threading
from pathlib import Path

from mono2vr.backends import BACKENDS, DEFAULT_BACKEND, get_backend
from mono2vr.job import DEFAULT_CODEC, DEFAULT_METHOD, DEFAULT_PIX_FMT, Job, parse_convergence
from mono2vr.naming import LAYOUTS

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


def main() -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("Mono2VR")
    root.geometry("920x860")
    root.minsize(760, 680)
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")
    App(root, tk, ttk, filedialog, messagebox)
    root.mainloop()


class App:
    def __init__(self, root, tk, ttk, filedialog, messagebox):
        self.root = root
        self.tk = tk
        self.ttk = ttk
        self.filedialog = filedialog
        self.messagebox = messagebox
        self._queue: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._photo = None
        self._last_metric: bool | None = None

        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.backend_var = tk.StringVar(value=DEFAULT_BACKEND)
        self.custom_var = tk.StringVar()
        self.method_var = tk.StringVar(value=DEFAULT_METHOD)
        self.layout_var = tk.StringVar(value="full_sbs")
        self.codec_var = tk.StringVar(value=DEFAULT_CODEC)
        self.pix_fmt_var = tk.StringVar(value=DEFAULT_PIX_FMT)
        self.depth_cap_var = tk.StringVar(value="1080p")
        self.strength_var = tk.StringVar(value="1.0")
        self.convergence_var = tk.StringVar(value="auto")
        self.fov_var = tk.StringVar(value="60")
        self.focal_var = tk.StringVar()
        self.clamp_var = tk.StringVar(value="0.025")
        self.fps_var = tk.StringVar(value="120")
        self.scene_var = tk.BooleanVar(value=True)
        self.ema_var = tk.BooleanVar(value=False)
        self.low_vram_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value="Choose a video.")

        pad = {"padx": 8, "pady": 4}
        frame = ttk.Frame(root, padding=8)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)

        self._row_path(frame, 0, "Input video", self.input_var, self._pick_file, "File")
        ttk.Button(frame, text="Folder", command=self._pick_folder).grid(row=0, column=3, **pad)
        self._row_path(frame, 1, "Output folder", self.output_var, self._pick_output, "Browse")

        ttk.Label(frame, text="Depth backend").grid(row=2, column=0, sticky="w", **pad)
        backend = ttk.Combobox(frame, textvariable=self.backend_var, values=[item.id for item in BACKENDS], state="readonly")
        backend.grid(row=2, column=1, columnspan=3, sticky="ew", **pad)
        backend.bind("<<ComboboxSelected>>", lambda _event: self._sync_backend())
        self.custom_var.trace_add("write", lambda *_args: self._sync_backend())
        self.note = ttk.Label(frame, text="", wraplength=640)
        self.note.grid(row=3, column=1, columnspan=3, sticky="w", **pad)

        ttk.Label(frame, text="Other iw3 model").grid(row=4, column=0, sticky="w", **pad)
        ttk.Entry(frame, textvariable=self.custom_var).grid(row=4, column=1, columnspan=3, sticky="ew", **pad)

        options = ttk.Frame(frame)
        options.grid(row=5, column=0, columnspan=4, sticky="ew")
        ttk.Label(options, text="Stereo").pack(side="left", padx=(8, 4))
        ttk.Combobox(options, textvariable=self.method_var, values=_METHODS, state="readonly", width=18).pack(side="left")
        ttk.Label(options, text="Layout").pack(side="left", padx=(16, 4))
        ttk.Combobox(
            options,
            textvariable=self.layout_var,
            values=list(LAYOUTS),
            state="readonly",
            width=12,
        ).pack(side="left")

        self.strength_label = ttk.Label(frame, text="Depth boost (1 = 65 mm)")
        self.strength_label.grid(row=6, column=0, sticky="w", **pad)
        self.strength_box = ttk.Spinbox(frame, textvariable=self.strength_var, from_=0.1, to=10, increment=0.1, width=8)
        self.strength_box.grid(row=6, column=1, sticky="w", **pad)
        self.strength_hint = ttk.Label(frame, text="", wraplength=460)
        self.strength_hint.grid(row=6, column=2, columnspan=2, sticky="w", **pad)
        self.convergence_label = ttk.Label(frame, text="Screen distance")
        self.convergence_label.grid(row=7, column=0, sticky="w", **pad)
        self.convergence_box = ttk.Entry(frame, textvariable=self.convergence_var, width=12)
        self.convergence_box.grid(row=7, column=1, sticky="w", **pad)
        self.convergence_hint = ttk.Label(frame, text="", wraplength=460)
        self.convergence_hint.grid(row=7, column=2, columnspan=2, sticky="w", **pad)

        extra = ttk.Frame(frame)
        extra.grid(row=8, column=0, columnspan=4, sticky="ew")
        ttk.Label(extra, text="Field of view").pack(side="left", padx=(8, 4))
        ttk.Spinbox(extra, textvariable=self.fov_var, from_=10, to=170, increment=1, width=6).pack(side="left")
        ttk.Label(extra, text="Focal px").pack(side="left", padx=(16, 4))
        ttk.Entry(extra, textvariable=self.focal_var, width=10).pack(side="left")
        ttk.Label(extra, text="Clamp").pack(side="left", padx=(16, 4))
        ttk.Spinbox(extra, textvariable=self.clamp_var, from_=0.005, to=0.1, increment=0.005, width=8).pack(side="left")
        ttk.Label(extra, text="Max fps").pack(side="left", padx=(16, 4))
        ttk.Spinbox(extra, textvariable=self.fps_var, from_=1, to=240, increment=1, width=6).pack(side="left")

        encode = ttk.Frame(frame)
        encode.grid(row=9, column=0, columnspan=4, sticky="ew")
        ttk.Label(encode, text="Encoder").pack(side="left", padx=(8, 4))
        ttk.Combobox(encode, textvariable=self.codec_var, values=_CODECS, state="readonly", width=14).pack(side="left")
        ttk.Label(encode, text="Color depth").pack(side="left", padx=(16, 4))
        ttk.Combobox(encode, textvariable=self.pix_fmt_var, values=_PIX_FMTS, state="readonly", width=14).pack(side="left")
        ttk.Label(encode, text="Depth cap").pack(side="left", padx=(16, 4))
        ttk.Combobox(encode, textvariable=self.depth_cap_var, values=_DEPTH_CAPS, state="readonly", width=8).pack(
            side="left"
        )

        checks = ttk.Frame(frame)
        checks.grid(row=10, column=0, columnspan=4, sticky="w")
        ttk.Checkbutton(checks, text="Scene cuts", variable=self.scene_var).pack(side="left", padx=8)
        self.ema_check = ttk.Checkbutton(checks, text="Flicker smoothing (relative depth)", variable=self.ema_var)
        self.ema_check.pack(side="left", padx=8)
        ttk.Checkbutton(checks, text="Low VRAM", variable=self.low_vram_var).pack(side="left", padx=8)

        buttons = ttk.Frame(frame)
        buttons.grid(row=11, column=0, columnspan=4, sticky="w", pady=8)
        self.preview_button = ttk.Button(buttons, text="Preview 5 s", command=lambda: self._start(preview_seconds=5))
        self.preview_button.pack(side="left", padx=8)
        self.frame_button = ttk.Button(buttons, text="Preview frame", command=lambda: self._start(preview_frame=True))
        self.frame_button.pack(side="left", padx=4)
        self.convert_button = ttk.Button(buttons, text="Convert", command=lambda: self._start())
        self.convert_button.pack(side="left", padx=4)
        self.stop_button = ttk.Button(buttons, text="Stop", command=self._stop_run, state="disabled")
        self.stop_button.pack(side="left", padx=4)

        self.progress = ttk.Progressbar(frame, mode="determinate")
        self.progress.grid(row=12, column=0, columnspan=4, sticky="ew", padx=8, pady=4)
        ttk.Label(frame, textvariable=self.status_var).grid(row=13, column=0, columnspan=4, sticky="w", padx=8)

        self.log = tk.Text(frame, height=10, wrap="word")
        self.log.grid(row=14, column=0, columnspan=4, sticky="nsew", padx=8, pady=4)
        frame.rowconfigure(14, weight=1)
        self.preview = ttk.Label(frame)
        self.preview.grid(row=15, column=0, columnspan=4, sticky="w", padx=8, pady=4)

        self._sync_backend()
        self.root.after(100, self._poll)
        self.root.protocol("WM_DELETE_WINDOW", self._close)

    def _row_path(self, frame, row, label, variable, command, button):
        self.ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", padx=8, pady=4)
        self.ttk.Entry(frame, textvariable=variable).grid(row=row, column=1, columnspan=2, sticky="ew", padx=8, pady=4)
        self.ttk.Button(frame, text=button, command=command).grid(row=row, column=3, padx=8, pady=4)

    def _pick_file(self):
        path = self.filedialog.askopenfilename(
            filetypes=[("Video", "*.mp4 *.mkv *.mov *.webm *.avi *.m4v *.ts *.mpg *.mpeg *.wmv"), ("All files", "*.*")]
        )
        if path:
            self.input_var.set(path)

    def _pick_folder(self):
        path = self.filedialog.askdirectory()
        if path:
            self.input_var.set(path)

    def _pick_output(self):
        path = self.filedialog.askdirectory()
        if path:
            self.output_var.set(path)

    def _backend_id(self) -> str:
        custom = self.custom_var.get().strip()
        return custom or self.backend_var.get().strip()

    def _sync_backend(self):
        spec = get_backend(self._backend_id())
        self.note.configure(text=spec.license_note)
        metric = spec.metric
        if metric:
            self.strength_label.configure(text="Depth boost (1 = 65 mm)")
            self.strength_hint.configure(text="Higher than 1 widens the 65 mm baseline when a wide shot looks flat.")
            self.convergence_label.configure(text="Screen distance (auto or m)")
            self.convergence_hint.configure(text="auto puts each scene's nearer subject on the screen.")
            self.ema_var.set(False)
            self.ema_check.state(["disabled"])
        else:
            self.strength_label.configure(text="3D strength (divergence)")
            self.strength_hint.configure(text="iw3 divergence. Higher is stronger.")
            self.convergence_label.configure(text="Convergence (0 to 1)")
            self.convergence_hint.configure(text="0 is the far plane, 1 is the near plane.")
            self.ema_check.state(["!disabled"])
        if self._last_metric is not None and self._last_metric != metric:
            if metric:
                self.strength_var.set("1.0")
                self.convergence_var.set("auto")
            else:
                self.strength_var.set("2.0")
                self.convergence_var.set("0.5")
                self.ema_var.set(True)
        self._last_metric = metric
        kind = "true baseline" if metric else "relative depth"
        self.status_var.set(f"{spec.id}: {kind}. {_LAYOUT_LABELS.get(self.layout_var.get(), self.layout_var.get())}.")

    def _job(self, preview_seconds, preview_frame) -> Job:
        focal_text = self.focal_var.get().strip()
        return Job(
            inputs=(Path(self.input_var.get().strip()),),
            output_dir=Path(self.output_var.get().strip()),
            backend=self._backend_id(),
            layout=self.layout_var.get(),
            method=self.method_var.get(),
            strength=float(self.strength_var.get()),
            convergence=parse_convergence(self.convergence_var.get()),
            fov_deg=float(self.fov_var.get()),
            focal_px=float(focal_text) if focal_text else None,
            max_disparity_fraction=float(self.clamp_var.get()),
            scene_detect=bool(self.scene_var.get()),
            ema=bool(self.ema_var.get()),
            codec=self.codec_var.get(),
            pix_fmt=self.pix_fmt_var.get(),
            depth_max_height=_DEPTH_CAP_HEIGHT[self.depth_cap_var.get()],
            max_fps=float(self.fps_var.get()),
            low_vram=bool(self.low_vram_var.get()),
            preview_seconds=preview_seconds,
            preview_frame=preview_frame,
        )

    def _start(self, preview_seconds=None, preview_frame=False):
        if self._worker is not None and self._worker.is_alive():
            return
        if not self.input_var.get().strip() or not self.output_var.get().strip():
            self.messagebox.showerror("Mono2VR", "Choose an input video and an output folder.")
            return
        try:
            job = self._job(preview_seconds, preview_frame)
        except ValueError as exc:
            self.messagebox.showerror("Mono2VR", str(exc))
            return
        self._stop.clear()
        self._set_busy(True)
        self.progress.configure(mode="indeterminate", value=0)
        self.progress.start(12)
        self.status_var.set("Working.")
        self._worker = threading.Thread(target=self._run, args=(job,), daemon=True)
        self._worker.start()

    def _run(self, job: Job):
        from mono2vr.engine import convert

        handler = _QueueLog(self._queue)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)

        def on_progress(done, total, desc):
            self._queue.put(("progress", (done, total, desc)))

        try:
            written = convert(job, progress=on_progress, stop_event=self._stop)
            self._queue.put(("done", written))
        except Exception as exc:
            self._queue.put(("error", str(exc)))
        finally:
            logger.removeHandler(handler)

    def _stop_run(self):
        self._stop.set()
        self.status_var.set("Stopping.")

    def _poll(self):
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "log":
                    self._append(payload)
                elif kind == "progress":
                    done, total, desc = payload
                    if total:
                        self.progress.stop()
                        self.progress.configure(mode="determinate", maximum=max(total, 1), value=done)
                    self.status_var.set(f"{desc} {done}" + (f"/{total}" if total else ""))
                elif kind == "done":
                    self._finish(payload)
                elif kind == "error":
                    self._set_busy(False)
                    self.progress.stop()
                    self.status_var.set("Failed.")
                    self._append(payload)
                    self.messagebox.showerror("Mono2VR", payload)
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _finish(self, written):
        self._set_busy(False)
        self.progress.stop()
        self.progress.configure(mode="determinate", value=self.progress["maximum"] or 1)
        if not written:
            self.status_var.set("Stopped.")
            return
        self.status_var.set(f"Wrote {written[-1].name}")
        self._append(str(written[-1]))
        png = written[-1].with_suffix(".png")
        if png.is_file():
            self._show_png(png)

    def _show_png(self, path: Path):
        try:
            from PIL import Image, ImageTk
        except ImportError:
            self._append(f"Preview image: {path}")
            return
        image = Image.open(path)
        image.thumbnail((860, 280))
        self._photo = ImageTk.PhotoImage(image)
        self.preview.configure(image=self._photo)

    def _append(self, text: str):
        self.log.insert("end", text + "\n")
        self.log.see("end")

    def _set_busy(self, busy: bool):
        state = "disabled" if busy else "normal"
        for button in (self.preview_button, self.frame_button, self.convert_button):
            button.configure(state=state)
        self.stop_button.configure(state="normal" if busy else "disabled")

    def _close(self):
        self._stop.set()
        self.root.destroy()


class _QueueLog(logging.Handler):
    def __init__(self, messages: queue.Queue):
        super().__init__()
        self._messages = messages

    def emit(self, record: logging.LogRecord) -> None:
        self._messages.put(("log", record.getMessage()))
