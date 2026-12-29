# Mono2VR

Mono2VR turns one ordinary 2D video into stereo for a VR headset. The default layout is full side-by-side, with a 65 mm interpupillary baseline when the depth model returns meters.

It is a local desktop program. The stereo warp, scene-cut detection, flicker smoothing, NVENC encoding, and the existing depth models come from [iw3](https://github.com/nagadomi/nunif/blob/master/iw3/README.md) (MIT). [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) is an optional metric depth backend. Neither project is modified. Depth Pro 2 is registered as an iw3 depth model from this package.

Pinned checkouts:

- `third_party/nunif` at `689c3f632252656e704ff108d378dd3a06ec9eb1`
- `third_party/ml-depth-pro-2` at `aa389cbb0b74341664ed663a0966c859905cd6c0`

## Windows setup

The target machine is Windows 11 with an RTX 5090 (Blackwell, sm_120). PyTorch has to be the CUDA 12.8 build, version 2.7 or newer.

Python 3.11 or newer is required. The setup script prefers 3.12 when the `py` launcher has it; 3.14.5 worked on the RTX 5090 machine. The script creates a virtual environment and puts every cache under a folder you choose. The default is `.local` inside the project: the venv, model weights, Hugging Face and torch caches, and temp files. If the project itself is on the Windows system drive, pass `-LocalRoot` on another drive. The script refuses to create those caches on the system drive.

```powershell
git clone --recurse-submodules https://github.com/l2ound3d/Mono2VR.git
cd Mono2VR
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -LocalRoot D:\mono2vr-local
```

Leave `-LocalRoot` off when the clone is already on another drive. Setup then uses `.\.local`.

```powershell
.\Mono2VR.bat
.\scripts\run-cli.ps1 -i D:\clips\film.mp4 -o D:\clips\out --backend DP2_S --preview-seconds 5
.\scripts\run-cli.ps1 -i D:\clips\film.mp4 -o D:\clips\out --depth-boost 2
D:\mono2vr-local\venv\Scripts\python.exe -m pytest
```

`scripts\run-cli.ps1` forwards every argument as typed. `-i` and `-o` are not PowerShell parameters.

`DP2_S` is the default. On an RTX 5090 it held about 9.4 fps on a 16 s 1920×800 clip (52 s). `DP2_H` is the H+ model from the Depth Pro 2 paper; the same clip took 304 s (about 1.3 fps) and about 14.6 GB more VRAM. `VDA_S` took 23 s and is the faster relative-depth choice when metric scale is not required. Depth weights download into the local torch cache on first use. The `forward_inpaint` weights (`light_inpaint_v1`, image and video) download into the local nunif cache, `NUNIF_HOME` (`<local root>\nunif\iw3\pretrained_models\hub\checkpoints`), during setup and again on the first inpaint convert if they are missing. B and L sit between S and H.

Depth Pro 2's own install notes cover Linux and Apple silicon. On the RTX 5090 machine (Windows 11, Python 3.14.5, torch 2.11.0+cu128) the install and a bf16 forward both succeeded. The setup script still stops with that install's error if it does not.

## Window and command line

Drop videos or folders onto the window, or use the file picker. Mono2VR scans folders recursively and converts one queued clip at a time. By default, videos go to the app's `output` folder. Set `MONO2VR_OUTPUT_DIR` to choose a different location.

Scrub to a scene and use the frame preview to inspect depth and stereo alignment. **Preview 5s** renders a sample from the selected position. Depth boost starts at 1.0× (65 mm baseline). The default export uses Full SBS, HEVC NVENC, 8-bit color and the Balanced depth model (`DP2_S`).

- **Upscale to 4K · Lanczos** (`--upscale-4k`) is off by default. Smaller videos fit within 3840 × 2160 (2160 × 3840 for portrait) before stereo packing. The frame retains its aspect ratio up to even-pixel rounding. Sources already at or above the size limit skip upscaling. Upscaled filenames include `_4K`. Full SBS doubles the per-eye width, so a widescreen source can produce a 7680 × 2160 file.
- **Frame rate** defaults to the source rate. Optional 60 fps motion interpolation (`--interpolate-60`) processes each eye separately. Check fast motion in a preview before converting a long clip.
- **TensorRT Auto** is the default. At 1920 × 1080, Auto and On use the same full-frame TensorRT engines for Depth Pro 2 and video inpainting when available. Auto can fall back to PyTorch if an engine fails. On stops the job instead.
- On the RTX 5090 with TensorRT 11.5, Auto skips known failed full-frame inpainting builds for 2560 × 1440 and 3840 × 2160 frames (padded to 2624 × 1472 and 3904 × 2176 respectively). At those sizes, if no full-frame engine is cached, Auto uses PyTorch for inpainting and keeps TensorRT for Depth Pro 2.
- Choose **TensorRT On** to use two overlapping, full-height tiles for 1440p inpainting or four overlapping tiles for 4K at those padded sizes. Both preserve the full resolution and 12 frames of temporal context. Individual pixels can differ from full-frame inpainting. On requires a working TensorRT engine and compiles each new tile size once.
- Inpainting engine builds can use up to 8 GiB of temporary TensorRT workspace. When CUDA reports free memory, the limit leaves at least 2 GiB outside the workspace budget. Other GPU allocations are separate.
- **Borders** defaults to adaptive protection. Mono2VR also checks frame cadence after rendering and repairs problematic AVI timestamps in temporary storage.
- Use `--preview-frame` on the command line to save the first stereo frame as a PNG.

```text
python -m mono2vr
python -m mono2vr.cli --help
python -m mono2vr.cli --list-backends
python -m mono2vr.cli -i film.mp4 -o out --backend VDA_Metric_S --fov-deg 60
python -m mono2vr.cli -i film.mp4 -o out --backend VDA_S --strength 2.5 --convergence 0.5
python -m mono2vr.cli -i film.mp4 -o out --backend DP2_S --depth-boost 2 --convergence 4
```

On Windows, prefer `scripts\run-cli.ps1` and `Mono2VR.bat` so the project venv is the one that runs. `Mono2VR.bat` opens `Mono2VR.exe` when the native window has been built, and otherwise opens the Tkinter window.

## Desktop window

The native window is a Tauri 2 shell in `desktop/src-tauri` with a static page in `desktop/ui`. Building it does not need Node. On Windows:

```powershell
.\scripts\build-desktop.ps1
```

That script keeps the Cargo registry, the build output, and temp files under the project `.local` folder (never the system drive) and copies `Mono2VR.exe` next to `Mono2VR.bat`. It needs Rust 1.89 or newer. The window starts `.local\venv\Scripts\python.exe -m mono2vr.bridge`, which probes the GPU, reads clip metadata, writes thumbnails under `.local\tmp\thumbs`, and runs Preview 5s and the queue with JSON progress lines. The Tkinter window and the CLI stay as they are.

Built-in backends:

| Id | Depth | Focal length |
| --- | --- | --- |
| `DP2_S`, `DP2_B`, `DP2_L`, `DP2_H` | metric meters | estimated, or `--focal-px` |
| `VDA_Metric_S`, `VDA_Metric_B`, `VDA_Metric_L` | metric meters | field of view, default 60 degrees |
| `ZoeD_Any_N` | metric indoor meters | field of view |
| `VDA_S`, `VDA_B`, `VDA_L` | relative | iw3 divergence and convergence |
| `Any_V3_Mono`, `Any_V3_Mono_01` | relative | iw3 divergence and convergence |

iw3 currently ships Depth Anything 3 mono as a relative model, not a metric checkpoint. A typed name that iw3 knows but this list does not is still accepted. Names containing `Metric`, and the `ZoeD` / `Any_V2_N` / `Any_V2_K` families, are treated as metric.

`forward_inpaint` is the default stereo method. On an RTX 5090, `row_flow_v3` blends a ghost copy of the foreground into one eye and smears edges around people. `forward_inpaint` with iw3's `light_inpaint_v1` fills those holes. It costs about 20 percent more render time. Any other iw3 method string is accepted on the command line. The window offers `forward_inpaint`, `row_flow_v3`, `mlbw_l2`, and `forward_fill`. `mlbw_l2_inpaint` is left out of the window because it draws vertical stripes in this setup.

`--inpaint-model` defaults to unset, which is `light_inpaint_v1` inside iw3. `--synthetic-view` defaults to `both`, and `--pix-fmt` defaults to `yuv420p`. The window's color control offers `yuv420p` and `yuv420p10le`.

`forward_inpaint` uses a cleaner mask. `--inpaint-mask-dilation` (default 2) is the outer dilation passed to iw3, so the hole grows 2 px past the jagged foreground fringe before the fill. `--inpaint-mask-feather` (default 2) blends that fill back over the warped frame: alpha stays 1 inside the dilated hole and falls off across 2 px outside it. Pass 0 to turn either one off. The same path runs for a 5 second preview and a full convert. `--mask-inner-dilation` and `--mask-outer-dilation` still default to 0; for any method other than `forward_inpaint`, `--mask-outer-dilation` is what iw3 receives.

## True baseline

For a metric model the per-pixel disparity is

```text
d = f_px * B * (1/Z - 1/Z_c)
```

`B` is 0.065 m times the depth boost (the strength control). 1.0 is a real 65 mm baseline. `Z` is metric depth. `Z_c` is the screen distance. The default is `auto`: at each scene cut, `Z_c` is the 10th percentile of that scene's depth (the nearer subject, not a one-pixel speck) and it is held until the next cut. The log prints that scene's `f_px`, the field of view it implies, and `Z_c`. Pass `--convergence 4` (or type meters in the window) for a fixed screen distance. Depth Pro 2 supplies `f_px`. Other metric models use the horizontal field of view, default 60 degrees, unless `--focal-px` is set. Depth is clipped to a sane range before the division. Disparity is then clipped to the comfort limit, default 2.5 percent of the frame width.

A fixed screen at 2 m makes a far shot look like a doubled flat picture. People standing at about 12 m are already past the comfort clamp, so every pixel gets the same shift. `auto` puts that nearer subject on the screen and lets the background recede.

True 65 mm on a wide shot is often milder than Video Depth Anything. VDA stretches relative depth across the whole comfort range, so it spends the full parallax budget. A metric model spends the parallax the distances justify: a bridge and its background a few meters apart, tens of meters from the camera, are a handful of pixels at 65 mm. Raise the depth boost when you want more pop. `--depth-boost` is the same control as `--strength`. 1.0 is 65 mm and 2.0 is 130 mm.

Depth Pro 2's focal estimate can be very long (one 1920-wide shot reported about 7750 px, roughly a 14 degree field). With `auto`, disparity is independent of that estimate, because both `Z` and `Z_c` scale with `f_px`. The mild look is the 65 mm baseline. A fixed screen distance in meters does use the focal estimate, so check the logged focal length when you type one.

iw3's warp does not take disparity in pixels. With its convergence held at 0.5, a full left-right shift of `d` pixels is the normalized depth

```text
depth = 0.5 + d / (divergence * 0.01 * max(height, width))
```

`divergence` is chosen so that comfort limit lands on depth 0 and depth 1, then capped at the value that stereo method was trained for. `forward_inpaint` and `row_flow_v3` were both trained up to 5. On a landscape frame the 2.5 percent clamp is exactly that cap. The same capped value is what iw3 receives, so the clamp and the warp agree. The mapper is forced to `none`. iw3 would otherwise run a metric model through its `div_6` curve and undo the linear disparity.

Relative models keep iw3's divergence (default 2) and convergence (default 0.5, in the 0 to 1 range). Flicker smoothing (`--ema-normalize`) stays on for those and stays off for true baseline, because a running min/max would throw away the metric scale. Scene-cut detection stays on for both. A cut resets Depth Pro 2's clip, its locked focal length, and the automatic screen distance.

Depth Pro 2 video uses its buffered mode: 16-frame clips overlapping by 4. Overlaps are cross-faded in inverse depth with the ramp that leaves the endpoints out, then converted to meters with the focal length locked for that shot. The first clip estimates the focal length unless you passed one in. `DepthPro2Model` ignores iw3's `--depth-aa`. `infer` and `flush` accept the flag because that is the iw3 call signature, and they do not apply it. The overlap blend is the temporal filter.

Depth Pro 2's inference height defaults to 1080 (`--depth-max-height`, or Depth cap in the window: `1080p`, `720p`, `Native`). A taller frame, such as 3840×2160, is downscaled for the network only (3840×2160 becomes 1920×1080). The focal length is scaled with the width, and the depth map is bilinearly upsampled back to the source size before the warp and `forward_inpaint`. The disparity is the same fraction of the frame it would be at native 4K. Frames that are already 1080 tall or shorter, including 1920×800, are not resized. `0` or Native leaves the source resolution unchanged.

## Output files

| Layout | Suffix |
| --- | --- |
| Full SBS | `_LRF_Full_SBS.mp4` |
| Half SBS | `_Half_SBS.mp4` |
| Full top-bottom | `_Full_TB.mp4` |
| Half top-bottom | `_Half_TB.mp4` |

A preview inserts `_preview` before the suffix, and the still is the same name with `.png`. Full SBS is the token DeoVR, Skybox, and Pigasus detect. Half SBS does not use `LRF`, because those players treat `LRF` as full width. Characters that Samba rejects are replaced, including a colon in the title. The colon is not treated as a Windows drive letter, so `a:b.mp4` stays `a_b_LRF_Full_SBS.mp4`.

After iw3 writes the video, Mono2VR copies the source audio packets onto it. A preview, or a convert that starts at `--start-time`, keeps only the audio that covers the frames actually written. iw3 starts at the keyframe at or before `--start-time`, and the audio starts there too, not at the requested clock time and not at the beginning of the file. A full convert with no start time still copies the whole soundtrack. If that remux fails, the file keeps whatever audio iw3 wrote and the log says so.

The default encoder is `hevc_nvenc` (NVENC preset `p5`, CRF 18, pixel format `yuv420p`). If this FFmpeg build has no `hevc_nvenc`, Mono2VR logs a warning and uses `libx264`. `--codec libx265`, `--codec libx264`, and any other explicit encoder stay as typed. The window lists `hevc_nvenc`, `libx264`, and `libx265`.

`yuv420p` is 8-bit and plays on current headsets. `yuv420p10le` is 10-bit. iw3 maps `yuv420p` to `nv12` and `yuv420p10le` to `p010le` for `hevc_nvenc`. On an RTX 5090 those mapped streams were valid HEVC Main and Main 10 MP4s up to 7680×2160 (4K full SBS).

Batch size stays at iw3's default of 2, and `--compile` is not exposed. `DP2_S`, `VDA_S`, and `forward_inpaint` do not use a larger batch: depth streams one frame at a time and the inpaint model uses a fixed sequence. On Windows without Triton, iw3 skips compile, and `DepthPro2Model.compile()` does nothing. Frame rate is capped at 120 so a 60 fps source is not dropped to 30.

## Licenses

Mono2VR's own code is MIT. See `LICENSE`.

iw3 / nunif is MIT. See `third_party/nunif/LICENSE`. Its README is the table for the depth checkpoints it downloads. Video Depth Anything B and L, including the metric B and L checkpoints, are CC-BY-NC-4.0. The small VDA checkpoints are the ones iw3 auto-downloads. Place the non-commercial checkpoints yourself under the local nunif cache (`NUNIF_HOME`, inside the local root, `iw3/pretrained_models/hub/checkpoints`).

Depth Pro 2's code and its weights are separate. The weights are under the Apple Machine Learning Research Model license in `third_party/ml-depth-pro-2/LICENSE_MODEL`: non-commercial scientific research, not a commercial product, and not a license to ship the weights onward. This program does not redistribute them. It is for the owner's personal use.

## Tests

CPU tests use a mock metric backend and tiny synthetic videos. They do not load nunif, PyTorch, or Depth Pro 2. Pytest's temp files stay under `.local/tmp/pytest`.

```powershell
.\.local\venv\Scripts\python.exe -m pytest
```

From the setup venv, the same command is printed at the end of `scripts\setup.ps1`.

## What to verify on the RTX 5090

Already checked on Windows 11, Python 3.14.5, torch 2.11.0+cu128, RTX 5090: Depth Pro 2 installs, `DP2_S` and `DP2_H` run in bf16, `hevc_nvenc` writes HEVC Main (`yuv420p` → `nv12`) and Main 10 (`yuv420p10le` → `p010le`) up to 7680×2160, the SBS name and AAC passthrough match, and a scene cut resets depth and focal length. `DP2_S`, `VDA_S`, and `forward_inpaint` ignore iw3's batch size, and `--compile` is skipped on Windows without Triton.

Still worth a look after this change, on a real shot rather than the synthetic CPU clips:

1. `auto` screen distance. A far subject (people around 12 m, screen previously stuck at 2 m) should sit near the screen instead of as a doubled flat picture. The log line `Scene N: f_px=…, Z_c=… m (auto)` should change at each cut and stay put inside the shot.
2. A 5 s preview of a longer file should have about 5 s of audio, including the keyframe iw3 adds before `--start-time`, not the whole soundtrack.
3. Depth boost above 1 on a wide shot. 1.0 is the true 65 mm and will look milder than `VDA_S`. The logged focal length can be several thousand pixels; with `auto` that does not itself flatten the stereo.
4. `.\scripts\run-cli.ps1 -i clip.mp4 -o out --backend DP2_S` from PowerShell, and a title that contains a colon.
5. `forward_inpaint` is the default because `row_flow_v3` ghosted foreground into one eye and smeared edges on the 5090. The inpaint pass is about 20 percent slower. `row_flow_v3` and `forward_fill` should still agree while divergence stays at or below 5. The learned warp was trained to copy the pixel warp inside that range, and it is still an approximation.
6. A phone video with a rotation tag. The size used for the baseline and the size iw3 warps should match. A squashed result means the display matrix and the warp disagreed.
7. ZoeDepth and Video Depth Anything metric use the 60 degree focal fallback, so their scale needs a look. A hard cut should not carry the previous shot's depth, focal length, or screen distance.

## Roadmap

Two extension points are registered and do nothing yet.

- **M2SVid** ([google-research/m2svid](https://github.com/google-research/m2svid), Apache-2.0) as an optional disocclusion inpainter. iw3 already fills holes inside its own warp. Replacing that fill means a hook around the warp, which `mono2vr.extensions.apply_disocclusion` reserves. It is not called today, because calling it from inside iw3 would mean editing iw3.
- **MV-HEVC** export for Apple Vision Pro, reserved as `mono2vr.extensions.mv_hevc`.

`register_inpainter` and `register_exporter` are the functions a later change should call.
