# Mono2VR

Mono2VR turns one ordinary 2D video into stereo for a VR headset. The default layout is full side-by-side, with a 65 mm interpupillary baseline when the depth model returns meters.

It is a local desktop program. The stereo warp, scene-cut detection, flicker smoothing, NVENC encoding, and the existing depth models come from [iw3](https://github.com/nagadomi/nunif/blob/master/iw3/README.md) (MIT). [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) is an optional metric depth backend. Neither project is modified. Depth Pro 2 is registered as an iw3 depth model from this package.

Pinned checkouts:

- `third_party/nunif` at `689c3f632252656e704ff108d378dd3a06ec9eb1`
- `third_party/ml-depth-pro-2` at `aa389cbb0b74341664ed663a0966c859905cd6c0`

## Windows setup

The target machine is Windows 11 with an RTX 5090 (Blackwell, sm_120). PyTorch has to be the CUDA 12.8 build, version 2.7 or newer.

Python 3.11 or 3.12 is required. The setup script creates a virtual environment and puts every cache under a folder you choose. The default is `.local` inside the project: the venv, model weights, Hugging Face and torch caches, and temp files. If the project itself is on the Windows system drive, pass `-LocalRoot` on another drive. The script refuses to create those caches on the system drive.

```powershell
git clone --recurse-submodules https://origin.cursor.com/git/l2ound3d/tmp-8b815d4c791c6145.git
cd tmp-8b815d4c791c6145
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -LocalRoot D:\mono2vr-local
```

Leave `-LocalRoot` off when the clone is already on another drive. Setup then uses `.\.local`.

```powershell
.\Mono2VR.bat
.\scripts\run-cli.ps1 -i D:\clips\film.mp4 -o D:\clips\out --backend DP2_S --preview-seconds 5
.\scripts\run-cli.ps1 -i D:\clips\film.mp4 -o D:\clips\out --backend DP2_H
D:\mono2vr-local\venv\Scripts\python.exe -m pytest
```

`DP2_S` is the small checkpoint (about 97 MB) and is the right first run. `DP2_H` is the H+ model (about 3.5 GB) and is the default, which matches the Depth Pro 2 paper. Weights download into the local torch cache on first use. B and L sit between those two.

Depth Pro 2's own install notes cover Linux and Apple silicon. Whether `pip install -e third_party/ml-depth-pro-2` and a short forward pass succeed on Windows is part of the GPU check below. The setup script stops with that install's error if it does not.

## Window and command line

The window asks for an input video (or a folder), an output folder, a depth backend, 3D strength, convergence, a layout, and a codec. Full SBS is the default. Preview 5 s encodes the opening five seconds. Preview frame encodes about a second, long enough for one Depth Pro 2 clip, and saves a PNG of the first stereo frame. Convert encodes the whole file. Stop sets the event iw3 watches.

```text
python -m mono2vr
python -m mono2vr.cli --help
python -m mono2vr.cli --list-backends
python -m mono2vr.cli -i film.mp4 -o out --backend VDA_Metric_S --fov-deg 60
python -m mono2vr.cli -i film.mp4 -o out --backend VDA_S --strength 2.5 --convergence 0.5
```

On Windows, prefer `scripts\run-cli.ps1` and `Mono2VR.bat` so the project venv is the one that runs.

Built-in backends:

| Id | Depth | Focal length |
| --- | --- | --- |
| `DP2_S`, `DP2_B`, `DP2_L`, `DP2_H` | metric meters | estimated, or `--focal-px` |
| `VDA_Metric_S`, `VDA_Metric_B`, `VDA_Metric_L` | metric meters | field of view, default 60 degrees |
| `ZoeD_Any_N` | metric indoor meters | field of view |
| `VDA_S`, `VDA_B`, `VDA_L` | relative | iw3 divergence and convergence |
| `Any_V3_Mono`, `Any_V3_Mono_01` | relative | iw3 divergence and convergence |

iw3 currently ships Depth Anything 3 mono as a relative model, not a metric checkpoint. A typed name that iw3 knows but this list does not is still accepted. Names containing `Metric`, and the `ZoeD` / `Any_V2_N` / `Any_V2_K` families, are treated as metric.

Any other iw3 method string is accepted on the command line (`--method row_flow_v3` is the default). The window offers `row_flow_v3`, `mlbw_l2`, and `forward_fill`.

## True baseline

For a metric model the per-pixel disparity is

```text
d = f_px * B * (1/Z - 1/Z_c)
```

`B` is 0.065 m times the strength slider (1.0 is a real 65 mm baseline). `Z` is metric depth. `Z_c` is the screen distance, default 2 m. Depth Pro 2 supplies `f_px`. Other metric models use the horizontal field of view, default 60 degrees, unless `--focal-px` is set. Depth is clipped to a sane range before the division. Disparity is then clipped to the comfort limit, default 2.5 percent of the frame width.

iw3's warp does not take disparity in pixels. With its convergence held at 0.5, a full left-right shift of `d` pixels is the normalized depth

```text
depth = 0.5 + d / (divergence * 0.01 * max(height, width))
```

`divergence` is chosen so that comfort limit lands on depth 0 and depth 1, then capped at the value that stereo method was trained for. `row_flow_v3` was trained up to 5. On a landscape frame the 2.5 percent clamp is exactly that cap. The same capped value is what iw3 receives, so the clamp and the warp agree. The mapper is forced to `none`. iw3 would otherwise run a metric model through its `div_6` curve and undo the linear disparity.

Relative models keep iw3's divergence (default 2) and convergence (default 0.5, in the 0 to 1 range). Flicker smoothing (`--ema-normalize`) stays on for those and stays off for true baseline, because a running min/max would throw away the metric scale. Scene-cut detection stays on for both, and a cut resets Depth Pro 2's clip and its locked focal length.

Depth Pro 2 video uses its buffered mode: 16-frame clips overlapping by 4. Overlaps are cross-faded in inverse depth with the ramp that leaves the endpoints out, then converted to meters with the focal length locked for that shot. The first clip estimates the focal length unless you passed one in.

## Output files

| Layout | Suffix |
| --- | --- |
| Full SBS | `_LRF_Full_SBS.mp4` |
| Half SBS | `_Half_SBS.mp4` |
| Full top-bottom | `_Full_TB.mp4` |
| Half top-bottom | `_Half_TB.mp4` |

A preview inserts `_preview` before the suffix, and the still is the same name with `.png`. Full SBS is the token DeoVR, Skybox, and Pigasus detect. Half SBS does not use `LRF`, because those players treat `LRF` as full width. Characters that Samba rejects are replaced.

After iw3 writes the video, Mono2VR copies the source audio packets onto it. If that remux fails, the file keeps whatever audio iw3 wrote and the log says so.

Codecs: `libx264` (default, CRF 18), `libx265`, `h264_nvenc`, `hevc_nvenc`. Frame rate is capped at 120 so a 60 fps source is not dropped to 30.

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

These cannot be checked in a CPU-only environment:

1. `pip install -e third_party/ml-depth-pro-2` completes on Windows. Upstream does not document that platform.
2. A short `DP2_S` forward in bf16 on sm_120, then `DP2_H` if you want the paper's default. The first run also downloads the focal-length head.
3. `h264_nvenc` or `hevc_nvenc` produces a file the headset plays.
4. With `Z_c` at 2 m, a person standing about 2 m from the camera sits on the screen. Depth Pro 2 estimates focal length. ZoeDepth and Video Depth Anything metric use the 60 degree fallback, so their scale needs a look.
5. `row_flow_v3` and `forward_fill` should agree while divergence stays at or below 5. The learned warp was trained to copy the pixel warp inside that range, and it is still an approximation.
6. A phone video with a rotation tag. The size used for the baseline and the size iw3 warps should match. A squashed result means the display matrix and the warp disagreed.
7. A hard cut should not carry the previous shot's depth or focal length.
8. The output audio should be the source audio. A mismatch means the remux fell back to iw3's encoder; the log will say so.

## Roadmap

Two extension points are registered and do nothing yet.

- **M2SVid** ([google-research/m2svid](https://github.com/google-research/m2svid), Apache-2.0) as an optional disocclusion inpainter. iw3 already fills holes inside its own warp. Replacing that fill means a hook around the warp, which `mono2vr.extensions.apply_disocclusion` reserves. It is not called today, because calling it from inside iw3 would mean editing iw3.
- **MV-HEVC** export for Apple Vision Pro, reserved as `mono2vr.extensions.mv_hevc`.

`register_inpainter` and `register_exporter` are the functions a later change should call.
