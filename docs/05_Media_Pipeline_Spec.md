# 05. Media Pipeline Specification

## 1. Probe (`SourceInfo`)

Use `ffprobe -v error -select_streams v:0 -show_streams -show_format -of json`. Extract the fields in `04` section 2.5. Rules, all implemented and tested in `spikes/spike_media.py` (E-M05, E-M08):

| Rule | Detail |
|---|---|
| Frame rate | Keep `r_frame_rate` and `avg_frame_rate` as fractions; never convert to float for output |
| VFR | `vfr = true` if the two differ by more than 1% |
| Rotation | Read `side_data_list[].rotation` (or the legacy `rotate` tag). If `abs(rotation) mod 180 = 90`, **display size = coded height x coded width** |
| Colour | Read `color_range`, `color_space`, `color_transfer`, `color_primaries`; keep them as given, including "unknown" |
| Warnings | `vfr`, `rotation`, `high_bit_depth` (above 8), `hdr_or_log` (transfer `smpte2084`, `arib-std-b67`, or a log curve), `no_color_tags` |

## 2. Decode and proxy

| Topic | Rule | Evidence |
|---|---|---|
| Decode path | **CPU decode by default.** Hardware decode is an optional fallback for heavy codecs (for example 10-bit HEVC at 4K60), chosen by a quick benchmark at open, not assumed | Measured on 4K H.264 24 fps: CPU 108.7 to 108.9 fps, CUDA 84.2 to 84.6, QSV 73.8 to 75.1, D3D11VA 64.6 to 64.7, DXVA2 49.5 to 50.5 (E-M05) |
| Codec coverage | Only H.264 8-bit 4:2:0 is measured. HEVC, 10-bit and ProRes sources are **UNVERIFIED** (R-09) | E-M05 |
| Decode library | PENDING P-02: PyAV or FFmpeg command line. Deciding test: frame-accurate seek (T-F05) and scrub latency (T-P03) | `03` |
| Proxy purpose | Instant scrubbing and tracker input. Maximum 720p, even dimensions, `INTER_AREA` downscale, 8-bit RGB | E-M04 used 720p proxies |
| Proxy storage | **Settled (`P-01`, `E-M24`):** short-lived 720p even-dimension `INTER_AREA` MJPEG (`-q:v 4`, `.mov`) in `sessions\<id>\proxy\` paired with byte-budgeted LRU `FrameCache`. Measured p95 2.07–3.19 ms on C9/C10 (≤ 33 ms `NFR-P3`) at 28.1–74.7 MB/min (≤ 500 MB `NFR-D1`); falls back to direct PyAV + RAM cache when no session dir is given or projected size exceeds disk budget | `03`, `02`, `12` |
| Seek | Frame-accurate by frame index, not by timestamp guess. The frame index is built once at open from packet timestamps | T-F05 |

## 3. Export presets (matte only)

All presets receive **8-bit grayscale full-frame matte frames** from the pipeline. Measured on a 4 s, 3840x2160, 24 fps clip (96 frames), matte generated from the clip's brightness (flat black/white regions, so sizes are a lower bound for real soft mattes) (E-M05):

| Preset (FR-E01) | FFmpeg codec / pixel format | ms per frame | Size per minute at 4K | Frames, size, fps checks |
|---|---|---|---|---|
| **ProRes 422 HQ gray (default)** | `prores_ks -profile:v 3`, `yuv422p10le` | 194 | about 650 MB | exact |
| PNG sequence 8-bit gray | PNG, `gray` | 29 | about 52 MB | exact (96 files) |
| ProRes 4444 with alpha | `prores_ks -profile:v 4444`, `yuva444p10le` | 304 to 331 | about 2.1 GB | exact |
| FFV1 lossless | `ffv1 -level 3`, `gray`, MKV | 24 to 26 | about 29 MB | exact |
| x264 preview | `libx264 -crf 12`, `yuv420p` | 94 to 102 | about 63 MB | exact |

**Default choice (D-11):** ProRes 422 HQ grayscale. Reason: DaVinci Resolve external mattes are normally grayscale clips (E-R11) and ProRes is decoded natively on Windows since Resolve 12.5.1 (E-R11); size is a third of 4444. Embedded alpha is awkward to use in Resolve (E-R11), so ProRes 4444 is an option, not the default. **PENDING P-04 (R-20):** confirm black = 0 and white = 1 on Resolve's scopes (T-C01). If the range is wrong, fix the range tagging or make PNG sequence the default.

## 4. Export of video with the matte applied (FR-E03)

| Mode | Behaviour |
|---|---|
| (a) Composite over a solid colour | Output keeps the source codec family, displayed size, frame rate, pixel format class and colour tags; audio is stream-copied (`-c:a copy`). Bitrate cannot be identical after a re-encode and is not promised |
| (b) ProRes 4444 with alpha | As the matte preset, with RGB plus alpha |
| Encoder choice | **h264_nvenc default** (fast), **libx264 "maximum quality"** option |

Measured, 4K, 4 s: libx264 CRF 18: 6.0 to 6.7 fps, 5.6 MB, PSNR 56.9 dB. h264_nvenc: 44.1 to 44.8 fps, 11.3 MB, 57.7 dB. h264_nvenc slow preset: 25.8 to 26.6 fps, 10.0 MB, 58.6 dB. hevc_nvenc: 51.4 to 54.0 fps, 9.4 MB, 56.3 dB (E-M05). So NVENC works on the reference GPU and is about 7x faster at about twice the file size for similar PSNR. NVENC availability varies by GPU generation (E-R12), so the app tests for it at first use and falls back to libx264 (R-16).

## 5. Fidelity rules (NFR-F1, T-F01 to T-F06)

| Rule | Implementation |
|---|---|
| Frame count equal | Pass-through timestamps: `-fps_mode passthrough` (older FFmpeg: `-vsync 0`). Never duplicate or drop frames |
| Displayed size equal | Matte frames are built at displayed size (after rotation). FFmpeg auto-rotates on decode, which matches what editors show |
| Frame rate equal | Output frame rate equals source `r_frame_rate` for CFR (`vfr=false`) or `avg_frame_rate` for VFR (`vfr=true`) (`CR-04`, `P-03`) |
| Duration | Equal within one frame |
| VFR sources | **Settled (`P-03`, `CR-04`, `E-M17`):** warn the user; export constant-rate mattes at the source `avg_frame_rate` with one matte frame per decoded source frame (index alignment) so duration matches DaVinci Resolve's VFR conform |
| Colour | Video-with-matte export copies colour tags from the source. Matte files carry no source colour claim; their range tagging is P-04 |
| Source untouched | SHA-256 before and after export is identical (T-F04) |

## 6. FFmpeg command templates

Variables: `W`, `H` displayed size; `FPS` as `num/den`; `OUT`. Raw frames arrive on stdin. **Templates marked "tested" were run on real clips; "derived" are adapted for raw input and must pass T-F01 at M2.**

```
# Matte, ProRes 422 HQ gray (default) — derived from the tested file-input form
ffmpeg -hide_banner -y -f rawvideo -pix_fmt gray -s {W}x{H} -r {FPS} -i - -an \
  -fps_mode passthrough -vf format=yuv422p10le -c:v prores_ks -profile:v 3 {OUT}.partial.mov

# Matte, PNG sequence
ffmpeg -hide_banner -y -f rawvideo -pix_fmt gray -s {W}x{H} -r {FPS} -i - -an \
  -fps_mode passthrough -pix_fmt gray {OUT_DIR}/%05d.png

# Matte, ProRes 4444 + alpha (alpha = matte, colour = white) — tested form used filter_complex alphamerge
# Matte, FFV1:  -c:v ffv1 -level 3 -pix_fmt gray   (container .mkv)
# Matte, x264 preview: -vf format=yuv420p -c:v libx264 -preset fast -crf 12

# Probe — tested
ffprobe -v error -select_streams v:0 -show_streams -show_format -of json {SRC}

# Frame count of the first N seconds, same way encodes are made — tested
ffmpeg -hide_banner -loglevel error -stats -t {N} -i {SRC} -an -fps_mode passthrough -f null -

# Video with matte, NVENC — measured settings
-c:v h264_nvenc -preset p5 -rc vbr -cq 19 -b:v 0      (slow: -preset slow)
# Video with matte, x264 maximum quality — measured setting
-c:v libx264 -preset medium -crf 18
```
After finishing, rename `.partial` to the final name (`04` section 5). Atomic rule applies to PNG sequences too: write into `<dir>.partial`, rename the folder at the end.

## 7. Making test files with unusual timing (tested, FFmpeg 6.1)

```
# variable frame rate (drops irregular frames but keeps timestamps)
ffmpeg -i src60.mp4 -vf "select='not(eq(mod(n\,5)\,3))'" -fps_mode vfr -c:v libx264 -pix_fmt yuv420p vfr.mp4
# add a 90 degree rotation tag without re-encoding
ffmpeg -display_rotation 90 -i vfr.mp4 -c copy vfr_rot.mp4
```
Result on a 60 fps source: `r_frame_rate` 60/1, `avg_frame_rate` 11520/239, rotation 90, 1280x720 coded, and `spike_media.py` reported VFR, rotation 90 and a displayed size of 720x1280 (E-M08). The research file's suggestion `-vf fps=60` produces a constant-rate file and does not create VFR.

## 8. FFmpeg build and licence (pointer)

Development uses the owner's FFmpeg (a GPL-enabled build with libx264, libx265, NVENC, ProRes). Distribution rules are in `11` section 4 (P-08).

## 9. Input and timing policies (FR-M05, FR-M07, P-13)

| Case | Policy |
|---|---|
| Audio-only, empty, truncated or corrupt file | Refuse with a clear message; never crash |
| Several video streams | Use the first; warn |
| Odd dimensions | Output keeps the source size exactly; even-dimension rounding applies only to proxies and matting crops |
| Non-ASCII or very long paths | Supported. FFmpeg is always started with an argument list, never a shell string |
| Non-zero start time or edit list | Frames are counted from 0 in decode order; matte frame i = source frame i |
| Timecode tag | Written into ProRes mattes (`-timecode`); PNG and FFV1 carry none, which the export summary states |
| Anamorphic (pixel aspect ratio not 1) | **PENDING P-13.** Until settled the matte uses pixel dimensions and the app warns |
| Resolution change inside the stream | Refuse with a message (not supported in v1) |
| Range selection (FR-M06) | Output contains exactly the chosen frames; frame 0 of the output is the first chosen frame |

