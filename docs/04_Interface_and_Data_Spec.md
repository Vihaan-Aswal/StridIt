# 04. Interface and Data Specification

Design status: the protocol and layouts below are **design decisions (JUDGMENT, E-J02)**, constrained by measured behaviour (E-M01 to E-M05) and research (E-R13). They are validated by the tests named in each section.

## 1. Transport

| Item | Rule |
|---|---|
| Control channel | Worker `stdin` (commands) and `stdout` (results, events). `stderr` is for log lines only |
| Framing | 4-byte little-endian length, then a UTF-8 JSON object. Maximum message 1 MB |
| Frames and masks | Shared-memory blocks named `vmt-<session>-<role>-<seq>`. The sender creates, the receiver reads and closes, the **sender unlinks after the receiver's `ack`**. A block is never reused before its `ack` |
| Back-pressure | At most 4 unacknowledged blocks per channel |
| Versioning | Every message carries `"v": 1`. Unknown fields are ignored; an unknown `name` returns `E_BAD_INPUT` |
| Time | All durations in seconds (float), all sizes in bytes (int), frame indices are 0-based display order |

### Envelope
```json
{ "v": 1, "id": "c41f...", "kind": "cmd|res|evt|err", "name": "track.prompt",
  "reply_to": "c41f...", "payload": { } }
```
`res` and `err` carry `reply_to`. `evt` is unsolicited (progress, per-frame results).

### Frame block descriptor (used inside payloads)
```json
{ "shm": "vmt-ab12-media-0007", "w": 1280, "h": 720, "fmt": "rgb24|gray8|rgba32", "stride": 3840 }
```

## 2. Messages

### 2.1 Media worker

| Name | Payload | Result |
|---|---|---|
| `media.open` | `{path}` | `SourceInfo` (section 2.5) |
| `media.frame` | `{index, max_h}` | frame descriptor (proxy size) |
| `media.proxy_segment` | `{start, count, dir}` | `{dir, count}`: writes proxy JPEGs (quality 95) for the tracker into `dir` |
| `media.crop_chunk` | `{start, count, box:[x0,y0,x1,y1], out_w, out_h, dir}` | `{dir, count}`: writes crop JPEGs (quality 95) for matting into `dir` |
| `media.full_frame` | `{index}` | frame descriptor at full displayed size |
| `media.close` | `{}` | `{}` |

### 2.2 Tracker worker

| Name | Payload | Result / events |
|---|---|---|
| `track.load` | `{ckpt}` | `{vram_bytes}`; error `E_VRAM_GUARD` if the guard refuses |
| `track.open_segment` | `{dir, start, count}` | `{}` |
| `track.prompt` | `{frame, points:[{x,y,label}], box?, mask?}` (`label` 1 = positive, 0 = negative; coordinates in proxy pixels; `mask` = descriptor, used for segment hand-off) | `{mask: descriptor}` |
| `track.propagate` | `{from, to, direction}` | events `track.mask {frame, mask: descriptor}` per frame, then `track.done {frames}` |
| `track.cancel` | `{}` | `{}` |
| `track.close_segment` | `{}` | `{}` |
| `track.unload` | `{}` | `{}` |

### 2.3 Matting worker

File-based, as measured (E-M04 used a frame folder in and PNG alpha frames out).

| Name | Payload | Result / events |
|---|---|---|
| `matte.load` | `{}` | `{vram_bytes}` |
| `matte.run_chunk` | `{in_dir, first_mask_png, out_dir, count, warmup}` | events `progress`, then `{out_dir, count}` (alpha PNG frames, 8-bit, in order) |
| `matte.cancel` | `{}` | `{}` |
| `matte.unload` | `{}` | `{}` |

### 2.4 Export worker

| Name | Payload | Result / events |
|---|---|---|
| `export.start` | `{preset, dest, w, h, fps_num, fps_den, frame_count, source_path?, color_tags, mode` is one of `matte`, `composite`, `alpha_video, bg_color?}` | `{partial_path}` |
| `export.frame` | `{index, frame: descriptor}` (gray8 for matte, rgb24 for composite, rgba32 for alpha video) | `ack` |
| `export.finish` | `{}` | `{path, bytes, frames}` after the atomic rename |
| `export.abort` | `{}` | `{}` and the `.partial` file is deleted |

### 2.5 `SourceInfo`
```json
{ "path": "...", "container": "mov,mp4", "codec": "h264", "profile": "High", "pix_fmt": "yuv420p",
  "bit_depth": 8, "coded_w": 3840, "coded_h": 2160, "rotation": 0,
  "display_w": 3840, "display_h": 2160,
  "r_frame_rate": "24/1", "avg_frame_rate": "24/1", "vfr": false,
  "frame_count": 96, "duration_s": 4.0,
  "color": { "range": null, "matrix": null, "transfer": null, "primaries": null },
  "timecode": null, "audio": [ { "codec": "aac", "rate": 48000, "channels": 2 } ],
  "warnings": ["vfr", "rotation", "high_bit_depth", "hdr_or_log", "no_color_tags"] }
```
`display_w/h` swap `coded_w/h` when `abs(rotation) mod 180 = 90`. `vfr` is true when `r_frame_rate` and `avg_frame_rate` differ by more than 1% (the rule used and tested in `spikes/spike_media.py`, E-M05, E-M08).

### 2.6 Common events and errors

| Name | Payload |
|---|---|
| `progress` | `{job, done, total, eta_s, stage_ms:{decode, gpu, post, encode}}` |
| `log` | `{level, text}` |

| Error code | Meaning | Required UI behaviour |
|---|---|---|
| `E_BAD_INPUT` | Unknown message or invalid fields | Developer error; log |
| `E_OOM_GPU` | GPU memory cap reached | Message: close other GPU programs; job stopped |
| `E_VRAM_GUARD` | Not enough free VRAM to load | Same message, before any work |
| `E_DISK_FULL` | Write failed for lack of space | Delete `.partial`; message with free space |
| `E_FFMPEG` | FFmpeg exited non-zero | Show last 20 stderr lines |
| `E_MODEL_MISSING` | Weights absent or SHA-256 mismatch | Offer download |
| `E_CANCELLED` | Job cancelled | Not an error dialog |
| `E_INTERNAL` | Anything else | Log with traceback; offer "copy details" |

## 3. Workspace layout (`%LOCALAPPDATA%\VMT\` or `VMT_DATA_DIR`)

Runtime data root defaults to `%LOCALAPPDATA%\VMT\` when shipped, and honors the `VMT_DATA_DIR` environment variable override when set (used in dev via `scripts/dev_env.ps1` to contain runtime data on `D:\`).

```
config.json                      persistent settings (section 7)
models\<name>\<files>            persistent weights + sha256; user may delete
logs\vmt.log, vmt.log.1, .2      rotating, 5 MB each (NFR-D3)
sessions\<session_id>\           ephemeral, one per open video
    session.lock                 {pid, started, app_version}; opened exclusively for the session's life
    manifest.json                media identity, SourceInfo, settings, chunk list with SHA-256, `partials` (paths of in-progress export files, written before the export starts and cleared after the rename)
    proxy\                       P-01 (may not exist if the proxy lives in RAM)
    track_seg_<n>\*.jpg          tracker input; deleted when the segment finishes
    masks\chunk_<k>.vmk          compressed masks (section 4)
    matte_<n>\in\*.jpg, out\*.png   deleted when the chunk is consumed
```
Nothing else is created. Export files exist only at the user-chosen destination.

### Session lifecycle

| Event | Action |
|---|---|
| Open video | Create `sessions\<id>\`, create and exclusively lock `session.lock`, write `manifest.json` |
| Close video | Release lock, delete the session folder (unless "Keep session for resume" is on, then delete only `track_seg_*` and `matte_*`) |
| App launch | For each session folder: if the lock can be acquired (nobody holds it) or the folder is older than 24 h, **first delete every path listed in its `manifest.json` under `partials`** (export `.partial` files at the user's destination, only if they still exist), then delete the folder. Also delete `*.partial` files inside the workspace older than 24 h |
| Normal exit | As "close video" for every open session |

Verified by T-D01, T-D02 (risk R-08).

## 4. Mask storage

| Item | Rule |
|---|---|
| Unit | Chunk of 16 to 32 frames (default 32), file `masks\chunk_<k>.vmk` |
| Resolution | Proxy resolution of the tracker (at most 720p). Full-resolution alpha is never stored |
| Tracker masks (binary) | `numpy.packbits` then zlib |
| Soft alpha (only if "keep session" stores matte previews) | 8-bit PNG/zlib |
| Per chunk header | magic `VMK1`, frame range, width, height, codec id, per-frame byte length |
| Integrity | SHA-256 of each chunk in `manifest.json`; a mismatch discards that chunk and its masks are recomputed |
| Key flags | Per frame: `ai` (tracker output) or `locked` (user edit). Propagation may overwrite `ai`, never `locked` (FR-C04) |
| Cache key | media identity (size, mtime, SHA-256 of first and last 4 MB) + prompt configuration + model version. A different prompt never reuses another prompt's masks |

Basis: E-R13 (per-chunk codec, content-keyed cache). Frame counts per chunk are the research recommendation; the exact default is confirmed in M3.

## 5. Atomic writes (masks, manifests, exports)

1. Write to `<name>.partial` in the **same directory** as the destination.
2. Flush and `fsync`.
3. `os.replace(partial, final)`. On `PermissionError` retry up to 5 times with 100 ms backoff (Windows antivirus/indexers can hold files briefly).
4. On cancel or failure, delete only the `.partial` this run created.
5. Never leave a file at the final path unless the write completed (NFR-F3).

Basis: E-R13.

## 6. Project file (`<name>.vmt.json`, FR-S03)

| Field | Content |
|---|---|
| `version` | 1 |
| `media` | `{path, size, mtime, hash_head_tail}` |
| `prompts` | list of `{frame, points, box}` |
| `locked_keys` | list of `{frame, mask_rle_zlib_base64}` at proxy resolution |
| `settings` | quality level, preset, matting budget, feather, refine flag |

Rules: JSON only, no media, no AI masks (they are recomputed), size warning above 50 MB. Relinking after a move uses `hash_head_tail`.

## 7. `config.json` defaults

| Key | Default | Note |
|---|---|---|
| `keep_session_for_resume` | false | FR-S01 |
| `quality_default` | `"final"` or `"draft"` per last use | UI |
| `matte_preset_default` | `"prores422hq_gray"` | D-11, pending P-04 |
| `matting_budget_mp` | 0.42 | D-05 |
| `refine_edges` | false | D-08 |
| `vram_cap_gb` | 3.2 | NFR-M1 |
| `ram_budget_gb` | 10 | NFR-M2 |
| `proxy_max_h` | 720 | FR-M02 |
| `log_max_mb` / `log_files` | 5 / 3 | NFR-D3 |
| `models_dir` | `<data_root>\models` (`%LOCALAPPDATA%\VMT\models` by default; follows `VMT_DATA_DIR` when set) | FR-Y01 |

## 8. Tracker segment limit (important)

The EdgeTAM/SAM 2 video predictor loads every frame of a segment into RAM as a 1024 x 1024 float32 tensor: about 12.6 MB per frame (JUDGMENT from the predictor's loading code; UNVERIFIED for this build, test T-R04). A 1-minute clip at 30 fps would need about 22 GB, which does not fit a 16 GB machine.

GPU memory also grows with the number of frames in a segment (the predictor keeps a memory entry per frame). The measured 0.5 GB peak covers only 24 to 60 frames (E-M01, E-M04); growth over 300 frames is **UNVERIFIED** (R-19).

Therefore: the tracker works on **segments of at most 300 frames (about 3.8 GB of RAM)** (initial value, P-10). The last mask of a segment becomes the mask prompt (`track.prompt` with `mask`) of the next. The segment size and the quality of the hand-off are settled in M3 with T-R04 and T-Q04.
