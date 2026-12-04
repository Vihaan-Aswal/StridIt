# 01. Product Requirements

## 1. Purpose

Cutting a subject out of a video by hand (rotoscoping) takes hours. VMT lets the user click on a subject once, tracks it through the clip, and writes out a clean matte (a black-and-white or alpha image per frame) that DaVinci Resolve can use directly. The original video is never touched.

## 2. User

One user: the owner, a freelance developer who edits video in **DaVinci Resolve** on a laptop (Intel i5-10300H, 16 GB RAM, GTX 1650 Ti with 4 GB VRAM). Clips are 1080p and 4K, usually under one minute; longer videos are cut into pieces. There is no other user group in version 1 (decision D-01). The owner may later share the tool free of charge; this is undecided and the build keeps the option open (`11` section 3.1).

## 3. Problems to solve

| # | Problem | Today |
|---|---|---|
| P1 | Masking a moving subject frame by frame is slow | Manual rotoscoping or paid tools |
| P2 | Free AI tools need setup (servers, command lines) | Not usable casually |
| P3 | Many tools fill the disk with caches and temp files and never clean up | Wasted space |
| P4 | Some tools re-encode the video and change its properties | Problems in the editor |

## 4. Goals

| ID | Goal | Measure of success |
|---|---|---|
| G1 | Good automatic masks from a single click | The subject is tracked through the test clips without losing it (T-Q01) |
| G2 | Easy to fix mistakes | A bad span is repaired with a few clicks (FR-C01) |
| G3 | Output the editor can use unchanged | Frame count, size and frame rate match the source exactly (T-F01) |
| G4 | Run smoothly on the reference PC | Targets in `02` section 4 are met (T-P01 to T-P05) |
| G5 | Leave nothing behind | After closing, no session files remain; after a crash they are removed at next start (T-D01, T-D02) |
| G6 | Install and use like a normal app | One installer, no server, no command line (T-I01) |
| G7 | Free to build and run | Only open-source code and freely downloadable model weights (D-01, `11`) |

## 5. Non-goals (version 1)

- Selling, sharing for money, or running ads (licence prohibits it, `11` section 2).
- Cloud processing, accounts, telemetry.
- More than one subject per run.
- Automatic recovery after long occlusion, text prompts ("the person in red"), training our own models.
- Mac, Linux, or non-Nvidia GPUs. (Only the reference PC is tested.)
- Editing video, colour grading, or any feature of an editor.

## 6. Scope

| Release | Contents |
|---|---|
| **v1** | Open video, scrub, click or box prompt, track forward and backward, correct with clicks and brush, Draft and Final quality, export matte (ProRes 422 HQ gray default, PNG sequence, ProRes 4444 alpha, FFV1, preview), export video with the matte applied, session cleanup, installer |
| **v2 (deferred)** | Occlusion and re-entry recovery, text prompts, multi-subject runs, bad-frame ranking, optional ONNX/DirectML engine, 16-bit alpha, GPU edge filters |

## 7. User stories and acceptance

Each story is done only when its linked requirement passes its test.

| ID | As the user, I want to... | Acceptance (plain words) | Requirement |
|---|---|---|---|
| US-01 | open a video and see what it is | A summary shows size, frame rate, whether the frame rate varies, rotation and colour info | FR-M01, FR-M03 |
| US-02 | scrub through the video smoothly | Dragging the slider follows my hand without visible lag | FR-M02, NFR-P3 |
| US-03 | click on the subject and see a mask at once | A mask appears in under half a second | FR-T01, NFR-P1 |
| US-04 | track forward and backward and watch it fill in | The mask appears frame by frame while I keep working; I can cancel | FR-T02, FR-T03 |
| US-05 | fix a bad frame with extra clicks | New clicks fix that stretch only; my earlier fixes stay | FR-C01, FR-C04 |
| US-06 | paint or erase parts of the mask | Brush and eraser with size and softness; undo works | FR-C02, FR-C03 |
| US-07 | get a high-quality matte for hair and edges | "Final" quality runs in the background with progress and a cancel button | FR-F01, FR-F02 |
| US-08 | export a matte DaVinci Resolve accepts | The matte imports and works as an external matte, same frame count and size as the video | FR-E01, FR-E02, T-C01 |
| US-09 | export the video with the cut-out applied | Same codec family, size, frame rate and colour tags as the source; audio copied | FR-E03 |
| US-10 | be told before the disk fills up | The app refuses or warns before starting an export that would not fit | FR-E04 |
| US-11 | trust that nothing is left behind | After closing or a crash, the app's temporary folders are gone | FR-S01, FR-S02 |
| US-12 | install once and run offline | First run downloads models once; afterwards no internet is needed | FR-Y01, FR-Y06 |
| US-13 | remove everything cleanly | Uninstalling removes the app, its data and (on request) the models | FR-Y07 |

## 8. Success measures for the finished v1

1. All requirements in `02` pass their tests on the reference PC.
2. A 10-second 1080p clip goes from click to finished Final-quality matte in about 3 minutes (measured estimate: 0.59 s per frame, E-M04).
3. The eight-clip test set (`08` section 3) runs without lost tracks or flicker flags.
4. After 20 open/process/close cycles, the workspace folder is empty and memory returns to its starting level (T-R03, T-D01).

## 9. Constraints

| Constraint | Value | Source |
|---|---|---|
| Cost | Zero: open-source and free weights only | Owner |
| Licence | Personal, non-commercial | D-01, E-R04 |
| Hardware floor | NVIDIA GPU with 4 GB VRAM | E-M03, E-R08 |
| Install size | About 4.4 GB installed, about 2 GB installer (estimate); accepted trade-off | E-R02, D-13 |
| Speed | About 0.6 s per frame in Final quality at 1080p; jobs are slow but run in the background | E-M04 |

## 10. Assumptions (each is tracked as a risk or pending decision)

| Assumption | If wrong |
|---|---|
| 4K footage gives acceptable edges with the 0.42 MP matting crop | R-01: raise the crop budget for close-ups or accept softer edges |
| DaVinci Resolve treats a grayscale ProRes 422 HQ file as a normal external matte, black = 0 and white = 1 | P-04: change the range tagging or default to PNG sequence |
| A single crop per chunk is enough for a moving subject | R-07: shorten chunks or crop per frame |
| The owner edits only in DaVinci Resolve for v1 | P-04: re-check formats for another editor |

## 11. Dependencies

PyTorch (CUDA 12.6), EdgeTAM, MatAnyone 2, FFmpeg, PySide6, PyInstaller. Versions and licences: `11`, `14`.
