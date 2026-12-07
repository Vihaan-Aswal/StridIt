# M2-12 DaVinci Resolve Verification Audit

- **Date:** 2026-12-07
- **DaVinci Resolve version:** DaVinci Resolve 21 (shown in the page footer)
- **Overall status:** PARTIAL

## Summary Table

| Test ID | Clip(s) | Expected | Observed in Resolve | Status |
|---|---|---|---|---|
| T-C01 | C1_hair.mp4; C1_matte_prores422hq_gray.mov; C1_matte_png_sequence/ | External Matte waveform reaches black 0 (±2) and white 1023 (±2), with a smooth gradient and Auto Data Levels, for the ProRes matte and PNG sequence. | ProRes matte was added as a Color Page External Matte and viewed directly; its Waveform showed a smooth ramp from the 0 endpoint to the 1023 endpoint. The first PNG, 00001.png, was added as a matte and viewed directly; its Waveform showed the same ramp. Resolve displayed the PNG folder as individual stills, so sequence playback was not verified. | UNVERIFIED |
| T-C02 | C1_alpha_prores4444.mov over C1_hair.mp4 | Alpha auto-detected as Straight and composites a smooth left-to-right transparency gradient over V1 without a manual Clip Attributes change. | Clip Attributes showed Alpha Mode Straight, Data Levels Auto, Video Frame Rate 30. V1 contained C1_hair.mp4 and V2 contained C1_alpha_prores4444.mov, both starting at timeline frame 0. The viewer showed the hair with a smooth horizontal transparency gradient. | PASS |
| T-F02 | C5_vfr_rot90.mp4; C5_vfr_rot90_matte_prores422hq_gray.mov | Both upright at 2160 × 3840, 77 frames, matching duration within one frame (about 3.96 s at about 19.433 fps / 4800/247). | Source: 2160 × 3840, 19.000 fps, 76 frames, TC 00:00:00:00–00:00:04:00. Matte: 2160 × 3840, 19.000 fps, 75 frames, TC 00:00:00:00–00:00:03:18. In Timeline 1, source V1 and matte V2 start together at 01:00:05:22; both are active at 01:00:07:22. The matte is visible at 01:00:09:19; at 01:00:09:20 the source is visible without the matte, consistent with their one-frame media count difference. Timeline start aligns; expected 77 frames and about 19.433 fps were not met. | FAIL |
| T-F09 | start_offset_itsoffset.mp4; start_offset_itsoffset_matte_prores422hq_gray.mov; timecode_source.mov; timecode_source_matte_prores422hq_gray.mov | Both pairs start at 01:00:00:00. Start-offset pair: 320 × 240, 24 frames, 24 fps. Timecode pair: 1280 × 720, 48 frames, 24 fps. Each aligns 1:1 at start, middle, and last frames. | Start-offset source: 320 × 240, 24.000 fps, 84 frames; matte: 320 × 240, 24.000 fps, 24 frames. Both Start TC 01:00:00:00. On V1/V2 they start together at 01:00:12:13; sampled start/mid/last positions 12:13, 13:01, and 13:12 show the matte over the source, then the source continues beyond the matte. Timecode pair: both 1280 × 720, 24.000 fps, 48 frames, Start TC 01:00:00:00; on V1/V2 they start together at 01:00:10:13 and remain aligned at 11:13 and 12:12. Overall fail: start-offset source has 84 frames instead of 24. | FAIL |

## Raw Observations

### T-C01

- Waveform scope scale shown: 0–1023.
- ProRes External Matte selected directly: smooth diagonal grayscale trace spanning the visible black endpoint 0 through white endpoint 1023. No numeric cursor/sample readout was displayed.
- C1_matte_prores422hq_gray.mov Media Pool metadata: 1920 × 1080; 30.000 fps; 48 frames; Start TC 00:00:00:00; End TC 00:00:01:18; Bit Depth 10; Data Level Auto.
- The ProRes matte's Data Level Auto was read in Media Pool metadata. Its Clip Attributes Data Levels field was not separately confirmed.
- The PNG folder opened as separate files including 00001.png, 00002.png, 00003.png, and 00004.png. 00001.png was added as a matte and viewed directly. Its Waveform showed a smooth trace spanning visible 0–1023 endpoints.
- Full PNG sequence playback, frame count, and sequence Data Levels in Clip Attributes: UNVERIFIED. The Media Pool presented individual PNG stills rather than one sequence clip.

### T-C02

- C1_hair.mp4 Media Pool metadata: 1920 × 1080; 30.000 fps; Start TC 00:00:00:00; End TC 00:00:05:12; Start Frame 0; End Frame 161; 162 frames; Data Level Auto.
- C1_alpha_prores4444.mov Media Pool metadata: 1920 × 1080; 30.000 fps; Start TC 00:00:00:00; End TC 00:00:01:18; Start Frame 0; End Frame 47; 48 frames; Data Level Auto.
- C1_alpha_prores4444.mov Clip Attributes Video tab: Video Frame Rate 30; Data Levels Auto; Alpha Mode Straight; Image Orientation 0°.
- Timeline placement observed: C1_hair.mp4 on V1 and C1_alpha_prores4444.mov on V2, both at timeline frame 0. At the first frame, the viewer showed the hair image with a smooth left-to-right transparency gradient over V1. No manual Alpha Mode change was made.
- Timeline total duration: UNVERIFIED.

### T-F02

- C5_vfr_rot90.mp4: 2160 × 3840; 19.000 fps; Start TC 00:00:00:00; End TC 00:00:04:00; Start Frame 0; End Frame 75; 76 frames; Data Level Auto.
- C5_vfr_rot90_matte_prores422hq_gray.mov: 2160 × 3840; 19.000 fps; Start TC 00:00:00:00; End TC 00:00:03:18; Start Frame 0; End Frame 74; 75 frames; Data Level Auto; Bit Depth 10.
- Both Media Pool thumbnails appeared portrait and upright.
- Timeline retry for T-F02: C5 source on V1 and matte on V2 start together at timeline TC 01:00:05:22. At 01:00:07:22 both are active. The matte remains visible at 01:00:09:19; at 01:00:09:20 the source is visible without the matte, consistent with the one-frame difference in source frame counts. Both clips are portrait/upright. The observed rate/count still fail the expected values.

### T-F09

- start_offset_itsoffset.mp4: 320 × 240; 24.000 fps; Start TC 01:00:00:00; End TC 01:00:03:12; Start Frame 0; End Frame 83; 84 frames; Data Level Auto.
- Its Clip Attributes Video tab showed Video Frame Rate 24, Data Levels Auto, Alpha Mode None. Timecode tab showed Current Frame 01:00:03:11, Slate 01:00:03:11, Offset Source 0 frames.
- start_offset_itsoffset_matte_prores422hq_gray.mov: 320 × 240; 24.000 fps; Start TC 01:00:00:00; End TC 01:00:01:00; Start Frame 0; End Frame 23; 24 frames; Data Level Auto; Bit Depth 10.
- timecode_source.mov: 1280 × 720; 24.000 fps; Start TC 01:00:00:00; End TC 01:00:02:00; Start Frame 0; End Frame 47; 48 frames; Data Level Auto.
- timecode_source_matte_prores422hq_gray.mov: 1280 × 720; 24.000 fps; Start TC 01:00:00:00; End TC 01:00:02:00; Start Frame 0; End Frame 47; 48 frames; Data Level Auto; Bit Depth 10.
- Start-offset timeline retry: source on V1 and matte on V2 start together at 01:00:12:13. At 01:00:13:01 (midpoint) and 01:00:13:12 (last matte frame), the matte remains visible over the source. The source continues after the 24-frame matte ends; Timeline 1 duration display after setup was 00:00:16:01.
- Timecode-source timeline retry: source on V1 and matte on V2 start together at 01:00:10:13. Both are present at the start, midpoint 01:00:11:13, and last frame 01:00:12:12; no visible frame offset was observed.
- Timeline frame-step samples were performed in the 24 fps timeline. These placements confirm shared starts and overlap at the sampled frames; they do not remove the start-offset source length mismatch.

### Timeline Notes

- Timeline 1 used for T-C02 had C1_hair.mp4 on V1 and C1_alpha_prores4444.mov on V2 starting at frame 0.
- A V2 track was added during setup. The Color page also contains the ProRes External Matte and a 00001.png matte node used for direct views.
- Timeline 1 duration display after the retry placements: 00:00:16:01. Pair start positions and frame samples are recorded under T-F02 and T-F09 above.
- Source video files were not modified.

## Issues / Follow-ups

- T-C01: ProRes External Matte and the first PNG still both showed smooth 0–1023 ramps. Resolve imported the PNG folder as individual stills, so the complete sequence was not verified. The ProRes matte's Clip Attributes Data Levels field was not separately opened.
- T-C02 passed with Alpha Mode Straight, Data Levels Auto, and the observed V1/V2 composite.
- T-F02 fails its expected rate/frame-count metadata (Resolve showed 19.000 fps and 76/75 frames rather than about 19.433 fps and 77/77). The V1/V2 pair starts together; Resolve showed the matte at 09:19 and source without matte at 09:20.
- T-F09 fails because the start-offset source is 84 frames versus its 24-frame matte. Their V1/V2 timeline starts and sampled first 24 frames align; the timecode-source pair also aligns at start, midpoint, and last frame.
- Resolve's UI automation stalled when invoking Clip Attributes from the Media Pool context menu during rechecks. The C1_alpha_prores4444.mov dialog was successfully read after it was opened; no source clip settings were changed during inspection.



- Final continuation note (2026-12-07): Retried the timeline checks in Resolve project Test 2 after adding a lower video track. The C5 pair and both F09 pairs were placed on V1/V2 at shared starts. C5 rate/count remain wrong versus expected, with a one-frame end difference visible. The timecode-source pair aligned at start/middle/last; the start-offset source continues beyond its 24-frame matte. T-F02 and T-F09 remain FAIL on metadata; no source video files were modified.
