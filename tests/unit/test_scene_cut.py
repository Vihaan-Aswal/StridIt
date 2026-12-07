"""Unit and clip tests for M3-08 scene-cut detection (P-14)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from vmt.pipeline.scene_cut import detect_scene_cuts, detect_scene_cuts_in_video, frame_cut_score

logger = logging.getLogger(__name__)

CLIPS_DIR = Path(r"D:\Video Masking Project Downloads\footage\clips")
C11_CLIP = CLIPS_DIR / "C11_hardcut.mp4"
C9_CLIP = CLIPS_DIR / "C9_person_1080p.mp4"
C10_CLIP = CLIPS_DIR / "C10_4k.mp4"


def test_scene_cut_synthetic_hard_cut_and_smooth_motion() -> None:
    rng = np.random.default_rng(7)
    shot_a = rng.integers(10, 60, size=(90, 160, 3), dtype=np.uint8)
    shot_b = rng.integers(180, 240, size=(90, 160, 3), dtype=np.uint8)

    frames = [shot_a.copy() for _ in range(5)] + [shot_b.copy() for _ in range(5)]
    res = detect_scene_cuts(frames)
    assert res.cuts == (5,)
    assert res.frames_analyzed == 10

    hd, ld = frame_cut_score(shot_a, shot_b)
    assert hd > 0.55 and ld > 0.15


def test_scene_cut_real_c11_hardcut_and_zero_false_positives_on_c9_c10() -> None:
    if not C11_CLIP.exists() or not C9_CLIP.exists() or not C10_CLIP.exists():
        return

    res_c11 = detect_scene_cuts_in_video(C11_CLIP)
    res_c9 = detect_scene_cuts_in_video(C9_CLIP, max_frames=120)
    res_c10 = detect_scene_cuts_in_video(C10_CLIP, max_frames=60)

    logger.info(
        "E-M28 scene_cut: C11=%s (max_hist=%.3f, max_luma=%.3f) | "
        "C9=%s (max_hist=%.3f, max_luma=%.3f) | C10(0..59)=%s (max_hist=%.3f, max_luma=%.3f)",
        res_c11.cuts,
        res_c11.max_hist_dist,
        res_c11.max_luma_diff,
        res_c9.cuts,
        res_c9.max_hist_dist,
        res_c9.max_luma_diff,
        res_c10.cuts,
        res_c10.max_hist_dist,
        res_c10.max_luma_diff,
    )

    assert res_c11.cuts == (60,)
    assert res_c9.cuts == ()
    assert res_c10.cuts == ()
