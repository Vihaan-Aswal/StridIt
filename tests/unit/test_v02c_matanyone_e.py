"""Unit tests for MatAnyone-E default, Ultra 2.07 MP, seed hygiene, & crop tightening (v0.2-C)."""

from __future__ import annotations

import numpy as np

from vmt.core.config import AppConfig, validate_config_dict
from vmt.core.ipc_schemas import MatteLoadCmd
from vmt.pipeline.mask_hygiene import clean_seed_mask_for_matting
from vmt.pipeline.matting import (
    DEFAULT_WASTE_SPLIT_THRESHOLD,
    MAX_MATTING_PIXELS,
    MAX_MATTING_PIXELS_ULTRA,
    ULTRA_MATTING_BUDGET_MP,
    compute_matting_size,
)
from vmt.workers.matting import MatAnyone2Matter, MatAnyoneEMatter
from vmt.workers.vram_guard import (
    MATTING_E_042_ESTIMATE_BYTES,
    MATTING_E_094_ESTIMATE_BYTES,
    MATTING_E_207_ESTIMATE_BYTES,
    VramGuard,
)


def test_config_defaults_to_matanyone_e_and_allows_207_mp() -> None:
    cfg = AppConfig()
    assert cfg.matting_engine == "matanyone_e"
    validated = validate_config_dict(
        {"matting_engine": "matanyone_e", "matting_budget_mp": ULTRA_MATTING_BUDGET_MP}
    )
    assert validated.matting_engine == "matanyone_e"
    assert validated.matting_budget_mp == 2.07

    fb = validate_config_dict({"matting_engine": "matanyone2", "matting_budget_mp": 0.94})
    assert fb.matting_engine == "matanyone2"


def test_matte_load_cmd_engine_roundtrip() -> None:
    cmd = MatteLoadCmd(vram_cap_gb=3.2, budget_mp=2.07, engine="matanyone_e")
    parsed = MatteLoadCmd.from_dict(cmd.to_dict())
    assert parsed.engine == "matanyone_e"
    assert parsed.budget_mp == 2.07
    assert MatteLoadCmd.from_dict({"vram_cap_gb": 3.2}).engine == "matanyone_e"


def test_ultra_207_mp_sizing_and_vram_guard_estimates() -> None:
    w, h, _ = compute_matting_size(1600, 1400, budget_mp=ULTRA_MATTING_BUDGET_MP)
    assert w * h <= MAX_MATTING_PIXELS_ULTRA
    assert w * h > MAX_MATTING_PIXELS

    # MatAnyone 2 strictly capped at 1.0 MP
    w2, h2, _ = compute_matting_size(1600, 1400, budget_mp=0.94, max_pixels=MAX_MATTING_PIXELS)
    assert w2 * h2 <= MAX_MATTING_PIXELS

    guard = VramGuard(cap_gb=3.2)
    me_std = MatAnyoneEMatter(budget_mp=0.42, guard=guard)
    me_hd = MatAnyoneEMatter(budget_mp=0.94, guard=guard)
    me_ultra = MatAnyoneEMatter(budget_mp=2.07, guard=guard)
    assert me_std.vram_estimate_bytes(0, 0) == MATTING_E_042_ESTIMATE_BYTES
    assert me_hd.vram_estimate_bytes(0, 0) == MATTING_E_094_ESTIMATE_BYTES
    assert me_ultra.vram_estimate_bytes(0, 0) == MATTING_E_207_ESTIMATE_BYTES
    assert me_ultra._max_pixels_limit() == MAX_MATTING_PIXELS_ULTRA
    assert MatAnyone2Matter(budget_mp=0.94, guard=guard)._max_pixels_limit() == MAX_MATTING_PIXELS
    assert DEFAULT_WASTE_SPLIT_THRESHOLD <= 1.65


def test_clean_seed_mask_for_matting_fills_pinholes_and_removes_specks() -> None:
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:80, 20:80] = 255
    mask[45:50, 45:50] = 0  # interior pinhole
    mask[2:5, 2:5] = 255  # tiny floating speck

    cleaned = clean_seed_mask_for_matting(mask)
    assert int(cleaned[47, 47]) == 255, "Interior pinhole must be filled"
    assert int(cleaned[3, 3]) == 0, "Tiny detached speck must be removed"
    assert int(cleaned[20, 20]) == 255, "Main subject must remain intact"
