"""Stage 3B tests: multi-subject IPC, handoff, memory gate, export scopes (P6)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from stridit.core.errors import BadInputError
from stridit.core.ipc_schemas import (
    ExportStartCmd,
    TrackDoneEvent,
    TrackPromptCmd,
    TrackPropagateCmd,
    parse_obj_id,
    parse_obj_ids,
)
from stridit.pipeline.batch_queue import BatchJob, cast_layer_scope, parse_target_obj_ids
from stridit.pipeline.compositing import (
    apply_edge_finishing_u8,
    combine_alphas,
    sanitize_layer_slug,
    separate_output_paths,
    validate_layer_scope,
)
from stridit.pipeline.mask_store import MaskStore
from stridit.pipeline.memory_gate import (
    MemoryGateState,
    PerObjectMemoryGate,
    should_admit_to_memory,
)
from stridit.pipeline.project import (
    SubjectLayer,
    default_layer_color,
    locked_layer_obj_ids,
    resolve_active_obj_id,
    visible_layer_obj_ids,
)
from stridit.pipeline.segments import collect_handoff_seeds, plan_segments

W, H = 16, 12


def _mask(x0: int = 0, x1: int | None = None) -> np.ndarray:
    m = np.zeros((H, W), dtype=np.uint8)
    m[:, x0 : W if x1 is None else x1] = 255
    return m


def _store(tmp_path: Path) -> MaskStore:
    return MaskStore(tmp_path / "session", width=W, height=H, chunk_size=4)


# --- IPC schemas: multi-obj + single-subject compat --------------------------


def test_track_prompt_cmd_obj_id_roundtrip_and_legacy_default() -> None:
    cmd = TrackPromptCmd(frame=7, obj_id=2, points=((10.0, 20.0, 1),))
    assert cmd.to_dict()["obj_id"] == 2
    assert TrackPromptCmd.from_dict(cmd.to_dict()) == cmd
    legacy = TrackPromptCmd.from_dict({"frame": 3, "points": [{"x": 1, "y": 2, "label": 1}]})
    assert legacy.obj_id == 1
    assert legacy.points == ((1.0, 2.0, 1),)
    with pytest.raises(BadInputError):
        TrackPromptCmd(frame=0, obj_id=0)


def test_track_propagate_cmd_obj_ids_roundtrip_and_legacy() -> None:
    cmd = TrackPropagateCmd(from_frame=0, to_frame=99, direction="forward", obj_ids=(1, 2))
    assert cmd.to_dict()["obj_ids"] == [1, 2]
    assert TrackPropagateCmd.from_dict(cmd.to_dict()) == cmd
    legacy = TrackPropagateCmd.from_dict({"from": 0, "to": 10})
    assert legacy.obj_ids == ()
    assert "obj_ids" not in legacy.to_dict()
    dup = TrackPropagateCmd.from_dict({"from": 0, "to": 1, "obj_ids": [2, 2, 0, True, 1]})
    assert dup.obj_ids == (2, 1)


def test_track_done_and_export_cmd_obj_fields() -> None:
    done = TrackDoneEvent(count=5, obj_ids=(1, 2))
    assert TrackDoneEvent.from_dict(done.to_dict()) == done
    assert TrackDoneEvent.from_dict({"count": 5}).obj_ids == ()
    base = {
        "mode": "matte",
        "preset": "prores422hq_gray",
        "dest": "out.mov",
        "w": 16,
        "h": 12,
        "fps_num": 24,
        "fps_den": 1,
        "frame_count": 10,
    }
    cmd = ExportStartCmd(**base, layer_scope="separate", target_obj_ids=(2, 1))  # type: ignore[arg-type]
    assert cmd.to_dict()["layer_scope"] == "separate"
    assert ExportStartCmd.from_dict(cmd.to_dict()) == cmd
    legacy = ExportStartCmd.from_dict(base)
    assert legacy.layer_scope == "active" and legacy.target_obj_ids == ()
    assert parse_obj_id(None) == 1 and parse_obj_id(3) == 3 and parse_obj_id(0) == 1
    assert parse_obj_ids("nope") == ()


def test_tracker_select_obj_channel() -> None:
    from stridit.workers.tracker import _select_obj_channel

    logits = np.arange(2 * 4, dtype=np.float32).reshape(2, 2, 2)
    sel = _select_obj_channel(logits, [1, 2], 2)
    assert np.array_equal(np.asarray(sel), logits[1])
    sel1 = _select_obj_channel(logits, [2, 1], 1)
    assert np.array_equal(np.asarray(sel1), logits[1])


# --- Segment boundary handoff -------------------------------------------------


def test_handoff_plan_300_overlap_and_collect_all_seeded(tmp_path: Path) -> None:
    plans = plan_segments(0, 399, anchor_frame=0, max_segment_frames=300)
    assert plans[1].handoff_from_frame == 299
    assert plans[1].start_frame == 299
    store = _store(tmp_path)
    store.put_mask(299, _mask(0, 8), obj_id=1)
    store.put_mask(299, _mask(8, 16), obj_id=2)

    def has_seed(oid: int, fidx: int) -> bool:
        m = store.get_mask(fidx, obj_id=oid)
        return m is not None and int(np.count_nonzero(m)) > 0

    seeds = collect_handoff_seeds(299, [1, 2], has_seed)
    assert seeds == {1: 299, 2: 299}
    # Subject 2 missing on overlap must not drop subject 1 (no break-on-empty).
    store.delete_mask(299, obj_id=2)
    assert collect_handoff_seeds(299, [1, 2], has_seed) == {1: 299}
    store.delete_mask(299, obj_id=1)
    assert collect_handoff_seeds(299, [1, 2], has_seed) == {}


def test_handoff_never_reads_locked_other_object_masks(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.put_mask(10, _mask(0, 8), key_flag="locked", obj_id=2)
    # AI write to a locked frame of obj 2 is rejected; obj 1 unaffected.
    assert store.put_mask(10, _mask(), key_flag="ai", obj_id=2) is False
    assert store.put_mask(10, _mask(), key_flag="ai", obj_id=1) is True
    locked_mask = store.get_mask(10, obj_id=2)
    assert locked_mask is not None and int(np.count_nonzero(locked_mask)) > 0
    assert store.get_key_flag(10, obj_id=2) == "locked"


def test_layer_resolution_helpers() -> None:
    layers = (
        SubjectLayer(1, "Subject 1", default_layer_color(1)),
        SubjectLayer(2, "Subject 2", default_layer_color(2), visible=False),
        SubjectLayer(3, "Subject 3", default_layer_color(3), locked=True),
    )
    assert resolve_active_obj_id(layers, 3) == 3
    assert resolve_active_obj_id(layers, 99) == 1
    assert resolve_active_obj_id((), None) == 1
    assert visible_layer_obj_ids(layers) == (1, 3)
    assert visible_layer_obj_ids(layers, (3,)) == (3,)
    assert locked_layer_obj_ids(layers) == frozenset({3})


# --- Per-obj memory gate -------------------------------------------------------


def test_per_object_memory_gate_isolation_and_single_compat() -> None:
    gate = PerObjectMemoryGate()
    assert gate.should_admit(1, frame_luma_mean=100.0, area_px=1000, max_logit=5.0)[0]
    # Obj 1 collapses to 1% of its EMA -> rejected; obj 2 unaffected.
    admit1, reason1 = gate.should_admit(1, frame_luma_mean=100.0, area_px=10, max_logit=5.0)
    assert not admit1 and reason1 == "area_collapse"
    assert gate.should_admit(2, frame_luma_mean=100.0, area_px=10, max_logit=5.0)[0]
    assert gate.should_admit(2, frame_luma_mean=0.0, area_px=1000, max_logit=5.0) == (
        False,
        "black_frame",
    )
    assert gate.obj_ids() == (1, 2)
    # Single-subject sequence matches the bare stateful function exactly.
    state = MemoryGateState()
    solo = PerObjectMemoryGate()
    for area in (1000, 1100, 5, 1200):
        expected = should_admit_to_memory(
            frame_luma_mean=100.0, area_px=area, max_logit=5.0, state=state
        )
        got = solo.should_admit(1, frame_luma_mean=100.0, area_px=area, max_logit=5.0)
        assert got == expected
    with pytest.raises(ValueError):
        gate.state_for(0)


# --- Combined compositing -------------------------------------------------------


def test_combine_alphas_max_union_and_edge_finishing() -> None:
    a = np.zeros((4, 8), dtype=np.uint8)
    a[:, :4] = 128
    b = np.zeros((4, 8), dtype=np.uint8)
    b[:, 4:] = 255
    combined = combine_alphas([a, None, b])
    assert combined is not None
    assert combined[0, 0] == 128 and combined[0, 7] == 255
    assert combine_alphas([None, None]) is None
    finished = apply_edge_finishing_u8(combined, feather_px=1.0)
    assert finished.shape == combined.shape
    assert int(finished[0, 0]) > 0


def test_maskstore_combined_alpha_per_obj(tmp_path: Path) -> None:
    store = _store(tmp_path)
    a1 = np.zeros((H, W), dtype=np.uint8)
    a1[:, :8] = 200
    a2 = np.zeros((H, W), dtype=np.uint8)
    a2[:, 8:] = 100
    store.put_alpha(3, a1, obj_id=1)
    store.put_alpha(3, a2, obj_id=2)
    combined = store.get_combined_alpha(3, [1, 2])
    assert combined is not None
    assert combined[0, 0] == 200 and combined[0, -1] == 100
    only2 = store.get_combined_alpha(3, [2])
    assert only2 is not None and only2[0, 0] == 0


# --- Separate path sanitize / dedup --------------------------------------------


def test_sanitize_and_separate_paths_file_and_sequence() -> None:
    assert sanitize_layer_slug("Person A!", 1) == "person_a"
    assert sanitize_layer_slug("  ", 2) == "subject2"
    assert sanitize_layer_slug("A/B\\C:D", 3) == "a_b_c_d"
    dest = Path("exports") / "clip_matte.mov"
    paths = separate_output_paths(dest, [(1, "Person A"), (2, "person-a"), (3, "Person A")])
    names = [p.name for p in paths]
    assert names[0] == "clip_matte_person_a.mov"
    assert len(set(names)) == 3
    assert all(n.startswith("clip_matte_") and n.endswith(".mov") for n in names)
    seq = separate_output_paths(
        Path("exports") / "clip_matte", [(1, "Subject 1")], is_sequence=True
    )
    assert seq[0].name == "clip_matte_subject_1"
    taken = separate_output_paths(
        dest, [(1, "Person A")], existing=[Path("exports") / "clip_matte_person_a.mov"]
    )
    assert taken[0].name != "clip_matte_person_a.mov"


# --- Batch queue schema-v1 compat ------------------------------------------------


def test_batch_job_layer_scope_v1_compat_roundtrip(tmp_path: Path) -> None:
    job = BatchJob(
        project_path=str(tmp_path / "p.vmt.json"),
        label="P",
        preset_id="prores422hq_gray",
        output_dir=str(tmp_path),
        layer_scope="combined",
        target_obj_ids=(1, 2, 2),
    )
    assert job.target_obj_ids == (1, 2)
    restored = BatchJob.from_dict(job.to_dict())
    assert restored.layer_scope == "combined" and restored.target_obj_ids == (1, 2)
    legacy = BatchJob.from_dict(
        {
            "project_path": str(tmp_path / "p.vmt.json"),
            "label": "P",
            "preset_id": "prores422hq_gray",
            "output_dir": str(tmp_path),
        }
    )
    assert legacy.layer_scope == "active" and legacy.target_obj_ids == ()
    assert cast_layer_scope("bogus") == "active"
    assert cast_layer_scope("separate") == "separate"
    assert parse_target_obj_ids([2, 0, "x", 2, 1]) == (2, 1)
    assert validate_layer_scope("active") == "active"
    with pytest.raises(BadInputError):
        validate_layer_scope("bogus")


def test_single_subject_defaults_unchanged() -> None:
    # Legacy payloads (no obj fields anywhere) stay obj 1 / active scope.
    assert TrackPromptCmd.from_dict({"frame": 0}).obj_id == 1
    assert TrackPropagateCmd.from_dict({"from": 0, "to": 1}).obj_ids == ()
    assert collect_handoff_seeds(5, [1], lambda oid, f: oid == 1) == {1: 5}


def test_separate_paths_multi_collision_and_windows_reserved(tmp_path: Path) -> None:
    assert sanitize_layer_slug("CON", 1) == "layer_con"
    assert sanitize_layer_slug("nul", 2) == "layer_nul"
    assert sanitize_layer_slug("COM1", 3) == "layer_com1"

    dest = tmp_path / "clip.mov"
    existing = [
        tmp_path / "clip_hero.mov",
        tmp_path / "clip_hero_obj1.mov",
        tmp_path / "clip_hero_obj1_2.mov",
        tmp_path / "clip_hero_obj1_3.mov",
    ]
    paths = separate_output_paths(dest, [(1, "Hero"), (2, "Hero")], existing=existing)
    assert paths[0].name == "clip_hero_obj1_4.mov"
    assert paths[1].name == "clip_hero_obj2.mov"
    assert all(p.suffix == ".mov" for p in paths)


def test_batch_controller_start_matting_routes_layer_scope(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from stridit.app.controllers.batch_controller import BatchController
    from stridit.pipeline.batch_queue import BatchQueueStore

    calls: list[tuple[int | None, bool]] = []

    class _FakeMatteCtrl:
        def start_matting(
            self, *, obj_id: int | None = None, refine_all_layers: bool = False
        ) -> str:
            calls.append((obj_id, refine_all_layers))
            return "job-1"

    store = BatchQueueStore(tmp_path / "q.json")
    win = SimpleNamespace(_active_matte_run_id=7, matte_ctrl=_FakeMatteCtrl())
    ctrl = BatchController(win, store)  # type: ignore[arg-type]
    ctrl._connect_matte_signals = lambda: None  # type: ignore[method-assign]

    for scope, targets in (
        ("combined", (1, 2)),
        ("separate", (1, 2)),
        ("active", (2,)),
        ("active", ()),
    ):
        job = BatchJob(
            project_path=str(tmp_path / "p.vmt.json"),
            label="P",
            preset_id="prores422hq_gray",
            output_dir=str(tmp_path),
            layer_scope=scope,  # type: ignore[arg-type]
            target_obj_ids=targets,
        )
        assert ctrl._start_matting(job) is True

    assert calls == [(None, True), (None, True), (2, False), (None, False)]


def test_viewer_lut_fill_composite_bit_exact() -> None:
    from stridit.app.viewer import _compose_overlay_region

    rng = np.random.default_rng(42)
    rgb = rng.integers(0, 256, size=(32, 48, 3), dtype=np.uint8)
    mask = np.zeros((32, 48), dtype=np.uint8)
    mask[4:24, 6:40] = 255
    tint = (55, 160, 235)
    out = np.empty_like(rgb)
    _compose_overlay_region(rgb, mask, "fill", out, roi=None, tint_rgb=tint)

    expected = rgb.copy()
    fg = mask == 255
    expected[fg] = (
        (
            expected[fg].astype(np.uint16) * np.uint16(141)
            + np.array(tint, dtype=np.uint16) * np.uint16(115)
        )
        >> 8
    ).astype(np.uint8)
    assert np.array_equal(out, expected)
