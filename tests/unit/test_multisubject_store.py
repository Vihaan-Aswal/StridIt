"""Stage 3A tests: multi-subject MaskStore v2, UndoStack tagging, .vmt.json v2."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest

from stridit.core.errors import BadInputError
from stridit.pipeline.mask_edit import (
    BatchMaskEdit,
    MaskPatchEdit,
    MaskUndoStack,
    PromptEdit,
    apply_patch,
    make_mask_patch_edit,
    record_obj_id,
)
from stridit.pipeline.mask_store import MaskStore
from stridit.pipeline.project import (
    DEFAULT_LAYER_COLORS,
    ProjectLockedKey,
    ProjectMediaRef,
    ProjectPrompt,
    SubjectLayer,
    VmtProject,
    default_subject_layer,
    encode_mask_b64,
    load_project,
    save_project,
)

W, H = 32, 24


def _mask(value: int = 255) -> np.ndarray:
    return np.full((H, W), value, dtype=np.uint8)


def _half_mask() -> np.ndarray:
    m = np.zeros((H, W), dtype=np.uint8)
    m[:, : W // 2] = 255
    return m


def _store(tmp_path: Path, name: str = "session", chunk_size: int = 4) -> MaskStore:
    return MaskStore(tmp_path / name, width=W, height=H, chunk_size=chunk_size)


def test_subject_layer_defaults_and_validation() -> None:
    layer = SubjectLayer(obj_id=2, name="Subject 2", color_rgb=DEFAULT_LAYER_COLORS[1])
    assert layer.visible is True and layer.locked is False
    assert default_subject_layer(1).name == "Subject 1"
    assert default_subject_layer(1).color_rgb == DEFAULT_LAYER_COLORS[0]
    assert default_subject_layer(9).color_rgb == DEFAULT_LAYER_COLORS[8 % len(DEFAULT_LAYER_COLORS)]
    assert SubjectLayer.from_dict(layer.to_dict()) == layer
    with pytest.raises(BadInputError):
        SubjectLayer(obj_id=0, name="bad", color_rgb=(1, 2, 3))
    with pytest.raises(BadInputError):
        SubjectLayer(obj_id=1, name="bad", color_rgb=(1, 2, 999))
    with pytest.raises(BadInputError):
        default_subject_layer(0)


def test_obj1_vs2_mask_alpha_lock_isolation(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.put_mask(0, _mask(255), key_flag="locked", obj_id=1) is True
    assert store.put_mask(0, _half_mask(), key_flag="ai", obj_id=2) is True
    # Locked guard is per-object: ai write to locked obj1 rejected, obj2 unaffected.
    assert store.put_mask(0, _mask(0), key_flag="ai", obj_id=1) is False
    assert store.put_mask(0, _mask(0), key_flag="ai", obj_id=2) is True
    got1 = store.get_mask(0, obj_id=1)
    got2 = store.get_mask(0, obj_id=2)
    assert got1 is not None and np.array_equal(got1, _mask(255))
    assert got2 is not None and np.array_equal(got2, _mask(0))
    assert store.get_key_flag(0) == "locked"
    assert store.get_key_flag(0, obj_id=2) == "ai"
    assert store.list_states(obj_id=1) == {0: "locked"}
    assert store.list_states(obj_id=2) == {0: "ai"}
    assert store.list_states() == {0: "locked"}  # legacy default = obj 1

    a1 = np.full((H, W), 100, dtype=np.uint8)
    a2 = np.full((H, W), 200, dtype=np.uint8)
    store.put_alpha(0, a1, obj_id=1)
    store.put_alpha(0, a2, obj_id=2)
    assert store.get_alpha(0, obj_id=1) is not None
    assert int(store.get_alpha(0, obj_id=1)[0, 0]) == 100  # type: ignore[index]
    assert int(store.get_alpha(0, obj_id=2)[0, 0]) == 200  # type: ignore[index]
    assert store.has_alpha(0, obj_id=1) and store.has_alpha(0, obj_id=2)

    crop = np.full((4, 6), 77, dtype=np.uint8)
    store.put_crop_alpha(0, crop, (1, 2, 7, 6), W, H, obj_id=2)
    assert store.has_crop_alpha(0, obj_id=2) is True
    assert store.has_crop_alpha(0, obj_id=1) is False
    entry = store.get_crop_alpha(0, obj_id=2)
    assert entry is not None and entry.crop_box == (1, 2, 7, 6) and int(entry.alpha_u8[0, 0]) == 77

    # Batches are per-object too.
    assert store.put_masks_batch({1: (_mask(255), "ai")}, obj_id=2) == 1
    assert store.get_mask(1, obj_id=1) is None
    ranged = store.get_masks_in_range(0, 1, obj_id=2)
    assert set(ranged) == {0, 1}
    assert int(ranged[0][0, 0]) == 0
    assert store.list_obj_ids() == [1, 2]

    # Chunk files are namespaced on disk (obj 1 keeps legacy names).
    names = {p.name for p in store.masks_dir.glob("*.vmk")}
    assert "chunk_0000.vmk" in names and "chunk_obj2_0000.vmk" in names
    assert "alpha_chunk_obj2_0000.vmk" in names
    assert "crop_alpha_chunk_obj2_0000.vmk" in names

    with pytest.raises(BadInputError):
        store.put_mask(0, _mask(), obj_id=0)
    with pytest.raises(BadInputError):
        store.get_mask(0, obj_id=-1)


def test_delete_object_and_per_object_deletes(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.put_mask(0, _mask(255), obj_id=1)
    store.put_mask(0, _mask(200), obj_id=2)
    store.put_mask(1, _mask(200), obj_id=2)
    store.put_alpha(0, _mask(90), obj_id=2)
    store.put_crop_alpha(0, np.full((2, 2), 5, dtype=np.uint8), (0, 0, 2, 2), W, H, obj_id=2)

    assert store.delete_mask(1, obj_id=2) is True
    assert store.get_mask(1, obj_id=2) is None
    assert store.delete_alpha(0, obj_id=2) is True
    assert store.has_alpha(0, obj_id=2) is False and store.has_crop_alpha(0, obj_id=2) is False
    assert store.get_mask(0, obj_id=2) is not None  # alpha delete keeps binary mask

    # Re-add alpha, then delete whole object 2; obj 1 untouched.
    store.put_alpha(0, _mask(90), obj_id=2)
    removed = store.delete_object(2)
    assert removed == 1  # only frame 0 remains for obj 2
    assert store.get_mask(0, obj_id=2) is None
    assert store.list_states(obj_id=2) == {}
    assert store.get_mask(0, obj_id=1) is not None
    assert store.list_obj_ids() == [1]
    assert not list(store.masks_dir.glob("*_obj2_*.vmk"))
    assert store.delete_object(2) == 0

    # Per-object clear leaves the other object intact; bare clear() clears all (legacy).
    store.put_mask(3, _mask(), obj_id=2)
    store.clear(obj_id=2)
    assert store.get_mask(3, obj_id=2) is None and store.get_mask(0, obj_id=1) is not None
    store.clear()
    assert store.list_states(obj_id=1) == {} and store.list_obj_ids() == [1]


def test_combined_alpha_union_math(tmp_path: Path) -> None:
    store = _store(tmp_path)
    a1 = np.zeros((H, W), dtype=np.uint8)
    a1[:12] = 100
    a2 = np.zeros((H, W), dtype=np.uint8)
    a2[6:18] = 200
    store.put_alpha(0, a1, obj_id=1)
    store.put_alpha(0, a2, obj_id=2)
    combined = store.get_combined_alpha(0, [1, 2])
    assert combined is not None
    assert np.array_equal(combined, np.maximum(a1, a2))
    assert int(combined[0, 0]) == 100 and int(combined[8, 0]) == 200 and int(combined[20, 0]) == 0
    # Subset and missing frames.
    combined_sub = store.get_combined_alpha(0, [2])
    assert combined_sub is not None and np.array_equal(combined_sub, a2)
    assert store.get_combined_alpha(9, [1, 2]) is None
    # Binary-mask fallback when no soft alpha exists for an object.
    store.put_mask(5, _half_mask(), obj_id=3)
    combined5 = store.get_combined_alpha(5, [1, 3])
    assert combined5 is not None and np.array_equal(combined5, _half_mask())


def test_legacy_v1_index_and_chunks_read_as_obj1(tmp_path: Path) -> None:
    # Build a genuine v1 store layout by hand: legacy names + bare-int index.
    legacy = _store(tmp_path, "legacy")
    legacy.put_mask(0, _mask(255), key_flag="locked")
    legacy.put_alpha(1, _mask(120))
    index_path = legacy.masks_dir / "index.json"
    data = json.loads(index_path.read_text(encoding="utf-8"))
    data.pop("version", None)
    data.pop("obj_ids", None)
    data["states"] = {"0": "locked"}
    data["alpha_frames"] = [1]
    data["crop_alpha_frames"] = []
    index_path.write_text(json.dumps(data), encoding="utf-8")

    reloaded = _store(tmp_path, "legacy")
    assert reloaded.get_key_flag(0) == "locked"
    got_legacy = reloaded.get_mask(0)
    assert got_legacy is not None and np.array_equal(got_legacy, _mask(255))
    assert reloaded.has_alpha(1) is True and int(reloaded.get_alpha(1)[0, 0]) == 120  # type: ignore[index]
    assert reloaded.list_obj_ids() == [1]
    # Saving after reload upgrades the index to v3 RLE while obj-1 chunks stay legacy-named.
    reloaded.put_mask(2, _mask(255), obj_id=2)
    upgraded = json.loads(index_path.read_text(encoding="utf-8"))
    assert upgraded["version"] == 3 and upgraded["obj_ids"] == [1, 2]
    assert upgraded["states_rle"] == {"1": [[0, 0, "locked"]], "2": [[2, 2, "ai"]]}
    assert upgraded["alpha_frames_rle"] == {"1": [[1, 1]]}
    assert (legacy.masks_dir / "chunk_0000.vmk").is_file()


def test_cross_layer_undo_stack_targets_edited_layer_only() -> None:
    stack = MaskUndoStack()
    zero = np.zeros((H, W), dtype=np.uint8)
    full = _mask(255)
    e1 = make_mask_patch_edit(
        0, "mask", zero, full, (0, 0, W, H), prev_key_flag="ai", prev_strip_state="ai", obj_id=1
    )
    e2 = make_mask_patch_edit(
        0, "mask", zero, full, (0, 0, W, H), prev_key_flag="ai", prev_strip_state="ai", obj_id=2
    )
    assert e1.obj_id == 1 and e2.obj_id == 2
    legacy = MaskPatchEdit(
        frame_idx=1,
        target="mask",
        roi=(0, 0, W, H),
        before_zlib=b"",
        after_zlib=b"",
        prev_key_flag=None,
        new_key_flag=None,
        prev_strip_state=None,
        new_strip_state=None,
    )
    assert legacy.obj_id == 1  # default tag for pre-3A constructions
    prompt = PromptEdit(
        frame_idx=3,
        before_points=(),
        before_box=None,
        after_points=((1.0, 2.0, 1),),
        after_box=None,
        obj_id=2,
    )
    assert record_obj_id(prompt) == 2
    batch = BatchMaskEdit((e2,))
    assert batch.obj_id == 2 and record_obj_id(batch) == 2

    stack.push(e1)
    stack.push(e2)  # newest edit belongs to layer 2
    # Layer-1 undo after "switching" must skip layer 2's entry, not corrupt it.
    rec1 = stack.undo(obj_id=1)
    assert rec1 is e1
    assert stack.undo_count == 1
    rec2 = stack.undo(obj_id=2)
    assert rec2 is e2
    assert stack.undo(obj_id=2) is None
    # Redo is likewise layer-scoped; patch bytes still round-trip per record.
    assert stack.redo(obj_id=1) is e1
    assert stack.redo(obj_id=2) is e2
    assert np.array_equal(apply_patch(full, e2.roi, e2.before_zlib), zero)
    # Unscoped undo keeps legacy LIFO behavior.
    assert stack.undo() is e2
    with pytest.raises(BadInputError):
        stack.undo(obj_id=0)


def test_project_v1_to_v2_migration_round_trip(tmp_path: Path) -> None:
    media = tmp_path / "clip.bin"
    media.write_bytes(b"x" * 2048)
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[4:12, 4:20] = 255
    v1 = {
        "version": 1,
        "media": {
            "path": str(media),
            "size": media.stat().st_size,
            "mtime": 1.0,
            "hash_head_tail": "AA",
        },
        "prompts": [{"frame": 0, "points": [[3.0, 4.0, 1]], "box": None}],
        "locked_keys": [
            {"frame": 2, "width": W, "height": H, "mask_rle_zlib_base64": encode_mask_b64(mask)}
        ],
        "settings": {"quality": "final"},
    }
    p1 = tmp_path / "legacy.vmt.json"
    p1.write_text(json.dumps(v1), encoding="utf-8")
    loaded1 = load_project(p1)
    assert loaded1.version == 2
    assert loaded1.layers == (default_subject_layer(1),)
    assert loaded1.layers[0].name == "Subject 1"
    assert loaded1.active_obj_id == 1
    assert loaded1.prompts[0].obj_id == 1 and loaded1.locked_keys[0].obj_id == 1

    # Round-trip through save: v2 on disk with layers + per-obj entries.
    layers2 = (
        default_subject_layer(1),
        SubjectLayer(2, "Second", DEFAULT_LAYER_COLORS[1], visible=False, locked=True),
    )
    proj2 = VmtProject(
        version=loaded1.version,
        media=loaded1.media,
        prompts=(ProjectPrompt(frame=0, points=((3.0, 4.0, 1),), obj_id=2),),
        locked_keys=(
            ProjectLockedKey(
                frame=2, width=W, height=H, mask_rle_zlib_base64=encode_mask_b64(mask), obj_id=2
            ),
        ),
        layers=layers2,
        active_obj_id=2,
    )
    p2 = tmp_path / "multi.vmt.json"
    save_project(p2, proj2)
    raw2 = json.loads(p2.read_text(encoding="utf-8"))
    assert raw2["version"] == 2 and raw2["active_obj_id"] == 2
    assert [entry["obj_id"] for entry in raw2["layers"]] == [1, 2]
    assert raw2["layers"][1]["visible"] is False and raw2["layers"][1]["locked"] is True
    loaded2 = load_project(p2)
    assert loaded2.layers == proj2.layers and loaded2.active_obj_id == 2
    assert loaded2.prompts == proj2.prompts and loaded2.locked_keys == proj2.locked_keys
    assert loaded2.effective_layers == proj2.layers

    # A v1-constructed project (no layers) migrates on save to the default layer.
    legacy_proj = VmtProject(
        version=1,
        media=ProjectMediaRef(
            path=str(media), size=media.stat().st_size, mtime=1.0, hash_head_tail="AA"
        ),
    )
    p3 = tmp_path / "migrated.vmt.json"
    save_project(p3, legacy_proj)
    assert load_project(p3).layers == (default_subject_layer(1),)

    bad = tmp_path / "bad.vmt.json"
    bad.write_text('{"version": 99, "media": {"path": "x"}}', encoding="utf-8")
    with pytest.raises(BadInputError):
        load_project(bad)


def test_concurrent_multithread_rlock_stress(tmp_path: Path) -> None:
    store = _store(tmp_path, chunk_size=8)
    errors: list[BaseException] = []

    def worker(obj_id: int, base: int) -> None:
        try:
            for i in range(40):
                frame = base + i
                alpha = np.full((H, W), (obj_id * 37 + i) % 256, dtype=np.uint8)
                store.put_mask(frame, _mask(255), obj_id=obj_id)
                store.put_alpha(frame, alpha, obj_id=obj_id)
                got = store.get_alpha(frame, obj_id=obj_id)
                assert got is not None and np.array_equal(got, alpha)
                assert store.get_mask(frame, obj_id=obj_id) is not None
                if i % 3 == 0:
                    store.get_masks_in_range(frame, frame, obj_id=obj_id)
        except BaseException as exc:  # surfaced after join
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=(1, 0)),
        threading.Thread(target=worker, args=(2, 100)),
        threading.Thread(target=worker, args=(1, 200)),
        threading.Thread(target=worker, args=(2, 300)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert all(not t.is_alive() for t in threads)
    assert errors == []
    # No cross-object bleed under contention; persisted chunks reload cleanly.
    for frame in (0, 39, 200, 239):
        assert store.get_mask(frame, obj_id=1) is not None
        assert store.get_mask(frame, obj_id=2) is None
    for frame in (100, 139, 300, 339):
        assert store.get_mask(frame, obj_id=2) is not None
        assert store.get_mask(frame, obj_id=1) is None
    reloaded = _store(tmp_path, chunk_size=8)
    assert reloaded.list_obj_ids() == [1, 2]
    got_100 = reloaded.get_mask(100, obj_id=2)
    assert got_100 is not None and np.array_equal(got_100, _mask(255))


def test_mask_store_ignores_malformed_index_refs(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.put_mask(0, _mask(255), obj_id=1)
    idx_path = store.masks_dir / "index.json"
    raw = json.loads(idx_path.read_text(encoding="utf-8"))
    raw["alpha_frames"] = [
        ["bad", 1],
        [None, 2],
        [True, 3],
        [1, -5],
        -1,
        [2, 4],
    ]
    raw["crop_alpha_frames"] = [[1, "oops"], [False, 0], [1, 7]]
    raw.setdefault("states", {})["1:-3"] = "ai"
    raw.setdefault("states_rle", {})["1"] = [[0, 0, "ai"], [-1, 2, "ai"], [True, 3, "locked"]]
    idx_path.write_text(json.dumps(raw), encoding="utf-8")

    reloaded = _store(tmp_path)
    assert reloaded.has_alpha(4, obj_id=2) is True
    assert reloaded.has_crop_alpha(7, obj_id=1) is True
    assert reloaded.get_key_flag(-3, obj_id=1) is None
