"""Out-of-process EdgeTAM tracker worker (M3-01..M3-05, docs/04 §2.2, D-03, D-04, E-M15).

Runs EdgeTAM FP32 at native 1024 internal resolution with ``offload_video_to_cpu=True``
under the 3.2 GB ``VramGuard``, streaming binary masks over shared memory and
supporting cooperative cancel while ``WorkerBase.run()`` handles ``shm.ack``.
"""

from __future__ import annotations

import contextlib
import math
import os
import statistics
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from stridit.core.errors import BadInputError, VmtError, exception_to_vmt_error
from stridit.core.ipc_schemas import (
    TrackOpenSegmentShmCmd,
    parse_obj_id,
    parse_obj_ids,
)
from stridit.core.ipc_schemas import (
    req_int as _req_int,
)
from stridit.core.models import verify_model_weights
from stridit.core.protocol import Message
from stridit.core.shm import FrameDescriptor, ShmChunkBuffer, ShmSenderChannel, open_shm_frame
from stridit.pipeline.mask_hygiene import clean_binary_mask_u8
from stridit.pipeline.memory_gate import PerObjectMemoryGate
from stridit.workers.base import WorkerBase
from stridit.workers.base import percentile as _percentile
from stridit.workers.vram_guard import TRACKER_ESTIMATE_BYTES, VramGuard


def _cv2_connected_components(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-OpenCV fallback for ``sam2.utils.misc.get_connected_components`` on Windows."""
    mask_np = mask.detach().to(torch.uint8).cpu().numpy()
    n, c, h, w = mask_np.shape
    labels_out = np.zeros((n, c, h, w), dtype=np.int32)
    counts_out = np.zeros((n, c, h, w), dtype=np.int32)
    for bi in range(n):
        for ci in range(c):
            num_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(
                mask_np[bi, ci], connectivity=8
            )
            labels_out[bi, ci] = lbl_map
            if num_lbl > 1:
                area_lut = np.zeros(num_lbl, dtype=np.int32)
                area_lut[1:] = stats[1:, cv2.CC_STAT_AREA]
                counts_out[bi, ci] = area_lut[lbl_map]
    return (
        torch.from_numpy(labels_out).to(device=mask.device),
        torch.from_numpy(counts_out).to(device=mask.device),
    )


def _ensure_sam2_perceiver_multiobj_fallback() -> None:
    """Patch ``PerceiverResampler.forward_2d`` for multi-object batches (Stage 3B).

    Upstream does ``latents_2d.unsqueeze(0).expand(B, -1, -1).view(-1, 1, C)``;
    with ``B > 1`` (two+ tracked objects) the expanded tensor is not viewable
    (RuntimeError in the memory encoder during propagation preflight, verified
    on C8). ``reshape`` materializes the same replication with identical
    semantics; single-object (B=1) behavior is unchanged.
    """
    try:
        from sam2.modeling.perceiver import PerceiverResampler, window_partition  # type: ignore[import-not-found]
    except ImportError:
        return
    if getattr(PerceiverResampler.forward_2d, "_vmt_reshape_patched", False):
        return

    def _forward_2d(self: Any, x: Any) -> Any:
        B, C, H, W = x.shape
        latents_2d = self.latents_2d.unsqueeze(0).expand(B, -1, -1).reshape(-1, 1, C)
        num_window = int(math.sqrt(self.num_latents_2d))
        window_size = H // num_window
        x_win = x.permute(0, 2, 3, 1)
        x_win = window_partition(x_win, window_size)
        x_win = x_win.flatten(1, 2)
        for layer in self.layers:
            latents_2d = layer(latents_2d, x_win)
        latents_2d = latents_2d.view(B, num_window, num_window, C).permute(0, 3, 1, 2)
        pos_2d = self.position_encoding(latents_2d)
        pos_2d = pos_2d.permute(0, 2, 3, 1).flatten(1, 2)
        latents_2d = latents_2d.permute(0, 2, 3, 1).flatten(1, 2)
        latents_2d = self.norm(latents_2d)
        return latents_2d, pos_2d

    _forward_2d._vmt_reshape_patched = True  # type: ignore[attr-defined]
    PerceiverResampler.forward_2d = _forward_2d


def _ensure_sam2_connected_components_fallback() -> None:
    """Patch ``sam2.utils.misc.get_connected_components`` when ``sam2._C`` is absent."""
    try:
        from sam2 import _C  # type: ignore[import-not-found] # noqa: F401
    except ImportError:
        from sam2.utils import misc as sam2_misc  # type: ignore[import-not-found]

        sam2_misc.get_connected_components = _cv2_connected_components


def _select_obj_channel(logits: Any, obj_ids: Any, obj_id: int) -> Any:
    """Pick ``obj_id``'s channel from EdgeTAM consolidated ``(N,H,W)`` logits.

    ``propagate_in_video``/``add_new_*`` yield ``(frame_idx, obj_ids, masks)``
    with one channel per tracked obj in ``obj_ids`` order (verified against
    installed sam2). Falls back to channel 0 when ordering is unavailable.
    """
    try:
        ids = [int(o) for o in obj_ids] if obj_ids is not None else []
    except (TypeError, ValueError):
        ids = []
    idx = ids.index(obj_id) if obj_id in ids else 0
    if hasattr(logits, "shape") and len(logits.shape) >= 3 and logits.shape[0] > idx:
        return logits[idx]
    return logits


def _logits_to_mask_and_max(
    logits: Any, expected_h: int, expected_w: int, *, channel: int = 0
) -> tuple[NDArray[np.uint8], float]:
    """Convert logits to a cleaned uint8 mask and max logit using a single D2H sync."""
    sel = logits[channel] if hasattr(logits, "shape") and len(logits.shape) >= 3 else logits
    has_elems = bool(hasattr(sel, "numel") and sel.numel() > 0)
    if has_elems:
        max_t = sel.max().detach().cpu()
        arr = (sel > 0.0).detach().cpu().numpy()
        max_logit = float(max_t.item())
    else:
        arr = (sel > 0.0).detach().cpu().numpy()
        max_logit = -1.0
    if arr.ndim == 3:
        arr = arr[0]
    mask_u8: NDArray[np.uint8] = np.ascontiguousarray(arr.astype(np.uint8) * np.uint8(255))
    if mask_u8.shape != (expected_h, expected_w):
        resized = cv2.resize(mask_u8, (expected_w, expected_h), interpolation=cv2.INTER_NEAREST)
        mask_u8 = np.ascontiguousarray(resized, dtype=np.uint8)
    return clean_binary_mask_u8(mask_u8), max_logit


def _logits_to_mask_u8(
    logits: Any, expected_h: int, expected_w: int, *, channel: int = 0
) -> NDArray[np.uint8]:
    mask_u8, _ = _logits_to_mask_and_max(logits, expected_h, expected_w, channel=channel)
    return mask_u8


# SAM2 ImageNet normalization applied to ``inference_state["images"]``: normalized CHW
# float tensors built as uint8/255 then (x - mean_c) / std_c per channel
# (sam2.utils.misc.load_video_frames_from_jpg_images defaults).
_SAM2_IMG_MEAN = (0.485, 0.456, 0.406)
_SAM2_IMG_STD = (0.229, 0.224, 0.225)


def _true_luma_mean(img_t: Any) -> float:
    """Mean luma on the 0..255 scale from a normalized SAM2 ``images`` CHW tensor.

    Un-normalizes with the exact SAM2 mean/std above, so a pure-black frame gives
    ~0.0 (the previous ``std * 100`` proxy gave ~13.3 for black, above the gate's
    4.0 black threshold, because per-channel offsets create nonzero overall std).
    Reduces spatially before un-normalizing (linearity of mean) to avoid a 12 MB
    per-frame temporary tensor allocation.
    """
    t = img_t.float()
    if t.ndim == 3 and t.shape[0] == 3:
        ch_means = t.mean(dim=(1, 2))
        mean = torch.tensor(_SAM2_IMG_MEAN, dtype=torch.float32, device=ch_means.device)
        std = torch.tensor(_SAM2_IMG_STD, dtype=torch.float32, device=ch_means.device)
        return float((ch_means * std + mean).mean().item()) * 255.0
    return float(t.mean().item()) * 255.0


def _evict_rejected_noncond_frame(inference_state: Any, frame_idx: int) -> None:
    """Evict a gate-rejected frame's non-conditioning memory entry from SAM2 state.

    Mirrors SAM2's own non-cond removal (``_clear_non_cond_mem_around_input`` pops
    ``output_dict`` and per-object non-cond stores; propagation preflight also
    discards the consolidated non-cond index): subsequent frames read memory from
    ``output_dict["non_cond_frame_outputs"]`` (sam2_base), so popping only the
    per-object slice leaves the poisoned entry in the memory bank. Conditioning
    frames are never evicted, and ``frames_already_tracked`` (indexing state, not
    memory) is intentionally kept.
    """
    if not isinstance(inference_state, dict):
        return
    consolidated = inference_state.get("consolidated_frame_inds")
    if isinstance(consolidated, dict):
        cond_inds = consolidated.get("cond_frame_outputs")
        if isinstance(cond_inds, (set, frozenset)) and frame_idx in cond_inds:
            return
    output_dict = inference_state.get("output_dict")
    if isinstance(output_dict, dict):
        non_cond = output_dict.get("non_cond_frame_outputs")
        if isinstance(non_cond, dict):
            non_cond.pop(frame_idx, None)
    per_obj = inference_state.get("output_dict_per_obj")
    if isinstance(per_obj, dict):
        for obj_dict in per_obj.values():
            if isinstance(obj_dict, dict):
                non_cond = obj_dict.get("non_cond_frame_outputs")
                if isinstance(non_cond, dict):
                    non_cond.pop(frame_idx, None)
    if isinstance(consolidated, dict):
        non_cond_inds = consolidated.get("non_cond_frame_outputs")
        if isinstance(non_cond_inds, set):
            non_cond_inds.discard(frame_idx)


def _sample_seed_anchors(
    seed_u8: NDArray[np.uint8],
    neg_points: list[tuple[float, float]],
    *,
    max_anchors: int = 3,
) -> list[tuple[float, float]]:
    """Sample well-spaced interior positive anchors inside ``seed_u8`` away from negative clicks."""
    fg = np.ascontiguousarray((seed_u8 > 127).astype(np.uint8))
    for nx, ny in neg_points:
        cv2.circle(fg, (int(round(nx)), int(round(ny))), 20, 0, -1)
    if int(np.count_nonzero(fg)) == 0:
        return []
    dist = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    anchors: list[tuple[float, float]] = []
    for _ in range(max_anchors):
        max_val = float(np.max(dist))
        if max_val < 2.0:
            break
        flat_idx = int(np.argmax(dist))
        ay, ax = divmod(flat_idx, dist.shape[1])
        anchors.append((float(ax), float(ay)))
        suppress_r = max(24, int(max_val * 1.5))
        cv2.circle(dist, (ax, ay), suppress_r, 0.0, -1)
    return anchors


@contextlib.contextmanager
def _offline_timm_backbone() -> Any:
    """Force ``pretrained=False`` in EdgeTAM's ``TimmBackbone`` so timm never hits HF Hub."""
    import sam2.modeling.backbones.timm as sam2_timm  # type: ignore[import-not-found]
    import timm
    import timm.models as timm_models

    orig_sam2 = sam2_timm.create_model
    orig_timm = timm.create_model
    orig_models = timm_models.create_model

    def _no_pretrained(*args: Any, **kwargs: Any) -> Any:
        kwargs["pretrained"] = False
        return orig_sam2(*args, **kwargs)

    sam2_timm.create_model = _no_pretrained
    timm.create_model = _no_pretrained
    timm_models.create_model = _no_pretrained
    try:
        yield
    finally:
        sam2_timm.create_model = orig_sam2
        timm.create_model = orig_timm
        timm_models.create_model = orig_models


class _LazyNormalizedFrames:
    """Memory-efficient uint8 frame store that normalizes 1 FP32 tensor on demand.

    Replaces a contiguous ``(N, 3, 1024, 1024)`` FP32 tensor (3.52 GiB for 300
    frames) with uint8 RGB24 proxy frames (791 MiB for 300 720p frames, 4.55x
    smaller) while matching SAM2/EdgeTAM's ``images[idx]`` / ``len(images)``
    interface and exact FP32 ImageNet normalization (D-04).
    """

    def __init__(self, count: int, h: int, w: int, img_size: int) -> None:
        self._frames: NDArray[np.uint8] = np.empty((count, h, w, 3), dtype=np.uint8)
        self._img_size = img_size
        mean = torch.tensor(_SAM2_IMG_MEAN, dtype=torch.float32)[:, None, None]
        std = torch.tensor(_SAM2_IMG_STD, dtype=torch.float32)[:, None, None]
        self._inv_std_255 = (1.0 / (255.0 * std)).contiguous()
        self._neg_mean_std = (-mean / std).contiguous()
        self.dtype = torch.float32

    def frame_luma_mean(self, idx: int) -> float:
        """Fast mean luma in ``[0, 255]`` from strided raw uint8 proxy frame."""
        return float(self._frames[idx][::4, ::4].mean())

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (int(self._frames.shape[0]), 3, self._img_size, self._img_size)

    def size(self, dim: int | None = None) -> tuple[int, int, int, int] | int:
        s = self.shape
        return s if dim is None else s[dim]

    def __len__(self) -> int:
        return int(self._frames.shape[0])

    def write_slice(self, offset: int, src: NDArray[np.uint8]) -> None:
        self._frames[offset : offset + int(src.shape[0])] = src

    def __getitem__(self, idx: int) -> torch.Tensor:
        rgb = self._frames[idx]
        if rgb.shape[0] != self._img_size or rgb.shape[1] != self._img_size:
            rgb_r = cv2.resize(
                rgb, (self._img_size, self._img_size), interpolation=cv2.INTER_LINEAR
            )
        else:
            rgb_r = rgb
        t = torch.from_numpy(np.ascontiguousarray(rgb_r)).permute(2, 0, 1).to(dtype=torch.float32)
        return t.mul_(self._inv_std_255).add_(self._neg_mean_std)

    def to(self, *_args: Any, **_kwargs: Any) -> _LazyNormalizedFrames:
        return self


@contextlib.contextmanager
def _inject_preloaded_frames(images: Any, h: int, w: int) -> Any:
    """Temporarily replace ``load_video_frames`` so ``init_state`` uses preloaded SHM frames."""
    patched: list[tuple[Any, Any]] = []
    try:
        import sam2.sam2_video_predictor as sam2_vp  # type: ignore[import-not-found]
    except ImportError:
        sam2_vp = None
    try:
        import sam2.utils.misc as sam2_misc  # type: ignore[import-not-found]
    except ImportError:
        sam2_misc = None

    def _return_preloaded(*_args: Any, **_kwargs: Any) -> tuple[Any, int, int]:
        return images, h, w

    if sam2_vp is not None and hasattr(sam2_vp, "load_video_frames"):
        patched.append((sam2_vp, sam2_vp.load_video_frames))
        sam2_vp.load_video_frames = _return_preloaded
    if sam2_misc is not None and hasattr(sam2_misc, "load_video_frames"):
        patched.append((sam2_misc, sam2_misc.load_video_frames))
        sam2_misc.load_video_frames = _return_preloaded
    try:
        yield
    finally:
        for mod, orig in patched:
            mod.load_video_frames = orig


class TrackerWorker(WorkerBase):
    """EdgeTAM FP32 video tracker worker (one GPU model at a time, D-07)."""

    role = "tracker"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._guard: VramGuard | None = None
        self._predictor: Any = None
        self._state: Any = None
        self._shm: ShmSenderChannel | None = None
        self._seg_start: int = 0
        self._seg_count: int = 0
        self._proxy_w: int = 0
        self._proxy_h: int = 0
        self._staging_images: _LazyNormalizedFrames | None = None
        self._staging_start: int = 0
        self._staging_total: int = 0
        self._staging_w: int = 0
        self._staging_h: int = 0

        self._cancel_event = threading.Event()
        self._prop_thread: threading.Thread | None = None

        self.register("track.load", self._handle_load)
        self.register("track.open_segment", self._handle_open_segment)
        self.register("track.open_segment_shm", self._handle_open_segment_shm)
        self.register("track.prompt", self._handle_prompt)
        self.register("track.propagate", self._handle_propagate)
        self.register("track.cancel", self._handle_cancel)
        self.register("track.reset", self._handle_reset)
        self.register("track.close_segment", self._handle_close_segment)
        self.register("track.unload", self._handle_unload)
        self.register("shm.ack", self._handle_shm_ack)
        self.register("track.test_oom", self._handle_test_oom)

    def _stop_propagation(self, timeout_s: float = 2.0) -> None:
        self._cancel_event.set()
        t = self._prop_thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout_s)
        self._prop_thread = None

    def _handle_load(self, msg: Message) -> dict[str, Any]:
        self._unload_all()
        raw_ckpt = msg.payload.get("ckpt")
        override = Path(raw_ckpt) if isinstance(raw_ckpt, str) and raw_ckpt.strip() else None
        ckpt_path = verify_model_weights("edgetam", override_path=override)
        os.environ["HF_HUB_OFFLINE"] = "1"

        raw_cap = msg.payload.get("vram_cap_gb")
        cap_gb = float(raw_cap) if isinstance(raw_cap, (int, float)) else None
        guard = VramGuard(cap_gb=cap_gb)
        guard.enforce_fp32()
        guard.pre_load_check(TRACKER_ESTIMATE_BYTES)

        _ensure_sam2_connected_components_fallback()
        _ensure_sam2_perceiver_multiobj_fallback()
        from hydra import initialize_config_module
        from hydra.core.global_hydra import GlobalHydra
        from sam2.build_sam import build_sam2_video_predictor  # type: ignore[import-not-found]

        GlobalHydra.instance().clear()
        initialize_config_module("sam2", version_base="1.2")

        with guard.guard_cuda_oom(), _offline_timm_backbone():
            try:
                predictor = build_sam2_video_predictor(
                    "configs/edgetam.yaml",
                    ckpt_path=str(ckpt_path),
                    device="cuda",
                    hydra_overrides_extra=["++model.fill_hole_area=32"],
                )
            except Exception:
                predictor = build_sam2_video_predictor(
                    "edgetam.yaml",
                    ckpt_path=str(ckpt_path),
                    device="cuda",
                    hydra_overrides_extra=["++model.fill_hole_area=32"],
                )

        raw_sid = msg.payload.get("session_id")
        sid = (
            raw_sid.strip()
            if isinstance(raw_sid, str) and raw_sid.strip()
            else uuid.uuid4().hex[:8]
        )
        self._guard = guard
        self._predictor = predictor
        self._shm = ShmSenderChannel(sid, self.role)

        snap = guard.query_snapshot()
        return {
            "vram_bytes": snap.torch_allocated_bytes,
            "nvml_used_bytes": snap.used_bytes,
        }

    def _handle_open_segment(self, msg: Message) -> dict[str, Any]:
        if self._predictor is None or self._guard is None:
            raise BadInputError("Tracker model is not loaded; call track.load first")
        self._stop_propagation()

        raw_dir = msg.payload.get("dir")
        if not isinstance(raw_dir, str) or not raw_dir.strip():
            raise BadInputError("'dir' must be a non-empty directory path")
        seg_dir = Path(raw_dir)
        if not seg_dir.is_dir():
            raise BadInputError(f"Segment directory does not exist: '{seg_dir}'")

        jpegs = sorted(seg_dir.glob("*.jpg"))
        if not jpegs:
            raise BadInputError(f"Segment directory has no JPEG frames: '{seg_dir}'")

        start = _req_int(msg.payload, "start")
        count = _req_int(msg.payload, "count")
        if start < 0 or count < 1 or count > len(jpegs):
            raise BadInputError(
                f"Invalid segment start={start}, count={count} (found {len(jpegs)} JPEGs)"
            )

        raw_bytes = jpegs[0].read_bytes()
        sample = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if sample is None:
            raise BadInputError(f"Failed to read first segment frame '{jpegs[0].name}'")
        h, w = int(sample.shape[0]), int(sample.shape[1])

        self._state = None
        self._guard.release_cache()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        with self._guard.guard_cuda_oom(), torch.inference_mode():
            state = self._predictor.init_state(
                video_path=str(seg_dir),
                offload_video_to_cpu=True,
            )

        self._state = state
        self._seg_start = start
        self._seg_count = count
        self._proxy_w = w
        self._proxy_h = h
        return {"start": start, "count": count, "w": w, "h": h}

    def _handle_open_segment_shm(self, msg: Message) -> dict[str, Any]:
        """Ingest proxy RGB24 frames from SHM into EdgeTAM without JPEG disk I/O."""
        if self._predictor is None or self._guard is None:
            raise BadInputError("Tracker model is not loaded; call track.load first")
        cmd = TrackOpenSegmentShmCmd.from_dict(msg.payload)
        img_size = int(getattr(self._predictor, "image_size", 1024))

        if cmd.frame_offset == 0:
            self._stop_propagation()
            self._state = None
            self._staging_images = None
            self._guard.release_cache()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            self._staging_images = _LazyNormalizedFrames(cmd.total_count, cmd.h, cmd.w, img_size)
            self._staging_start = cmd.start
            self._staging_total = cmd.total_count
            self._staging_w = cmd.w
            self._staging_h = cmd.h
        elif (
            self._staging_images is None
            or self._staging_total != cmd.total_count
            or self._staging_start != cmd.start
            or self._staging_w != cmd.w
            or self._staging_h != cmd.h
        ):
            raise BadInputError(
                "track.open_segment_shm batch does not match active staging segment"
            )

        assert self._staging_images is not None
        need_bytes = cmd.count * cmd.h * cmd.w * 3

        try:
            with ShmChunkBuffer(cmd.shm_name, create=False) as shm_buf:
                if need_bytes > shm_buf.nbytes:
                    raise BadInputError(
                        f"SHM buffer {cmd.shm_name!r} too small ({shm_buf.nbytes} < {need_bytes})"
                    )
                src_view = np.ndarray(
                    (cmd.count, cmd.h, cmd.w, 3), dtype=np.uint8, buffer=shm_buf.buf
                )
                self._staging_images.write_slice(cmd.frame_offset, src_view)
        except BaseException:
            self._staging_images = None
            raise

        if cmd.finalize:
            images = self._staging_images
            self._staging_images = None
            with (
                self._guard.guard_cuda_oom(),
                torch.inference_mode(),
                _inject_preloaded_frames(images, cmd.h, cmd.w),
            ):
                state = self._predictor.init_state(
                    video_path="<shm>",
                    offload_video_to_cpu=True,
                )
            self._state = state
            self._seg_start = cmd.start
            self._seg_count = cmd.total_count
            self._proxy_w = cmd.w
            self._proxy_h = cmd.h

        return {
            "start": cmd.start,
            "count": cmd.total_count,
            "w": cmd.w,
            "h": cmd.h,
            "finalized": cmd.finalize,
        }

    def _handle_prompt(self, msg: Message) -> dict[str, Any]:
        if (
            self._predictor is None
            or self._state is None
            or self._guard is None
            or self._shm is None
        ):
            raise BadInputError("Tracker segment is not open; call track.open_segment first")
        self._stop_propagation()

        global_frame = _req_int(msg.payload, "frame")
        local_idx = global_frame - self._seg_start
        if local_idx < 0 or local_idx >= self._seg_count:
            raise BadInputError(
                f"Prompt frame {global_frame} outside segment "
                f"[{self._seg_start}, {self._seg_start + self._seg_count - 1}]"
            )

        obj_id = parse_obj_id(msg.payload.get("obj_id", 1))

        t0 = time.perf_counter()
        if isinstance(self._state, dict) and self._state.get("tracking_has_started", False):
            # Legacy reset clears ALL objects; only safe for single-subject
            # state. With multiple subjects seeded, never wipe the others.
            state_obj_ids = self._state.get("obj_ids") or []
            if len(state_obj_ids) <= 1:
                self._predictor.reset_state(self._state)

        if bool(msg.payload.get("reset_frame_logits", False)) and isinstance(self._state, dict):
            temp_per_obj = self._state.get("temp_output_dict_per_obj")
            if isinstance(temp_per_obj, dict):
                id_map = self._state.get("obj_id_to_idx")
                obj_idx = id_map.get(obj_id) if isinstance(id_map, dict) else None
                scoped = temp_per_obj.get(obj_idx) if obj_idx is not None else None
                values = [scoped] if isinstance(scoped, dict) else list(temp_per_obj.values())
                for obj_temp in values:
                    if isinstance(obj_temp, dict):
                        for storage in obj_temp.values():
                            if isinstance(storage, dict):
                                storage.pop(local_idx, None)

        raw_mask = msg.payload.get("mask")
        raw_seed_mask = msg.payload.get("seed_mask")
        with self._guard.guard_cuda_oom(), torch.inference_mode():
            if isinstance(raw_mask, dict):
                in_desc = FrameDescriptor.from_dict(raw_mask)
                with open_shm_frame(in_desc) as raw_view:
                    mask_bool = (
                        np.frombuffer(raw_view, dtype=np.uint8).reshape((in_desc.h, in_desc.w))
                        > 127
                    ).copy()
                _fidx, ret_obj_ids, out_logits = self._predictor.add_new_mask(
                    inference_state=self._state,
                    frame_idx=local_idx,
                    obj_id=obj_id,
                    mask=mask_bool,
                )
            else:
                raw_points = msg.payload.get("points")
                raw_box = msg.payload.get("box")
                pts_arr: NDArray[np.float32] | None = None
                lbl_arr: NDArray[np.int32] | None = None
                box_arr: NDArray[np.float32] | None = None

                if isinstance(raw_points, list) and raw_points:
                    coords = [[float(pt["x"]), float(pt["y"])] for pt in raw_points]
                    labels = [int(pt["label"]) for pt in raw_points]
                    pts_arr = np.array(coords, dtype=np.float32)
                    lbl_arr = np.array(labels, dtype=np.int32)
                if isinstance(raw_box, list) and len(raw_box) == 4:
                    box_arr = np.array([float(v) for v in raw_box], dtype=np.float32)

                if pts_arr is None and box_arr is None:
                    raise BadInputError("track.prompt requires 'points', 'box', or 'mask'")

                # Seed SAM 2 / EdgeTAM with an existing tracked mask so correction points
                # refine prev_sam_mask_logits instead of resetting the frame from scratch.
                if isinstance(raw_seed_mask, dict):
                    seed_desc = FrameDescriptor.from_dict(raw_seed_mask)
                    with open_shm_frame(seed_desc) as seed_view:
                        seed_arr = (
                            np.frombuffer(seed_view, dtype=np.uint8)
                            .reshape((seed_desc.h, seed_desc.w))
                            .copy()
                        )
                    seed_bool = seed_arr > 127
                    self._predictor.add_new_mask(
                        inference_state=self._state,
                        frame_idx=local_idx,
                        obj_id=obj_id,
                        mask=seed_bool,
                    )
                    if box_arr is None and pts_arr is not None and lbl_arr is not None:
                        neg_pts = [
                            (float(pts_arr[i, 0]), float(pts_arr[i, 1]))
                            for i in range(len(lbl_arr))
                            if int(lbl_arr[i]) == 0
                        ]
                        anchors = _sample_seed_anchors(seed_arr, neg_pts, max_anchors=3)
                        if anchors:
                            a_pts = np.array(anchors, dtype=np.float32)
                            a_lbl = np.ones((len(anchors),), dtype=np.int32)
                            pts_arr = np.concatenate([a_pts, pts_arr], axis=0)
                            lbl_arr = np.concatenate([a_lbl, lbl_arr], axis=0)

                clear_old = bool(msg.payload.get("clear_old_points", True))
                _fidx, ret_obj_ids, out_logits = self._predictor.add_new_points_or_box(
                    inference_state=self._state,
                    frame_idx=local_idx,
                    obj_id=obj_id,
                    points=pts_arr,
                    labels=lbl_arr,
                    clear_old_points=clear_old,
                    normalize_coords=True,
                    box=box_arr,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        sel_logits = _select_obj_channel(out_logits, ret_obj_ids, obj_id)
        mask_u8 = _logits_to_mask_u8(sel_logits, self._proxy_h, self._proxy_w)
        desc = self._shm.send_frame(
            memoryview(np.ascontiguousarray(mask_u8)).cast("B"),
            w=self._proxy_w,
            h=self._proxy_h,
            fmt="gray8",
            timeout_sec=10.0,
        )
        return {
            "mask": desc.to_dict(),
            "frame": global_frame,
            "obj_id": obj_id,
            "area_px": int(np.count_nonzero(mask_u8)),
            "latency_ms": latency_ms,
        }

    def _handle_propagate(self, msg: Message) -> dict[str, Any]:
        if (
            self._predictor is None
            or self._state is None
            or self._guard is None
            or self._shm is None
        ):
            raise BadInputError("Tracker segment is not open")
        if self._prop_thread is not None and self._prop_thread.is_alive():
            raise BadInputError("Propagation is already running")

        from_global = _req_int(msg.payload, "from")
        to_global = _req_int(msg.payload, "to")
        direction = str(msg.payload.get("direction", "forward"))
        if direction not in ("forward", "backward", "both"):
            raise BadInputError(f"Invalid direction: {direction!r}")

        seg_end = self._seg_start + self._seg_count - 1
        if not (self._seg_start <= from_global <= seg_end) or not (
            self._seg_start <= to_global <= seg_end
        ):
            raise BadInputError(
                f"Propagation [{from_global}, {to_global}] outside segment "
                f"[{self._seg_start}, {seg_end}]"
            )

        req_obj_ids = parse_obj_ids(msg.payload.get("obj_ids"))
        self._cancel_event.clear()
        self._prop_thread = threading.Thread(
            target=self._run_propagation,
            args=(from_global, to_global, direction, req_obj_ids),
            name="vmt-track-propagate",
            daemon=True,
        )
        self._prop_thread.start()
        return {"started": True, "obj_ids": list(req_obj_ids)}

    def _run_propagation(
        self,
        from_global: int,
        to_global: int,
        direction: str,
        req_obj_ids: tuple[int, ...] = (),
    ) -> None:
        assert self._predictor is not None and self._state is not None
        assert self._guard is not None and self._shm is not None

        from_local = from_global - self._seg_start
        to_local = to_global - self._seg_start

        passes: list[tuple[int, int, bool]] = []
        if direction == "forward":
            passes.append((from_local, max(0, to_local - from_local), False))
        elif direction == "backward":
            passes.append((from_local, max(0, from_local - to_local), True))
        else:
            if to_local >= from_local:
                passes.append((from_local, to_local - from_local, False))
            if from_local > 0:
                passes.append((from_local, from_local, True))

        total_expected = sum(n + 1 for _, n, _ in passes)
        emitted_frames: set[int] = set()
        emitted_obj_ids: set[int] = set()
        frame_times_ms: list[float] = []
        gate = PerObjectMemoryGate()
        t_start = time.perf_counter()
        cancelled = False

        try:
            self._logger.info("Propagation thread started: passes=%s", passes)
            with self._guard.guard_cuda_oom(), torch.inference_mode():
                for start_idx, max_track, reverse in passes:
                    if self._cancel_event.is_set():
                        cancelled = True
                        break
                    t_prev = time.perf_counter()
                    for out_local, _obj_ids, out_logits in self._predictor.propagate_in_video(
                        self._state,
                        start_frame_idx=start_idx,
                        max_frame_num_to_track=max_track,
                        reverse=reverse,
                    ):
                        self._logger.debug("Propagated frame local=%d", int(out_local))
                        if self._cancel_event.is_set():
                            cancelled = True
                            break
                        dt_ms = (time.perf_counter() - t_prev) * 1000.0
                        t_prev = time.perf_counter()

                        global_idx = self._seg_start + int(out_local)
                        if global_idx in emitted_frames:
                            continue
                        emitted_frames.add(global_idx)
                        frame_times_ms.append(dt_ms)

                        # EdgeTAM native multi-obj: one logits channel per
                        # tracked obj in _obj_ids order. Emit one event per
                        # requested obj (all tracked when obj_ids omitted).
                        ret_ids = [int(o) for o in _obj_ids] if _obj_ids else [1]
                        emit_ids = (
                            [oid for oid in ret_ids if oid in req_obj_ids]
                            if req_obj_ids
                            else ret_ids
                        )
                        frame_luma: float | None = None
                        if isinstance(self._state, dict):
                            imgs = self._state.get("images")
                            if imgs is not None and 0 <= int(out_local) < len(imgs):
                                if hasattr(imgs, "frame_luma_mean"):
                                    frame_luma = float(imgs.frame_luma_mean(int(out_local)))
                                else:
                                    img_t = imgs[int(out_local)]
                                    frame_luma = _true_luma_mean(img_t)

                        frame_admits: list[bool] = []
                        per_obj: list[tuple[int, Any, int]] = []
                        for emit_oid in emit_ids:
                            sel = _select_obj_channel(out_logits, ret_ids, emit_oid)
                            m_u8, max_logit = _logits_to_mask_and_max(
                                sel, self._proxy_h, self._proxy_w
                            )
                            a_px = int(np.count_nonzero(m_u8))
                            # v0.3-B/3B: per-obj_id clean-room memory gating.
                            admit_oid, reason_oid = gate.should_admit(
                                emit_oid,
                                frame_luma_mean=frame_luma,
                                area_px=a_px,
                                max_logit=max_logit,
                            )
                            frame_admits.append(admit_oid)
                            per_obj.append((emit_oid, m_u8, a_px))
                            if not admit_oid:
                                self._logger.debug(
                                    "Memory gate rejected frame %d obj %d (%s)",
                                    global_idx,
                                    emit_oid,
                                    reason_oid,
                                )
                        # SAM2 memory is consolidated per frame: evict only
                        # when every emitted obj rejected (single-obj identical).
                        if frame_admits and not any(frame_admits) and isinstance(self._state, dict):
                            _evict_rejected_noncond_frame(self._state, int(out_local))
                        for emit_oid, m_u8, a_px in per_obj:
                            emitted_obj_ids.add(emit_oid)
                            desc = self._shm.send_frame(
                                memoryview(np.ascontiguousarray(m_u8)).cast("B"),
                                w=self._proxy_w,
                                h=self._proxy_h,
                                fmt="gray8",
                                timeout_sec=10.0,
                            )
                            self.emit_event(
                                "track.mask",
                                {
                                    "frame": global_idx,
                                    "obj_id": emit_oid,
                                    "mask": desc.to_dict(),
                                    "area_px": a_px,
                                },
                            )

                        done = len(emitted_frames)
                        elapsed = max(1e-6, time.perf_counter() - t_start)
                        eta_s = max(0.0, (elapsed / done) * max(0, total_expected - done))
                        self.emit_event(
                            "progress",
                            {
                                "job": "track",
                                "done": done,
                                "total": max(1, total_expected),
                                "eta_s": eta_s,
                                "stage_ms": {
                                    "decode": 0.0,
                                    "gpu": dt_ms,
                                    "post": 0.0,
                                    "encode": 0.0,
                                },
                            },
                        )
                    if cancelled:
                        break
        except VmtError as exc:
            self._logger.exception("Propagation failed (VmtError)")
            self.emit_event("track.error", {"code": exc.code.value, "detail": exc.detail})
            return
        except Exception as exc:
            self._logger.exception("Propagation failed")
            err = exception_to_vmt_error(exc)
            self.emit_event("track.error", {"code": err.code.value, "detail": err.detail})
            return

        snap = self._guard.query_snapshot()
        med_ms = statistics.median(frame_times_ms) if frame_times_ms else 0.0
        p95_ms = _percentile(frame_times_ms, 0.95)
        self.emit_event(
            "track.done",
            {
                "frames": len(emitted_frames),
                "obj_ids": sorted(emitted_obj_ids),
                "cancelled": cancelled,
                "med_ms": med_ms,
                "p95_ms": p95_ms,
                "peak_vram_bytes": snap.torch_peak_allocated_bytes,
                "nvml_used_bytes": snap.used_bytes,
            },
        )

    def _handle_cancel(self, _msg: Message) -> dict[str, Any]:
        self._stop_propagation(timeout_s=2.0)
        return {"cancelled": True}

    def _handle_reset(self, _msg: Message) -> dict[str, Any]:
        self._stop_propagation()
        if self._predictor is not None and self._state is not None:
            self._predictor.reset_state(self._state)
        return {}

    def _handle_close_segment(self, _msg: Message) -> dict[str, Any]:
        self._stop_propagation()
        self._state = None
        self._staging_images = None
        if self._guard is not None:
            self._guard.release_cache()
        return {}

    def _unload_all(self) -> None:
        self._stop_propagation()
        self._state = None
        self._staging_images = None
        self._predictor = None
        if self._guard is not None:
            self._guard.release_cache()
            self._guard = None
        if self._shm is not None:
            with contextlib.suppress(Exception):
                self._shm.close()
            self._shm = None

    def _handle_unload(self, _msg: Message) -> dict[str, Any]:
        self._unload_all()
        return {}

    def _handle_shm_ack(self, msg: Message) -> dict[str, Any]:
        raw_shm = msg.payload.get("shm")
        if not isinstance(raw_shm, str) or not raw_shm.strip():
            raise BadInputError("'shm' must be a non-empty string")
        acked = self._shm.ack(raw_shm) if self._shm is not None else False
        return {"shm": raw_shm, "acked": acked}

    def _handle_test_oom(self, msg: Message) -> dict[str, Any]:
        """Test hook for T-R02: request CUDA allocation beyond the 3.2 GB VRAM cap."""
        mb = _req_int(msg.payload, "mb")
        guard = self._guard if self._guard is not None else VramGuard()
        with guard.guard_cuda_oom():
            _ = torch.empty((mb * 1024 * 1024 // 4,), dtype=torch.float32, device="cuda")
        return {"allocated_mb": mb}

    def on_shutdown(self) -> None:
        self._unload_all()
