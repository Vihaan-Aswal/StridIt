"""Out-of-process MatAnyone 2 matting worker (M5-03, docs/04 §2.3, docs/06 §5, D-04, D-06, D-07).

Runs MatAnyone 2 strictly offline in FP32 on crop chunks under the 3.2 GB
``VramGuard``, supporting cooperative ``matte.cancel`` (<= 2 s) and
``matte.test_oom`` (T-R02).
"""

from __future__ import annotations

import inspect
import json
import math
import os
import queue
import statistics
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from vmt.core.errors import (
    BadInputError,
    ErrorCode,
    VmtError,
    exception_to_vmt_error,
)
from vmt.core.identity import CONFIG_FILENAME
from vmt.core.ipc_schemas import MatteLoadCmd, MatteRunChunkCmd, MatteRunChunkShmCmd
from vmt.core.models import verify_model_weights
from vmt.core.protocol import (
    Message,
    make_error,
    make_error_from_exception,
    make_result,
    read_message,
)
from vmt.core.shm import ShmChunkBuffer
from vmt.pipeline.matting import (
    DEFAULT_MATTING_BUDGET_MP,
    MAX_MATTING_PIXELS,
    MAX_MATTING_PIXELS_ULTRA,
)
from vmt.workers.base import WorkerBase
from vmt.workers.vram_guard import (
    MATTING_042_ESTIMATE_BYTES,
    MATTING_094_ESTIMATE_BYTES,
    MATTING_E_042_ESTIMATE_BYTES,
    MATTING_E_094_ESTIMATE_BYTES,
    MATTING_E_207_ESTIMATE_BYTES,
    VramGuard,
)

NVML_SAMPLE_EVERY = 16


def _req_int(payload: dict[str, Any], key: str) -> int:
    val = payload.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise BadInputError(f"'{key}' must be an integer")
    return val


def _req_str(payload: dict[str, Any], key: str) -> str:
    val = payload.get(key)
    if not isinstance(val, str) or not val.strip():
        raise BadInputError(f"'{key}' must be a non-empty string")
    return val


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(pct * len(ordered))) - 1))
    return ordered[idx]


class Matter(Protocol):
    """Pluggable matting backend interface (docs/06 §5)."""

    name: str
    budget_mp: float

    def vram_estimate_bytes(self, w: int, h: int) -> int: ...

    def load(self) -> None: ...

    def run_chunk(
        self,
        in_dir: str,
        first_mask_png: str,
        out_dir: str,
        count: int,
    ) -> None: ...

    def unload(self) -> None: ...


_DEFAULT_MATANYONE2_CFG: dict[str, Any] = {
    "cfg": {
        "amp": False,
        "chunk_size": -1,
        "flip_aug": False,
        "long_term": {
            "buffer_tokens": 2000,
            "count_usage": True,
            "max_mem_frames": 10,
            "max_num_tokens": 10000,
            "min_mem_frames": 5,
            "num_prototypes": 128,
        },
        "max_internal_size": -1,
        "max_mem_frames": 5,
        "mem_every": 5,
        "model": {
            "pretrained_resnet": False,
            "aux_loss": {
                "query": {"enabled": True, "weight": 0.01},
                "sensory": {"enabled": True, "weight": 0.01},
            },
            "embed_dim": 256,
            "key_dim": 64,
            "mask_decoder": {"up_dims": [256, 128, 128, 64, 16]},
            "mask_encoder": {"final_dim": 256, "type": "resnet18"},
            "object_summarizer": {
                "add_pe": True,
                "embed_dim": "${model.object_transformer.embed_dim}",
                "num_summaries": "${model.object_transformer.num_queries}",
            },
            "object_transformer": {
                "embed_dim": "${model.embed_dim}",
                "ff_dim": 2048,
                "num_blocks": 3,
                "num_heads": 8,
                "num_queries": 16,
                "pixel_self_attention": {"add_pe_to_qkv": [True, True, False]},
                "query_self_attention": {"add_pe_to_qkv": [True, True, False]},
                "read_from_memory": {"add_pe_to_qkv": [True, True, False]},
                "read_from_past": {"add_pe_to_qkv": [True, True, False]},
                "read_from_pixel": {
                    "add_pe_to_qkv": [True, True, False],
                    "input_add_pe": False,
                    "input_norm": False,
                },
                "read_from_query": {
                    "add_pe_to_qkv": [True, True, False],
                    "output_norm": False,
                },
            },
            "pixel_dim": 256,
            "pixel_encoder": {"ms_dims": [1024, 512, 256, 64, 3], "type": "resnet50"},
            "pixel_mean": [0.485, 0.456, 0.406],
            "pixel_pe_scale": 32,
            "pixel_pe_temperature": 128,
            "pixel_std": [0.229, 0.224, 0.225],
            "sensory_dim": 256,
            "value_dim": 256,
        },
        "output_dir": None,
        "save_all": True,
        "save_aux": False,
        "save_scores": False,
        "stagger_updates": 5,
        "top_k": 30,
        "use_all_masks": False,
        "use_long_term": False,
        "visualize": False,
    },
    "single_object": True,
}


class MatAnyone2Matter:
    """Offline FP32 MatAnyone 2 backend enforcing D-04, D-06, P-07, and NFR-M1."""

    name = "matanyone2"

    def __init__(
        self,
        *,
        budget_mp: float = DEFAULT_MATTING_BUDGET_MP,
        ckpt_override: Path | None = None,
        guard: VramGuard | None = None,
    ) -> None:
        self.budget_mp = float(budget_mp)
        self._ckpt_override = ckpt_override
        self._guard = guard if guard is not None else VramGuard()
        self._model: Any = None
        self.last_peak_nvml_bytes: int = 0

    def vram_estimate_bytes(self, w: int, h: int) -> int:
        if (w > 0 and h > 0 and w * h > 550_000) or self.budget_mp >= 0.8:
            return MATTING_094_ESTIMATE_BYTES
        return MATTING_042_ESTIMATE_BYTES

    def load(self) -> None:
        self.unload()
        ckpt_path = verify_model_weights("matanyone2", override_path=self._ckpt_override)
        snapshot_dir = ckpt_path.parent
        cfg_file = snapshot_dir / CONFIG_FILENAME
        if cfg_file.is_file():
            raw_cfg: dict[str, Any] = json.loads(cfg_file.read_text(encoding="utf-8"))
        else:
            raw_cfg = _DEFAULT_MATANYONE2_CFG

        # Strictly offline: never contact Hugging Face or PyTorch Hub (TORCH_HOME) at runtime.
        os.environ["HF_HUB_OFFLINE"] = "1"
        self._guard.enforce_fp32()
        self._guard.pre_load_check(self.vram_estimate_bytes(0, 0))

        from matanyone2 import MatAnyone2  # type: ignore[import-untyped]
        from omegaconf import OmegaConf
        from safetensors.torch import load_file

        cfg = OmegaConf.create(raw_cfg.get("cfg", _DEFAULT_MATANYONE2_CFG["cfg"]))
        cfg.model.pretrained_resnet = False
        single_object = bool(raw_cfg.get("single_object", True))

        with self._guard.guard_cuda_oom():
            model = MatAnyone2(cfg, single_object=single_object)
            state_dict = load_file(str(ckpt_path), device="cpu")
            model.load_state_dict(state_dict, strict=False)
            model = model.to("cuda").eval()
        self._model = model

    def run_chunk(
        self,
        in_dir: str,
        first_mask_png: str,
        out_dir: str,
        count: int,
        *,
        warmup: int = 2,
        cancel_event: threading.Event | None = None,
        on_frame: Callable[[int, int, float], None] | None = None,
    ) -> None:
        if self._model is None:
            raise BadInputError("Matting model is not loaded; call matte.load first")
        if count < 1:
            raise BadInputError(f"count must be >= 1, got {count}")

        in_path = Path(in_dir)
        if not in_path.is_dir():
            raise BadInputError(f"Input chunk directory does not exist: '{in_path}'")
        frame_paths = sorted(in_path.glob("*.jpg"))
        if not frame_paths:
            frame_paths = sorted(in_path.glob("*.png"))
        if len(frame_paths) < count:
            raise BadInputError(
                f"Expected at least {count} frames in '{in_path}', found {len(frame_paths)}"
            )

        mask_path = Path(first_mask_png)
        if not mask_path.is_file():
            raise BadInputError(f"First mask PNG does not exist: '{mask_path}'")
        mask_arr = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask_arr is None:
            raise BadInputError(f"Failed to read mask PNG: '{mask_path}'")

        sample = cv2.imread(str(frame_paths[0]))
        if sample is None:
            raise BadInputError(f"Failed to read first frame '{frame_paths[0].name}'")
        h, w = int(sample.shape[0]), int(sample.shape[1])
        if w * h > self._max_pixels_limit():
            raise BadInputError(
                f"Matting crop {w}x{h} ({w * h} px) exceeds D-06 limit "
                f"({self._max_pixels_limit()} px)"
            )

        if mask_arr.shape != (h, w):
            has_soft = bool(np.any((mask_arr > 0) & (mask_arr < 255)))
            interp = cv2.INTER_LINEAR if has_soft else cv2.INTER_NEAREST
            mask_arr = cv2.resize(mask_arr, (w, h), interpolation=interp)

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        def _read_disk_rgb(idx: int) -> NDArray[np.uint8]:
            bgr = cv2.imread(str(frame_paths[idx]))
            if bgr is None:
                raise BadInputError(f"Failed to read frame '{frame_paths[idx].name}'")
            return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)

        def _write_disk_alpha(idx: int, alpha_u8: NDArray[np.uint8]) -> None:
            if not cv2.imwrite(str(out_path / f"{idx:05d}.png"), alpha_u8):
                raise BadInputError(f"Failed to write alpha frame {idx:05d}.png")

        self._run_inference_loop(
            h=h,
            w=w,
            count=count,
            mask_arr=np.ascontiguousarray(mask_arr, dtype=np.uint8),
            read_rgb=_read_disk_rgb,
            write_alpha=_write_disk_alpha,
            warmup=warmup,
            cancel_event=cancel_event,
            on_frame=on_frame,
        )

    def run_chunk_shm(
        self,
        in_shm: str,
        seed_shm: str,
        out_shm: str,
        w: int,
        h: int,
        count: int,
        *,
        warmup: int = 2,
        cancel_event: threading.Event | None = None,
        on_frame: Callable[[int, int, float], None] | None = None,
    ) -> None:
        """Zero-disk FP32 matting directly from/to caller-owned SHM buffers (v0.2-B)."""
        if self._model is None:
            raise BadInputError("Matting model is not loaded; call matte.load first")
        if count < 1:
            raise BadInputError(f"count must be >= 1, got {count}")
        if w * h > self._max_pixels_limit():
            raise BadInputError(
                f"Matting crop {w}x{h} ({w * h} px) exceeds D-06 limit "
                f"({self._max_pixels_limit()} px)"
            )

        with (
            ShmChunkBuffer(in_shm, create=False) as in_buf,
            ShmChunkBuffer(seed_shm, create=False) as seed_buf,
            ShmChunkBuffer(out_shm, create=False) as out_buf,
        ):
            in_view: NDArray[np.uint8] = np.ndarray(
                (count, h, w, 3), dtype=np.uint8, buffer=in_buf.buf
            )
            seed_view: NDArray[np.uint8] = np.ndarray((h, w), dtype=np.uint8, buffer=seed_buf.buf)
            out_view: NDArray[np.uint8] = np.ndarray(
                (count, h, w), dtype=np.uint8, buffer=out_buf.buf
            )
            mask_arr = np.ascontiguousarray(seed_view, dtype=np.uint8)

            def _read_shm_rgb(idx: int) -> NDArray[np.uint8]:
                frame: NDArray[np.uint8] = in_view[idx]
                return frame

            def _write_shm_alpha(idx: int, alpha_u8: NDArray[np.uint8]) -> None:
                out_view[idx] = alpha_u8

            self._run_inference_loop(
                h=h,
                w=w,
                count=count,
                mask_arr=mask_arr,
                read_rgb=_read_shm_rgb,
                write_alpha=_write_shm_alpha,
                warmup=warmup,
                cancel_event=cancel_event,
                on_frame=on_frame,
            )

    def _max_pixels_limit(self) -> int:
        return MAX_MATTING_PIXELS

    def _create_inference_core(self) -> Any:
        from matanyone2 import InferenceCore

        return InferenceCore(self._model, cfg=self._model.cfg, device="cuda")

    def _run_inference_loop(
        self,
        *,
        h: int,
        w: int,
        count: int,
        mask_arr: NDArray[np.uint8],
        read_rgb: Callable[[int], NDArray[np.uint8]],
        write_alpha: Callable[[int, NDArray[np.uint8]], None],
        warmup: int = 2,
        cancel_event: threading.Event | None = None,
        on_frame: Callable[[int, int, float], None] | None = None,
    ) -> None:
        import torch

        cuda_ok = torch.cuda.is_available()
        if cuda_ok:
            torch.cuda.reset_peak_memory_stats()

        proc: Any = None
        peak_nvml = 0
        try:
            with (
                self._guard.guard_cuda_oom(),
                torch.inference_mode(),
                torch.amp.autocast(device_type="cuda", enabled=False),
            ):
                proc = self._create_inference_core()
                mask_t = torch.from_numpy(mask_arr.astype(np.float32)).to("cuda", non_blocking=True)
                host_in_u8 = torch.empty((h, w, 3), dtype=torch.uint8, pin_memory=cuda_ok)
                host_out_u8 = torch.empty((h, w), dtype=torch.uint8, pin_memory=cuda_ok)
                host_in_np = host_in_u8.numpy()
                host_out_np = host_out_u8.numpy()

                for idx in range(count):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    host_in_np[:] = read_rgb(idx)
                    frame_t = (
                        host_in_u8.to("cuda", non_blocking=True)
                        .permute(2, 0, 1)
                        .to(dtype=torch.float32)
                        .mul_(1.0 / 255.0)
                    )

                    t_f0 = time.perf_counter()
                    if idx == 0:
                        proc.step(frame_t, mask_t, objects=[1])
                        out = proc.step(frame_t, first_frame_pred=True)
                        for _ in range(max(0, warmup)):
                            if cancel_event is not None and cancel_event.is_set():
                                break
                            out = proc.step(frame_t, first_frame_pred=True)
                    else:
                        out = proc.step(frame_t)

                    if cancel_event is not None and cancel_event.is_set():
                        break

                    alpha_t = proc.output_prob_to_mask(out)
                    alpha_u8_gpu = alpha_t.mul(255.0).round_().clamp_(0, 255).to(torch.uint8)
                    host_out_u8.copy_(alpha_u8_gpu, non_blocking=False)
                    dt_ms = (time.perf_counter() - t_f0) * 1000.0

                    write_alpha(idx, host_out_np)

                    if idx == 0 or (idx + 1) % NVML_SAMPLE_EVERY == 0 or idx == count - 1:
                        nvml_now = self._guard.query_snapshot().used_bytes
                        if nvml_now > peak_nvml:
                            peak_nvml = nvml_now

                    if on_frame is not None:
                        on_frame(idx + 1, count, dt_ms)
        finally:
            if cuda_ok:
                torch.cuda.synchronize()
            self.last_peak_nvml_bytes = max(peak_nvml, self._guard.query_snapshot().used_bytes)
            del proc
            self._guard.release_cache()

    def unload(self) -> None:
        self._model = None
        self._guard.release_cache()


class MatAnyoneEMatter(MatAnyone2Matter):
    """Offline FP32 MatAnyone-E backend (default per CR-09, E-M44, up to 2.07 MP)."""

    name = "matanyone_e"

    def vram_estimate_bytes(self, w: int, h: int) -> int:
        px = w * h if (w > 0 and h > 0) else 0
        if px > 1_100_000 or self.budget_mp > 1.0:
            return MATTING_E_207_ESTIMATE_BYTES
        if px > 550_000 or self.budget_mp >= 0.8:
            return MATTING_E_094_ESTIMATE_BYTES
        return MATTING_E_042_ESTIMATE_BYTES

    def load(self) -> None:
        self.unload()
        ckpt_path = verify_model_weights("matanyone_e", override_path=self._ckpt_override)

        os.environ["HF_HUB_OFFLINE"] = "1"
        self._guard.enforce_fp32()
        self._guard.pre_load_check(self.vram_estimate_bytes(0, 0))

        import matanyone_e  # type: ignore[import-untyped]
        import torch
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        from matanyone_e.model.matanyone_e import MatAnyoneE  # type: ignore[import-untyped]
        from omegaconf import open_dict

        cfg_dir = str(Path(matanyone_e.__file__).resolve().parent / "config")
        GlobalHydra.instance().clear()
        with initialize_config_dir(version_base="1.3.2", config_dir=cfg_dir, job_name="vmt_me"):
            cfg = compose(config_name="eval_matanyone_config")
            with open_dict(cfg):
                cfg["weights"] = str(ckpt_path)
                cfg.model.pretrained_resnet = False

        with self._guard.guard_cuda_oom():
            model = MatAnyoneE(cfg, single_object=True).to("cuda").float().eval()
            weights = torch.load(str(ckpt_path), map_location="cuda")
            model.load_state_dict(weights, strict=True)
        self._model = model

    def _max_pixels_limit(self) -> int:
        return MAX_MATTING_PIXELS_ULTRA

    def _create_inference_core(self) -> Any:
        from matanyone_e.inference.inference_core import InferenceCore  # type: ignore[import-untyped]

        return InferenceCore(self._model, cfg=self._model.cfg)


MatterFactory = Callable[[float, Path | None, VramGuard], Matter]


def _default_matter_factory(
    budget_mp: float, ckpt_override: Path | None, guard: VramGuard
) -> Matter:
    return MatAnyoneEMatter(budget_mp=budget_mp, ckpt_override=ckpt_override, guard=guard)


class MattingWorker(WorkerBase):
    """MatAnyone 2 FP32 chunk matting worker (one GPU model at a time, D-07)."""

    role = "matting"

    def __init__(
        self,
        *,
        matter_factory: MatterFactory | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._matter_factory = (
            matter_factory if matter_factory is not None else _default_matter_factory
        )
        self._guard: VramGuard | None = None
        self._matter: Matter | None = None
        self._cancel_event = threading.Event()
        self._chunk_thread: threading.Thread | None = None
        self._chunk_running = threading.Event()

        self.register("matte.load", self._handle_load)
        self.register("matte.run_chunk", self._handle_run_chunk)
        self.register("matte.run_chunk_shm", self._handle_run_chunk_shm)
        self.register("matte.cancel", self._handle_cancel)
        self.register("matte.unload", self._handle_unload)
        self.register("matte.test_oom", self._handle_test_oom)

    def run(self) -> int:
        """Run IPC reader on a background thread so all CUDA matting runs on main thread."""
        self._logger.info("Worker %s started (pid=%d)", self.role, os.getpid())
        cmd_queue: queue.Queue[Message | None] = queue.Queue()

        def _reader() -> None:
            try:
                while not self._stop:
                    try:
                        msg = read_message(self._stdin)
                    except BadInputError as exc:
                        self._logger.warning("Malformed IPC message: %s", exc.detail)
                        self.send(make_error_from_exception("sys.protocol", None, exc))
                        break
                    if msg is None:
                        self._logger.info("stdin closed; exiting worker %s cleanly", self.role)
                        self._cancel_event.set()
                        break

                    if msg.name == "matte.cancel":
                        self._cancel_event.set()
                        self.send(make_result(msg.name, msg.id, {"cancelled": True}))
                        continue
                    if msg.name == "sys.heartbeat":
                        self.send(make_result(msg.name, msg.id, {"ok": True, "pid": os.getpid()}))
                        continue
                    if msg.name == "sys.shutdown":
                        self._cancel_event.set()
                        self._stop = True
                        self.send(make_result(msg.name, msg.id, {"ok": True}))
                        break
                    cmd_queue.put(msg)
            finally:
                cmd_queue.put(None)

        reader_thread = threading.Thread(target=_reader, name="vmt-matte-stdin", daemon=True)
        reader_thread.start()

        try:
            while True:
                msg = cmd_queue.get()
                if msg is None:
                    break
                handler = self._handlers.get(msg.name)
                if handler is None:
                    self.send(
                        make_error(
                            msg.name,
                            msg.id,
                            ErrorCode.E_BAD_INPUT,
                            f"Unknown command: {msg.name}",
                        )
                    )
                    continue

                if msg.name == "matte.run_chunk":
                    try:
                        in_dir, first_mask_png, out_dir, count, warmup = self._validate_run_chunk(
                            msg
                        )
                    except VmtError as exc:
                        self.send(make_error_from_exception(msg.name, msg.id, exc))
                        continue
                    except Exception as exc:
                        self._logger.exception("Unhandled error in %s", msg.name)
                        self.send(
                            make_error_from_exception(msg.name, msg.id, exception_to_vmt_error(exc))
                        )
                        continue
                    self.send(
                        make_result(
                            msg.name,
                            msg.id,
                            {"started": True, "out_dir": out_dir, "count": count},
                        )
                    )
                    self._run_chunk_sync(in_dir, first_mask_png, out_dir, count, warmup)
                    continue

                if msg.name == "matte.run_chunk_shm":
                    try:
                        shm_cmd = self._validate_run_chunk_shm(msg)
                    except VmtError as exc:
                        self.send(make_error_from_exception(msg.name, msg.id, exc))
                        continue
                    except Exception as exc:
                        self._logger.exception("Unhandled error in %s", msg.name)
                        self.send(
                            make_error_from_exception(msg.name, msg.id, exception_to_vmt_error(exc))
                        )
                        continue
                    self.send(
                        make_result(
                            msg.name,
                            msg.id,
                            {"started": True, "out_shm": shm_cmd.out_shm, "count": shm_cmd.count},
                        )
                    )
                    self._run_chunk_shm_sync(shm_cmd)
                    continue

                try:
                    result_payload = handler(msg)
                except VmtError as exc:
                    self.send(make_error_from_exception(msg.name, msg.id, exc))
                except Exception as exc:
                    self._logger.exception("Unhandled error in %s", msg.name)
                    self.send(
                        make_error_from_exception(msg.name, msg.id, exception_to_vmt_error(exc))
                    )
                else:
                    self.send(make_result(msg.name, msg.id, result_payload))
        finally:
            self.on_shutdown()
            self._logger.info("Worker %s stopped", self.role)
        return 0

    def _stop_chunk(self, timeout_s: float = 2.0) -> None:
        self._cancel_event.set()
        t = self._chunk_thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout_s)
        self._chunk_thread = None

    def _handle_load(self, msg: Message) -> dict[str, Any]:
        self._unload_all()
        cmd = MatteLoadCmd.from_dict(msg.payload)
        cap_gb = cmd.vram_cap_gb if "vram_cap_gb" in msg.payload else None
        ckpt_override = Path(cmd.ckpt) if cmd.ckpt is not None and cmd.ckpt.strip() else None

        guard = VramGuard(cap_gb=cap_gb)
        if self._matter_factory is _default_matter_factory:
            if cmd.engine == "matanyone2":
                matter: Matter = MatAnyone2Matter(
                    budget_mp=min(cmd.budget_mp, 0.94),
                    ckpt_override=ckpt_override,
                    guard=guard,
                )
            else:
                matter = MatAnyoneEMatter(
                    budget_mp=cmd.budget_mp,
                    ckpt_override=ckpt_override,
                    guard=guard,
                )
        else:
            matter = self._matter_factory(cmd.budget_mp, ckpt_override, guard)
        matter.load()

        self._guard = guard
        self._matter = matter
        snap = guard.query_snapshot()
        return {
            "vram_bytes": snap.torch_allocated_bytes,
            "nvml_used_bytes": snap.used_bytes,
        }

    def _validate_run_chunk(self, msg: Message) -> tuple[str, str, str, int, int]:
        if self._matter is None or self._guard is None:
            raise BadInputError("Matting model is not loaded; call matte.load first")
        if self._chunk_running.is_set() or (
            self._chunk_thread is not None and self._chunk_thread.is_alive()
        ):
            raise BadInputError("Matting chunk is already running")

        cmd = MatteRunChunkCmd.from_dict(msg.payload)
        return cmd.in_dir, cmd.first_mask_png, cmd.out_dir, cmd.count, cmd.warmup

    def _validate_run_chunk_shm(self, msg: Message) -> MatteRunChunkShmCmd:
        if self._matter is None or self._guard is None:
            raise BadInputError("Matting model is not loaded; call matte.load first")
        if self._chunk_running.is_set() or (
            self._chunk_thread is not None and self._chunk_thread.is_alive()
        ):
            raise BadInputError("Matting chunk is already running")
        return MatteRunChunkShmCmd.from_dict(msg.payload)

    def _handle_run_chunk_shm(self, msg: Message) -> dict[str, Any]:
        cmd = self._validate_run_chunk_shm(msg)
        self._cancel_event.clear()
        self._chunk_thread = threading.Thread(
            target=self._run_chunk_shm_sync,
            args=(cmd,),
            name="vmt-matte-chunk-shm",
            daemon=True,
        )
        self._chunk_thread.start()
        return {"started": True, "out_shm": cmd.out_shm, "count": cmd.count}

    def _run_chunk_shm_sync(self, cmd: MatteRunChunkShmCmd) -> None:
        assert self._matter is not None and self._guard is not None
        self._cancel_event.clear()
        self._chunk_running.set()
        frame_times_ms: list[float] = []
        t_start = time.perf_counter()

        def _on_frame(done: int, total: int, gpu_ms: float) -> None:
            frame_times_ms.append(gpu_ms)
            elapsed = max(1e-6, time.perf_counter() - t_start)
            eta_s = max(0.0, (elapsed / done) * max(0, total - done))
            self.emit_event(
                "progress",
                {
                    "job": "matte",
                    "done": done,
                    "total": total,
                    "eta_s": eta_s,
                    "stage_ms": {
                        "decode": 0.0,
                        "gpu": gpu_ms,
                        "post": 0.0,
                        "encode": 0.0,
                    },
                },
            )

        try:
            run_shm = getattr(self._matter, "run_chunk_shm", None)
            if not callable(run_shm):
                raise BadInputError("Active matting backend does not support SHM streaming")
            run_shm(
                cmd.in_shm,
                cmd.seed_shm,
                cmd.out_shm,
                cmd.w,
                cmd.h,
                cmd.count,
                warmup=cmd.warmup,
                cancel_event=self._cancel_event,
                on_frame=_on_frame,
            )
        except VmtError as exc:
            self.emit_event("matte.error", {"code": exc.code.value, "detail": exc.detail})
            return
        except Exception as exc:
            err = exception_to_vmt_error(exc)
            self.emit_event("matte.error", {"code": err.code.value, "detail": err.detail})
            return
        finally:
            self._chunk_running.clear()

        snap = self._guard.query_snapshot()
        peak_nvml = getattr(self._matter, "last_peak_nvml_bytes", 0)
        nvml_used = max(snap.used_bytes, int(peak_nvml) if isinstance(peak_nvml, int) else 0)
        med_ms = statistics.median(frame_times_ms) if frame_times_ms else 0.0
        p95_ms = _percentile(frame_times_ms, 0.95)
        self.emit_event(
            "matte.done",
            {
                "out_shm": cmd.out_shm,
                "count": len(frame_times_ms) if frame_times_ms else cmd.count,
                "cancelled": self._cancel_event.is_set(),
                "med_ms": med_ms,
                "p95_ms": p95_ms,
                "peak_vram_bytes": snap.torch_peak_allocated_bytes,
                "nvml_used_bytes": nvml_used,
            },
        )

    def _handle_run_chunk(self, msg: Message) -> dict[str, Any]:
        in_dir, first_mask_png, out_dir, count, warmup = self._validate_run_chunk(msg)
        self._cancel_event.clear()
        self._chunk_thread = threading.Thread(
            target=self._run_chunk_sync,
            args=(in_dir, first_mask_png, out_dir, count, warmup),
            name="vmt-matte-chunk",
            daemon=True,
        )
        self._chunk_thread.start()
        return {"started": True, "out_dir": out_dir, "count": count}

    def _run_chunk_sync(
        self,
        in_dir: str,
        first_mask_png: str,
        out_dir: str,
        count: int,
        warmup: int,
    ) -> None:
        assert self._matter is not None and self._guard is not None
        self._cancel_event.clear()
        self._chunk_running.set()
        frame_times_ms: list[float] = []
        t_start = time.perf_counter()

        def _on_frame(done: int, total: int, gpu_ms: float) -> None:
            frame_times_ms.append(gpu_ms)
            elapsed = max(1e-6, time.perf_counter() - t_start)
            eta_s = max(0.0, (elapsed / done) * max(0, total - done))
            self.emit_event(
                "progress",
                {
                    "job": "matte",
                    "done": done,
                    "total": total,
                    "eta_s": eta_s,
                    "stage_ms": {
                        "decode": 0.0,
                        "gpu": gpu_ms,
                        "post": 0.0,
                        "encode": 0.0,
                    },
                },
            )

        try:
            sig = inspect.signature(self._matter.run_chunk)
            kwargs: dict[str, Any] = {}
            if "warmup" in sig.parameters:
                kwargs["warmup"] = warmup
            if "cancel_event" in sig.parameters:
                kwargs["cancel_event"] = self._cancel_event
            if "on_frame" in sig.parameters:
                kwargs["on_frame"] = _on_frame
            self._matter.run_chunk(in_dir, first_mask_png, out_dir, count, **kwargs)
        except VmtError as exc:
            self.emit_event("matte.error", {"code": exc.code.value, "detail": exc.detail})
            return
        except Exception as exc:
            err = exception_to_vmt_error(exc)
            self.emit_event("matte.error", {"code": err.code.value, "detail": err.detail})
            return
        finally:
            self._chunk_running.clear()

        snap = self._guard.query_snapshot()
        peak_nvml = getattr(self._matter, "last_peak_nvml_bytes", 0)
        nvml_used = max(snap.used_bytes, int(peak_nvml) if isinstance(peak_nvml, int) else 0)
        med_ms = statistics.median(frame_times_ms) if frame_times_ms else 0.0
        p95_ms = _percentile(frame_times_ms, 0.95)
        self.emit_event(
            "matte.done",
            {
                "out_dir": out_dir,
                "count": len(frame_times_ms) if frame_times_ms else count,
                "cancelled": self._cancel_event.is_set(),
                "med_ms": med_ms,
                "p95_ms": p95_ms,
                "peak_vram_bytes": snap.torch_peak_allocated_bytes,
                "nvml_used_bytes": nvml_used,
            },
        )

    def _handle_cancel(self, _msg: Message) -> dict[str, Any]:
        self._stop_chunk(timeout_s=2.0)
        return {"cancelled": True}

    def _unload_all(self) -> None:
        self._stop_chunk(timeout_s=2.0)
        if self._matter is not None:
            self._matter.unload()
            self._matter = None
        if self._guard is not None:
            self._guard.release_cache()
            self._guard = None

    def _handle_unload(self, _msg: Message) -> dict[str, Any]:
        self._unload_all()
        return {}

    def _handle_test_oom(self, msg: Message) -> dict[str, Any]:
        """Test hook for T-R02: request CUDA allocation beyond the 3.2 GB VRAM cap."""
        import torch

        mb = _req_int(msg.payload, "mb")
        guard = self._guard if self._guard is not None else VramGuard()
        with guard.guard_cuda_oom():
            _ = torch.empty((mb * 1024 * 1024 // 4,), dtype=torch.float32, device="cuda")
        return {"allocated_mb": mb}

    def on_shutdown(self) -> None:
        self._unload_all()
