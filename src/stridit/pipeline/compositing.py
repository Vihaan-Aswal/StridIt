"""Foreground color decontamination, non-destructive edge finishing, and alpha-mode math (v0.3-A).

Clean-room NumPy/OpenCV implementation:
- 2-pass blur-fusion foreground estimation (inspired by Forte ICIP 2021) inside the subject CropBox
  (CPU-only, zero extra VRAM).
- Non-destructive Feather, Choke (erode/dilate), and Matte Gamma in float32 (for 16-bit PNG /
  export) and fast uint8 + 256-entry LUT (for < 2 ms 720p viewer preview).
- Straight vs. Premultiplied RGBA composition with strict ordering (de-fringe on un-multiplied
  RGB first, premultiply only at the final step).
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from stridit.core.errors import BadInputError

AlphaMode = Literal["straight", "premultiplied"]
LayerScope = Literal["active", "combined", "separate"]
LAYER_SCOPES: tuple[LayerScope, ...] = ("active", "combined", "separate")


def validate_layer_scope(scope: str) -> LayerScope:
    """Return ``scope`` when valid, else raise ``BadInputError`` (Stage 3B)."""
    if scope not in LAYER_SCOPES:
        raise BadInputError(f"layer_scope must be one of {LAYER_SCOPES}, got {scope!r}")
    return scope


def combine_alphas(
    alphas: Iterable[NDArray[np.uint8] | None],
) -> NDArray[np.uint8] | None:
    """Per-pixel ``np.maximum`` (screen-union) of per-layer alphas; ``None`` if all empty."""
    combined: NDArray[np.uint8] | None = None
    for alpha in alphas:
        if alpha is None:
            continue
        if combined is None:
            combined = np.ascontiguousarray(alpha, dtype=np.uint8).copy()
        else:
            np.maximum(combined, alpha, out=combined)
    return combined


_SLUG_RE = re.compile(r"[^a-z0-9]+")
_SLUG_MAX = 40
_WINDOWS_RESERVED_SLUGS = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)


def sanitize_layer_slug(name: str, obj_id: int) -> str:
    """Filesystem-safe layer slug for separate exports: ``<stem>_<slug>.<ext>``."""
    slug = _SLUG_RE.sub("_", str(name).strip().lower()).strip("_")
    slug = re.sub(r"_+", "_", slug)[:_SLUG_MAX].strip("_")
    if not slug:
        return f"subject{obj_id}"
    if slug in _WINDOWS_RESERVED_SLUGS:
        return f"layer_{slug}"
    return slug


def separate_output_paths(
    dest: Path,
    layers: Iterable[tuple[int, str]] | Mapping[int, str],
    *,
    is_sequence: bool = False,
    existing: Iterable[Path] = (),
) -> list[Path]:
    """Per-visible-layer destinations with slug sanitization + collision dedup.

    File dest ``clip.mov`` -> ``clip_<slug>.mov``; sequence dest folder
    ``clip_matte`` -> sibling folder ``clip_matte_<slug>``. Duplicate slugs
    (or names already in ``existing``) gain ``_obj<id>`` then ``_2``/``_3``…
    suffixes. Paths only — atomic ``.partial`` writes happen in ExportSession.
    """
    items = list(layers.items()) if isinstance(layers, Mapping) else list(layers)
    taken: set[str] = {str(p).lower() for p in existing}
    out: list[Path] = []
    for obj_id, name in items:
        slug = sanitize_layer_slug(name, obj_id)
        if is_sequence:
            candidate = dest.with_name(f"{dest.name}_{slug}")
        elif dest.suffix:
            candidate = dest.with_name(f"{dest.stem}_{slug}{dest.suffix}")
        else:
            candidate = dest.with_name(f"{dest.name}_{slug}")
        if str(candidate).lower() in taken:
            with_obj = (
                dest.with_name(f"{dest.name}_{slug}_obj{obj_id}")
                if is_sequence or not dest.suffix
                else dest.with_name(f"{dest.stem}_{slug}_obj{obj_id}{dest.suffix}")
            )
            candidate = with_obj
        base_name = candidate.name
        base_stem = candidate.stem
        base_suffix = candidate.suffix
        counter = 2
        while str(candidate).lower() in taken:
            if is_sequence or not base_suffix:
                candidate = dest.with_name(f"{base_name}_{counter}")
            else:
                candidate = dest.with_name(f"{base_stem}_{counter}{base_suffix}")
            counter += 1
        taken.add(str(candidate).lower())
        out.append(candidate)
    return out


EDGE_FEATHER_MIN = 0.0
EDGE_FEATHER_MAX = 20.0
EDGE_CHOKE_MIN = -10.0
EDGE_CHOKE_MAX = 10.0
MATTE_GAMMA_MIN = 0.25
MATTE_GAMMA_MAX = 4.0


@dataclass(frozen=True)
class EdgeSettings:
    """Non-destructive edge-finishing & foreground-decontamination parameters."""

    feather_px: float = 0.0
    choke_px: float = 0.0
    matte_gamma: float = 1.0
    defringe_enabled: bool = False

    @property
    def is_alpha_identity(self) -> bool:
        return (
            self.feather_px <= 1e-4
            and abs(self.choke_px) <= 1e-4
            and abs(self.matte_gamma - 1.0) <= 1e-4
        )

    @property
    def is_identity(self) -> bool:
        return self.is_alpha_identity and not self.defringe_enabled

    def scaled(self, scale: float) -> EdgeSettings:
        """Scale pixel radii proportionally from proxy resolution to full export resolution."""
        s = max(0.0, float(scale))
        return EdgeSettings(
            feather_px=self.feather_px * s,
            choke_px=self.choke_px * s,
            matte_gamma=self.matte_gamma,
            defringe_enabled=self.defringe_enabled,
        )


@functools.lru_cache(maxsize=128)
def _gamma_lut(gamma_q: int) -> NDArray[np.uint8]:
    """Return a 256-entry uint8 LUT for ``gamma = gamma_q / 100.0``."""
    gamma = max(MATTE_GAMMA_MIN, min(MATTE_GAMMA_MAX, gamma_q / 100.0))
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    y = np.power(x, 1.0 / gamma)
    return np.clip(np.round(y * 255.0), 0.0, 255.0).astype(np.uint8)


@functools.lru_cache(maxsize=64)
def _morph_kernel_cached(r: int) -> NDArray[np.uint8]:
    k = 2 * r + 1
    return np.asarray(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), dtype=np.uint8)


def _morph_kernel(radius_px: float) -> NDArray[np.uint8]:
    return _morph_kernel_cached(max(1, int(round(abs(radius_px)))))


def apply_edge_finishing_f32(
    alpha_u8: NDArray[np.uint8],
    *,
    feather_px: float = 0.0,
    choke_px: float = 0.0,
    gamma: float = 1.0,
) -> NDArray[np.float32]:
    """Apply Choke -> Feather -> Gamma in float32, returning ``[0.0, 1.0]`` ``(H, W)``."""
    src_u8 = alpha_u8
    do_choke = abs(choke_px) > 1e-4
    do_feather = feather_px > 1e-4
    do_gamma = abs(gamma - 1.0) > 1e-4
    if not do_choke and not do_feather and not do_gamma:
        if src_u8.dtype == np.float32:
            return np.ascontiguousarray(np.clip(src_u8, 0.0, 1.0), dtype=np.float32)
        return np.ascontiguousarray(src_u8.astype(np.float32) * (1.0 / 255.0), dtype=np.float32)

    if src_u8.dtype == np.uint8 and do_choke:
        kernel = _morph_kernel(choke_px)
        src_u8 = np.asarray(
            cv2.dilate(src_u8, kernel) if choke_px > 0.0 else cv2.erode(src_u8, kernel),
            dtype=np.uint8,
        )
        do_choke = False

    h, w = src_u8.shape[:2]
    sigma = max(0.1, float(feather_px) * 0.5) if do_feather else 0.0
    pad = (int(round(abs(choke_px))) if do_choke else 0) + (
        int(np.ceil(3.0 * sigma)) + 2 if do_feather else 0
    )
    use_roi = False
    x0, y0, x1, y1 = 0, 0, w, h
    if src_u8.dtype == np.uint8 and h > 32 and w > 32 and not do_choke:
        bx, by, bw, bh = cv2.boundingRect(src_u8)
        if bw == 0 or bh == 0:
            return np.zeros((h, w), dtype=np.float32)
        rx0 = max(0, bx - pad)
        ry0 = max(0, by - pad)
        rx1 = min(w, bx + bw + pad)
        ry1 = min(h, by + bh + pad)
        if (rx1 - rx0) * (ry1 - ry0) < int(0.85 * h * w):
            x0, y0, x1, y1 = rx0, ry0, rx1, ry1
            use_roi = True

    work = src_u8[y0:y1, x0:x1] if use_roi else src_u8
    out = work.astype(np.float32) * (1.0 / 255.0)
    if do_choke:
        kernel = _morph_kernel(choke_px)
        out = np.asarray(
            cv2.dilate(out, kernel) if choke_px > 0.0 else cv2.erode(out, kernel),
            dtype=np.float32,
        )
    if do_feather:
        out = np.asarray(
            cv2.GaussianBlur(out, (0, 0), sigmaX=sigma, sigmaY=sigma), dtype=np.float32
        )
    if do_gamma:
        g = max(MATTE_GAMMA_MIN, min(MATTE_GAMMA_MAX, float(gamma)))
        inv_g = 1.0 / g
        np.clip(out, 0.0, 1.0, out=out)
        mid = (out > 0.0) & (out < 1.0)
        if np.any(mid):
            out[mid] = np.power(out[mid], inv_g, dtype=np.float32)
    else:
        np.clip(out, 0.0, 1.0, out=out)

    if use_roi:
        full = np.zeros((h, w), dtype=np.float32)
        full[y0:y1, x0:x1] = out
        return full
    return np.ascontiguousarray(out, dtype=np.float32)


def apply_edge_finishing_u8(
    alpha_u8: NDArray[np.uint8],
    *,
    feather_px: float = 0.0,
    choke_px: float = 0.0,
    gamma: float = 1.0,
) -> NDArray[np.uint8]:
    """Fast uint8 edge finishing for real-time 720p viewer preview (< 2 ms p95)."""
    if feather_px <= 1e-4 and abs(choke_px) <= 1e-4 and abs(gamma - 1.0) <= 1e-4:
        return alpha_u8
    out = alpha_u8
    if abs(choke_px) > 1e-4:
        kernel = _morph_kernel(choke_px)
        if choke_px > 0.0:
            out = np.asarray(cv2.dilate(out, kernel), dtype=np.uint8)
        else:
            out = np.asarray(cv2.erode(out, kernel), dtype=np.uint8)
    if feather_px > 1e-4:
        sigma = max(0.1, float(feather_px) * 0.5)
        out = np.asarray(cv2.GaussianBlur(out, (0, 0), sigmaX=sigma, sigmaY=sigma), dtype=np.uint8)
    if abs(gamma - 1.0) > 1e-4:
        lut = _gamma_lut(int(round(gamma * 100.0)))
        out = np.asarray(cv2.LUT(out, lut), dtype=np.uint8)
    return np.ascontiguousarray(out, dtype=np.uint8)


def apply_edge_finishing_u16(
    alpha_u8: NDArray[np.uint8],
    *,
    feather_px: float = 0.0,
    choke_px: float = 0.0,
    gamma: float = 1.0,
) -> NDArray[np.uint16]:
    """Apply float32 edge finishing and quantize smoothly to 16-bit ``uint16`` (0..65535)."""
    a_f32 = apply_edge_finishing_f32(
        alpha_u8, feather_px=feather_px, choke_px=choke_px, gamma=gamma
    )
    return np.ascontiguousarray(np.round(a_f32 * 65535.0), dtype=np.uint16)


_SRGB_U8_STEPS = np.arange(256, dtype=np.float32) * (1.0 / 255.0)
_SRGB_U8_TO_LINEAR_LUT: NDArray[np.float32] = np.ascontiguousarray(
    np.clip(
        np.where(
            _SRGB_U8_STEPS <= 0.04045,
            _SRGB_U8_STEPS / 12.92,
            np.power((_SRGB_U8_STEPS + 0.055) / 1.055, 2.4),
        ),
        0.0,
        1.0,
    ),
    dtype=np.float32,
)


def srgb_to_linear_f32(rgb: NDArray[Any]) -> NDArray[np.float32]:
    """Convert sRGB values to linear-light float32 in ``[0.0, 1.0]`` (exact EOTF).

    Accepts ``uint8`` arrays (values divided by 255) or float arrays (assumed
    sRGB-encoded ``0..1``, clamped to ``0..1`` first). Piecewise sRGB EOTF:
    ``c / 12.92`` for ``c <= 0.04045`` else ``((c + 0.055) / 1.055) ** 2.4``.
    Output shape matches input; alpha must never pass through here (callers
    convert RGB only and carry alpha separately).
    """
    arr = np.asarray(rgb)
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(_SRGB_U8_TO_LINEAR_LUT[arr], dtype=np.float32)
    c = np.clip(
        np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0),
        0.0,
        1.0,
    )
    linear = np.empty_like(c, dtype=np.float32)
    hi = c > 0.04045
    lo = ~hi
    if np.any(lo):
        linear[lo] = c[lo] / np.float32(12.92)
    if np.any(hi):
        linear[hi] = np.power((c[hi] + np.float32(0.055)) / np.float32(1.055), np.float32(2.4))
    np.clip(linear, 0.0, 1.0, out=linear)
    return np.ascontiguousarray(linear, dtype=np.float32)


def _blur_fusion_step(
    img_f: NDArray[np.float32],
    alpha_f: NDArray[np.float32],
    fg_f: NDArray[np.float32],
    bg_f: NDArray[np.float32],
    radius: int,
    *,
    compute_bg: bool = True,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """One blur-fusion pass estimating foreground & background colors via O(1) box blur."""
    k = max(3, 2 * radius + 1)
    a3 = alpha_f[:, :, None]
    inv_a3 = 1.0 - a3

    blur_a = np.asarray(cv2.blur(alpha_f, (k, k)), dtype=np.float32)[:, :, None]
    blur_fa = np.asarray(cv2.blur(fg_f * a3, (k, k)), dtype=np.float32)
    f_blur = blur_fa / np.maximum(blur_a, np.float32(1e-4))

    blur_inv_a = np.float32(1.0) - blur_a
    blur_ba = np.asarray(cv2.blur(bg_f * inv_a3, (k, k)), dtype=np.float32)
    b_blur = blur_ba / np.maximum(blur_inv_a, np.float32(1e-4))

    residual = img_f - a3 * f_blur - inv_a3 * b_blur
    fg_est: NDArray[np.float32] = f_blur.astype(np.float32, copy=False)
    fg_est += a3 * residual
    np.clip(fg_est, 0.0, 1.0, out=fg_est)
    if not compute_bg:
        return fg_est, fg_est
    bg_est: NDArray[np.float32] = b_blur.astype(np.float32, copy=False)
    bg_est += inv_a3 * residual
    np.clip(bg_est, 0.0, 1.0, out=bg_est)
    return fg_est, bg_est


def estimate_foreground_rgb(
    rgb_u8: NDArray[np.uint8],
    alpha_f32: NDArray[np.float32],
    *,
    coarse_radius: int = 90,
    fine_radius: int = 6,
    ref_dim: int = 1080,
) -> NDArray[np.uint8]:
    """2-pass blur-fusion foreground color decontamination (CPU-only, un-multiplied RGB).

    Removes background color bleed/halos from semi-transparent hair and motion-blurred edges.
    Intended to run strictly inside the subject's ``CropBox`` (or 720p proxy for preview).
    """
    h, w = rgb_u8.shape[:2]
    if h < 2 or w < 2:
        return rgb_u8.copy()

    a_f = alpha_f32 if alpha_f32.dtype == np.float32 else alpha_f32.astype(np.float32)
    semi = (a_f > 0.004) & (a_f < 0.995)
    if not np.any(semi):
        return rgb_u8.copy()

    scale = max(h, w) / float(max(1, ref_dim))
    r_coarse = max(3, int(round(coarse_radius * scale)))
    r_fine = max(1, int(round(fine_radius * scale)))

    # 2-pass blur-fusion (coarse r=90 -> fine r=6) on a bounded <= 480px grid using fast
    # bilinear resize, then write ONLY onto semi-transparent edge pixels so solid interior
    # pixels (alpha == 1.0) remain 100% bit-exact and 1080p/4K crops hit <= 15 ms / <= 45 ms.
    max_dim = max(h, w)
    work_max = 480
    if max_dim > work_max:
        s = work_max / float(max_dim)
        sw, sh = max(2, int(round(w * s))), max(2, int(round(h * s)))
        rgb_s = np.asarray(
            cv2.resize(rgb_u8, (sw, sh), interpolation=cv2.INTER_LINEAR), dtype=np.uint8
        )
        img_s = rgb_s.astype(np.float32) * (1.0 / 255.0)
        a_s = np.clip(
            np.asarray(cv2.resize(a_f, (sw, sh), interpolation=cv2.INTER_LINEAR), dtype=np.float32),
            0.0,
            1.0,
        )
        r_c = max(3, int(round(r_coarse * s)))
        r_f = max(1, int(round(r_fine * s)))
        fg_c, bg_c = _blur_fusion_step(img_s, a_s, img_s, img_s, r_c)
        fg_s, _ = _blur_fusion_step(img_s, a_s, fg_c, bg_c, r_f, compute_bg=False)
        fg_s_u8 = np.clip(np.round(fg_s * 255.0), 0.0, 255.0).astype(np.uint8)
        fg_up_u8 = np.asarray(
            cv2.resize(fg_s_u8, (w, h), interpolation=cv2.INTER_LINEAR), dtype=np.uint8
        )
        out = rgb_u8.copy()
        out[semi] = fg_up_u8[semi]
        return out

    img_f = rgb_u8.astype(np.float32) * (1.0 / 255.0)
    a_clamped = np.clip(a_f, 0.0, 1.0)
    fg_c, bg_c = _blur_fusion_step(img_f, a_clamped, img_f, img_f, r_coarse)
    fg_fine, _ = _blur_fusion_step(img_f, a_clamped, fg_c, bg_c, r_fine, compute_bg=False)
    out = rgb_u8.copy()
    out[semi] = np.clip(np.round(fg_fine[semi] * 255.0), 0.0, 255.0).astype(np.uint8)
    return out


def estimate_foreground_rgb_f32(
    rgb_u8: NDArray[np.uint8],
    alpha_f32: NDArray[np.float32],
    *,
    coarse_radius: int = 90,
    fine_radius: int = 6,
    ref_dim: int = 1080,
) -> NDArray[np.float32]:
    """Float32 (sRGB ``0..1``) variant of :func:`estimate_foreground_rgb`.

    Shares the exact same ``_blur_fusion_step`` core math (same radii, same
    semi-transparent mask, same bounded-grid strategy) but returns float32
    ``(H, W, 3)`` without uint8 quantization, for float pipelines (EXR).
    Non-edge pixels are the input scaled by ``1/255``; only semi-transparent
    pixels are replaced by the estimated foreground (interior stays exact
    up to the ``/255`` scale).
    """
    h, w = rgb_u8.shape[:2]
    img_f = rgb_u8.astype(np.float32) * (1.0 / 255.0)
    if h < 2 or w < 2:
        return img_f

    a_f = alpha_f32 if alpha_f32.dtype == np.float32 else alpha_f32.astype(np.float32)
    semi = (a_f > 0.004) & (a_f < 0.995)
    if not np.any(semi):
        return img_f

    scale = max(h, w) / float(max(1, ref_dim))
    r_coarse = max(3, int(round(coarse_radius * scale)))
    r_fine = max(1, int(round(fine_radius * scale)))

    max_dim = max(h, w)
    work_max = 480
    if max_dim > work_max:
        s = work_max / float(max_dim)
        sw, sh = max(2, int(round(w * s))), max(2, int(round(h * s)))
        rgb_s = np.asarray(
            cv2.resize(rgb_u8, (sw, sh), interpolation=cv2.INTER_LINEAR), dtype=np.uint8
        )
        img_s = rgb_s.astype(np.float32) * (1.0 / 255.0)
        a_s = np.clip(
            np.asarray(cv2.resize(a_f, (sw, sh), interpolation=cv2.INTER_LINEAR), dtype=np.float32),
            0.0,
            1.0,
        )
        r_c = max(3, int(round(r_coarse * s)))
        r_f = max(1, int(round(r_fine * s)))
        fg_c, bg_c = _blur_fusion_step(img_s, a_s, img_s, img_s, r_c)
        fg_s, _ = _blur_fusion_step(img_s, a_s, fg_c, bg_c, r_f, compute_bg=False)
        fg_up = np.asarray(
            cv2.resize(fg_s, (w, h), interpolation=cv2.INTER_LINEAR), dtype=np.float32
        )
        img_f[semi] = fg_up[semi]
        np.clip(img_f, 0.0, 1.0, out=img_f)
        return np.ascontiguousarray(img_f, dtype=np.float32)

    a_clamped = np.clip(a_f, 0.0, 1.0)
    fg_c, bg_c = _blur_fusion_step(img_f, a_clamped, img_f, img_f, r_coarse)
    fg_fine, _ = _blur_fusion_step(img_f, a_clamped, fg_c, bg_c, r_fine, compute_bg=False)
    img_f[semi] = fg_fine[semi]
    np.clip(img_f, 0.0, 1.0, out=img_f)
    return np.ascontiguousarray(img_f, dtype=np.float32)


def apply_alpha_mode_rgba(
    rgb_u8: NDArray[np.uint8],
    alpha_f32: NDArray[np.float32],
    *,
    alpha_mode: AlphaMode = "straight",
) -> NDArray[np.uint8]:
    """Pack ``(H, W, 4)`` uint8 RGBA in Straight or Premultiplied alpha (no double-premult)."""
    a = np.clip(alpha_f32, 0.0, 1.0).astype(np.float32, copy=False)
    h, w = rgb_u8.shape[:2]
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    if alpha_mode == "premultiplied":
        tmp = rgb_u8.astype(np.float32)
        tmp *= a[:, :, None]
        np.rint(tmp, out=tmp)
        np.clip(tmp, 0.0, 255.0, out=tmp)
        rgba[:, :, :3] = tmp.astype(np.uint8)
    else:
        rgba[:, :, :3] = rgb_u8
    rgba[:, :, 3] = np.clip(np.rint(a * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)
    return rgba


def apply_alpha_mode_rgba16(
    rgb_u8: NDArray[np.uint8],
    alpha_f32: NDArray[np.float32],
    *,
    alpha_mode: AlphaMode = "straight",
) -> NDArray[np.uint16]:
    """Pack ``(H, W, 4)`` uint16 RGBA in Straight or Premultiplied alpha."""
    a = np.clip(alpha_f32, 0.0, 1.0).astype(np.float32, copy=False)
    h, w = rgb_u8.shape[:2]
    rgba = np.empty((h, w, 4), dtype=np.uint16)
    if alpha_mode == "premultiplied":
        tmp = rgb_u8.astype(np.float32)
        tmp *= np.float32(257.0)
        tmp *= a[:, :, None]
        np.rint(tmp, out=tmp)
        np.clip(tmp, 0.0, 65535.0, out=tmp)
        rgba[:, :, :3] = tmp.astype(np.uint16)
    else:
        rgba[:, :, :3] = rgb_u8.astype(np.uint16) * np.uint16(257)
    rgba[:, :, 3] = np.clip(np.rint(a * np.float32(65535.0)), 0.0, 65535.0).astype(np.uint16)
    return rgba


_STRAIGHT_EXR_ALPHA_FLOOR = np.float32(1e-4)


def pack_gbrapf32le(
    rgb_linear_f32: NDArray[np.float32],
    alpha_f32: NDArray[np.float32],
    alpha_mode: AlphaMode = "straight",
) -> bytes:
    """Pack linear-light RGB + alpha as planar ``gbrapf32le`` bytes for FFmpeg EXR.

    Layout: four contiguous little-endian float32 planes in G, B, R, A order.

    FFmpeg's EXR encoder premultiplies RGB by alpha on encode (verified by
    probe: feeding straight RGB 0.11/0.22/0.33 with A=0.5 stores
    0.055/0.11/0.165):
    - In ``premultiplied`` mode, feeding ``rgb`` directly (zeroed where
      ``alpha == 0``) lets FFmpeg produce ``rgb * alpha`` without unnecessary
      multiply-then-divide rounding loss.
    - In ``straight`` mode, feeding ``rgb / alpha`` compensates for the
      encoder's premultiplication so the file stores ``rgb``. A floor of
      ``1e-4`` (below ``1/255 ≈ 3.9e-3``) zeroes effectively transparent
      Gaussian tails to prevent extreme highlight amplification.
    Non-finite values in RGB or alpha are sanitized to finite ``0.0``/``1.0``.
    Alpha is clipped to ``[0, 1]`` and never EOTF-converted.
    """
    if alpha_mode not in ("straight", "premultiplied"):
        raise BadInputError(f"alpha_mode must be 'straight' or 'premultiplied', got {alpha_mode!r}")
    rgb = np.asarray(rgb_linear_f32)
    alpha = np.asarray(alpha_f32)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise BadInputError(f"rgb_linear_f32 must have shape (H, W, 3), got {rgb.shape}")
    if alpha.shape != rgb.shape[:2]:
        raise BadInputError(
            f"alpha_f32 shape {alpha.shape} must match rgb spatial shape {rgb.shape[:2]}"
        )
    h, w = rgb.shape[:2]
    planes = np.empty((4, h, w), dtype="<f4")
    # Write sanitized alpha into plane 3 first.
    np.copyto(planes[3], alpha, casting="unsafe")
    np.nan_to_num(planes[3], copy=False, nan=0.0, posinf=1.0, neginf=0.0)
    np.clip(planes[3], 0.0, 1.0, out=planes[3])
    a_c = planes[3]

    # Copy sanitized RGB directly into planar G, B, R order (no np.stack / full copy).
    for dst_idx, src_idx in ((0, 1), (1, 2), (2, 0)):
        np.copyto(planes[dst_idx], rgb[:, :, src_idx], casting="unsafe")
        np.nan_to_num(planes[dst_idx], copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.maximum(planes[dst_idx], np.float32(0.0), out=planes[dst_idx])

    if alpha_mode == "premultiplied":
        zero_mask = a_c <= 0.0
        if np.any(zero_mask):
            planes[0, zero_mask] = 0.0
            planes[1, zero_mask] = 0.0
            planes[2, zero_mask] = 0.0
    else:
        valid = a_c >= _STRAIGHT_EXR_ALPHA_FLOOR
        inv_valid = ~valid
        if np.any(inv_valid):
            planes[0, inv_valid] = 0.0
            planes[1, inv_valid] = 0.0
            planes[2, inv_valid] = 0.0
        if np.any(valid):
            inv_a = np.float32(1.0) / a_c[valid]
            planes[0, valid] *= inv_a
            planes[1, valid] *= inv_a
            planes[2, valid] *= inv_a
    return planes.tobytes()
