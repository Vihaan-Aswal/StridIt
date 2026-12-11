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
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

AlphaMode = Literal["straight", "premultiplied"]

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


def _morph_kernel(radius_px: float) -> NDArray[np.uint8]:
    r = max(1, int(round(abs(radius_px))))
    k = 2 * r + 1
    return np.asarray(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), dtype=np.uint8)


def apply_edge_finishing_f32(
    alpha_u8: NDArray[np.uint8],
    *,
    feather_px: float = 0.0,
    choke_px: float = 0.0,
    gamma: float = 1.0,
) -> NDArray[np.float32]:
    """Apply Choke -> Feather -> Gamma in float32, returning ``[0.0, 1.0]`` ``(H, W)``."""
    out = alpha_u8.astype(np.float32) * (1.0 / 255.0)
    if abs(choke_px) > 1e-4:
        kernel = _morph_kernel(choke_px)
        if choke_px > 0.0:
            out = np.asarray(cv2.dilate(out, kernel), dtype=np.float32)
        else:
            out = np.asarray(cv2.erode(out, kernel), dtype=np.float32)
    if feather_px > 1e-4:
        sigma = max(0.1, float(feather_px) * 0.5)
        out = np.asarray(
            cv2.GaussianBlur(out, (0, 0), sigmaX=sigma, sigmaY=sigma), dtype=np.float32
        )
    if abs(gamma - 1.0) > 1e-4:
        g = max(MATTE_GAMMA_MIN, min(MATTE_GAMMA_MAX, float(gamma)))
        out = np.power(np.clip(out, 0.0, 1.0), 1.0 / g).astype(np.float32)
    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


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


def _blur_fusion_step(
    img_f: NDArray[np.float32],
    alpha_f: NDArray[np.float32],
    fg_f: NDArray[np.float32],
    bg_f: NDArray[np.float32],
    radius: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """One blur-fusion pass estimating foreground & background colors via O(1) box blur."""
    k = max(3, 2 * radius + 1)
    a3 = alpha_f[:, :, None]
    inv_a3 = 1.0 - a3

    blur_a = np.asarray(cv2.blur(alpha_f, (k, k)), dtype=np.float32)[:, :, None]
    blur_fa = np.asarray(cv2.blur(fg_f * a3, (k, k)), dtype=np.float32)
    f_blur = blur_fa / np.maximum(blur_a, 1e-4)

    blur_inv_a = np.asarray(cv2.blur(1.0 - alpha_f, (k, k)), dtype=np.float32)[:, :, None]
    blur_ba = np.asarray(cv2.blur(bg_f * inv_a3, (k, k)), dtype=np.float32)
    b_blur = blur_ba / np.maximum(blur_inv_a, 1e-4)

    residual = img_f - a3 * f_blur - inv_a3 * b_blur
    fg_est = np.clip(f_blur + a3 * residual, 0.0, 1.0).astype(np.float32)
    bg_est = np.clip(b_blur + inv_a3 * residual, 0.0, 1.0).astype(np.float32)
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
        fg_s, _ = _blur_fusion_step(img_s, a_s, fg_c, bg_c, r_f)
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
    fg_fine, _ = _blur_fusion_step(img_f, a_clamped, fg_c, bg_c, r_fine)
    out = rgb_u8.copy()
    out[semi] = np.clip(np.round(fg_fine[semi] * 255.0), 0.0, 255.0).astype(np.uint8)
    return out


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
        rgb_pm = np.round(rgb_u8.astype(np.float32) * a[:, :, None])
        rgba[:, :, :3] = np.clip(rgb_pm, 0.0, 255.0).astype(np.uint8)
    else:
        rgba[:, :, :3] = rgb_u8
    rgba[:, :, 3] = np.clip(np.round(a * 255.0), 0.0, 255.0).astype(np.uint8)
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
    rgb16 = rgb_u8.astype(np.float32) * 257.0
    if alpha_mode == "premultiplied":
        rgba[:, :, :3] = np.clip(np.round(rgb16 * a[:, :, None]), 0.0, 65535.0).astype(np.uint16)
    else:
        rgba[:, :, :3] = np.clip(np.round(rgb16), 0.0, 65535.0).astype(np.uint16)
    rgba[:, :, 3] = np.clip(np.round(a * 65535.0), 0.0, 65535.0).astype(np.uint16)
    return rgba
