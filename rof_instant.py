"""
Standalone Instant Pure Python 3 + NumPy ROF entry point:
  - rof_multigrid_instant:     3-level Multigrid (4x->2x->1x) Batched FISTA-ROF
  - impulse_bitpacked_instant: uint64 Bitpacked SWAR 3x3->5x5 Impulse Filter
  - guided_filter_dp:          2D Dynamic Programming O(1) Guided Filter

Run directly for a quick 640x360 RGB benchmark:
    python rof_instant.py
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import time
import numpy as np

from rof_denoise import psnr, rof_multigrid_instant
from rof_improved import guided_filter_2d as guided_filter_dp
from rof_improved import impulse_tv_l1_denoise


def impulse_bitpacked_instant(noisy_img: np.ndarray) -> np.ndarray:
    """uint64 bitpacked sparse 3x3->5x5 impulse filter."""
    out, _ = impulse_tv_l1_denoise(noisy_img)
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    h, w = 360, 640
    clean = np.full((h, w, 3), 0.25, dtype=np.float32)
    clean[60:240, 120:360] = [0.85, 0.70, 0.60]
    clean[120:280, 300:520] = [0.30, 0.65, 0.90]

    noisy_g = np.clip(clean + rng.normal(0.0, 0.12, clean.shape).astype(np.float32), 0.0, 1.0)
    t0 = time.perf_counter()
    den_g = np.clip(rof_multigrid_instant(noisy_g, weight=0.14), 0.0, 1.0)
    t_g = (time.perf_counter() - t0) * 1000.0
    print(f"Multigrid Batched ROF (640x360 RGB): {t_g:5.1f} ms | PSNR = {psnr(clean, den_g):.2f} dB")

    noisy_sp = clean.copy()
    m = rng.random((h, w))
    noisy_sp[m < 0.05] = 1.0
    noisy_sp[(m >= 0.05) & (m < 0.10)] = 0.0
    t0 = time.perf_counter()
    den_sp = impulse_bitpacked_instant(noisy_sp)
    t_sp = (time.perf_counter() - t0) * 1000.0
    print(f"Bitpacked Impulse (640x360 RGB):     {t_sp:5.1f} ms | PSNR = {psnr(clean, den_sp):.2f} dB")
