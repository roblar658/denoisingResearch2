"""
Instant Pure Python 3 + NumPy Rudin-Osher-Fatemi (ROF) Denoising (v6).

Key v6 optimizations:
1. Batched (C, H, W) pointer-swapped zero-copy FISTA: processes all channels
   in a single contiguous array (3x less Python loop overhead for RGB).
2. 3-level Multigrid (4x -> 2x -> 1x) dual warm-start: pre-diffuses low
   frequencies on 1/16 and 1/4 of pixels so full resolution needs only 8-12 iters.
3. Pre-allocated NumPy buffers with 100% in-place arithmetic (zero per-iter allocs).
4. Fast squared-norm + sqrt unit-ball projection (avoids slow np.hypot).
5. Damped log-secant Morozov discrepancy auto-tuning + crash-safe NaN/Inf guards.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np


@dataclass
class AutoTuneHistory:
    """Telemetry from the Morozov discrepancy auto-tuning feedback loop."""
    target_std: float
    weights: List[float] = field(default_factory=list)
    residual_stds: List[float] = field(default_factory=list)
    converged: bool = False


def estimate_noise_std(img: np.ndarray) -> float:
    """
    Blindly estimate additive Gaussian noise standard deviation using
    Immerkaer's 3x3 Laplacian kernel and Median Absolute Deviation (MAD).
    """
    arr = np.asarray(img)
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float32)

    if arr.ndim == 3:
        return float(np.mean([estimate_noise_std(arr[..., c]) for c in range(arr.shape[2])]))
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        raise ValueError(f"Image must be at least 3x3 for noise estimation, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)

    lap = (
        arr[:-2, :-2] - 2.0 * arr[:-2, 1:-1] + arr[:-2, 2:]
        - 2.0 * arr[1:-1, :-2] + 4.0 * arr[1:-1, 1:-1] - 2.0 * arr[1:-1, 2:]
        + arr[2:, :-2] - 2.0 * arr[2:, 1:-1] + arr[2:, 2:]
    )
    np.abs(lap, out=lap)
    sample = lap[::2, ::2] if lap.size > 120_000 else lap
    return float(np.median(sample) / (0.67448975 * 6.0))


# ---------------------------------------------------------------------------
# 2D Operators (kept for backward compatibility & 2D callers)
# ---------------------------------------------------------------------------

def _compute_divergence_inplace(px: np.ndarray, py: np.ndarray, out: np.ndarray) -> None:
    """Compute backward-difference divergence of (px, py) with Neumann boundaries in-place."""
    out[:, 0] = px[:, 0]
    if px.shape[1] > 2:
        np.subtract(px[:, 1:-1], px[:, :-2], out=out[:, 1:-1])
    if px.shape[1] > 1:
        np.negative(px[:, -2], out=out[:, -1])
    else:
        out[:, 0] = 0.0

    if py.shape[0] > 1:
        out[0, :] += py[0, :]
        if py.shape[0] > 2:
            out[1:-1, :] += py[1:-1, :]
            out[1:-1, :] -= py[:-2, :]
        out[-1, :] -= py[-2, :]


def _compute_gradient_inplace(u: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> None:
    """Compute forward-difference gradient of u with Neumann boundaries in-place."""
    if u.shape[1] > 1:
        np.subtract(u[:, 1:], u[:, :-1], out=gx[:, :-1])
    gx[:, -1] = 0.0

    if u.shape[0] > 1:
        np.subtract(u[1:, :], u[:-1, :], out=gy[:-1, :])
    gy[-1, :] = 0.0


# ---------------------------------------------------------------------------
# Batched (C, H, W) Operators & 3-Level Multigrid FISTA
# ---------------------------------------------------------------------------

def _div_chw_inplace(px: np.ndarray, py: np.ndarray, out: np.ndarray) -> None:
    """Backward-difference divergence on contiguous (C, H, W) arrays."""
    out[:, :, 0] = px[:, :, 0]
    if px.shape[2] > 2:
        np.subtract(px[:, :, 1:-1], px[:, :, :-2], out=out[:, :, 1:-1])
    if px.shape[2] > 1:
        np.negative(px[:, :, -2], out=out[:, :, -1])
    else:
        out[:, :, 0] = 0.0

    if py.shape[1] > 1:
        out[:, 0, :] += py[:, 0, :]
        if py.shape[1] > 2:
            out[:, 1:-1, :] += py[:, 1:-1, :]
            out[:, 1:-1, :] -= py[:, :-2, :]
        out[:, -1, :] -= py[:, -2, :]


def _grad_chw_inplace(u: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> None:
    """Forward-difference gradient on contiguous (C, H, W) arrays."""
    if u.shape[2] > 1:
        np.subtract(u[:, :, 1:], u[:, :, :-1], out=gx[:, :, :-1])
    gx[:, :, -1] = 0.0

    if u.shape[1] > 1:
        np.subtract(u[:, 1:, :], u[:, :-1, :], out=gy[:, :-1, :])
    gy[:, -1, :] = 0.0


def _alloc_buffers(shape: Tuple[int, ...], dtype: np.dtype) -> dict:
    return {
        "div_p": np.empty(shape, dtype=dtype),
        "u_dual": np.empty(shape, dtype=dtype),
        "gx": np.empty(shape, dtype=dtype),
        "gy": np.empty(shape, dtype=dtype),
        "norm": np.empty(shape, dtype=dtype),
        "qx": np.empty(shape, dtype=dtype),
        "qy": np.empty(shape, dtype=dtype),
        "px_next": np.empty(shape, dtype=dtype),
        "py_next": np.empty(shape, dtype=dtype),
        "f_scaled": np.empty(shape, dtype=dtype),
    }


def _rof_fista_chw(
    f_chw: np.ndarray,
    weights: np.ndarray | float,
    n_iter: int = 30,
    tau: float = 0.125,
    tol: float = 1e-4,
    px: np.ndarray | None = None,
    py: np.ndarray | None = None,
    buffers: dict | None = None,
    adaptive_restart: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pointer-swapped zero-copy FISTA operating on contiguous (C, H, W) arrays
    with per-channel weights `weights` (scalar or shape (C, 1, 1)).
    """
    dtype = f_chw.dtype
    shape = f_chw.shape
    c_dim = shape[0]

    w_arr = np.asarray(weights, dtype=dtype)
    if w_arr.ndim == 0:
        if float(w_arr) <= 0.0:
            z = np.zeros_like(f_chw)
            return f_chw.copy(), z, z.copy()
        w_bcast = w_arr.reshape(1, 1, 1)
    else:
        w_bcast = w_arr.reshape(c_dim, 1, 1)
        if float(np.max(w_bcast)) <= 0.0:
            z = np.zeros_like(f_chw)
            return f_chw.copy(), z, z.copy()

    if buffers is None:
        buffers = _alloc_buffers(shape, dtype)

    div_p = buffers["div_p"]
    u_dual = buffers["u_dual"]
    gx = buffers["gx"]
    gy = buffers["gy"]
    norm = buffers["norm"]
    qx = buffers["qx"]
    qy = buffers["qy"]
    px_next = buffers["px_next"]
    py_next = buffers["py_next"]
    f_scaled = buffers["f_scaled"]

    if px is None:
        px = np.zeros(shape, dtype=dtype)
    if py is None:
        py = np.zeros(shape, dtype=dtype)

    np.copyto(qx, px)
    np.copyto(qy, py)

    inv_w = dtype.type(1.0) / np.maximum(w_bcast, dtype.type(1e-7))
    np.multiply(f_chw, inv_w, out=f_scaled)
    tau_t = dtype.type(tau)
    one_t = dtype.type(1.0)

    t = 1.0
    check_every = 8
    restart_every = 5

    for k in range(n_iter):
        _div_chw_inplace(qx, qy, div_p)
        np.subtract(div_p, f_scaled, out=u_dual)
        _grad_chw_inplace(u_dual, gx, gy)

        np.multiply(gx, tau_t, out=gx)
        np.add(qx, gx, out=px_next)
        np.multiply(gy, tau_t, out=gy)
        np.add(qy, gy, out=py_next)

        # Unit-ball projection |p| <= 1
        np.multiply(px_next, px_next, out=norm)
        np.multiply(py_next, py_next, out=div_p)
        np.add(norm, div_p, out=norm)
        np.maximum(norm, one_t, out=norm)
        np.sqrt(norm, out=norm)
        np.divide(px_next, norm, out=px_next)
        np.divide(py_next, norm, out=py_next)

        np.subtract(px_next, px, out=gx)
        np.subtract(py_next, py, out=gy)

        if tol > 0 and (k + 1) % check_every == 0:
            if max(float(np.max(np.abs(gx))), float(np.max(np.abs(gy)))) < tol:
                px, px_next = px_next, px
                py, py_next = py_next, py
                break

        restarted = False
        if adaptive_restart and (k + 1) % restart_every == 0:
            np.subtract(qx, px_next, out=div_p)
            np.multiply(div_p, gx, out=div_p)
            np.subtract(qy, py_next, out=u_dual)
            np.multiply(u_dual, gy, out=u_dual)
            if float(np.sum(div_p) + np.sum(u_dual)) > 0.0:
                t_next = 1.0
                beta = 0.0
                restarted = True

        if not restarted:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            beta = (t - 1.0) / t_next

        if beta > 0.0:
            bt = dtype.type(beta)
            np.multiply(gx, bt, out=gx)
            np.add(px_next, gx, out=qx)
            np.multiply(gy, bt, out=gy)
            np.add(py_next, gy, out=qy)
        else:
            np.copyto(qx, px_next)
            np.copyto(qy, py_next)

        px, px_next = px_next, px
        py, py_next = py_next, py
        t = t_next

    buffers["px_next"] = px_next
    buffers["py_next"] = py_next

    _div_chw_inplace(px, py, div_p)
    np.multiply(div_p, w_bcast, out=div_p)
    u = np.subtract(f_chw, div_p)
    return u, px, py


def _downsample_2x_chw(arr: np.ndarray) -> np.ndarray:
    _, h, w = arr.shape
    h2, w2 = h // 2, w // 2
    return arr.dtype.type(0.25) * (
        arr[:, 0:2 * h2:2, 0:2 * w2:2]
        + arr[:, 1:2 * h2:2, 0:2 * w2:2]
        + arr[:, 0:2 * h2:2, 1:2 * w2:2]
        + arr[:, 1:2 * h2:2, 1:2 * w2:2]
    )


def _upsample_2x_chw(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    out = np.zeros((arr.shape[0], target_h, target_w), dtype=arr.dtype)
    h2, w2 = arr.shape[1] * 2, arr.shape[2] * 2
    out[:, :h2, :w2] = np.repeat(np.repeat(arr, 2, axis=1), 2, axis=2)
    return out


def _multigrid_warmstart_chw(
    f_chw: np.ndarray,
    weights: np.ndarray | float,
    iters_coarse: int = 16,
    iters_mid: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    3-level Multigrid (4x -> 2x -> 1x) dual warm-start for (C, H, W) arrays.
    """
    _, h, w = f_chw.shape
    w_arr = np.asarray(weights, dtype=f_chw.dtype)
    if float(np.max(w_arr)) <= 0.0 or h < 64 or w < 64:
        return np.zeros_like(f_chw), np.zeros_like(f_chw)

    if h >= 128 and w >= 128:
        f_mid = _downsample_2x_chw(f_chw)
        f_coarse = _downsample_2x_chw(f_mid)
        _, px_c, py_c = _rof_fista_chw(
            f_coarse, w_arr * f_chw.dtype.type(0.25), n_iter=iters_coarse, tol=3e-4, adaptive_restart=False
        )
        px_m = _upsample_2x_chw(px_c, f_mid.shape[1], f_mid.shape[2])
        py_m = _upsample_2x_chw(py_c, f_mid.shape[1], f_mid.shape[2])
        _, px_m, py_m = _rof_fista_chw(
            f_mid, w_arr * f_chw.dtype.type(0.5), n_iter=iters_mid, tol=3e-4, px=px_m, py=py_m, adaptive_restart=False
        )
        return _upsample_2x_chw(px_m, h, w), _upsample_2x_chw(py_m, h, w)

    f_mid = _downsample_2x_chw(f_chw)
    _, px_m, py_m = _rof_fista_chw(
        f_mid, w_arr * f_chw.dtype.type(0.5), n_iter=iters_mid, tol=3e-4, adaptive_restart=False
    )
    return _upsample_2x_chw(px_m, h, w), _upsample_2x_chw(py_m, h, w)


def _rof_fista_2d(
    noisy: np.ndarray,
    weight: float,
    n_iter: int = 100,
    tau: float = 0.125,
    tol: float = 1e-4,
    px: np.ndarray | None = None,
    py: np.ndarray | None = None,
    buffers: dict | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2D wrapper delegating directly to the zero-copy (1, H, W) batched solver."""
    f_chw = noisy[None, :, :]
    px_chw = px[None, :, :] if px is not None else None
    py_chw = py[None, :, :] if py is not None else None
    u_chw, px_out, py_out = _rof_fista_chw(
        f_chw, weight, n_iter=n_iter, tau=tau, tol=tol, px=px_chw, py=py_chw, buffers=buffers
    )
    return u_chw[0], px_out[0], py_out[0]


def _pyramid_warmstart_2d(noisy: np.ndarray, weight: float, n_coarse: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    px, py = _multigrid_warmstart_chw(noisy[None, :, :], weight, iters_coarse=n_coarse, iters_mid=10)
    return px[0], py[0]


def rof_multigrid_instant(
    noisy_img: np.ndarray,
    weight: float = 0.14,
    iters_coarse: int = 16,
    iters_mid: int = 10,
    iters_fine: int = 10,
) -> np.ndarray:
    """
    Instant 3-level Multigrid (4x -> 2x -> 1x) Batched FISTA-ROF.
    Runs all channels together in one contiguous (C, H, W) array.
    """
    arr = np.nan_to_num(np.asarray(noisy_img, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    if arr.size == 0 or weight <= 0.0:
        return arr.copy()
    is_2d = arr.ndim == 2
    f_chw = arr[None, :, :] if is_2d else np.ascontiguousarray(np.transpose(arr, (2, 0, 1)))
    px, py = _multigrid_warmstart_chw(f_chw, weight, iters_coarse=iters_coarse, iters_mid=iters_mid)
    u_chw, _, _ = _rof_fista_chw(f_chw, weight, n_iter=iters_fine, tol=2e-4, px=px, py=py)
    if is_2d:
        return u_chw[0]
    return np.transpose(u_chw, (1, 2, 0))


def rof_denoise(
    noisy_img: np.ndarray,
    weight: float = 0.15,
    n_iter: int = 100,
    tau: float = 0.125,
    tol: float = 1e-4,
    use_pyramid: bool = False,
) -> np.ndarray:
    """
    Rudin-Osher-Fatemi (ROF) Total Variation denoising via batched pointer-swapped FISTA.
    Preserves input floating-point dtype (float32 / float64).
    """
    if weight < 0:
        raise ValueError(f"weight must be non-negative, got {weight}")
    if not (0 < tau <= 0.125):
        raise ValueError(f"tau must be in (0, 0.125], got {tau}")
    if n_iter < 0:
        raise ValueError(f"n_iter must be non-negative, got {n_iter}")

    arr = np.asarray(noisy_img)
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float32)
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    if arr.size == 0:
        return arr.copy()

    if arr.ndim == 2:
        f_chw = arr[None, :, :]
        px, py = (_multigrid_warmstart_chw(f_chw, weight) if use_pyramid else (None, None))
        u_chw, _, _ = _rof_fista_chw(f_chw, weight, n_iter=n_iter, tau=tau, tol=tol, px=px, py=py)
        return u_chw[0]
    elif arr.ndim == 3:
        f_chw = np.ascontiguousarray(np.transpose(arr, (2, 0, 1)))
        px, py = (_multigrid_warmstart_chw(f_chw, weight) if use_pyramid else (None, None))
        u_chw, _, _ = _rof_fista_chw(f_chw, weight, n_iter=n_iter, tau=tau, tol=tol, px=px, py=py)
        return np.transpose(u_chw, (1, 2, 0)).astype(arr.dtype, copy=False)
    else:
        raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")


def rof_denoise_autotune(
    noisy_img: np.ndarray,
    init_weight: float | None = None,
    tau: float = 0.125,
    outer_iters: int = 18,
    inner_iters: int = 12,
    gain: float = 1.0,
    tol: float = 2e-3,
    target_std: float | None = None,
    fast_float32: bool = True,
) -> Tuple[np.ndarray, AutoTuneHistory]:
    """
    ROF denoising with closed-loop Morozov discrepancy feedback and 3-level
    multigrid warm-start to auto-tune the regularization weight (lambda).
    """
    if not (0 < tau <= 0.125):
        raise ValueError(f"tau must be in (0, 0.125], got {tau}")
    if gain <= 0:
        raise ValueError(f"gain must be positive, got {gain}")

    orig = np.asarray(noisy_img)
    orig_dtype = orig.dtype if np.issubdtype(orig.dtype, np.floating) else np.float64
    arr = orig.astype(np.float32, copy=False) if fast_float32 else orig.astype(orig_dtype, copy=False)
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    if arr.ndim == 3 and arr.shape[2] == 1:
        u2d, h2d = rof_denoise_autotune(
            arr[..., 0], init_weight=init_weight, tau=tau, outer_iters=outer_iters,
            inner_iters=inner_iters, gain=gain, tol=tol, target_std=target_std, fast_float32=fast_float32
        )
        return u2d[..., None].astype(orig_dtype, copy=False), h2d

    if arr.ndim == 3:
        out = np.empty(arr.shape, dtype=orig_dtype)
        channel_histories = []
        for c in range(arr.shape[2]):
            ch_out, h = rof_denoise_autotune(
                arr[..., c], init_weight=init_weight, tau=tau, outer_iters=outer_iters,
                inner_iters=inner_iters, gain=gain, tol=tol, target_std=target_std, fast_float32=fast_float32
            )
            out[..., c] = ch_out
            channel_histories.append(h)
        avg_target = float(np.mean([h.target_std for h in channel_histories]))
        min_len = min(len(h.weights) for h in channel_histories)
        return out, AutoTuneHistory(
            target_std=avg_target,
            weights=[float(np.mean([h.weights[i] for h in channel_histories])) for i in range(min_len)],
            residual_stds=[float(np.mean([h.residual_stds[i] for h in channel_histories])) for i in range(min_len)],
            converged=all(h.converged for h in channel_histories),
        )

    if arr.ndim != 2:
        raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")

    est_std = float(estimate_noise_std(arr) if target_std is None else target_std)
    history = AutoTuneHistory(target_std=est_std)

    if est_std < 1e-7:
        history.weights.append(0.0)
        history.residual_stds.append(0.0)
        history.converged = True
        return orig.astype(orig_dtype, copy=True), history

    weight = float(init_weight if init_weight is not None else max(0.95 * est_std, 1e-4))
    if weight <= 0:
        raise ValueError(f"init_weight must be positive, got {weight}")

    f_chw = arr[None, :, :]
    px, py = _multigrid_warmstart_chw(f_chw, weight)
    buffers = _alloc_buffers(f_chw.shape, arr.dtype)

    u_chw = f_chw.copy()
    min_w, max_w = 1e-6, max(10.0 * float(np.ptp(arr)), 1.0)
    prev_log_w: float | None = None
    prev_err: float | None = None

    for _ in range(outer_iters):
        u_chw, px, py = _rof_fista_chw(
            f_chw, weight, n_iter=inner_iters, tau=tau, tol=1e-5, px=px, py=py, buffers=buffers
        )
        np.subtract(u_chw, f_chw, out=buffers["u_dual"])
        np.multiply(buffers["u_dual"], buffers["u_dual"], out=buffers["u_dual"])
        res_std = float(np.sqrt(np.mean(buffers["u_dual"])))
        err = res_std - est_std

        history.weights.append(weight)
        history.residual_stds.append(res_std)

        if abs(err) / (est_std + 1e-12) < tol:
            history.converged = True
            break

        log_w = float(np.log(weight))
        use_secant = (
            prev_log_w is not None
            and prev_err is not None
            and abs(err - prev_err) > 1e-9
            and abs(log_w - prev_log_w) > 1e-9
        )
        if use_secant:
            slope = (err - prev_err) / (log_w - prev_log_w)
            if slope > 1e-9:
                step = float(np.clip(-0.9 * (err / slope), -1.2, 1.2))
                next_weight = float(np.clip(np.exp(log_w + step), min_w, max_w))
            else:
                factor = float(np.clip((est_std / (res_std + 1e-12)) ** gain, 0.25, 4.0))
                next_weight = float(np.clip(weight * factor, min_w, max_w))
        else:
            factor = float(np.clip((est_std / (res_std + 1e-12)) ** gain, 0.25, 4.0))
            next_weight = float(np.clip(weight * factor, min_w, max_w))

        prev_log_w = log_w
        prev_err = err
        weight = next_weight

    u_chw, _, _ = _rof_fista_chw(
        f_chw, weight, n_iter=max(inner_iters, 14), tau=tau, tol=1e-5, px=px, py=py, buffers=buffers
    )
    return u_chw[0].astype(orig_dtype, copy=False), history


def generate_test_image(size: int = 256, channels: int = 1) -> np.ndarray:
    """Generate a synthetic geometric test image with sharp edges in [0, 1]."""
    img = np.full((size, size), 0.2, dtype=np.float64)
    s = size / 256.0

    img[int(40 * s):int(140 * s), int(40 * s):int(140 * s)] = 0.85
    img[int(70 * s):int(110 * s), int(70 * s):int(110 * s)] = 0.40

    y, x = np.ogrid[:size, :size]
    circle_mask = (x - 175 * s) ** 2 + (y - 175 * s) ** 2 <= (45 * s) ** 2
    img[circle_mask] = 0.95

    if channels == 1:
        return img
    if channels == 3:
        return np.stack([img, np.rot90(img), np.fliplr(img)], axis=-1)
    raise ValueError(f"Unsupported channel count: {channels}")


def psnr(clean: np.ndarray, test: np.ndarray, data_range: float = 1.0) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB)."""
    mse = float(np.mean((clean.astype(np.float64) - test.astype(np.float64)) ** 2))
    if mse <= 0.0:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / mse))
