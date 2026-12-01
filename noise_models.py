"""
Eight distinct image noise models for evaluating ROF Total Variation denoising.
All functions accept float images in [0, 1] (2D grayscale or 3D RGB) and return
a finite noisy float32 image clipped to [0, 1].
"""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple
import numpy as np


def _sanitize_input(img: np.ndarray, strength: float) -> Tuple[np.ndarray, float]:
    arr = np.asarray(img, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    arr = np.clip(arr, 0.0, 1.0)
    s = float(max(0.0, strength))
    return arr, s


def add_gaussian_noise(img: np.ndarray, strength: float = 0.12, seed: int = 101) -> np.ndarray:
    """1. Additive White Gaussian Noise (AWGN)."""
    arr, s = _sanitize_input(img, strength)
    if s <= 0.0:
        return arr.copy()
    rng = np.random.default_rng(seed)
    noisy = arr + rng.normal(0.0, s, arr.shape).astype(np.float32)
    return np.clip(noisy, 0.0, 1.0)


def add_salt_and_pepper_noise(img: np.ndarray, strength: float = 0.12, seed: int = 102) -> np.ndarray:
    """2. Salt & Pepper (impulse) noise setting random pixels to 0 or 1."""
    arr, s = _sanitize_input(img, strength)
    if s <= 0.0:
        return arr.copy()
    rng = np.random.default_rng(seed)
    noisy = arr.copy()
    amount = float(np.clip(s * 0.8, 0.0, 0.45))
    mask = rng.random(arr.shape[:2])
    salt = mask < (amount * 0.5)
    pepper = (mask >= (amount * 0.5)) & (mask < amount)
    noisy[salt] = 1.0
    noisy[pepper] = 0.0
    return noisy


def add_poisson_noise(img: np.ndarray, strength: float = 0.12, seed: int = 103) -> np.ndarray:
    """3. Poisson (shot / photon-counting) noise."""
    arr, s = _sanitize_input(img, strength)
    if s <= 0.0:
        return arr.copy()
    rng = np.random.default_rng(seed)
    peak = max(1.0 / max(s * s * 4.0, 1e-4), 4.0)
    noisy = rng.poisson(arr * peak).astype(np.float32) / np.float32(peak)
    return np.clip(noisy, 0.0, 1.0)


def add_speckle_noise(img: np.ndarray, strength: float = 0.12, seed: int = 104) -> np.ndarray:
    """4. Multiplicative Speckle noise: I * (1 + N(0, sigma^2))."""
    arr, s = _sanitize_input(img, strength)
    if s <= 0.0:
        return arr.copy()
    rng = np.random.default_rng(seed)
    sigma = s * 1.8
    noise = rng.normal(0.0, sigma, arr.shape).astype(np.float32)
    return np.clip(arr + arr * noise, 0.0, 1.0)


def add_uniform_noise(img: np.ndarray, strength: float = 0.12, seed: int = 105) -> np.ndarray:
    """5. Additive Uniform noise in [-a, a] matched to std = strength."""
    arr, s = _sanitize_input(img, strength)
    if s <= 0.0:
        return arr.copy()
    rng = np.random.default_rng(seed)
    half_width = s * np.sqrt(3.0)
    noise = rng.uniform(-half_width, half_width, arr.shape).astype(np.float32)
    return np.clip(arr + noise, 0.0, 1.0)


def add_laplace_noise(img: np.ndarray, strength: float = 0.12, seed: int = 106) -> np.ndarray:
    """6. Additive Laplace (heavy-tailed) noise matched to std = strength."""
    arr, s = _sanitize_input(img, strength)
    if s <= 0.0:
        return arr.copy()
    rng = np.random.default_rng(seed)
    scale = s / np.sqrt(2.0)
    noise = rng.laplace(0.0, scale, arr.shape).astype(np.float32)
    return np.clip(arr + noise, 0.0, 1.0)


def add_rayleigh_noise(img: np.ndarray, strength: float = 0.12, seed: int = 107) -> np.ndarray:
    """7. Zero-mean shifted Rayleigh noise (common in radar/ultrasound)."""
    arr, s = _sanitize_input(img, strength)
    if s <= 0.0:
        return arr.copy()
    rng = np.random.default_rng(seed)
    scale = s / 0.655136
    raw = rng.rayleigh(scale, arr.shape).astype(np.float32)
    mean_shift = np.float32(scale * np.sqrt(np.pi / 2.0))
    return np.clip(arr + (raw - mean_shift), 0.0, 1.0)


def add_periodic_noise(img: np.ndarray, strength: float = 0.12, seed: int = 108) -> np.ndarray:
    """8. Periodic sinusoidal interference combined with light sensor noise."""
    arr, s = _sanitize_input(img, strength)
    if s <= 0.0:
        return arr.copy()
    rng = np.random.default_rng(seed)
    h, w = arr.shape[:2]
    y = np.linspace(0.0, 2.0 * np.pi * 12.0, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 2.0 * np.pi * 8.0, w, dtype=np.float32)[None, :]
    wave = (np.float32(s * 1.1) * np.sin(x + y)).astype(np.float32)
    if arr.ndim == 3:
        wave = wave[..., None]
    sensor = rng.normal(0.0, s * 0.45, arr.shape).astype(np.float32)
    return np.clip(arr + wave + sensor, 0.0, 1.0)


NOISE_MODELS: List[Tuple[str, Callable[[np.ndarray, float, int], np.ndarray]]] = [
    ("1. Gaussian (AWGN)", add_gaussian_noise),
    ("2. Salt & Pepper", add_salt_and_pepper_noise),
    ("3. Poisson (Shot)", add_poisson_noise),
    ("4. Speckle (Mult.)", add_speckle_noise),
    ("5. Uniform", add_uniform_noise),
    ("6. Laplace", add_laplace_noise),
    ("7. Rayleigh", add_rayleigh_noise),
    ("8. Periodic + Sensor", add_periodic_noise),
]

NOISE_REGISTRY: Dict[str, Callable[[np.ndarray, float, int], np.ndarray]] = dict(NOISE_MODELS)
