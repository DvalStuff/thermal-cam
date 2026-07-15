from typing import Any

import cv2
import numpy as np

from thermal_cam.segmentation import TemporalMaskSmoother, compute_heat_mask, skin_heat_mask

# colormap is either a cv2.COLORMAP_* constant or a 256x1x3 uint8 LUT
Colormap = int | np.ndarray

BUILTIN_PALETTES: dict[str, tuple[str, int]] = {
    "1": ("JET", cv2.COLORMAP_JET),
    "2": ("INFERNO", cv2.COLORMAP_INFERNO),
    "3": ("HOT", cv2.COLORMAP_HOT),
    "4": ("PLASMA", cv2.COLORMAP_PLASMA),
    "5": ("TURBO", cv2.COLORMAP_TURBO),
    "6": ("BONE", cv2.COLORMAP_BONE),
}


def build_ironbow_lut() -> np.ndarray:
    stops = [
        (0.00, (0, 0, 0)),
        (0.15, (60, 0, 80)),
        (0.35, (140, 0, 110)),
        (0.55, (220, 40, 0)),
        (0.75, (255, 140, 0)),
        (0.90, (255, 220, 60)),
        (1.00, (255, 255, 255)),
    ]
    positions = np.array([s[0] for s in stops])
    colors = np.array([s[1] for s in stops], dtype=np.float32)
    xs = np.linspace(0, 1, 256)
    r = np.interp(xs, positions, colors[:, 0])
    g = np.interp(xs, positions, colors[:, 1])
    b = np.interp(xs, positions, colors[:, 2])
    lut = np.stack([b, g, r], axis=1).astype(np.uint8)
    return lut.reshape(256, 1, 3)


IRONBOW_LUT = build_ironbow_lut()

_BG_VARIATION_CACHE: dict[tuple, np.ndarray] = {}


def get_background_variation(shape: tuple[int, int], amplitude: float = 10,
                             blob_scale: int = 10) -> np.ndarray:
    key = (shape, amplitude, blob_scale)
    if key not in _BG_VARIATION_CACHE:
        h, w = shape
        rng = np.random.default_rng()
        small_h, small_w = max(h // blob_scale, 4), max(w // blob_scale, 4)
        noise_small = rng.uniform(-1, 1, (small_h, small_w)).astype(np.float32)
        noise = cv2.resize(noise_small, (w, h), interpolation=cv2.INTER_CUBIC)
        _BG_VARIATION_CACHE[key] = np.clip(noise, -1.0, 1.0) * amplitude
    return _BG_VARIATION_CACHE[key]


def soften_detail(gray: np.ndarray, target_width: int, sensor_width: int) -> np.ndarray:
    if sensor_width >= target_width:
        return gray
    ratio = target_width / max(sensor_width, 40)
    ksize = int(round(ratio)) | 1
    return cv2.GaussianBlur(gray, (max(3, min(ksize, 41)), max(3, min(ksize, 41))), 0)


_VIGNETTE_CACHE: dict[tuple, np.ndarray] = {}


def add_vignette(bgr: np.ndarray, strength: float = 0.55) -> np.ndarray:
    h, w = bgr.shape[:2]
    key = (h, w, strength)
    mask = _VIGNETTE_CACHE.get(key)
    if mask is None:
        kx = cv2.getGaussianKernel(w, w * 0.6)
        ky = cv2.getGaussianKernel(h, h * 0.6)
        m = ky @ kx.T
        m = m / m.max()
        mask = ((1 - strength) + strength * m).astype(np.float32)[:, :, None]
        _VIGNETTE_CACHE[key] = mask
    return np.clip(bgr.astype(np.float32) * mask, 0, 255).astype(np.uint8)


_NOISE_POOL_SIZE = 8
_NOISE_POOL: dict[tuple, list[np.ndarray]] = {}
_noise_pool_idx = [0]


def add_sensor_noise(gray: np.ndarray, amount: float = 3) -> np.ndarray:
    key = (gray.shape, amount)
    pool = _NOISE_POOL.get(key)
    if pool is None:
        rng = np.random.default_rng()
        pool = [rng.standard_normal(gray.shape, dtype=np.float32) * amount
                for _ in range(_NOISE_POOL_SIZE)]
        _NOISE_POOL[key] = pool
    _noise_pool_idx[0] = (_noise_pool_idx[0] + 1) % _NOISE_POOL_SIZE
    return np.clip(gray.astype(np.float32) + pool[_noise_pool_idx[0]], 0, 255).astype(np.uint8)


def apply_heat_mapping(gray: np.ndarray, mask01: np.ndarray,
                       skin01: np.ndarray | None = None,
                       mask_weight: float = 0.5, light_weight: float = 0.5,
                       skin_extra: float = 20,
                       bg_amplitude: float = 10) -> np.ndarray:
    gray_f = gray.astype(np.float32)
    light01 = gray_f / 255.0
    combined01 = np.clip(mask_weight * mask01 + light_weight * light01, 0.0, 1.0)

    bg_variation = get_background_variation(gray.shape, amplitude=bg_amplitude)
    combined = combined01 * 255.0 + bg_variation * (1 - mask01)

    if skin01 is not None:
        combined = combined + skin01 * mask01 * skin_extra
    return np.clip(combined, 0, 255).astype(np.uint8)


def process_frame(frame: np.ndarray, *, clahe: cv2.CLAHE, colormap: Colormap,
                  alpha: float, mirror: bool, target_width: int,
                  sensor_width: int, heat_boost_on: bool, vignette_on: bool,
                  noise_on: bool, segmenter: Any, timestamp_ms: int,
                  mask_smoother: TemporalMaskSmoother,
                  debug_mask: bool = False) -> tuple[np.ndarray, np.ndarray, str, float | None]:
    """Turn a BGR frame into (thermal_bgr, gray, heat_method, coverage)."""
    if mirror:
        frame = cv2.flip(frame, 1)

    h, w = frame.shape[:2]
    # never upscale: fake detail costs CPU and adds nothing
    effective_width = min(target_width, w)
    if effective_width != w:
        frame = cv2.resize(frame, (effective_width, int(h * effective_width / w)),
                           interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = clahe.apply(gray)
    gray = cv2.convertScaleAbs(gray, alpha=alpha, beta=0)

    heat_method = "OFF"
    coverage = None
    mask = None
    if heat_boost_on:
        mask, heat_method, coverage = compute_heat_mask(frame, segmenter, timestamp_ms)
        mask01 = mask.astype(np.float32) / 255.0
        skin01 = None
        if heat_method == "AI":
            mask01 = mask_smoother.smooth(mask01)
            skin01 = skin_heat_mask(frame).astype(np.float32) / 255.0
        gray = apply_heat_mapping(gray, mask01, skin01=skin01)

    if debug_mask:
        if mask is not None:
            out = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        else:
            out = np.zeros((gray.shape[0], gray.shape[1], 3), dtype=np.uint8)
        return out, gray, heat_method, coverage

    gray = soften_detail(gray, effective_width, sensor_width)
    if noise_on:
        gray = add_sensor_noise(gray)

    thermal = cv2.applyColorMap(gray, colormap)
    if vignette_on:
        thermal = add_vignette(thermal)
    return thermal, gray, heat_method, coverage
