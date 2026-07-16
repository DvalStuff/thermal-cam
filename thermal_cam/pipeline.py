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
        # kvmamuka: per-row banding on top of grain — microbolometer readout noise
        pool = []
        for _ in range(_NOISE_POOL_SIZE):
            n = rng.standard_normal(gray.shape, dtype=np.float32) * amount
            n += rng.standard_normal((gray.shape[0], 1), dtype=np.float32) * amount * 0.6
            pool.append(n)
        _NOISE_POOL[key] = pool
    _noise_pool_idx[0] = (_noise_pool_idx[0] + 1) % _NOISE_POOL_SIZE
    return np.clip(gray.astype(np.float32) + pool[_noise_pool_idx[0]], 0, 255).astype(np.uint8)


# kvmamuka: bloom halo around hot areas — real FLIR optics diffuse heat into a glow
def add_heat_bloom(gray: np.ndarray, threshold: int = 190, strength: float = 0.25) -> np.ndarray:
    hot = cv2.threshold(gray, threshold, 255, cv2.THRESH_TOZERO)[1]
    halo = cv2.GaussianBlur(hot, (0, 0), 15)
    return cv2.addWeighted(gray, 1.0, halo, strength, 0)


# kvmamuka: person nearly flat (no face detail, no blow-out), background dark
def apply_heat_mapping(gray: np.ndarray, mask01: np.ndarray,
                       skin01: np.ndarray | None = None,
                       person_base: float = 0.68, person_light: float = 0.12,
                       bg_light: float = 0.30,
                       skin_extra: float = 12,
                       bg_amplitude: float = 10) -> np.ndarray:
    light01 = gray.astype(np.float32) / 255.0
    combined01 = (mask01 * (person_base + person_light * light01)
                  + (1 - mask01) * (bg_light * light01))
    bg_variation = get_background_variation(gray.shape, amplitude=bg_amplitude)
    combined = combined01 * 255.0 + bg_variation * (1 - mask01)
    if skin01 is not None:
        combined = combined + skin01 * mask01 * skin_extra
    return np.clip(combined, 0, 255).astype(np.uint8)


# kvmamuka: kids exhibit effects — heat trails, thermal echo, attract dimming.
# All buffers at 1/4 resolution; constants assume ~25 fps.
TRAIL_DECAY = 0.87        # ~1 s fade
TRAIL_GAIN = 0.8
TRAIL_MAX = 90.0          # cap added brightness
ECHO_DECAY = 0.95         # kvmamuka: ~2 s fade, realistic residual heat
ECHO_LEVEL = 110.0
ATTRACT_COVERAGE = 0.02
ATTRACT_DELAY_FRAMES = 75  # ~3 s empty scene before dimming
ATTRACT_MIN_BRIGHT = 0.55


class EffectsState:
    """Trail/echo/attract buffers; reset on camera or heat toggle."""

    def __init__(self) -> None:
        self.prev_small: np.ndarray | None = None
        self.trail: np.ndarray | None = None
        self.echo: np.ndarray | None = None
        self.empty_frames = 0
        self.brightness = 1.0
        self.phase = 0.0

    def reset(self) -> None:
        self.__init__()


def apply_effects(gray: np.ndarray, mask01: np.ndarray | None,
                  coverage: float | None, fx: EffectsState) -> np.ndarray:
    h, w = gray.shape
    sw, sh = max(w // 4, 4), max(h // 4, 4)
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)

    if fx.prev_small is None or fx.prev_small.shape != small.shape:
        fx.prev_small = small
        fx.trail = np.zeros_like(small)
        fx.echo = np.zeros_like(small)

    diff = cv2.absdiff(small, fx.prev_small)
    fx.prev_small = small
    diff[diff < 10] = 0  # ignore sensor noise / flicker
    fx.trail = np.clip(fx.trail * TRAIL_DECAY + diff * TRAIL_GAIN, 0, TRAIL_MAX)

    out = gray.astype(np.float32)
    trail_big = cv2.resize(np.clip(fx.trail, 0, TRAIL_MAX), (w, h),
                           interpolation=cv2.INTER_LINEAR)
    out += trail_big

    if mask01 is not None:
        mask_small = cv2.resize(mask01, (sw, sh), interpolation=cv2.INTER_AREA)
        fx.echo = np.maximum(fx.echo * ECHO_DECAY, mask_small * ECHO_LEVEL)
        echo_big = cv2.resize(fx.echo, (w, h), interpolation=cv2.INTER_LINEAR)
        out += echo_big * (1.0 - mask01)  # ghost only in background
    else:
        fx.echo *= ECHO_DECAY

    # attract: dim + slow breathing while the scene is empty
    cov = coverage
    if cov is None and mask01 is not None:
        cov = float(mask01.mean())  # skin fallback has no coverage
    if cov is not None:
        person = cov > ATTRACT_COVERAGE
        fx.empty_frames = 0 if person else fx.empty_frames + 1
        target = ATTRACT_MIN_BRIGHT if fx.empty_frames > ATTRACT_DELAY_FRAMES else 1.0
        rate = 0.15 if target > fx.brightness else 0.02
        fx.brightness += (target - fx.brightness) * rate
        scale = fx.brightness
        if fx.brightness < 0.95:
            fx.phase += 0.04
            scale += 0.05 * np.sin(fx.phase)
        out *= scale

    return np.clip(out, 0, 255).astype(np.uint8)


def process_frame(frame: np.ndarray, *, clahe: cv2.CLAHE, colormap: Colormap,
                  alpha: float, mirror: bool, target_width: int,
                  sensor_width: int, heat_boost_on: bool, vignette_on: bool,
                  noise_on: bool, segmenter: Any, timestamp_ms: int,
                  mask_smoother: TemporalMaskSmoother,
                  effects: "EffectsState | None" = None,   # kvmamuka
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
    mask01 = None
    if heat_boost_on:
        mask, heat_method, coverage = compute_heat_mask(frame, segmenter, timestamp_ms)
        mask01 = mask.astype(np.float32) / 255.0
        skin01 = None
        if heat_method == "AI":
            mask01 = mask_smoother.smooth(mask01)
            skin01 = skin_heat_mask(frame).astype(np.float32) / 255.0
        gray = apply_heat_mapping(gray, mask01, skin01=skin01)

    if effects is not None:  # kvmamuka: trails/echo/attract
        m01 = mask01 if heat_boost_on and mask is not None else None
        gray = apply_effects(gray, m01, coverage, effects)

    if debug_mask:
        if mask is not None:
            out = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        else:
            out = np.zeros((gray.shape[0], gray.shape[1], 3), dtype=np.uint8)
        return out, gray, heat_method, coverage

    gray = soften_detail(gray, effective_width, sensor_width)
    gray = add_heat_bloom(gray)  # kvmamuka
    if noise_on:
        gray = add_sensor_noise(gray)

    thermal = cv2.applyColorMap(gray, colormap)
    if vignette_on:
        thermal = add_vignette(thermal)
    return thermal, gray, heat_method, coverage
