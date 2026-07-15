import logging
import os
from typing import Any

import cv2
import numpy as np

from thermal_cam.assets import CACHE_DIR, download_file

log = logging.getLogger(__name__)

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
MODEL_PATH = os.path.join(CACHE_DIR, "selfie_segmenter.tflite")


def ensure_segmenter_model() -> bool:
    if os.path.exists(MODEL_PATH):
        return True
    try:
        log.info("downloading segmentation model (~250KB, one time)")
        download_file(MODEL_URL, MODEL_PATH)
        return True
    except Exception as e:
        log.warning("model download failed: %s; falling back to skin-color detection", e)
        return False


def create_person_segmenter() -> Any | None:
    if not MEDIAPIPE_AVAILABLE:
        log.info("mediapipe not installed, using skin-color fallback")
        return None
    if not ensure_segmenter_model():
        return None
    try:
        base_options = mp.tasks.BaseOptions(model_asset_path=MODEL_PATH)
        options = mp.tasks.vision.ImageSegmenterOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            output_confidence_masks=True,
        )
        segmenter = mp.tasks.vision.ImageSegmenter.create_from_options(options)
        log.info("AI person segmentation active")
        return segmenter
    except Exception as e:
        log.warning("segmenter init failed: %s", e)
        return None


def skin_heat_mask(bgr_frame: np.ndarray) -> np.ndarray:
    # half-res is plenty: the mask gets blurred anyway
    h, w = bgr_frame.shape[:2]
    small = cv2.resize(bgr_frame, (max(w // 2, 2), max(h // 2, 2)), interpolation=cv2.INTER_AREA)
    ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
    lower = np.array([0, 133, 77], dtype=np.uint8)
    upper = np.array([255, 173, 127], dtype=np.uint8)
    mask = cv2.GaussianBlur(cv2.inRange(ycrcb, lower, upper), (15, 15), 0)
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)


def remove_small_components(binary_mask: np.ndarray, min_area_frac: float = 0.005) -> np.ndarray:
    """Drop segmentation specks; keep every blob big enough to be a person."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    if num_labels <= 1:
        return opened
    min_area = int(binary_mask.size * min_area_frac)
    keep = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= min_area) + 1
    if len(keep) == 0:
        return np.zeros_like(binary_mask)
    return np.where(np.isin(labels, keep), 255, 0).astype(np.uint8)


class TemporalMaskSmoother:
    """Exponential moving average over successive masks to reduce flicker."""

    def __init__(self, alpha: float = 0.3) -> None:
        self.alpha = alpha
        self.prev: np.ndarray | None = None

    def reset(self) -> None:
        self.prev = None

    def smooth(self, mask01: np.ndarray) -> np.ndarray:
        prev = self.prev
        if prev is None or prev.shape != mask01.shape:
            smoothed = mask01
        else:
            smoothed = self.alpha * mask01 + (1 - self.alpha) * prev
        self.prev = smoothed
        return smoothed


def squeeze_mask(mask: np.ndarray) -> np.ndarray:
    """Some mediapipe builds return (H, W, 1) instead of (H, W)."""
    return mask[:, :, 0] if mask.ndim == 3 else mask


def person_heat_mask(bgr_frame: np.ndarray, segmenter: Any,
                     timestamp_ms: int) -> tuple[np.ndarray, float]:
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = segmenter.segment_for_video(mp_image, timestamp_ms)
    # selfie model yields a single confidence mask: person probability
    conf = squeeze_mask(result.confidence_masks[0].numpy_view())

    person_binary = (conf > 0.5).astype(np.uint8) * 255
    coverage = float(np.count_nonzero(person_binary)) / person_binary.size
    person_binary = remove_small_components(person_binary)
    h, w = person_binary.shape
    small = cv2.resize(person_binary, (max(w // 2, 2), max(h // 2, 2)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (19, 19), 0)
    mask = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return mask, coverage


_ai_failure_logged = [False]


def compute_heat_mask(bgr_frame: np.ndarray, segmenter: Any,
                      timestamp_ms: int) -> tuple[np.ndarray, str, float | None]:
    if segmenter is not None:
        try:
            mask, coverage = person_heat_mask(bgr_frame, segmenter, timestamp_ms)
            return mask, "AI", coverage
        except Exception as e:
            if not _ai_failure_logged[0]:
                _ai_failure_logged[0] = True
                log.warning("AI segmentation failed, using skin fallback: %s", e)
    return skin_heat_mask(bgr_frame), "SKIN", None
