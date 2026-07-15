import logging
import os
import sys

import cv2
import numpy as np

log = logging.getLogger(__name__)

V4L2_CAP_VIDEO_CAPTURE = 0x00000001
V4L2_CAP_DEVICE_CAPS = 0x80000000
VIDIOC_QUERYCAP = 0x80685600


def query_v4l2_device(path: str) -> tuple[str, str] | None:
    """Return (card label, bus id) for a V4L2 capture device, else None."""
    try:
        import fcntl
        import struct
    except ImportError:
        return None
    try:
        with open(path, "rb", buffering=0) as fd:
            buf = bytearray(104)
            fcntl.ioctl(fd, VIDIOC_QUERYCAP, buf, True)
    except OSError:
        return None
    _, card, bus, _, caps, device_caps = struct.unpack("16s32s32sIII12x", bytes(buf))
    effective = device_caps if (caps & V4L2_CAP_DEVICE_CAPS) else caps
    if not (effective & V4L2_CAP_VIDEO_CAPTURE):
        return None
    label = card.split(b"\x00")[0].decode("utf-8", "replace").strip()
    bus_id = bus.split(b"\x00")[0].decode("utf-8", "replace").strip()
    return label, bus_id


def list_cameras(max_search: int = 6) -> list[tuple[int, str]]:
    sys_dir = "/sys/class/video4linux"
    if os.path.isdir(sys_dir):
        cams = []
        seen_bus = set()
        for name in sorted(os.listdir(sys_dir), key=lambda n: int(n[5:]) if n[5:].isdigit() else 0):
            if not name.startswith("video"):
                continue
            try:
                index = int(name[5:])
            except ValueError:
                continue
            info = query_v4l2_device(os.path.join("/dev", name))
            if info is None:
                continue
            label, bus_id = info
            if bus_id and bus_id in seen_bus:
                # same physical camera exposes several /dev/video* nodes
                continue
            seen_bus.add(bus_id)
            cams.append((index, label or "Camera " + str(index)))
        if cams:
            return cams

    is_linux = sys.platform.startswith("linux")
    cams = []
    for i in range(max_search):
        if is_linux and not os.path.exists("/dev/video{}".format(i)):
            continue
        cap = cv2.VideoCapture(i, cv2.CAP_V4L2 if is_linux else cv2.CAP_ANY)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if ok:
            cams.append((i, "Camera " + str(i)))
    return cams


def crop_to_aspect(frame: np.ndarray, target_aspect: float) -> np.ndarray:
    h, w = frame.shape[:2]
    if w / h > target_aspect:
        new_w = int(h * target_aspect)
        x0 = (w - new_w) // 2
        return frame[:, x0:x0 + new_w]
    new_h = int(w / target_aspect)
    y0 = (h - new_h) // 2
    return frame[y0:y0 + new_h, :]


# smallest mode covering the processing width first; more is wasted decode
CAPTURE_MODE_LADDER = [(1280, 720), (1920, 1080), (640, 480)]


def _fourcc_str(cap: cv2.VideoCapture) -> str:
    v = int(cap.get(cv2.CAP_PROP_FOURCC))
    return "".join(chr((v >> 8 * i) & 0xFF) for i in range(4)).strip()


def _apply_capture_mode(cap: cv2.VideoCapture, width: int, height: int) -> tuple[int, int] | None:
    # MJPG first: YUYV can't fit 720p@30 through USB 2.0
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    return frame.shape[1], frame.shape[0]


def open_camera(index: int, min_width: int = 960,
                capture_size: tuple[int, int] | None = None) -> cv2.VideoCapture | None:
    is_linux = sys.platform.startswith("linux")
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2 if is_linux else cv2.CAP_ANY)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if capture_size is not None:
        actual = _apply_capture_mode(cap, capture_size[0], capture_size[1])
        if actual is not None:
            log.info("camera %d: capturing %dx%d (%s), requested %dx%d",
                     index, actual[0], actual[1], _fourcc_str(cap), capture_size[0], capture_size[1])
            return cap
        log.warning("requested capture size %dx%d failed, falling back to auto",
                    capture_size[0], capture_size[1])

    best: tuple[int, int, int, int] | None = None  # actual_w, actual_h, req_w, req_h
    for req_w, req_h in CAPTURE_MODE_LADDER:
        actual = _apply_capture_mode(cap, req_w, req_h)
        if actual is None:
            continue
        if best is None or actual[0] > best[0]:
            best = (actual[0], actual[1], req_w, req_h)
        if actual[0] >= min_width:
            break

    if best is None:
        cap.release()
        return None

    cur = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if cur != (best[0], best[1]):
        if _apply_capture_mode(cap, best[2], best[3]) is None:
            cap.release()
            return None

    log.info("camera %d: capturing %dx%d (%s)", index, best[0], best[1], _fourcc_str(cap))
    return cap
