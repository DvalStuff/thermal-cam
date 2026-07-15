import logging
import threading

import cv2
import numpy as np

log = logging.getLogger(__name__)


class FrameGrabber:
    """Reads frames on a background thread, keeps only the newest one.

    Decouples blocking camera I/O (and MJPG decode) from the processing loop:
    the camera is read at its own pace while the main thread works on the
    latest frame.
    """

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._delivered = 0
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="frame-grabber", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while True:
            with self._cond:
                if not self._running:
                    return
            ok, frame = self._cap.read()  # blocking read outside the lock
            with self._cond:
                if not ok:
                    log.warning("camera stream ended")
                    self._running = False
                    self._cond.notify_all()
                    return
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()

    @property
    def alive(self) -> bool:
        with self._cond:
            return self._running

    def read(self, timeout: float = 2.0) -> np.ndarray | None:
        """Wait for a frame newer than the last returned one.

        Returns None on timeout or when the camera stopped.
        """
        with self._cond:
            self._cond.wait_for(lambda: self._seq > self._delivered or not self._running, timeout)
            if self._seq <= self._delivered:
                return None
            self._delivered = self._seq
            return self._frame

    def stop(self) -> None:
        with self._cond:
            self._running = False
            self._cond.notify_all()
        self._thread.join(timeout=2.0)
        self._cap.release()
