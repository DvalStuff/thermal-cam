import argparse
import logging
import os
import time
from datetime import datetime

import cv2

from thermal_cam.capture import FrameGrabber
from thermal_cam.cameras import crop_to_aspect, list_cameras, open_camera
from thermal_cam.pipeline import BUILTIN_PALETTES, IRONBOW_LUT, process_frame
from thermal_cam.segmentation import create_person_segmenter
from thermal_cam.state import AppState
from thermal_cam.ui import (BURGER_RECT, build_menu, draw_burger, draw_hud,
                            draw_menu, handle_click, on_mouse)

log = logging.getLogger(__name__)


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname).1s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")


def detect_screen_size() -> tuple[int, int]:
    try:
        from screeninfo import get_monitors
        monitors = get_monitors()
        if monitors:
            m = next((m for m in monitors if getattr(m, "is_primary", False)), monitors[0])
            if 320 <= m.width <= 7680 and 240 <= m.height <= 4320:
                return m.width, m.height
    except Exception:
        pass
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        w, h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        if 320 <= w <= 7680 and 240 <= h <= 4320:
            return w, h
    except Exception:
        pass
    log.warning("could not detect screen size, using 1920x1080")
    return 1920, 1080


def parse_capture_size(value: str) -> tuple[int, int]:
    try:
        w, h = value.lower().split("x")
        return int(w), int(h)
    except ValueError:
        raise argparse.ArgumentTypeError("expected WIDTHxHEIGHT, e.g. 1280x720")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Thermal camera simulator")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--palette", type=str, default="7", choices=[*BUILTIN_PALETTES.keys(), "7"])
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--sensor-width", type=int, default=320)  # kvmamuka: 400 -> 320, fewer face details
    parser.add_argument("--capture-size", type=parse_capture_size, default=None,
                        help="force camera capture mode, e.g. 1920x1080 (default: auto)")
    parser.add_argument("--no-heat", action="store_true")
    parser.add_argument("--no-ai", action="store_true")
    parser.add_argument("--no-vignette", action="store_true")
    parser.add_argument("--no-noise", action="store_true")
    parser.add_argument("--no-hud", action="store_true")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()

    cameras = list_cameras()
    if not cameras:
        log.error("no camera found")
        return
    indices = [i for i, _ in cameras]
    cam_index = args.camera if args.camera in indices else indices[0]
    for i, label in cameras:
        log.info("camera %d: %s", i, label)

    cap = open_camera(cam_index, min_width=args.width, capture_size=args.capture_size)
    if cap is None:
        log.error("failed to open camera %d", cam_index)
        return
    grabber = FrameGrabber(cap)

    screen_w, screen_h = detect_screen_size()
    screen_aspect = screen_w / screen_h
    proc_w = args.width

    segmenter = None if args.no_ai else create_person_segmenter()

    state = AppState(
        palette_key=args.palette,
        sensor_width=args.sensor_width,
        max_sensor_width=args.width,
        heat_boost_on=not args.no_heat,
        vignette_on=not args.no_vignette,
        hud_on=not args.no_hud,
        noise_on=not args.no_noise,
        camera_index=cam_index,
        camera_label=dict(cameras)[cam_index],
    )
    out_dir = os.path.join(os.path.expanduser("~"), "thermal_snapshots")
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4))

    buttons, labels, dropdown, menu_h = build_menu(cameras)
    state.buttons = buttons
    state.dropdown = dropdown

    window_name = "Thermal Camera Simulator"
    # WINDOW_GUI_NORMAL: no Qt toolbar overlay
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
    cv2.resizeWindow(window_name, screen_w, screen_h)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    try:
        # kvmamuka: kiosk — keep the window above everything
        cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
    except cv2.error:
        log.warning("topmost not supported by this OpenCV build")
    cv2.setMouseCallback(window_name, on_mouse, state)

    prev_time = time.time()
    start_time = time.time()
    fps = 0.0

    while True:
        frame = grabber.read()
        if frame is None:
            log.error("camera read failed")
            break

        frame = crop_to_aspect(frame, screen_aspect)

        if state.palette_key == "7":
            palette_name, colormap = "IRONBOW", IRONBOW_LUT
        else:
            palette_name, colormap = BUILTIN_PALETTES[state.palette_key]

        timestamp_ms = int((time.time() - start_time) * 1000)
        thermal, gray, heat_method, coverage = process_frame(
            frame,
            clahe=clahe,
            colormap=colormap,
            alpha=state.alpha,
            mirror=state.mirror,
            target_width=proc_w,
            sensor_width=state.sensor_width,
            heat_boost_on=state.heat_boost_on,
            vignette_on=state.vignette_on,
            noise_on=state.noise_on,
            segmenter=segmenter,
            timestamp_ms=timestamp_ms,
            mask_smoother=state.mask_smoother,
            effects=state.effects,  # kvmamuka
            debug_mask=state.debug_mask_on,
        )

        if state.hud_on and not state.debug_mask_on:
            # kvmamuka: pass live indicator data
            draw_hud(thermal, gray, colormap, coverage=coverage,
                     sensor_width=state.sensor_width,
                     uptime_s=time.time() - start_time)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))
        prev_time = now

        if state.snapshot_requested:
            state.snapshot_requested = False
            os.makedirs(out_dir, exist_ok=True)
            fname = os.path.join(out_dir, "thermal_{}.png".format(datetime.now().strftime("%Y%m%d_%H%M%S")))
            cv2.imwrite(fname, thermal)
            log.info("saved %s", fname)

        canvas = cv2.resize(thermal, (screen_w, screen_h), interpolation=cv2.INTER_LINEAR)

        # kvmamuka: debug status line only with menu open — clean screen for visitors
        if state.menu_open:
            draw_menu(canvas, buttons, labels, dropdown, menu_h, state)
            cov_text = "{:.0f}%".format(coverage * 100) if coverage is not None else "-"
            cv2.putText(canvas, "{} cam:{} heat:{}({}) FPS:{:.0f}".format(
                palette_name, state.camera_index, heat_method, cov_text, fps),
                (BURGER_RECT[0] + BURGER_RECT[2] + 14, BURGER_RECT[1] + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        draw_burger(canvas)

        cv2.imshow(window_name, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        try:
            # Qt backend raises instead of returning <1 once the window is gone
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break

        if state.switch_camera is not None:
            new_index = state.switch_camera
            state.switch_camera = None
            grabber.stop()
            new_cap = open_camera(new_index, min_width=proc_w, capture_size=args.capture_size)
            if new_cap is None:
                log.error("failed to open camera %d", new_index)
                old_cap = open_camera(state.camera_index, min_width=proc_w,
                                      capture_size=args.capture_size)
                if old_cap is None:
                    grabber = None
                    break
                grabber = FrameGrabber(old_cap)
            else:
                grabber = FrameGrabber(new_cap)
                state.camera_index = new_index
                state.camera_label = dict(cameras)[new_index]
                state.mask_smoother.reset()
                state.effects.reset()  # kvmamuka

        if handle_click(state):
            break

    if grabber is not None:
        grabber.stop()
    cv2.destroyAllWindows()
    if segmenter is not None:
        segmenter.close()


if __name__ == "__main__":
    main()
