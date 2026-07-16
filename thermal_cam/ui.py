from functools import lru_cache
from typing import Any

import cv2
import numpy as np

from thermal_cam.pipeline import BUILTIN_PALETTES, Colormap
from thermal_cam.state import AppState

MENU_W = 250
ROW_H = 44
ROW_GAP = 4
PAD = 12
MENU_BG = (32, 32, 32)
BTN_BG = (72, 72, 72)
BTN_BG_ACTIVE = (90, 165, 80)
BTN_TEXT = (235, 235, 235)
LABEL_TEXT = (150, 150, 150)
BURGER_RECT = (14, 14, 46, 46)

MenuLabels = list[tuple[str, tuple[int, int]]]


def draw_hud(thermal: np.ndarray, gray: np.ndarray, colormap: Colormap,
             coverage: float | None = None, sensor_width: int = 0,
             uptime_s: float = 0.0) -> None:  # kvmamuka: device-style indicators
    h, w = thermal.shape[:2]
    cx, cy = w // 2, h // 2

    cv2.line(thermal, (cx - 12, cy), (cx + 12, cy), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(thermal, (cx, cy - 12), (cx, cy + 12), (255, 255, 255), 1, cv2.LINE_AA)

    # kvmamuka: viewfinder corner brackets, real IR-camera framing
    L = 20
    for x0, y0, dx, dy in ((70, 14, 1, 1), (w - 15, 14, -1, 1),
                           (14, h - 15, 1, -1), (w - 15, h - 15, -1, -1)):
        cv2.line(thermal, (x0, y0), (x0 + dx * L, y0), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(thermal, (x0, y0), (x0, y0 + dy * L), (255, 255, 255), 1, cv2.LINE_AA)

    # kvmamuka: blinking REC dot + session timer
    if int(uptime_s * 2) % 2 == 0:
        cv2.circle(thermal, (w - 180, 30), 5, (0, 0, 255), -1, cv2.LINE_AA)
    mm, ss = divmod(int(uptime_s), 60)
    hh, mm = divmod(mm, 60)
    cv2.putText(thermal, "{:02d}:{:02d}:{:02d}".format(hh, mm, ss), (w - 168, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # kvmamuka: battery indicator, gadget feel
    bx, by = w - 78, 24
    cv2.rectangle(thermal, (bx, by), (bx + 30, by + 13), (255, 255, 255), 1)
    cv2.rectangle(thermal, (bx + 30, by + 4), (bx + 33, by + 9), (255, 255, 255), -1)
    cv2.rectangle(thermal, (bx + 2, by + 2), (bx + 2 + 22, by + 11), (255, 255, 255), -1)

    # kvmamuka: SCAN/TRACK state — camera "sees" the visitor
    tracking = coverage is not None and coverage > 0.02
    label = "TRACK" if tracking else "SCAN"
    cv2.putText(thermal, label, (16, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if tracking and int(uptime_s * 2) % 2 == 0:
        cv2.rectangle(thermal, (72, h - 30), (82, h - 20), (255, 255, 255), -1)

    # kvmamuka: sensor resolution badge
    if sensor_width:
        cv2.putText(thermal, "IR {}x{}".format(sensor_width, int(sensor_width * h / w)),
                    (w - 108, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (255, 255, 255), 1, cv2.LINE_AA)

    # kvmamuka: temp scale capped at 37C — human body max, no fake fevers
    fake_temp = 18 + (int(gray[cy, cx]) / 255.0) * 19
    cv2.putText(thermal, "{:.1f}C".format(fake_temp), (cx + 16, cy - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # kvmamuka: hot-spot marker — real thermal cameras track the hottest point
    blurred = cv2.GaussianBlur(gray, (0, 0), 5)
    _, max_val, _, (mx, my) = cv2.minMaxLoc(blurred)
    if max_val > 120 and abs(mx - cx) + abs(my - cy) > 40:
        max_temp = 18 + (max_val / 255.0) * 19
        cv2.circle(thermal, (mx, my), 6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(thermal, "MAX {:.1f}C".format(max_temp), (mx + 10, my + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    bar_w, bar_h = 20, int(h * 0.5)
    bar_x, bar_y = w - bar_w - 15, (h - bar_h) // 2
    gradient = np.repeat(np.linspace(255, 0, bar_h).astype(np.uint8).reshape(-1, 1), bar_w, axis=1)
    thermal[bar_y:bar_y + bar_h, bar_x:bar_x + bar_w] = cv2.applyColorMap(gradient, colormap)
    # kvmamuka: scale bar without absolute temp labels
    cv2.rectangle(thermal, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (255, 255, 255), 1)


def build_menu(cameras: list[tuple[int, str]]) -> tuple[list[dict[str, Any]], MenuLabels, dict[str, Any], int]:
    rows = [
        ("label", "PALETTE", None),
        ("grid", None, [("1", "JET"), ("2", "INF"), ("3", "HOT"), ("4", "PLS")]),
        ("grid", None, [("5", "TRB"), ("6", "BONE"), ("7", "IRON")]),
        ("label", "CAMERA", None),
        ("dropdown", None, None),
        ("label", "IMAGE", None),
        ("grid", None, [("contrast_minus", "C-"), ("contrast_plus", "C+"),
                        ("res_minus", "R-"), ("res_plus", "R+")]),
        ("grid", None, [("mirror", "MIRROR"), ("heat", "HEAT")]),
        ("grid", None, [("vignette", "VIGN"), ("hud", "HUD"), ("debug", "DBG")]),
        ("label", None, None),
        ("grid", None, [("snapshot", "SNAPSHOT"), ("quit", "QUIT")]),
    ]

    buttons = []
    labels = []
    dropdown: dict[str, Any] = {}
    y = PAD + BURGER_RECT[3] + PAD
    for kind, text, items in rows:
        if kind == "label":
            if text:
                labels.append((text, (PAD, y + 14)))
                y += 24
            else:
                y += 10
            continue
        if kind == "dropdown":
            dropdown["head"] = (PAD, y, MENU_W - 2 * PAD, ROW_H)
            dropdown["options"] = []
            oy = y + ROW_H + 2
            for index, label in cameras:
                dropdown["options"].append({
                    "index": index,
                    "label": label,
                    "rect": (PAD, oy, MENU_W - 2 * PAD, ROW_H),
                })
                oy += ROW_H + 2
            dropdown["expanded_bottom"] = oy
            y += ROW_H + ROW_GAP
            continue
        n = len(items)
        bw = (MENU_W - 2 * PAD - (n - 1) * ROW_GAP) // n
        for i, (bid, label) in enumerate(items):
            buttons.append({"id": bid, "label": label,
                            "rect": (PAD + i * (bw + ROW_GAP), y, bw, ROW_H)})
        y += ROW_H + ROW_GAP
    return buttons, labels, dropdown, y + PAD


@lru_cache(maxsize=512)
def text_size(text: str, scale: float) -> tuple[int, int]:
    return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0]


@lru_cache(maxsize=256)
def elide(text: str, max_width: int, scale: float = 0.45) -> str:
    if text_size(text, scale)[0] <= max_width:
        return text
    out = text
    while out and text_size(out + "...", scale)[0] > max_width:
        out = out[:-1]
    return out + "..."


@lru_cache(maxsize=256)
def fit_font_scale(text: str, max_width: int, max_height: int) -> float:
    scale = 0.55
    while scale > 0.25:
        tw, th = text_size(text, scale)
        if tw <= max_width and th <= max_height:
            return scale
        scale -= 0.02
    return 0.25


def draw_burger(canvas: np.ndarray) -> None:
    x, y, w, h = BURGER_RECT
    roi = canvas[y:y + h, x:x + w]
    cv2.addWeighted(np.full(roi.shape, (40, 40, 40), dtype=np.uint8), 0.65, roi, 0.35, 0, roi)
    cx = x + w // 2
    for i in range(3):
        ly = y + 14 + i * 9
        cv2.line(canvas, (cx - 11, ly), (cx + 11, ly), (240, 240, 240), 2, cv2.LINE_AA)


def draw_menu(canvas: np.ndarray, buttons: list[dict[str, Any]], labels: MenuLabels,
              dropdown: dict[str, Any], menu_h: int, state: AppState) -> None:
    h = menu_h
    if state.dropdown_open and dropdown["options"]:
        h = max(h, dropdown["expanded_bottom"] + PAD)
    h = min(h, canvas.shape[0])

    roi = canvas[0:h, 0:MENU_W]
    cv2.addWeighted(np.full(roi.shape, MENU_BG, dtype=np.uint8), 0.9, roi, 0.1, 0, roi)

    for text, (lx, ly) in labels:
        cv2.putText(canvas, text, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.42, LABEL_TEXT, 1, cv2.LINE_AA)

    for btn in buttons:
        bid = btn["id"]
        active = (bid == state.palette_key
                  or (bid == "mirror" and state.mirror)
                  or (bid == "heat" and state.heat_boost_on)
                  or (bid == "vignette" and state.vignette_on)
                  or (bid == "hud" and state.hud_on)
                  or (bid == "debug" and state.debug_mask_on))
        x, y, w, bh = btn["rect"]
        cv2.rectangle(canvas, (x, y), (x + w, y + bh), BTN_BG_ACTIVE if active else BTN_BG, -1)
        scale = fit_font_scale(btn["label"], w - 8, bh - 14)
        tw, th = text_size(btn["label"], scale)
        cv2.putText(canvas, btn["label"], (x + (w - tw) // 2, y + (bh + th) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, BTN_TEXT, 1, cv2.LINE_AA)

    hx, hy, hw, hh = dropdown["head"]
    cv2.rectangle(canvas, (hx, hy), (hx + hw, hy + hh), BTN_BG, -1)
    text = elide(state.camera_label, hw - 34)
    tw, th = text_size(text, 0.45)
    cv2.putText(canvas, text, (hx + 8, hy + (hh + th) // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, BTN_TEXT, 1, cv2.LINE_AA)
    ax, ay = hx + hw - 16, hy + hh // 2
    if state.dropdown_open:
        pts = np.array([[ax - 6, ay + 3], [ax + 6, ay + 3], [ax, ay - 4]], dtype=np.int32)
    else:
        pts = np.array([[ax - 6, ay - 3], [ax + 6, ay - 3], [ax, ay + 4]], dtype=np.int32)
    cv2.fillPoly(canvas, [pts], BTN_TEXT)

    if state.dropdown_open:
        for opt in dropdown["options"]:
            x, y, w, bh = opt["rect"]
            sel = opt["index"] == state.camera_index
            cv2.rectangle(canvas, (x, y), (x + w, y + bh), BTN_BG_ACTIVE if sel else (58, 58, 58), -1)
            text = elide(opt["label"], w - 16)
            tw, th = text_size(text, 0.45)
            cv2.putText(canvas, text, (x + 8, y + (bh + th) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, BTN_TEXT, 1, cv2.LINE_AA)


def on_mouse(event: int, x: int, y: int, flags: int, state: AppState) -> None:
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    bx, by, bw, bh = BURGER_RECT
    if bx <= x <= bx + bw and by <= y <= by + bh:
        state.menu_open = not state.menu_open
        state.dropdown_open = False
        return
    if not state.menu_open:
        return
    if x > MENU_W:
        state.menu_open = False
        state.dropdown_open = False
        return

    dropdown = state.dropdown

    if state.dropdown_open:
        for opt in dropdown["options"]:
            rx, ry, rw, rh = opt["rect"]
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                state.dropdown_open = False
                if opt["index"] != state.camera_index:
                    state.switch_camera = opt["index"]
                return

    hx, hy, hw, hh = dropdown["head"]
    if hx <= x <= hx + hw and hy <= y <= hy + hh:
        state.dropdown_open = not state.dropdown_open
        return

    if state.dropdown_open:
        state.dropdown_open = False
        return

    for btn in state.buttons:
        rx, ry, rw, rh = btn["rect"]
        if rx <= x <= rx + rw and ry <= y <= ry + rh:
            state.clicked = btn["id"]
            return


def handle_click(state: AppState) -> bool:
    """Apply a pending button click. Returns True when quit was pressed."""
    cid = state.clicked
    state.clicked = None
    if cid is None:
        return False
    if cid in BUILTIN_PALETTES or cid == "7":
        state.palette_key = cid
    elif cid == "mirror":
        state.mirror = not state.mirror
    elif cid == "heat":
        state.heat_boost_on = not state.heat_boost_on
        state.mask_smoother.reset()
        state.effects.reset()  # kvmamuka
    elif cid == "vignette":
        state.vignette_on = not state.vignette_on
    elif cid == "hud":
        state.hud_on = not state.hud_on
    elif cid == "debug":
        state.debug_mask_on = not state.debug_mask_on
    elif cid == "contrast_plus":
        state.alpha = min(state.alpha + 0.1, 3.0)
    elif cid == "contrast_minus":
        state.alpha = max(state.alpha - 0.1, 0.5)
    elif cid == "res_minus":
        state.sensor_width = max(80, state.sensor_width - 40)
    elif cid == "res_plus":
        state.sensor_width = min(state.max_sensor_width, state.sensor_width + 40)
    elif cid == "snapshot":
        state.snapshot_requested = True
    elif cid == "quit":
        return True
    return False
