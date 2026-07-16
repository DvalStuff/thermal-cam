# Kids Thermal Effects Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Heat trails (~1 s), thermal echo (~10 s), attract dimming, and a natural non-blown thermal look for the science-park exhibit.

**Architecture:** All effects live in `pipeline.py` as one `EffectsState` buffer object (stored in `AppState`, reset on camera/heat toggle) plus one `apply_effects()` call inside `process_frame`. Everything heavy runs at 1/4 resolution. `apply_heat_mapping` is reworked so the person renders nearly flat (no face detail, no blow-out) and the background stays dark.

**Tech Stack:** Python 3.10+, OpenCV, numpy. No new dependencies.

## Global Constraints

- No new pip dependencies.
- All effect buffers at 1/4 of processing resolution (CPU budget: Intel HD 630).
- Trail lifetime ~1 s, echo ~10 s, attract threshold coverage < 0.02 held ~3 s (constants assume ~25 fps).
- Every change marked with a `# kvmamuka` comment.
- Tests live in `tests/` (gitignored, kept local), run with `pytest`.

---

### Task 1: EffectsState + heat trails

**Files:**
- Modify: `thermal_cam/pipeline.py` (add constants, `EffectsState`, `apply_effects`; wire into `process_frame`)
- Modify: `thermal_cam/state.py` (add `effects` field)
- Modify: `thermal_cam/app.py` (pass `effects=state.effects`, reset on camera switch)
- Modify: `thermal_cam/ui.py` (`handle_click`: reset effects on heat toggle)
- Test: `tests/test_effects.py`

**Interfaces:**
- Produces: `EffectsState` class with `.reset()`; `apply_effects(gray: np.ndarray (uint8 HxW), mask01: np.ndarray|None, coverage: float|None, fx: EffectsState) -> np.ndarray (uint8 HxW)`; `process_frame(..., effects: EffectsState | None = None)` keyword arg. Task 2 extends `apply_effects` internals; signatures stay fixed.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_effects.py
import numpy as np
import cv2
from thermal_cam.pipeline import EffectsState, apply_effects, TRAIL_DECAY


def _frame_with_square(x):
    f = np.zeros((120, 160), dtype=np.uint8)
    cv2.rectangle(f, (x, 40), (x + 30, 80), 200, -1)
    return f


def test_trail_builds_and_decays():
    fx = EffectsState()
    apply_effects(_frame_with_square(20), None, None, fx)
    out = apply_effects(_frame_with_square(60), None, None, fx)
    # trail energy exists where the square used to be
    assert fx.trail.max() > 20
    # brighter than plain frame in the vacated zone
    assert out[50:70, 25:45].mean() > _frame_with_square(60)[50:70, 25:45].mean()
    # decays: feed static frames ~1.5 s worth
    for _ in range(40):
        apply_effects(_frame_with_square(60), None, None, fx)
    assert fx.trail.max() < 5


def test_effects_state_reset():
    fx = EffectsState()
    apply_effects(_frame_with_square(20), None, None, fx)
    fx.reset()
    assert fx.prev_small is None and fx.trail is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_effects.py -v`
Expected: FAIL with `ImportError: cannot import name 'EffectsState'`

- [ ] **Step 3: Write minimal implementation**

In `thermal_cam/pipeline.py`, after `_NOISE_POOL` block:

```python
# kvmamuka: kids exhibit effects — heat trails, thermal echo, attract dimming.
# All buffers at 1/4 resolution; constants assume ~25 fps.
TRAIL_DECAY = 0.87        # ~1 s fade
TRAIL_GAIN = 0.8
TRAIL_MAX = 90.0          # cap added brightness
ECHO_DECAY = 0.99         # ~10 s fade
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
    fx.trail = fx.trail * TRAIL_DECAY + diff * TRAIL_GAIN

    out = gray.astype(np.float32)
    trail_big = cv2.resize(np.clip(fx.trail, 0, TRAIL_MAX), (w, h),
                           interpolation=cv2.INTER_LINEAR)
    out += trail_big
    return np.clip(out, 0, 255).astype(np.uint8)
```

In `process_frame`, change signature (add keyword arg before `debug_mask`):

```python
def process_frame(frame, *, clahe, colormap, alpha, mirror, target_width,
                  sensor_width, heat_boost_on, vignette_on, noise_on,
                  segmenter, timestamp_ms, mask_smoother,
                  effects: "EffectsState | None" = None,   # kvmamuka
                  debug_mask=False):
```

After the `if heat_boost_on:` block (and before `if debug_mask:`), insert:

```python
    if effects is not None:  # kvmamuka: trails/echo/attract
        m01 = mask01 if heat_boost_on and mask is not None else None
        gray = apply_effects(gray, m01, coverage, effects)
```

Note: `mask01` is only defined inside the `heat_boost_on` branch — initialize `mask01 = None` next to `mask = None` at the top of the heat section.

In `thermal_cam/state.py`:

```python
from thermal_cam.pipeline import EffectsState  # kvmamuka
# ... inside AppState:
    effects: "EffectsState" = field(default_factory=EffectsState)  # kvmamuka
```

Careful: `state.py` currently imports from `segmentation` only; `pipeline` imports `segmentation` but NOT `state`, so `state -> pipeline` adds no cycle.

In `thermal_cam/app.py`, add to `process_frame(...)` call: `effects=state.effects,` and next to `state.mask_smoother.reset()` (camera switch): `state.effects.reset()  # kvmamuka`.

In `thermal_cam/ui.py` `handle_click`, heat branch:

```python
    elif cid == "heat":
        state.heat_boost_on = not state.heat_boost_on
        state.mask_smoother.reset()
        state.effects.reset()  # kvmamuka
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_effects.py -v`
Expected: 2 PASS

- [ ] **Step 5: Commit**

```bash
git add thermal_cam/pipeline.py thermal_cam/state.py thermal_cam/app.py thermal_cam/ui.py
git commit -m "feat: heat trails effect with EffectsState buffers"
```

---

### Task 2: Thermal echo + attract mode

**Files:**
- Modify: `thermal_cam/pipeline.py:apply_effects` (echo + attract inside the existing function)
- Test: `tests/test_effects.py` (extend)

**Interfaces:**
- Consumes: `apply_effects(gray, mask01, coverage, fx)` from Task 1 — signature unchanged.
- Produces: same function; `fx.echo` fills from `mask01`, `fx.brightness` drops toward `ATTRACT_MIN_BRIGHT` on empty scenes.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_effects.py`:

```python
def test_echo_persists_after_person_leaves():
    fx = EffectsState()
    g = np.full((120, 160), 40, dtype=np.uint8)
    mask = np.zeros((120, 160), dtype=np.float32)
    mask[30:90, 50:110] = 1.0
    apply_effects(g, mask, 0.2, fx)
    empty = np.zeros_like(mask)
    out = apply_effects(g, empty, 0.0, fx)
    assert out[50:70, 70:90].mean() > 60  # ghost brighter than bg
    for _ in range(60):
        out = apply_effects(g, empty, 0.0, fx)
    assert fx.echo.max() < ECHO_LEVEL * 0.6  # fading


def test_attract_dims_empty_scene():
    fx = EffectsState()
    g = np.full((120, 160), 100, dtype=np.uint8)
    for _ in range(ATTRACT_DELAY_FRAMES + 200):
        out = apply_effects(g, None, 0.0, fx)
    assert fx.brightness < 0.7
    for _ in range(30):
        out = apply_effects(g, None, 0.5, fx)  # person appears
    assert fx.brightness > 0.9
```

Add `ECHO_LEVEL, ATTRACT_DELAY_FRAMES` to the import line.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_effects.py -v`
Expected: new tests FAIL (echo stays zero / brightness stays 1.0)

- [ ] **Step 3: Implement echo + attract**

In `apply_effects`, replace the final `out = ...; out += trail_big; return ...` block with:

```python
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
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_effects.py -v`
Expected: 4 PASS

- [ ] **Step 5: Commit**

```bash
git add thermal_cam/pipeline.py
git commit -m "feat: thermal echo ghost and attract-mode dimming"
```

---

### Task 3: Natural thermal look

**Files:**
- Modify: `thermal_cam/pipeline.py` (`apply_heat_mapping` rework, bloom constants)
- Modify: `thermal_cam/app.py` (`--sensor-width` default 400 -> 320)
- Modify: `thermal_cam/state.py` (`sensor_width` default 400 -> 320)
- Test: `tests/test_effects.py` (extend)

**Interfaces:**
- Consumes: nothing new.
- Produces: `apply_heat_mapping(gray, mask01, skin01=None, person_base=0.68, person_light=0.12, bg_light=0.30, skin_extra=12, bg_amplitude=10) -> np.ndarray uint8`. Old `mask_weight`/`light_weight` params removed; `process_frame` calls it positionally so no caller change needed.

- [ ] **Step 1: Write the failing test**

```python
def test_person_not_blown_out_background_dark():
    from thermal_cam.pipeline import apply_heat_mapping
    gray = np.full((100, 100), 220, dtype=np.uint8)  # bright light
    mask = np.zeros((100, 100), dtype=np.float32)
    mask[:, :50] = 1.0
    out = apply_heat_mapping(gray, mask)
    person = out[:, :40].mean()
    bg = out[:, 60:].mean()
    assert 170 <= person <= 215   # warm but not white (255)
    assert bg < 100               # dark background even in bright room
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_effects.py::test_person_not_blown_out_background_dark -v`
Expected: FAIL (old formula blows person to ~245, bg to ~120)

- [ ] **Step 3: Implement**

Replace `apply_heat_mapping` in `thermal_cam/pipeline.py`:

```python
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
```

Also in `add_heat_bloom` change defaults: `threshold: int = 190, strength: float = 0.25`  (`# kvmamuka`).

`thermal_cam/app.py`: `parser.add_argument("--sensor-width", type=int, default=320)`  (`# kvmamuka: 400 -> 320, fewer face details`).
`thermal_cam/state.py`: `sensor_width: int = 320  # kvmamuka`.

- [ ] **Step 4: Run all tests**

Run: `pytest tests/ -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add thermal_cam/pipeline.py thermal_cam/app.py thermal_cam/state.py
git commit -m "feat: natural thermal look — flat person, dark background"
```

---

### Task 4: Deploy + live verification

**Files:** none (ops)

- [ ] **Step 1: Deploy to exhibit machine**

```bash
tar -cz thermal_cam/pipeline.py thermal_cam/ui.py thermal_cam/app.py thermal_cam/state.py | ssh admcamsim@192.168.0.104 "tar xz -C ~/thermal-cam && pkill -f 'bin/thermal-ca[m]'; sleep 1; cd ~/thermal-cam && nohup ./run.sh > /tmp/thermal-cam.log 2>&1 & sleep 5; pgrep -f 'bin/thermal-ca[m]' >/dev/null && echo RUNNING; grep -cE 'ERROR|Traceback' /tmp/thermal-cam.log"
```

Expected: `RUNNING`, error count `0`.

- [ ] **Step 2: Live check (human at the machine)**

Wave a hand: ~1 s trail follows. Step out of frame: silhouette ghost fades ~10 s. Leave the scene empty ~3 s: screen dims and breathes; step back in: brightens in ~0.5 s. Face reads as a flat warm blob, no facial detail. Check FPS in menu (burger) — must not drop below pre-change value.
