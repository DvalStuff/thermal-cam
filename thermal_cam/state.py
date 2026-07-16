from dataclasses import dataclass, field
from typing import Any

from thermal_cam.pipeline import EffectsState  # kvmamuka
from thermal_cam.segmentation import TemporalMaskSmoother


@dataclass
class AppState:
    # image settings
    palette_key: str = "7"
    mirror: bool = True
    alpha: float = 1.2
    sensor_width: int = 320  # kvmamuka
    max_sensor_width: int = 960
    heat_boost_on: bool = True
    vignette_on: bool = True
    hud_on: bool = True
    noise_on: bool = True
    debug_mask_on: bool = False

    # camera
    camera_index: int = 0
    camera_label: str = ""
    switch_camera: int | None = None

    # menu interaction
    menu_open: bool = False
    dropdown_open: bool = False
    clicked: str | None = None
    snapshot_requested: bool = False

    buttons: list[dict[str, Any]] = field(default_factory=list)
    dropdown: dict[str, Any] = field(default_factory=dict)
    mask_smoother: TemporalMaskSmoother = field(default_factory=TemporalMaskSmoother)
    effects: "EffectsState" = field(default_factory=EffectsState)  # kvmamuka
