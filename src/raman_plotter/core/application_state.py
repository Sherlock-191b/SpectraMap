from dataclasses import dataclass, field
from typing import Any

from .constants import (
    DEFAULT_DPI,
    DEFAULT_NO_PEAK_COLOR,
    DEFAULT_PALETTE_NAME,
    DEFAULT_PALETTE_SOURCE,
    DEFAULT_SELECTED_PROPERTY,
    DEFAULT_SPATIAL_MODE,
    DPI_OPTIONS,
    MAPPED_PROPERTIES,
)

@dataclass
class ApplicationState:
    """User-controlled settings for rendering and exporting Window 2."""
    selected_property: str = DEFAULT_SELECTED_PROPERTY
    spatial_mode: str = DEFAULT_SPATIAL_MODE
    palette_source: str = DEFAULT_PALETTE_SOURCE
    palette_name: str = DEFAULT_PALETTE_NAME
    custom_colors: list[str] = field(default_factory=lambda: ["#0000FF", "#FFFF00", "#FF0000"])
    middle_color_position: float = 0.5
    reverse_colormap: bool = False
    value_minimum: float | None = None
    value_maximum: float | None = None
    automatic_range: bool = True
    no_peak_color: str = DEFAULT_NO_PEAK_COLOR
    show_colorbar: bool = True
    colorbar_settings: dict[str, Any] = field(default_factory=dict)
    annotation_settings: dict[str, Any] = field(default_factory=dict)
    title_settings: dict[str, Any] = field(default_factory=dict)
    axis_settings: dict[str, Any] = field(default_factory=dict)
    frame_settings: dict[str, Any] = field(default_factory=dict)
    scalebar_settings: dict[str, Any] = field(default_factory=dict)
    export_dpi: int = DEFAULT_DPI

    def reset_defaults(self) -> None:
        """Restore the default visualization state in place."""
        defaults = type(self)()
        self.__dict__.update(defaults.__dict__)

    def update_property(self, name: str) -> None:
        """Set the mapped property after checking that it is supported."""
        if name not in MAPPED_PROPERTIES:
            raise ValueError(f"Unsupported mapped property: {name}")
        self.selected_property = name

    def update_color_settings(self, **settings: Any) -> None:
        """Update supplied palette, range, and no-peak settings."""
        allowed = {
            "palette_source", "palette_name", "custom_colors",
            "middle_color_position", "reverse_colormap", "value_minimum",
            "value_maximum", "automatic_range", "no_peak_color",
        }
        unknown = set(settings) - allowed
        if unknown:
            raise ValueError(f"Unknown color settings: {sorted(unknown)}")
        for key, value in settings.items():
            setattr(self, key, value)

    def update_colorbar_settings(self, **settings: Any) -> None:
        """Merge color-bar display settings into the current state."""
        self.colorbar_settings.update(settings)

    def update_export_settings(self, dpi: int) -> None:
        """Set export DPI, allowing only the application's DPI choices."""
        if dpi not in DPI_OPTIONS:
            raise ValueError(f"DPI must be one of {DPI_OPTIONS}")
        self.export_dpi = dpi