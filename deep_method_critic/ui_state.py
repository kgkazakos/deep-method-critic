"""UI state for the Streamlit app, kept free of Streamlit so it can be tested directly.

Holds the theme: the frame accent, its dark-mode variant and the CSS tokens.
"""

from __future__ import annotations

import colorsys
from typing import Optional

# ----------------------------------------------------------------------------- theme
ACCENT = "#4f3d8f"  # Frame A accent. The one place it is set; tests/test_theme.py
# checks .streamlit/config.toml against it.


def _rgb(hex_: str) -> tuple[float, float, float]:
    h = hex_.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]


def _hex(rgb) -> str:
    return "#" + "".join(f"{round(max(0.0, min(1.0, c)) * 255):02x}" for c in rgb)


def _hls(hex_: str, light: Optional[float] = None, sat: Optional[float] = None) -> str:
    h, l, s = colorsys.rgb_to_hls(*_rgb(hex_))
    return _hex(colorsys.hls_to_rgb(h, l if light is None else light, s if sat is None else sat))


def _mix(a: str, b: str, t: float) -> str:
    """t of the way from a to b."""
    return _hex(tuple(x + (y - x) * t for x, y in zip(_rgb(a), _rgb(b))))


def dark_accent(accent: str = ACCENT) -> str:
    """The accent lightened for dark mode, so it keeps contrast on the dark background."""
    _, l, s = colorsys.rgb_to_hls(*_rgb(accent))
    return _hls(accent, light=max(l, 0.6), sat=min(s * 1.25, 0.55))


LIGHT = {"bg": "#fbfaf8", "surface": "#ffffff", "soft": "#f2eee6", "text": "#1f1d1a", "body": "#34312c",
         "muted": "#7d776d", "rule": "#ebe6dc", "high": "#9b2c2c", "medium": "#a8701c", "low": "#8a8478",
         "ins": "#e6f1e8", "ins-text": "#1f5130", "del": "#f7e4e2", "del-text": "#8a2b24",
         "tip": "#26242b", "tip-text": "#f4f1eb"}
DARK = {"bg": "#16151b", "surface": "#1d1c23", "soft": "#211f27", "text": "#e8e5de", "body": "#d6d2c9",
        "muted": "#9a948a", "rule": "#2e2c35", "high": "#f08a80", "medium": "#e8b061", "low": "#9a948a",
        "ins": "#1e3426", "ins-text": "#a8dcb5", "del": "#3a2224", "del-text": "#f3a9a1",
        "tip": "#ece9e2", "tip-text": "#1d1c23"}


def theme_tokens(accent: str = ACCENT) -> tuple[dict[str, str], dict[str, str]]:
    """(light, dark) CSS tokens. Only the accent varies by tool."""
    da = dark_accent(accent)
    light = {**LIGHT, "accent": accent, "accent-text": accent, "accent-tint": _mix(accent, LIGHT["bg"], 0.9)}
    dark = {**DARK, "accent": da, "accent-text": _hls(da, light=0.8), "accent-tint": _mix(da, DARK["bg"], 0.8)}
    return light, dark


def theme_css(accent: str = ACCENT) -> str:
    """:root tokens for light, overridden for a dark system setting."""
    light, dark = theme_tokens(accent)
    decl = lambda t: " ".join(f"--{k}: {v};" for k, v in t.items())  # noqa: E731
    return f":root {{ {decl(light)} }}\n@media (prefers-color-scheme: dark) {{ :root {{ {decl(dark)} }} }}"
