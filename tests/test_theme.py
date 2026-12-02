"""The app is light only, and the frame accent is set once, in ui_state.ACCENT. This checks\n.streamlit/config.toml pins light and uses that accent."""

import re
from pathlib import Path

from deep_method_critic import ui_state as us

CONFIG = Path(__file__).resolve().parent.parent / ".streamlit" / "config.toml"


def _tables(text: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    cur = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#"):
            continue
        if m := re.fullmatch(r"\[([\w.]+)\]", line):
            cur = out.setdefault(m.group(1), {})
        elif cur is not None and (m := re.fullmatch(r'(\w+)\s*=\s*"([^"]*)".*', line)):
            cur[m.group(1)] = m.group(2)
    return out


def test_light_theme_pinned_with_the_frame_accent():
    t = _tables(CONFIG.read_text())
    theme = t.get("theme", {})
    assert theme.get("base") == "light", "light only: the app's custom HTML uses light colours"
    assert theme.get("primaryColor") == us.ACCENT
    assert "theme.dark" not in t and "theme.light" not in t
