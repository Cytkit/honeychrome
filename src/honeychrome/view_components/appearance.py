"""
The application's appearance: follow the operating system, or force light
or dark.

``apply_appearance`` is called once at startup, after the Fusion style is
set and before any window is built, because the plotting library and the
plugins read the palette when they start; a change in App Configuration
takes effect at the next start.

Auto keeps the system's palette, with one correction: on macOS in dark
mode the Inactive colour group has black button text while the Active
group has white, and a window turns inactive whenever a popup (a combo box
list, a menu) or another window takes focus, so combo boxes and buttons
showed black text on a dark background. Button text therefore follows the
Active colour in every state.

Light and Dark ask Qt for that colour scheme (so that, where the platform
supports it, title bars and native file dialogs match) and set an explicit
palette with the same colours in the Active and Inactive groups, so the
look does not change when a window loses focus.
"""

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette

AUTO = 'auto'
LIGHT = 'light'
DARK = 'dark'
APPEARANCES = {AUTO: 'Auto (follow the system)', LIGHT: 'Light', DARK: 'Dark'}

_DARK_COLOURS = {
    QPalette.ColorRole.Window: '#323232',
    QPalette.ColorRole.WindowText: '#ffffff',
    QPalette.ColorRole.Base: '#1e1e1e',
    QPalette.ColorRole.AlternateBase: '#2a2a2a',
    QPalette.ColorRole.ToolTipBase: '#3c3c3c',
    QPalette.ColorRole.ToolTipText: '#ffffff',
    QPalette.ColorRole.PlaceholderText: '#8a8a8a',
    QPalette.ColorRole.Text: '#ffffff',
    QPalette.ColorRole.Button: '#323232',
    QPalette.ColorRole.ButtonText: '#ffffff',
    QPalette.ColorRole.BrightText: '#ff6b6b',
    QPalette.ColorRole.Light: '#4a4a4a',
    QPalette.ColorRole.Midlight: '#3e3e3e',
    QPalette.ColorRole.Mid: '#2a2a2a',
    QPalette.ColorRole.Dark: '#1e1e1e',
    QPalette.ColorRole.Shadow: '#000000',
    QPalette.ColorRole.Highlight: '#314f78',
    QPalette.ColorRole.HighlightedText: '#ffffff',
    QPalette.ColorRole.Link: '#6ea8fe',
    QPalette.ColorRole.LinkVisited: '#b48ead',
}
_DISABLED_TEXT = {DARK: '#7f7f7f', LIGHT: '#a0a0a0'}
_TEXT_ROLES = (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText)


def _dark_palette() -> QPalette:
    palette = QPalette()
    for role, colour in _DARK_COLOURS.items():
        palette.setColor(role, QColor(colour))
    return palette


def _set_disabled_text(palette: QPalette, colour: str):
    for role in _TEXT_ROLES:
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(colour))


def _match_inactive(palette: QPalette, roles):
    for role in roles:
        palette.setColor(QPalette.ColorGroup.Inactive, role,
                         palette.color(QPalette.ColorGroup.Active, role))


def apply_appearance(app, mode: str):
    """Set *app*'s palette for *mode* ('auto', 'light' or 'dark'); an
    unknown mode is treated as 'auto'."""
    hints = app.styleHints()
    if mode in (LIGHT, DARK) and hasattr(hints, 'setColorScheme'):
        hints.setColorScheme(Qt.ColorScheme.Dark if mode == DARK else Qt.ColorScheme.Light)
    if mode == DARK:
        palette = _dark_palette()
    elif mode == LIGHT:
        palette = app.style().standardPalette()
    else:
        palette = app.palette()
        _match_inactive(palette, (QPalette.ColorRole.ButtonText,))
        app.setPalette(palette)
        return
    _match_inactive(palette, [r for r in QPalette.ColorRole
                              if r not in (QPalette.ColorRole.NoRole, QPalette.ColorRole.NColorRoles)])
    _set_disabled_text(palette, _DISABLED_TEXT[mode])
    app.setPalette(palette)
