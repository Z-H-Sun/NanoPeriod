"""Switch NanoPeriod between dark and light while it runs (F12), to check that
the program follows a change of the UI mode.

NanoPeriod fixes its UI mode at startup with ``--ui-mode light|dark``; without
it, it does what Qt does and follows the system, which may change while the
program runs.  That is rare, but the program is meant to follow it: windows,
read-only text boxes, Fusion's frames, the icons of the plots' toolbars, and
the plots themselves (unless their scheme was chosen with ``--plot-mode`` or
in the menu Theme).  This script makes such a change on demand, without
touching the Windows setting, so that it can be checked.

    python tests/try_dark_mode.py [--scheme dark|light|auto]
                                  [--style windows11|fusion|windowsvista]
                                  [--palette]
                                  [NanoPeriod arguments...]

``--scheme`` is the mode to start in (``auto``: the system's).  F12 in any
window switches between dark and light.

How the mode is switched:
- From Qt 6.8, with ``QStyleHints.setColorScheme``, as the system would.
- Before (Qt 5, or Qt 6 before 6.8), Qt cannot be told.  The script then
  uses the Fusion style with the program's own palettes (those of
  ``--ui-mode`` where Qt cannot be asked, ``gui_qt.ui_palette``): Fusion
  draws with whatever palette it is given, so the widgets are dark even on a
  light Windows (the title bars stay light: Windows draws them).
  ``--palette`` takes this way on any Qt, for comparison.

Notes:
- The "windowsvista" style draws only light; "windows11" (the default on
  Windows 11 from Qt 6.7) and "fusion" draw both.
- A tool for trying the program by hand, not a test: pytest does not collect
  it, and nothing here is imported by the program.
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))           # the repository root

# The program's own Qt layer: the binding NanoPeriod picks, and its helpers.
from gui_qt import QtCore, QtWidgets, is_dark_palette, qt, ui_palette  # noqa: E402


class _Toggle(QtCore.QObject):
    """Sets the mode, and F12 anywhere switches it."""

    def __init__(self, application, by_palette):
        super(_Toggle, self).__init__(application)
        self._application = application
        self._by_palette = by_palette
        self._key_press = qt.enum(QtCore.QEvent, "Type", "KeyPress")
        self._f12 = qt.qt_enum("Key", "Key_F12")
        self.dark = is_dark_palette(application.palette())

    def set_dark(self, dark):
        self.dark = dark
        if self._by_palette:
            self._application.setPalette(ui_palette(dark, self._application.style()))
        else:
            qt.request_color_scheme(self._application, dark)

    def eventFilter(self, watched, event):
        if (event.type() == self._key_press and event.key() == self._f12
                and not event.isAutoRepeat()):
            self.set_dark(not self.dark)
            print("UI mode:", "dark" if self.dark else "light")
            return True
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scheme", choices=("dark", "light", "auto"), default="dark")
    parser.add_argument("--style", help="Qt widget style, e.g. windows11, fusion")
    parser.add_argument("--palette", action="store_true",
                        help="Fusion with the program's own palettes, as on Qt before 6.8")
    ours, rest = parser.parse_known_args()

    print("Qt", QtCore.qVersion(), "| styles:", ", ".join(QtWidgets.QStyleFactory.keys()))
    application = qt.application(sys.argv[:1])
    # Where Qt cannot be asked for a color scheme (before 6.8), the palette is the way.
    by_palette = ours.palette or not qt.can_request_color_scheme(application)
    if by_palette:
        if ours.style and ours.style.lower() != "fusion":
            print("(the program's palettes need Fusion; --style %s ignored)" % ours.style)
        application.setStyle("Fusion")
    elif ours.style:
        application.setStyle(ours.style)
    toggle = _Toggle(application, by_palette)
    if ours.scheme != "auto":
        toggle.set_dark(ours.scheme == "dark")
    print("style:", qt.style_name(application.style()), "| dark:", toggle.dark,
          "| by", "palette" if by_palette else "color scheme", "(F12 switches)")
    application.installEventFilter(toggle)

    import NanoPeriod       # reuses the QApplication made above
    return NanoPeriod.main(rest)


if __name__ == "__main__":
    sys.exit(main())
