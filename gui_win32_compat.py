"""What only Windows needs: dark title bars where Qt does not ask Windows for
them, and round marks for the single-choice entries of the windows11 style's
menus.

Dark title bars
---------------

The program's dark mode is its own palette where Qt cannot be asked for a
color scheme (Qt 5, and Qt 6 before 6.8).  Qt draws the windows with it, but
Windows draws the title bars, and on a light system it keeps them light.  The
functions here ask Windows for dark ones, the way Windows' own programs do:

* ``SetPreferredAppMode`` (uxtheme.dll, ordinal 135, undocumented; from
  Windows 10 build 18334) with ``ForceDark``, for the whole process: the
  title bar's menu (the system menu) is then dark too;
* for each window, before it is shown: ``SetWindowTheme`` with
  ``DarkMode_Explorer`` and ``DwmSetWindowAttribute`` with
  ``DWMWA_USE_IMMERSIVE_DARK_MODE``.

Only for windows that have not been shown yet: a window already on the
screen keeps its title bar until it is redrawn, which nothing here does (the
UI mode does not change while the program runs, see
``QtBackend.set_ui_mode``).  Nothing here makes anything light again.

Imported only on Windows (``os.name == "nt"``).  Each call is guarded: on a
Windows without these functions, or one that changed them, the title bars
simply stay as they are.

Single-choice menu entries
--------------------------

The windows11 style (Qt 6.7 and later, built for Windows only) marks the
chosen entry of a single-choice group (an exclusive ``QActionGroup``) with
the same check mark as an option that is on.  :func:`radio_menu_style`
wraps it in a style that draws such an entry without the check mark and puts
a dot where the mark would be, in the color the mark has (the palette's text
color when the entry is drawn; everything else is still drawn by windows11,
which takes some of its colors from the UI mode when it is made: after a
new mode, a new style is needed, see ``gui_qt.radio_menus``).  The dot is drawn straight into the menu's
picture, in logical pixels, so it is as sharp at any display scaling.
"""

import ctypes
import sys

#: ``DWMWA_USE_IMMERSIVE_DARK_MODE``: 19 on Windows 10 before 20H1, 20 from
#: then on (and on Windows 11).  Tried in this order.
DWMWA_USE_IMMERSIVE_DARK_MODE = (19, 20)
#: The ordinal of ``SetPreferredAppMode`` in uxtheme.dll, and its mode
#: ``ForceDark`` (0: Default, 1: AllowDark, 2: ForceDark, 3: ForceLight).
SET_PREFERRED_APP_MODE = 135
FORCE_DARK = 2
#: The theme of Explorer's dark windows.
DARK_THEME = u"DarkMode_Explorer"

#: Where windows11 puts its check mark (Qt 6.10 to 6.12): the entry's
#: rectangle less MENU_ITEM_MARGIN on each side, then CHECK_OFFSET in from its
#: left edge (mirrored for right-to-left), a box of width ``PM_IndicatorWidth``
#: over the rest of the height.
MENU_ITEM_MARGIN = 2
CHECK_OFFSET = 6
#: The dot's diameter, a fraction of the height of the menu's text.
DOT_SIZE = 0.4

#: The first Windows 10 builds with dark title bars (1809) and with
#: ``SetPreferredAppMode`` (an Insider build just before 1903).
FIRST_DARK_BUILD = 17763
FIRST_APP_MODE_BUILD = 18334


def windows_version():
    """The (major, minor, build) of Windows itself (``platform_version``,
    Python 3.6 and later), not the one the process may be told it runs on."""
    version = sys.getwindowsversion()
    real = getattr(version, "platform_version", None)
    if real:
        return tuple(real[:3])
    return version.major, version.minor, version.build


def _support(version=None):
    """What *version* (default: this Windows) offers: ``(title_bars,
    app_mode)``, whether it has dark title bars and ``SetPreferredAppMode``.
    A version after Windows 10 (10.0) is taken to have both, whatever its
    build number."""
    major, minor, build = version or windows_version()
    if major < 10:
        return False, False
    later = (major, minor) > (10, 0)
    return later or build >= FIRST_DARK_BUILD, later or build >= FIRST_APP_MODE_BUILD


def dark_title_bars_possible(version=None):
    """Whether *version* (default: this Windows) has dark title bars."""
    return _support(version)[0]


def prefer_dark():
    """Ask Windows to draw the menus it draws for the program (the system
    menu) dark: ``SetPreferredAppMode(ForceDark)``.  To be called once,
    before the first window is shown.  Returns whether it was done."""
    if not _support()[1]:
        return False
    try:
        function = ctypes.WinDLL("uxtheme")[SET_PREFERRED_APP_MODE]
        function.argtypes = [ctypes.c_int]
        function.restype = ctypes.c_int
        function(FORCE_DARK)
    except Exception:                           # undocumented: may be gone or changed
        return False
    return True


def darken_title_bar(handle):
    """Give the window *handle* (an ``HWND``, a number) a dark title bar.
    To be called before the window is shown.  Returns whether Windows took
    it."""
    if not dark_title_bars_possible():
        return False
    try:
        set_theme = ctypes.WinDLL("uxtheme").SetWindowTheme
        set_theme.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_wchar_p]
        set_theme.restype = ctypes.c_long
        if set_theme(handle, DARK_THEME, None) != 0:
            return False
        set_attribute = ctypes.WinDLL("dwmapi").DwmSetWindowAttribute
        set_attribute.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint]
        set_attribute.restype = ctypes.c_long
        on = ctypes.c_int(1)
        for attribute in DWMWA_USE_IMMERSIVE_DARK_MODE:
            if set_attribute(handle, attribute, ctypes.byref(on), ctypes.sizeof(on)) == 0:
                return True
    except Exception:
        pass
    return False


_radio_menu_style = None


def radio_menu_style(qt, key="windows11"):
    """A new style that draws like *key* (one of ``QStyleFactory.keys()``),
    except that the chosen entry of a single-choice menu group gets a dot
    instead of a check mark (see the module's notes).  *qt* is the program's
    Qt binding (``gui_qt_compat.QtBinding``).  The style's own name is
    empty; its ``baseStyle`` tells which it is."""
    global _radio_menu_style
    if _radio_menu_style is None:
        _radio_menu_style = _radio_menu_class(qt)
    return _radio_menu_style(key)


def _radio_menu_class(qt):
    """The class of :func:`radio_menu_style`, made with the binding *qt*."""
    QtCore, QtGui, QtWidgets = qt.QtCore, qt.QtGui, qt.QtWidgets
    style_class = QtWidgets.QStyle
    item_class = QtWidgets.QStyleOptionMenuItem
    menu_item = qt.enum(style_class, "ControlElement", "CE_MenuItem")
    exclusive = qt.enum(item_class, "CheckType", "Exclusive")
    indicator_width = qt.enum(style_class, "PixelMetric", "PM_IndicatorWidth")
    antialiasing = qt.enum(QtGui.QPainter, "RenderHint", "Antialiasing")
    no_pen = qt.qt_enum("PenStyle", "NoPen")

    class RadioMenuStyle(QtWidgets.QProxyStyle):

        def drawControl(self, element, option, painter, widget=None):
            if (element != menu_item or not getattr(option, "checked", False)
                    or option.checkType != exclusive):
                return super(RadioMenuStyle, self).drawControl(element, option, painter, widget)
            # The entry as if it were not chosen: no check mark, the same
            # layout (the check column stays, the menu still has checkable
            # entries); an icon would show in its "off" state.
            plain = item_class(option)
            plain.checked = False
            super(RadioMenuStyle, self).drawControl(element, plain, painter, widget)
            rect = option.rect.adjusted(MENU_ITEM_MARGIN, MENU_ITEM_MARGIN,
                                        -MENU_ITEM_MARGIN, -MENU_ITEM_MARGIN)
            box = QtCore.QRect(rect.x() + CHECK_OFFSET, rect.y(),
                               self.proxy().pixelMetric(indicator_width, option, widget),
                               rect.height())
            box = style_class.visualRect(option.direction, option.rect, box)
            radius = 0.5 * DOT_SIZE * option.fontMetrics.height()
            painter.save()
            painter.setRenderHint(antialiasing)
            painter.setPen(no_pen)
            painter.setBrush(option.palette.text().color())
            painter.drawEllipse(QtCore.QRectF(box).center(), radius, radius)
            painter.restore()
            return None

    return RadioMenuStyle
