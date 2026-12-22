# -*- coding: utf-8 -*-
"""Loading a Qt binding and hiding the differences between bindings.

NanoPeriod is developed against PyQt6.  The other bindings differ from it in
a handful of well-known places, all of which are dealt with here, so that
``gui_qt.py`` contains no version checks:

===========================  ==================================================
difference                   handled by
===========================  ==================================================
which package to import      :func:`load` tries PyQt6, PySide6, PyQt5, PySide2
                             and PyQt4 (or what the ``QT_API`` environment
                             variable asks for)
widgets live in ``QtGui``    :attr:`QtBinding.QtWidgets` (Qt 4)
``QActionGroup``, ``QShortcut``  :attr:`QtBinding.QActionGroup`,
moved to ``QtGui`` (Qt 6)    :attr:`QtBinding.QShortcut`
enumerations are scoped      :meth:`QtBinding.enum`
(``Qt.CursorShape.X`` versus
``Qt.X``)
``exec()`` versus            :meth:`QtBinding.exec_`
``exec_()``
file dialogs return a tuple  :meth:`QtBinding.open_file_name`
or a string
Matplotlib canvas module     :attr:`QtBinding.FigureCanvas`,
                             :attr:`QtBinding.NavigationToolbar`
high-DPI scaling opt-in      :meth:`QtBinding.application` (Qt 5)
window icon twice too large  :meth:`QtBinding.set_window_icon` (Qt 5 with
                             monitors of different scaling)
pixels of an image not kept  :meth:`QtBinding.image` (PySide2)
slots with extra parameters  :meth:`QtBinding.connect_checked` (PySide2)
===========================  ==================================================

The test suite is run with PyQt6, PySide6, PyQt5 and PySide2; PyQt4 support is
written to the documented API differences but untested.

Two more pitfalls, to be avoided wherever Qt is used:

* PySide2: ``QAction.menu()`` destroys the menu.  Keep the menus that
  ``addMenu`` returns.
* PyQt: an object that Qt made (``combo.view()``, ``combo.completer()``) loses
  the slots connected to its signals in a garbage collection if nothing but
  those slots refers to its Python wrapper.  Keep a reference to it.

Two bindings must never be mixed in one process, so once a binding has been
imported (by this module or by anybody else) it is the only one considered.
"""

import os
import sys
from importlib import import_module

__all__ = ["QtBinding", "QtUnavailable", "load", "BINDINGS"]

#: name, Qt major version, module holding the widgets, Matplotlib backends to try
BINDINGS = (
    ("PyQt6", 6, "QtWidgets", ("backend_qtagg",)),
    ("PySide6", 6, "QtWidgets", ("backend_qtagg",)),
    ("PyQt5", 5, "QtWidgets", ("backend_qtagg", "backend_qt5agg")),
    ("PySide2", 5, "QtWidgets", ("backend_qtagg", "backend_qt5agg")),
    ("PyQt4", 4, "QtGui", ("backend_qt4agg",)),
)

_loaded = None

#: Enumeration values already looked up by QtBinding.enum: (owner, group, name) -> value.
_ENUMS = {}


class QtUnavailable(ImportError):
    """No usable Qt binding (with a matching Matplotlib backend) was found."""


class QtBinding(object):
    """A loaded Qt binding.

    Attributes
    ----------
    name : str
        ``"PyQt6"``, ``"PySide6"``, ...
    major : int
        Qt major version (6, 5 or 4).
    QtCore, QtGui, QtWidgets : module
        The Qt modules.  ``QtWidgets`` is ``QtGui`` for Qt 4.
    Qt : class
        The ``QtCore.Qt`` namespace.
    FigureCanvas, NavigationToolbar : class
        Matplotlib's canvas widget and its toolbar for this binding.
    """

    def __init__(self, name, major, core, gui, widgets, backend):
        self.name = name
        self.major = major
        self.QtCore = core
        self.QtGui = gui
        self.QtWidgets = widgets
        self.Qt = core.Qt
        # QActionGroup and QShortcut moved from QtWidgets to QtGui with Qt 6.
        self.QActionGroup = getattr(gui, "QActionGroup", None) or widgets.QActionGroup
        self.QShortcut = getattr(gui, "QShortcut", None) or widgets.QShortcut
        self.FigureCanvas = backend.FigureCanvasQTAgg
        self.NavigationToolbar = backend.NavigationToolbar2QT
        #: Whether the windows can follow a change of the system's light or
        #: dark mode while the program runs.  Qt 5 cannot be relied on: when
        #: Windows switches back to light it leaves the buttons in their
        #: dark faces (its per-class palettes are not refreshed), so there the
        #: program fixes the mode at its start (QtBackend.set_ui_mode).
        self.follows_system_live = self.major >= 6

    # -- enumerations ------------------------------------------------------
    @staticmethod
    def enum(owner, group, name):
        """Look up an enumeration value in either spelling.

        ``enum(Qt, "CursorShape", "CrossCursor")`` returns
        ``Qt.CursorShape.CrossCursor`` where enumerations are scoped (Qt 6)
        and ``Qt.CrossCursor`` otherwise.  Each value is looked up once and
        then remembered.
        """
        key = (owner, group, name)
        value = _ENUMS.get(key)
        if value is None:
            scoped = getattr(owner, group, None)
            if scoped is not None and hasattr(scoped, name):
                value = getattr(scoped, name)
            else:
                value = getattr(owner, name)
            _ENUMS[key] = value
        return value

    def qt_enum(self, group, name):
        """Shorthand for an enumeration of the ``Qt`` namespace."""
        return self.enum(self.Qt, group, name)

    # -- small behavioural differences --------------------------------------
    @staticmethod
    def exec_(target):
        """Run an event loop or a modal dialog (``exec`` is ``exec_`` before Qt 6)."""
        run = getattr(target, "exec", None) or getattr(target, "exec_")
        return run()

    def dialog_accepted(self, dialog):
        """Whether a dialog that has been closed was accepted (its result is
        an enumeration value in Qt 6 and a plain number before)."""
        accepted = self.enum(self.QtWidgets.QDialog, "DialogCode", "Accepted")
        return dialog.result() in (accepted, getattr(accepted, "value", accepted))

    @staticmethod
    def pixel_ratio(widget):
        """Physical pixels per logical pixel of a widget, e.g. 1.25 at a
        display scaling of 125 % (Qt 5's ``devicePixelRatio`` is a whole
        number, its fractional ``devicePixelRatioF`` came with Qt 5.6;
        Qt 6 has only the first, fractional)."""
        return float(getattr(widget, "devicePixelRatioF", widget.devicePixelRatio)())

    def without_help_button(self, window):
        """Take the "?" (context help) button off the title bar of *window*,
        before it is shown.  Qt 5 puts it on every dialog on Windows; the
        application-wide switch for that (see :meth:`application`) came with
        Qt 5.10 and only works if it is set before the application exists,
        which another program embedding this one may have made.  Qt 6 does
        not add the button, so nothing changes there."""
        hint = self.qt_enum("WindowType", "WindowContextHelpButtonHint")
        flags = window.windowFlags()
        if flags & hint:
            window.setWindowFlags(flags & ~hint)

    @staticmethod
    def event_point(event):
        """Where a mouse or wheel event happened in its widget, a ``QPoint``
        (``position()``, fractional, since Qt 6; ``pos()`` before)."""
        if hasattr(event, "position"):
            return event.position().toPoint()
        return event.pos()

    def image(self, pixels, width, height, bytes_per_line, image_format):
        """A ``QImage`` that shows the buffer *pixels* (bytes, or a contiguous
        ``memoryview``) without copying it.

        The other bindings keep the buffer alive as long as the image;
        PySide2 does not, so that an image made from a temporary value reads
        freed memory (a crash).  Hence the attribute, which does it in any
        binding.  It belongs to this Python object: an image that Qt goes on
        using without it (on the clipboard) has to be a ``copy()``."""
        image = self.QtGui.QImage(pixels, width, height, bytes_per_line, image_format)
        image.nanoperiod_pixels = pixels
        return image

    @staticmethod
    def connect_checked(signal, callback):
        """Connect a signal that passes a "checked" flag (``triggered`` of a
        checkable action) to ``callback(checked)``.

        For a slot with more parameters than the signal has, such as
        ``lambda checked, callback=callback: ...``, PySide2 picks the variant
        of the signal without the flag; the slot made here has just one."""
        def receive(checked=False):
            callback(checked)
        signal.connect(receive)

    def match_anywhere(self, completer):
        """Have a ``QCompleter`` offer the entries that contain the text
        anywhere, not only at their start (``setFilterMode`` came with Qt 5.2;
        before, it stays with the start)."""
        if hasattr(completer, "setFilterMode"):
            completer.setFilterMode(self.qt_enum("MatchFlag", "MatchContains"))

    @staticmethod
    def can_request_color_scheme(application):
        """Whether Qt can be asked to draw the application dark or light
        (``QStyleHints.setColorScheme``, Qt 6.8 and later)."""
        hints = getattr(application, "styleHints", None)
        return hints is not None and hasattr(hints(), "setColorScheme")

    def request_color_scheme(self, application, dark):
        """Ask Qt to draw the application dark or light, whatever the system
        uses (Qt then also darkens the title bars).  Returns False where Qt
        cannot be asked (:meth:`can_request_color_scheme`); the style may
        still not follow (a light-only style)."""
        if not self.can_request_color_scheme(application):
            return False
        application.styleHints().setColorScheme(
            self.qt_enum("ColorScheme", "Dark" if dark else "Light"))
        return True

    def system_dark(self, application):
        """Whether the color scheme is dark (the system's, or one the program
        asked for), as Qt reports it from 6.5 on, also where the style draws
        light anyway (windowsvista keeps a light palette in Qt 6).  Before
        6.5, or where the scheme is unknown, the palette tells."""
        hints = getattr(application, "styleHints", None)
        scheme = getattr(hints(), "colorScheme", None) if hints is not None else None
        if scheme is not None:
            value = scheme()
            if value == self.qt_enum("ColorScheme", "Dark"):
                return True
            if value == self.qt_enum("ColorScheme", "Light"):
                return False
        window = self.enum(self.QtGui.QPalette, "ColorRole", "Window")
        return application.palette().color(window).lightness() < 128

    @staticmethod
    def color_scheme_changed(application):
        """The signal that tells of a change of the color scheme (the
        system's or the application's), or None before Qt 6.5."""
        hints = getattr(application, "styleHints", None)
        return getattr(hints(), "colorSchemeChanged", None) if hints is not None else None

    @staticmethod
    def style_name(style):
        """The name of a ``QStyle`` ("fusion", "windows11", ...), lower case
        (``QStyle.name()`` since Qt 6.1; its object name before).  A
        ``QProxyStyle`` has no name of its own: that of the style it wraps."""
        base = getattr(style, "baseStyle", None)
        if base is not None:
            style = base()
        name = style.name() if hasattr(style, "name") else style.objectName()
        return str(name or type(style).__name__).lower()

    @staticmethod
    def refresh_toolbar_icons(toolbar):
        """Color the icons of a Matplotlib toolbar again for the current
        palette.  Matplotlib's Qt toolbar fills its icons with the text color
        when the background is dark, but only once, when it is built.  This
        uses its private ``_actions`` and ``_icon`` (Matplotlib 3.3 and
        later); with any other version nothing happens."""
        actions = getattr(toolbar, "_actions", None)
        make_icon = getattr(toolbar, "_icon", None)
        if not actions or make_icon is None:
            return
        for item in getattr(toolbar, "toolitems", ()):
            try:
                text, tip, image, callback = item
                if text and callback in actions:
                    actions[callback].setIcon(make_icon(image + ".png"))
            except Exception:                   # private API: never let it break the program
                continue

    def double_click_interval(self, application):
        """Longest time between the two clicks of a double click, in
        milliseconds, as the system is set up (``styleHints`` since Qt 5; the
        application's own setting in Qt 4)."""
        hints = getattr(application, "styleHints", None)
        if hints is not None:
            return int(hints().mouseDoubleClickInterval())
        return int(self.QtWidgets.QApplication.doubleClickInterval())

    @staticmethod
    def text_highlighted(combo):
        """The signal of a ``QComboBox`` that passes the text of the entry
        highlighted in its list: ``textHighlighted`` (Qt 5.14 and later);
        before, the overload of ``highlighted`` with the text (Qt 6 has only
        the one with the row)."""
        signal = getattr(combo, "textHighlighted", None)
        return signal if signal is not None else combo.highlighted[str]

    def available_geometry(self, widget):
        """The part of the screen *widget* is on that windows may use (without
        the task bar), a ``QRect`` in global coordinates.  (``QWidget.screen``
        came with Qt 5.14; before, ``QDesktopWidget`` tells, which Qt 6
        removed.)"""
        screen = getattr(widget, "screen", None)
        if screen is not None and screen() is not None:
            return screen().availableGeometry()
        return self.QtWidgets.QApplication.desktop().availableGeometry(widget)

    @staticmethod
    def text_width(metrics, text):
        """Advance width of *text* in a ``QFontMetrics``, logical pixels
        (``horizontalAdvance`` since Qt 5.11; ``width`` before, removed in
        Qt 6)."""
        advance = getattr(metrics, "horizontalAdvance", None) or metrics.width
        return advance(text)

    def dark_mode_arguments(self, ui_mode):
        """Command-line arguments for a new ``QApplication`` that set up the
        dark mode of Qt's Windows platform plugin (its option ``darkmode``,
        Qt 5.15 and 6), for the UI mode *ui_mode* (``"light"``, ``"dark"`` or
        None: the system's):

        * light: ``darkmode=0``, any Qt: light title bars and palette even
          on a dark system (from Qt 6.8 asking for the light color scheme
          does that too, but not before);
        * dark or the system's, Qt 5: ``darkmode=2``: on a dark system dark
          title bars and a dark palette, which is how the program learns of
          the system's mode at all (nothing changes on a light system);
          Qt 6 follows the system by itself.

        Nothing outside Windows, before Qt 5, or if ``QT_QPA_PLATFORM`` names
        a platform (the user's choice, e.g. ``offscreen``, wins).  WARNING:
        a ``-platform`` argument from elsewhere is not looked at; the
        program never passes one to the toolkit except this."""
        if sys.platform != "win32" or self.major < 5 or os.environ.get("QT_QPA_PLATFORM"):
            return []
        if ui_mode == "light":
            level = 0
        elif self.major == 5:
            level = 2
        else:
            return []
        return ["-platform", "windows:darkmode=%d" % level]

    def application(self, arguments, ui_mode=None):
        """Return the running ``QApplication`` or create one, with
        :meth:`dark_mode_arguments` for *ui_mode* added to *arguments*.

        WARNING: *arguments* must not hold ``-style`` or ``-platform``: the
        program reads the user's choice of style and platform only from
        ``QT_STYLE_OVERRIDE`` and ``QT_QPA_PLATFORM`` (to respect it), and
        adds the platform's options itself."""
        application = self.QtWidgets.QApplication.instance()
        if application is None:
            arguments = list(arguments) + self.dark_mode_arguments(ui_mode)
            if self.major == 5:
                # Qt 6 scales for high-DPI screens by itself; Qt 5 must be asked
                # before the application object exists.
                for attribute in ("AA_EnableHighDpiScaling", "AA_UseHighDpiPixmaps"):
                    if hasattr(self.Qt, attribute):
                        self.QtCore.QCoreApplication.setAttribute(getattr(self.Qt, attribute))
                # Qt 5 rounds scale factors to whole numbers by default, so a
                # 150 % monitor is treated as 200 %: everything is drawn too
                # large there and the true scaling can no longer be told.
                # Use the exact factor, as Qt 6 does (available from Qt 5.14).
                policy = getattr(self.Qt, "HighDpiScaleFactorRoundingPolicy", None)
                setter = getattr(self.QtGui.QGuiApplication,
                                 "setHighDpiScaleFactorRoundingPolicy", None)
                if policy is not None and setter is not None:
                    setter(policy.PassThrough)
                # Qt 5 gives every dialog a "?" button in its title bar on
                # Windows (context help, which nothing here offers); Qt 6 no
                # longer does.  Off for all dialogs, Qt's own included (5.10+;
                # see also without_help_button).
                if hasattr(self.Qt, "AA_DisableWindowContextHelpButton"):
                    self.QtCore.QCoreApplication.setAttribute(
                        self.Qt.AA_DisableWindowContextHelpButton)
            application = self.QtWidgets.QApplication(list(arguments))
        return application

    def set_window_icon(self, window, icon):
        """Give a top-level window (already shown) its icon.

        Qt 6 needs nothing special.  Qt 5 has a flaw when high-DPI pixmaps
        are enabled (as they are here, and as Matplotlib does): the images
        handed to the window system for the title bar and the task bar are
        enlarged by the highest scale factor of *any* connected screen,
        although the sizes requested are already in device pixels.  With a
        200 % monitor attached, a window on a 100 % monitor then gets the
        32 px image where 16 px was asked for, and 64 px instead of 32 px.
        The setting is read at the moment the icon is installed, so it is
        switched off just for that call.
        """
        attribute = getattr(self.Qt, "AA_UseHighDpiPixmaps", None) if self.major == 5 else None
        application = self.QtCore.QCoreApplication
        if attribute is None or not application.testAttribute(attribute):
            window.setWindowIcon(icon)
            return
        application.setAttribute(attribute, False)
        try:
            window.setWindowIcon(icon)
        finally:
            application.setAttribute(attribute, True)

    def open_file_name(self, parent, caption, directory, filters):
        """``QFileDialog.getOpenFileName`` returning just the path (or ``""``).

        PyQt5 and later return ``(path, selected_filter)``; PyQt4 returns the
        path alone.
        """
        result = self.QtWidgets.QFileDialog.getOpenFileName(parent, caption, directory, filters)
        if isinstance(result, tuple):
            result = result[0]
        return str(result or "")

    def save_file_name(self, parent, caption, directory, filters):
        """``QFileDialog.getSaveFileName`` returning ``(path, selected filter)``
        (``("", "")`` if cancelled).  PyQt4 has a separate function for the
        variant that also tells the filter."""
        dialog = self.QtWidgets.QFileDialog
        ask = getattr(dialog, "getSaveFileNameAndFilter", None) or dialog.getSaveFileName
        result = ask(parent, caption, directory, filters)
        if isinstance(result, tuple):
            return str(result[0] or ""), str(result[1] or "")
        return str(result or ""), ""

    def shift_held(self, qt_event):
        """True if Shift was down when *qt_event* (mouse or key) happened."""
        return self._modifier_held(qt_event, self._modifier_bits()[0])

    def alt_held(self, qt_event):
        """True if Alt was down when *qt_event* (mouse or key) happened."""
        return self._modifier_held(qt_event, self._modifier_bits()[1])

    def ctrl_held(self, qt_event):
        """True if Ctrl was down when *qt_event* (mouse or key) happened
        (the Control key on macOS too, where the program has Qt keep it
        apart from Command)."""
        return self._modifier_held(qt_event, self._modifier_bits()[2])

    def _modifier_bits(self):
        """The bits of Shift, Alt and Ctrl in a set of keyboard modifiers,
        as plain integers (looked up once)."""
        bits = getattr(self, "_bits", None)
        if bits is None:
            bits = self._bits = tuple(
                _flag_value(self.qt_enum("KeyboardModifier", name))
                for name in ("ShiftModifier", "AltModifier", "ControlModifier"))
        return bits

    @staticmethod
    def _modifier_held(qt_event, bit):
        """Whether the keyboard modifier with the integer *bit* was down when
        *qt_event* happened, or ``None`` if the event cannot tell."""
        try:
            modifiers = qt_event.modifiers()
        except (AttributeError, RuntimeError):
            return None
        return bool(_flag_value(modifiers) & bit)


def _flag_value(flags):
    """A set of Qt flags (or one flag) as a plain integer: ``.value`` of the
    Python enumerations of PyQt6 and PySide6, ``int()`` of Qt 5's flags."""
    value = getattr(flags, "value", None)
    return value if isinstance(value, int) else int(flags)


def _already_imported():
    return [entry for entry in BINDINGS if entry[0] + ".QtCore" in sys.modules]


def _candidates(preferred):
    """Bindings to try, in order."""
    loaded = _already_imported()
    if len(loaded) > 1:
        raise QtUnavailable("More than one Qt binding is already imported (%s); they cannot "
                            "be mixed." % ", ".join(entry[0] for entry in loaded))
    if loaded:
        return loaded
    wanted = (preferred or os.environ.get("QT_API") or "").strip().lower()
    if wanted:
        chosen = [entry for entry in BINDINGS if entry[0].lower() == wanted]
        if not chosen:
            raise QtUnavailable("Unknown Qt binding %r; choose one of %s."
                                % (wanted, ", ".join(entry[0] for entry in BINDINGS)))
        return chosen
    return list(BINDINGS)


def load(preferred=None):
    """Import a Qt binding together with its Matplotlib canvas.

    Parameters
    ----------
    preferred : str, optional
        Name of the binding to use (case-insensitive).  By default the
        ``QT_API`` environment variable is honoured, and otherwise the first
        binding that can be imported wins.

    Returns
    -------
    QtBinding
        The same object on every call.

    Raises
    ------
    QtUnavailable
        If no binding could be loaded; the message lists what went wrong.
    """
    global _loaded
    if _loaded is not None:
        return _loaded
    problems = []
    for name, major, widgets_name, backends in _candidates(preferred):
        try:
            core = import_module(name + ".QtCore")
            gui = import_module(name + ".QtGui")
            widgets = import_module(name + "." + widgets_name)
        except Exception as error:               # ImportError, or a broken installation
            problems.append("%s: %s" % (name, error))
            if name + ".QtCore" in sys.modules:
                break                            # half-loaded: no other binding may follow
            continue
        # Make Matplotlib use the binding that was just imported.
        os.environ["QT_API"] = name.lower()
        backend = None
        for backend_name in backends:
            try:
                backend = import_module("matplotlib.backends." + backend_name)
                break
            except Exception as error:
                problems.append("%s with Matplotlib %s: %s" % (name, backend_name, error))
        if backend is None:
            break                                # the binding is loaded; cannot try another
        _loaded = QtBinding(name, major, core, gui, widgets, backend)
        return _loaded
    raise QtUnavailable("No usable Qt binding found. "
                        + ("; ".join(problems) if problems else
                           "Install PyQt6 (or PySide6, PyQt5, PySide2)."))
