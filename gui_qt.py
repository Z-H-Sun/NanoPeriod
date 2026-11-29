# -*- coding: utf-8 -*-
"""The Qt backend: windows, buttons and dialogs.

This is the only module that touches Qt widgets, and it contains no program
logic: every user action is forwarded to the controller, and the controller
tells the view what to display (see :mod:`gui_base`).  Differences between Qt
bindings are hidden by :mod:`gui_qt_compat`, so nothing here depends on the
binding in use.

Importing this module loads a Qt binding; if none is available the import
fails with :class:`gui_qt_compat.QtUnavailable` (an ``ImportError``), which
:func:`gui_base.load_backend` turns into a readable message.

Main window::

    [Open...] [Full viewport] [x] Auto contrast                    [Analyze]
    file name, size, what was cropped, pixel size and where it comes from
    +-----------------------------------------------------------------+
    |                 micrograph with region of interest              |
    +-----------------------------------------------------------------+
    Region: 1024 x 702 px (1.905 x 1.306 um)
    hint / latest result

The result figure appears in a second window, which is reused for every
analysis and has Matplotlib's navigation toolbar (zoom, pan, save) and a menu
bar with three single-choice menus: Integration, Scale and Colormap.
"""

import os

import gui_qt_compat
from gui_base import COLORMAP_CHOICES, SCALE_CHOICES, WEIGHTING_CHOICES, Backend, View

__all__ = ["QtBackend", "QtView"]

qt = gui_qt_compat.load()
QtCore, QtGui, QtWidgets, Qt = qt.QtCore, qt.QtGui, qt.QtWidgets, qt.Qt

IMAGE_FILTERS = u"Micrographs (*.tif *.tiff *.png *.jpg *.jpeg *.bmp);;All files (*)"

_CURSOR_SHAPES = {
    "arrow": "ArrowCursor",
    "cross": "CrossCursor",
    "resize_ew": "SizeHorCursor",
    "resize_ns": "SizeVerCursor",
    "resize_nwse": "SizeFDiagCursor",
    "resize_nesw": "SizeBDiagCursor",
    "wait": "WaitCursor",
}


#: Folder with the pre-rendered cursor and icon images (see ``tools/``).
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

#: Cursor objects by ``(shape name, display scaling in percent)``; created on
#: first use and kept for the lifetime of the application.  A window moved to
#: a monitor with another scaling simply adds entries for that scaling.
_CURSORS = {}
#: Display scalings (percent) for which a rotation cursor exists.  The files
#: are named after their size in pixels, ``data/rotate_<size>.png`` with
#: size = 24 px x scaling (see ``tools/build_cursors.py``).
_CURSOR_SCALES = (100, 125, 150, 175, 200)
_CURSOR_BASE_SIZE = 24
#: Sizes for which ``data/app_<n>.png`` exists (see ``tools/build_icons.py``).
_ICON_SIZES = (16, 24, 32, 48, 64, 256)


def _scaling(widget):
    """Display scaling (percent) of the monitor a widget is on, rounded to
    the nearest scaling for which images exist."""
    ratio = float(getattr(widget, "devicePixelRatioF", widget.devicePixelRatio)())
    return min(_CURSOR_SCALES, key=lambda percent: abs(percent - 100.0 * ratio))


def _rotate_cursor(scale):
    """The circular-arrow cursor (Qt has no standard one for rotation),
    loaded from the image made for the display scaling *scale* (percent)."""
    path = os.path.join(DATA_DIR, "rotate_%d.png" % (_CURSOR_BASE_SIZE * scale // 100))
    pixmap = QtGui.QPixmap(path)
    if pixmap.isNull():
        raise IOError("cannot load %s" % path)
    # Tell Qt the image is already scaled, so it is shown 24 logical pixels
    # wide with the hot spot (in logical pixels) at its centre.
    pixmap.setDevicePixelRatio(scale / 100.0)
    return QtGui.QCursor(pixmap, 12, 12)


def _application_icon():
    """The program icon with all its sizes.

    A ``QIcon`` holds several images and Qt picks the one that fits each use
    (title bar, task bar, Alt+Tab).  This is the application-wide default;
    the program's own windows get :func:`_window_icon`, which also follows
    the scaling of the monitor.
    """
    icon = QtGui.QIcon()
    for size in _ICON_SIZES:
        path = os.path.join(DATA_DIR, "app_%d.png" % size)
        if os.path.exists(path):
            icon.addFile(path, QtCore.QSize(size, size))
    return icon


class _WindowIconEngine(QtGui.QIconEngine):
    """Icon source for a window on a monitor with a given relative scaling.

    Qt asks for the title-bar and task-bar images once, when the icon is
    installed, at the sizes that suit the *primary* monitor (16 and 32 px at
    100 %).  For a window on a monitor with another scaling the window
    system then stretches those images.  This engine answers such a request
    with the image made for the requested size times *factor* (the scaling
    of the window's monitor relative to the primary one), so that e.g. the
    24 and 48 px designs are used on a 150 % monitor.
    """

    def __init__(self, factor):
        super(_WindowIconEngine, self).__init__()
        self._factor = float(factor)

    def pixmap(self, size, mode, state):
        wanted = max(1, int(round(size.width() * self._factor)))
        source = ([s for s in _ICON_SIZES if s >= wanted] or [_ICON_SIZES[-1]])[0]
        pixmap = QtGui.QPixmap(os.path.join(DATA_DIR, "app_%d.png" % source))
        if source != wanted and not pixmap.isNull():
            pixmap = pixmap.scaled(wanted, wanted,
                                   qt.qt_enum("AspectRatioMode", "KeepAspectRatio"),
                                   qt.qt_enum("TransformationMode", "SmoothTransformation"))
        return pixmap

    def paint(self, painter, rect, mode, state):
        painter.drawPixmap(rect, self.pixmap(rect.size(), mode, state))

    def clone(self):
        return _WindowIconEngine(self._factor)


#: Window icons by relative monitor scaling, kept for the lifetime of the
#: application (like the cursors).
_WINDOW_ICONS = {}


def _true_scaling(screen):
    """Scaling of a screen as set in the system (1.5 for 150 %).

    Qt 5 rounds its own scale factor to a whole number and compensates
    through the logical DPI; the product of the two is the real value under
    both Qt 5 and Qt 6.
    """
    return float(screen.devicePixelRatio()) * screen.logicalDotsPerInch() / 96.0


def _window_icon(window):
    """The icon for a top-level window, made for the monitor it is on."""
    handle = window.windowHandle()
    screen = handle.screen() if handle is not None else None
    primary = QtWidgets.QApplication.primaryScreen()
    factor = 1.0
    if screen is not None and primary is not None:
        factor = round(_true_scaling(screen) / _true_scaling(primary), 3)
    if factor not in _WINDOW_ICONS:
        _WINDOW_ICONS[factor] = QtGui.QIcon(_WindowIconEngine(factor))
    return _WINDOW_ICONS[factor]


class _MainWindow(QtWidgets.QMainWindow):
    """Main window that accepts dropped files and closes its companions."""

    def __init__(self, view):
        super(_MainWindow, self).__init__()
        self._view = view
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            event.acceptProposedAction()
            # Open after the drop has finished, so the drag source is not blocked.
            QtCore.QTimer.singleShot(0, lambda: self._view.controller.open_image(paths[0]))

    def closeEvent(self, event):
        self._view.close_result()
        super(_MainWindow, self).closeEvent(event)


class _ResultToolbar(qt.NavigationToolbar):
    """Matplotlib's toolbar without "Configure subplots".

    That dialog adjusts margins by hand or with ``tight_layout``, both of
    which clash with the constrained layout of the result figure (its
    "Tight layout" button raises an error).
    """

    toolitems = [item for item in qt.NavigationToolbar.toolitems if item[0] != "Subplots"]


class QtView(View):
    """Qt implementation of :class:`gui_base.View`."""

    def __init__(self, controller):
        self.controller = controller
        self.canvas = None
        self._result_window = None
        self._result_canvas = None
        self._result_toolbar = None
        self._result_headline = None
        self._result_details = None
        self._message = None
        self._watching_result_screen = False
        self._cursor_shape = None
        self._watching_screen = False

        self.window = _MainWindow(self)
        central = QtWidgets.QWidget()
        self.window.setCentralWidget(central)
        self._layout = QtWidgets.QVBoxLayout(central)
        self._layout.setContentsMargins(10, 8, 10, 8)
        self._layout.setSpacing(6)

        # -- row of controls -----------------------------------------------
        controls = QtWidgets.QHBoxLayout()
        controls.setSpacing(8)
        self._layout.addLayout(controls)
        self._open = self._button(controls, u"Open…", controller.open_dialog, "Ctrl+O",
                                  u"Open a micrograph (Ctrl+O); files can also be dropped here")
        self._full = self._button(controls, u"Full viewport", controller.reset_roi, None,
                                  u"Select everything that is displayed as the region to analyse")
        self._contrast = QtWidgets.QCheckBox(u"Auto contrast")
        self._contrast.setToolTip(u"Show the image with automatic brightness and contrast "
                                  u"(display only; the analysis always uses the original data)")
        self._contrast.toggled.connect(lambda checked: controller.set_auto_contrast(checked))
        controls.addWidget(self._contrast)
        self._physical = QtWidgets.QCheckBox(u"Physical unit")
        self._physical.setToolTip(u"Show sizes below the image in nm instead of pixels")
        self._physical.toggled.connect(lambda checked: controller.set_physical_unit(checked))
        controls.addWidget(self._physical)
        controls.addStretch(1)
        self._analyze = self._button(controls, u"Analyze", controller.analyze, "Ctrl+Return",
                                     u"Fourier-analyse the selected region (Ctrl+Enter)")
        self._analyze.setDefault(True)
        font = self._analyze.font()
        font.setBold(True)
        self._analyze.setFont(font)
        self._analyze.setMinimumWidth(110)

        # -- text above and below the image --------------------------------
        # Above: pixel size | scale bar, then viewport | original file.
        # Below: region on the left half, measuring line on the right half.
        self._scale, self._scalebar = self._label_row()
        self._viewport, self._original = self._label_row()
        self._image_row = self._layout.count()           # the canvas is inserted here
        self._roi, self._line = self._label_row()
        self._status = self._label(selectable=True)
        self._layout.addWidget(self._status)

        screen = QtWidgets.QApplication.primaryScreen()
        available = screen.availableGeometry() if screen is not None else None
        width, height = 1040, 860
        if available is not None:
            width = min(width, available.width() - 40)
            height = min(height, available.height() - 80)
        self.window.resize(width, height)

    # -- construction helpers ----------------------------------------------
    @staticmethod
    def _button(layout, text, callback, shortcut, tip):
        button = QtWidgets.QPushButton(text)
        # ``clicked`` passes a "checked" flag, which the callbacks do not take.
        button.clicked.connect(lambda checked=False: callback())
        if shortcut:
            button.setShortcut(QtGui.QKeySequence(shortcut))
        button.setToolTip(tip)
        layout.addWidget(button)
        return button

    @staticmethod
    def _label(selectable=False):
        label = QtWidgets.QLabel()
        label.setWordWrap(True)
        if selectable:
            label.setTextInteractionFlags(
                qt.qt_enum("TextInteractionFlag", "TextSelectableByMouse"))
        return label

    def _label_row(self):
        """Add a line of two rich-text labels, each taking half of the width."""
        row = QtWidgets.QHBoxLayout()
        labels = (self._label(selectable=True), self._label(selectable=True))
        for label in labels:
            label.setTextFormat(qt.qt_enum("TextFormat", "RichText"))
            row.addWidget(label, 1)
        self._layout.addLayout(row)
        return labels

    # -- window --------------------------------------------------------------
    def show(self):
        self.window.show()
        handle = self.window.windowHandle()      # exists once the window is shown
        if handle is not None and not self._watching_screen:
            handle.screenChanged.connect(self._screen_changed)
            self._watching_screen = True
        qt.set_window_icon(self.window, _window_icon(self.window))

    def close(self):
        self.close_result()
        self.window.close()

    def close_result(self):
        if self._result_window is not None:
            self._result_window.close()

    def set_title(self, text):
        self.window.setWindowTitle(text)

    # -- canvases ------------------------------------------------------------
    def make_image_canvas(self, figure):
        canvas = qt.FigureCanvas(figure)
        canvas.setMinimumSize(420, 300)
        policy = qt.enum(QtWidgets.QSizePolicy, "Policy", "Expanding")
        canvas.setSizePolicy(policy, policy)
        # Matplotlib only receives key events while its widget has the focus;
        # take it whenever the mouse enters, so that Shift is noticed.
        canvas.setFocusPolicy(qt.qt_enum("FocusPolicy", "StrongFocus"))
        canvas.mpl_connect("figure_enter_event", lambda event: canvas.setFocus())
        self._layout.insertWidget(self._image_row, canvas, 1)
        self.canvas = canvas
        return canvas

    def set_cursor(self, shape):
        if self.canvas is None:
            return
        self._cursor_shape = shape
        key = (shape, _scaling(self.canvas))
        if key not in _CURSORS:
            if shape == "rotate":
                try:
                    cursor = _rotate_cursor(key[1])
                except Exception:               # never let a cursor break the program
                    cursor = QtGui.QCursor(qt.qt_enum("CursorShape", "PointingHandCursor"))
            else:
                # System cursors are scaled by the system; they are cached
                # under the same kind of key only for uniformity.
                cursor = QtGui.QCursor(qt.qt_enum("CursorShape", _CURSOR_SHAPES[shape]))
            _CURSORS[key] = cursor
        self.canvas.setCursor(_CURSORS[key])

    def _screen_changed(self, screen=None):
        """The window moved to another monitor: use the cursor image made for
        its scaling."""
        if self._cursor_shape is not None:
            self.set_cursor(self._cursor_shape)
        qt.set_window_icon(self.window, _window_icon(self.window))

    def shift_pressed(self, event):
        # Ask Qt itself: unlike Matplotlib's key tracking, this does not depend
        # on the canvas having had the keyboard focus when Shift went down.
        native = getattr(event, "guiEvent", None)
        if native is not None:
            held = qt.shift_held(native)
            if held is not None:
                return held
        return View.shift_pressed(self, event)

    # -- text ----------------------------------------------------------------
    def set_info(self, scale, scalebar, viewport, original):
        self._scale.setText(self._readout(u"Scale", scale))
        self._scalebar.setText(self._readout(u"Scalebar", scalebar))
        self._viewport.setText(self._readout(u"Viewport", viewport))
        self._original.setText(self._readout(u"Original", original))

    @staticmethod
    def _readout(name, text):
        """``<b>name</b> text`` with the text made safe for rich-text display."""
        safe = text.replace(u"&", u"&amp;").replace(u"<", u"&lt;").replace(u">", u"&gt;")
        return u"<b>%s</b>&nbsp; %s" % (name, safe)

    def set_roi_text(self, text):
        self._roi.setText(self._readout(u"Region", text))

    def set_line_text(self, text):
        self._line.setText(self._readout(u"Line", text))

    def set_status(self, text):
        self._status.setText(text)

    # -- controls ------------------------------------------------------------
    def set_image_loaded(self, loaded):
        for widget in (self._full, self._contrast, self._analyze):
            widget.setEnabled(bool(loaded))

    def set_auto_contrast(self, enabled):
        self._contrast.blockSignals(True)
        self._contrast.setChecked(bool(enabled))
        self._contrast.blockSignals(False)

    def set_physical_unit(self, checked, available):
        self._physical.blockSignals(True)
        self._physical.setChecked(bool(checked))
        self._physical.blockSignals(False)
        self._physical.setEnabled(bool(available))

    # -- dialogs -------------------------------------------------------------
    def ask_open_path(self, directory):
        return qt.open_file_name(self.window, u"Open micrograph", directory or "", IMAGE_FILTERS)

    def show_error(self, title, message):
        # Shown window-modal instead of with exec(): the box blocks the window
        # but does not start a nested event loop.  (Note for testing: with
        # Qt 5, showing a QMessageBox crashes the *off-screen* platform.)
        box = QtWidgets.QMessageBox(self.window)
        box.setIcon(qt.enum(QtWidgets.QMessageBox, "Icon", "Warning"))
        box.setWindowTitle(title)
        box.setText(message)
        box.setAttribute(qt.qt_enum("WidgetAttribute", "WA_DeleteOnClose"))
        box.setWindowModality(qt.qt_enum("WindowModality", "WindowModal"))
        self._message = box
        box.show()

    # -- result --------------------------------------------------------------
    def make_result_canvas(self, figure):
        # A window of its own, without a parent: a child window would always
        # stay in front of the main window and hide the region to be changed.
        # (The main window closes it when it is closed itself.)
        self._result_window = QtWidgets.QMainWindow()
        self._result_window.resize(1180, 640)
        content = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(content)
        layout.setContentsMargins(8, 8, 8, 8)
        canvas = qt.FigureCanvas(figure)
        policy = qt.enum(QtWidgets.QSizePolicy, "Policy", "Expanding")
        canvas.setSizePolicy(policy, policy)
        layout.addWidget(canvas, 1)
        self._result_toolbar = _ResultToolbar(canvas, content)
        layout.addWidget(self._result_toolbar)
        self._result_headline = self._label(selectable=True)
        font = self._result_headline.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() + 2.0)
        self._result_headline.setFont(font)
        layout.addWidget(self._result_headline)
        self._result_details = self._label(selectable=True)
        layout.addWidget(self._result_details)
        self._result_window.setCentralWidget(content)
        self._result_canvas = canvas

        # Single-choice menus; the controller holds the state and tells which
        # entry to mark (set_result_options).
        controller = self.controller
        bar = self._result_window.menuBar()
        self._weighting_actions = self._choice_menu(
            bar.addMenu(u"&Integration"), WEIGHTING_CHOICES, controller.set_weighting)
        scale_menu = bar.addMenu(u"&Scale")
        self._scale_actions = self._choice_menu(
            scale_menu, SCALE_CHOICES, controller.set_profile_scale)
        # An independent option below the choices: lengths in nm or in pixels.
        scale_menu.addSeparator()
        self._result_physical = scale_menu.addAction(u"Physical unit")
        self._result_physical.setCheckable(True)
        self._result_physical.triggered.connect(
            lambda checked=False: controller.set_result_physical_unit(checked))
        self._colormap_actions = self._choice_menu(
            bar.addMenu(u"&Colormap"), COLORMAP_CHOICES, controller.set_colormap,
            other=(u"Other\u2026", controller.choose_colormap))
        return canvas

    def _choice_menu(self, menu, choices, callback, other=None):
        """Fill a menu with mutually exclusive entries.

        Returns a dict ``value -> QAction``; the entry for *other*
        (``(label, callback)``, separated by a line) has the key ``None``.
        The entries are checkable and form an exclusive group; the current
        one is checked by :meth:`set_result_options`.  (How the mark looks is
        up to the Qt style: a bullet in some, a check mark in the native
        Windows style.)
        """
        group = qt.QActionGroup(menu)
        group.setExclusive(True)
        actions = {}

        def add(value, label, function):
            action = menu.addAction(label)
            action.setCheckable(True)
            group.addAction(action)
            # ``triggered`` passes a "checked" flag, which the callbacks do not take.
            action.triggered.connect(lambda checked=False: function())
            actions[value] = action

        for value, label in choices:
            add(value, label, lambda value=value: callback(value))
        if other is not None:
            menu.addSeparator()
            add(None, other[0], other[1])
        return actions

    def set_result_options(self, weighting, scale, colormap, physical_unit=True,
                           physical_available=True):
        if self._result_window is None:
            return
        self._result_physical.setChecked(bool(physical_unit))
        self._result_physical.setEnabled(bool(physical_available))
        for actions, value in ((self._weighting_actions, weighting),
                               (self._scale_actions, scale),
                               (self._colormap_actions, colormap)):
            # A value without an entry of its own belongs to "Other...".
            # (Clicking an entry checks it at once; this puts the mark back
            # where the controller says it belongs.)
            action = actions.get(value, actions.get(None))
            if action is not None:
                action.setChecked(True)

    def show_result(self, title, text):
        headline, _, details = text.partition("\n")
        self._result_headline.setText(headline)
        self._result_details.setText(details)
        self._result_window.setWindowTitle(title)
        # The figure was redrawn from scratch: forget the zoom history of the
        # previous result.
        self._result_toolbar.update()
        self._result_canvas.draw_idle()
        self._result_window.show()
        self._result_window.raise_()
        self._result_icon()
        handle = self._result_window.windowHandle()
        if handle is not None and not self._watching_result_screen:
            handle.screenChanged.connect(self._result_icon)
            self._watching_result_screen = True

    def _result_icon(self, screen=None):
        """(Re)install the icon of the result window for the monitor it is on."""
        qt.set_window_icon(self._result_window, _window_icon(self._result_window))

    # -- testing hook ----------------------------------------------------------
    def snapshot(self, path):
        written = []
        if self.window.grab().save(path):
            written.append(path)
        if self._result_window is not None and self._result_window.isVisible():
            stem, extension = os.path.splitext(path)
            result_path = stem + "_result" + extension
            if self._result_window.grab().save(result_path):
                written.append(result_path)
        return written


class QtBackend(Backend):
    """Qt implementation of :class:`gui_base.Backend`."""

    name = "qt"

    def __init__(self, arguments=()):
        self.qt = qt
        if os.name == "nt":
            # Without an identity of its own the program shares the task-bar
            # button (and icon) of the Python interpreter.
            try:
                import ctypes
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(u"NanoPeriod")
            except Exception:
                pass
        self.application = qt.application(["NanoPeriod"] + list(arguments))
        self.application.setApplicationName("NanoPeriod")
        self.icon = _application_icon()          # kept for the lifetime of the application
        self.application.setWindowIcon(self.icon)
        self.view = None

    def create_view(self, controller):
        self.view = QtView(controller)
        return self.view

    def run(self):
        return qt.exec_(self.application)

    def call_later(self, milliseconds, function):
        QtCore.QTimer.singleShot(int(milliseconds), function)

    def process_events(self):
        self.application.processEvents()

    def quit(self):
        self.application.quit()
