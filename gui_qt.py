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

    [path of the image file.....] [Open...] [Full viewport] [Calibrate...]
                                              [x] Auto contrast [x] Physical unit
    Scale ...                 Scalebar ...                         [         ]
    Viewport ...              Original ...                         [ Analyze ]
    +-----------------------------------------------------------------+
    |                 micrograph with region of interest              |
    +-----------------------------------------------------------------+
    Region: 1024 x 702 px (1.905 x 1.306 um)
    hint / latest result

The result figure appears in a second window, which is reused for every
analysis and has Matplotlib's navigation toolbar (zoom, pan, save) and a menu
bar with three menus: Integration, Scale and Theme.  Two small dialogs belong
to the Theme menu: a list of all colour maps with a colour bar
(:class:`_ColormapDialog`), and Qt's colour chooser for the colour of the fit.

Buttons, options and menu entries have an underlined letter that works with
Alt (``&`` in :data:`gui_base.LABELS`).
"""

import os

from matplotlib.backend_bases import MouseEvent
from matplotlib.colors import to_hex

import gui_qt_compat
import plotting
from gui_base import (COLORMAP_CHOICES, LABELS, SCALE_CHOICES, WEIGHTING_CHOICES, Backend,
                      View)

__all__ = ["QtBackend", "QtView"]

qt = gui_qt_compat.load()
QtCore, QtGui, QtWidgets, Qt = qt.QtCore, qt.QtGui, qt.QtWidgets, qt.Qt

# Values of Qt enumerations that are used in several places or at every
# repaint (the others are looked up where they are used; ``qt.enum`` keeps
# every value it has looked up).
_RGBA8888 = qt.enum(QtGui.QImage, "Format", "Format_RGBA8888")
_SMOOTH_PIXMAPS = qt.enum(QtGui.QPainter, "RenderHint", "SmoothPixmapTransform")
_MID_ROLE = qt.enum(QtGui.QPalette, "ColorRole", "Mid")
_RICH_TEXT = qt.qt_enum("TextFormat", "RichText")
_EXPANDING = qt.enum(QtWidgets.QSizePolicy, "Policy", "Expanding")
_ACCEPT_ROLE = qt.enum(QtWidgets.QDialogButtonBox, "ButtonRole", "AcceptRole")
_REJECT_ROLE = qt.enum(QtWidgets.QDialogButtonBox, "ButtonRole", "RejectRole")
_WARNING_ICON = qt.enum(QtWidgets.QMessageBox, "Icon", "Warning")
_NO_USER_INPUT = qt.enum(QtCore.QEventLoop, "ProcessEventsFlag", "ExcludeUserInputEvents")

#: Main window: space between the controls of the first row, smallest width
#: of the field with the path of the image, and what the Analyze button is
#: wider than its text, all in pixels.
CONTROL_SPACING = 2
PATH_MINIMUM_WIDTH = 150
ANALYZE_PADDING = 20
#: Smallest size of the result figure in the result window, in pixels.
RESULT_MINIMUM = (620, 340)
IMAGE_FILTERS = u"Micrographs (*.tif *.tiff *.png *.jpg *.jpeg *.bmp);;All files (*)"

_CURSOR_SHAPES = {
    "arrow": "ArrowCursor",
    "cross": "CrossCursor",
    "resize_ew": "SizeHorCursor",
    "resize_ns": "SizeVerCursor",
    "resize_nwse": "SizeFDiagCursor",
    "resize_nesw": "SizeBDiagCursor",
    "move": "SizeAllCursor",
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
    ratio = qt.pixel_ratio(widget)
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


class _LazyCanvas(qt.FigureCanvas):
    """A Matplotlib canvas that is not redrawn while it is being resized.

    Redrawing the result figure takes a few tenths of a second (layout, text,
    two legends, the spectrum), and a window that is dragged to another size
    asks for it dozens of times; the window then lags far behind the mouse.
    This canvas keeps Matplotlib out of it: from the first change of size on
    it only shows the last picture, scaled to fit the new size without changing
    its proportions (as large as possible, in the middle), and hands the final
    size to Matplotlib once it has not changed for :data:`SETTLE_MS`
    milliseconds, which then draws the figure once.
    """

    #: Milliseconds without a change of size after which the figure is redrawn.
    SETTLE_MS = 250
    #: Shown over the last picture until the figure has been redrawn:
    #: ``(title, text)`` as for :meth:`set_note`.
    PENDING_NOTE = (u"Pending redraw...", None)
    #: Pictures of notes kept at most (one for each note, font and
    #: resolution that has been shown, see :meth:`_paint_note`).
    NOTE_PICTURES = 8

    def __init__(self, figure):
        super(_LazyCanvas, self).__init__(figure)
        self._picture = None                    # the last picture, while resizing
        self._shown = None                      # renderer of the last drawing (_last_picture)
        self._settle_draw = False               # the drawing _settled asked for is to come
        self._note = None                       # (title, text) over the figure (set_note)
        self._note_pictures = {}                # (note, font, dpi) -> QImage
        self._settle = QtCore.QTimer(self)
        self._settle.setSingleShot(True)
        self._settle.timeout.connect(self._settled)

    def set_note(self, title, text=None):
        """Show a note over the figure, in the middle: *title* in bold and
        below it *text* (or nothing), smaller; no *title*: no note.

        The note is painted over the figure at every repaint
        (:meth:`paintEvent`), from a picture of it that is made once (see
        :meth:`_paint_note`), so the figure is not redrawn for it.
        While the canvas waits to be redrawn after a change of size it shows
        :data:`PENDING_NOTE` instead; that state is the canvas's own (see
        :meth:`resizeEvent`), which is why it is not set from outside.
        """
        note = (title, text) if title else None
        if note != self._note:
            self._note = note
            self.update()

    def _paint_note(self):
        """Paint the note in force (see :meth:`set_note`) over what the
        canvas shows.  Matplotlib draws it (``plotting.note_picture``), in
        the font and at the resolution of the figure, so it looks like the
        figure's own text; the picture is made once and then kept."""
        note = self.PENDING_NOTE if self._picture is not None else self._note
        if note is None:
            return
        dpi = self.figure.dpi                   # (includes the display scaling)
        key = (note, plotting.current_font(), dpi)
        image = self._note_pictures.get(key)
        if image is None:
            if len(self._note_pictures) >= self.NOTE_PICTURES:
                self._note_pictures.clear()
            pixels = plotting.note_picture(note[0], note[1], dpi)
            height, width = pixels.shape[:2]
            image = QtGui.QImage(pixels.tobytes(), width, height, 4 * width, _RGBA8888).copy()
            self._note_pictures[key] = image
        # In the middle, on whole physical pixels (the picture is not scaled).
        ratio = qt.pixel_ratio(self)
        image.setDevicePixelRatio(ratio)
        left = round(0.5 * (self.width() * ratio - image.width())) / ratio
        top = round(0.5 * (self.height() * ratio - image.height())) / ratio
        painter = QtGui.QPainter(self)
        painter.drawImage(QtCore.QPointF(left, top), image)
        painter.end()

    def _last_picture(self):
        """What the canvas shows now, as a pixmap: the picture of the last
        drawing; ``None`` before the first drawing (or where the picture
        cannot be converted).

        It is taken from the renderer that made that drawing, not from the
        canvas's renderer at the time: measuring text at a new size (the
        layout does so when the size has settled) gives the canvas a new,
        empty renderer until the next drawing, and a resize in between
        would show an empty picture.
        """
        if self._shown is None:
            return None
        try:
            buffer = self._shown.buffer_rgba()
            height, width = buffer.shape[:2]
            image = QtGui.QImage(bytes(buffer), width, height, 4 * width,
                                 _RGBA8888)
            return QtGui.QPixmap.fromImage(image.copy())    # copy(): own the pixels
        except Exception:
            return None

    def resizeEvent(self, event):
        if self._picture is None:
            self._picture = self._last_picture()
        if self._picture is None:
            super(_LazyCanvas, self).resizeEvent(event)     # nothing to show instead
            return
        QtWidgets.QWidget.resizeEvent(self, event)          # Matplotlib does not hear of it yet
        self._settle.start(self.SETTLE_MS)                  # (re)start the countdown
        self.update()

    def paintEvent(self, event):
        if self._picture is None:
            super(_LazyCanvas, self).paintEvent(event)
        else:
            painter = QtGui.QPainter(self)
            # The canvas paints all of itself: fill what the picture leaves
            # free with the background of the figure.
            painter.fillRect(self.rect(), QtGui.QColor(to_hex(self.figure.get_facecolor())))
            painter.setRenderHint(_SMOOTH_PIXMAPS)
            painter.drawPixmap(self._picture_rect(), self._picture)
            painter.end()
        # (Clipped to the part being repainted, like what was painted under it.)
        self._paint_note()

    def _picture_rect(self):
        """Where the last picture is painted: as large as fits into the
        widget without changing its proportions, in the middle."""
        width, height = self._picture.width(), self._picture.height()
        if width <= 0 or height <= 0:
            return QtCore.QRect(0, 0, 0, 0)
        scale = min(self.width() / float(width), self.height() / float(height))
        shown_width, shown_height = int(round(width * scale)), int(round(height * scale))
        return QtCore.QRect((self.width() - shown_width) // 2, (self.height() - shown_height) // 2,
                            shown_width, shown_height)

    def _settled(self, drawing=False):
        """The size has settled: let Matplotlib resize the figure, which asks
        for a drawing when idle.  *drawing*: the caller draws at once."""
        if self._picture is None:
            return
        self._picture = None
        super(_LazyCanvas, self).resizeEvent(QtGui.QResizeEvent(self.size(), self.size()))
        if drawing:
            # The drawing Matplotlib asked for would only repeat the caller's.
            # (Its flag of a pending idle drawing; the queued call then does
            # nothing.)
            if hasattr(self, "_draw_pending"):
                self._draw_pending = False
        else:
            self._settle_draw = True
        self.update()

    def draw(self, *args, **kwargs):
        if self._picture is not None:
            if self._settle_draw:
                # The drawing the last settling asked for, but the size has
                # changed again since (the button is still held): leave it to
                # the next settling instead of drawing at a size that is
                # already gone.
                self._settle_draw = False
                return None
            # New contents (another result, another option) while a resize is
            # pending: show them at once, at the size the window has by now.
            self._settle.stop()
            self._settled(drawing=True)
        self._settle_draw = False
        result = super(_LazyCanvas, self).draw(*args, **kwargs)
        self._shown = getattr(self, "renderer", None)
        return result

    def wheelEvent(self, event):
        # Matplotlib only reads the upright part of a wheel event and never
        # hears of a sideways scroll (a tilted wheel, two fingers on a touch
        # pad, and Shift+wheel on macOS, which turns it sideways).  Pass such
        # a scroll on as an upright one marked ``sideways``: it moves the
        # color range of the spectrum like Shift+wheel (gui_result_panel).
        angle, pixels = event.angleDelta(), event.pixelDelta()
        if abs(angle.x()) > abs(angle.y()) or abs(pixels.x()) > abs(pixels.y()):
            # (Steps as Matplotlib counts them for an upright scroll.)
            if pixels.isNull() or QtWidgets.QApplication.instance().platformName() == "xcb":
                step = angle.x() / 120.0
            else:
                step = float(pixels.x())
            if step:
                position = event.position().toPoint() if hasattr(event, "position") \
                    else event.pos()
                x, y = self.mouseEventCoords(position)
                scroll = MouseEvent("scroll_event", self, x, y, step=step, guiEvent=event)
                scroll.sideways = True
                self.callbacks.process("scroll_event", scroll)
            return
        super(_LazyCanvas, self).wheelEvent(event)


class _ColorBar(QtWidgets.QWidget):
    """A vertical colour bar: the high end of a colour map at the top."""

    def __init__(self, parent=None):
        super(_ColorBar, self).__init__(parent)
        self._image = None
        self._data = None                       # the pixels; QImage does not copy them
        self.setFixedWidth(40)
        self.setMinimumHeight(200)

    def set_colors(self, colors):
        """Show colours given from the low to the high end, shape (n, 3), uint8."""
        count = len(colors)
        pixels = bytearray(4 * count)           # one column of 32-bit pixels: B, G, R, unused
        for row, (red, green, blue) in enumerate(reversed([tuple(c) for c in colors])):
            pixels[4 * row:4 * row + 4] = bytes(bytearray((int(blue), int(green), int(red), 255)))
        self._data = bytes(pixels)
        self._image = QtGui.QImage(self._data, 1, count, 4,
                                   qt.enum(QtGui.QImage, "Format", "Format_RGB32"))
        self.update()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        area = self.rect().adjusted(0, 0, -1, -1)
        if self._image is not None:
            painter.setRenderHint(_SMOOTH_PIXMAPS)
            painter.drawImage(area, self._image)
        painter.setPen(self.palette().color(_MID_ROLE))
        painter.drawRect(area)
        painter.end()


class _ColormapDialog(QtWidgets.QDialog):
    """Choose a colour map: a list on the left, its colour bar on the right.

    Parameters
    ----------
    parent : QWidget
    names : list of (str or None)
        ``None`` is a separator, listed as ``---``; choosing it means the
        first name (the default colour map).
    current : str
        The name selected to begin with.
    colors : callable
        ``colors(name)`` -> array (n, 3) of uint8, low end first.
    """

    SEPARATOR = u"---"

    def __init__(self, parent, names, current, colors):
        super(_ColormapDialog, self).__init__(parent)
        self.setWindowTitle(u"Colormap")
        self._names = list(names)
        self._colors = colors
        layout = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        layout.addLayout(row, 1)
        self.list = QtWidgets.QListWidget()
        # The color maps of the menu are written as they are there.
        titles = dict((value, label.replace(u"&", u"")) for value, label in COLORMAP_CHOICES)
        for name in self._names:
            self.list.addItem(self.SEPARATOR if name is None else titles.get(name, name))
        row.addWidget(self.list, 1)
        self.bar = _ColorBar()
        row.addWidget(self.bar)

        buttons = QtWidgets.QDialogButtonBox()
        self.ok = buttons.addButton(LABELS["ok"], _ACCEPT_ROLE)
        self.cancel = buttons.addButton(LABELS["cancel"], _REJECT_ROLE)
        self.ok.setDefault(True)                # Enter; Esc cancels any QDialog
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.list.currentRowChanged.connect(self._show)
        self.list.itemDoubleClicked.connect(lambda item: self.accept())
        self.list.setCurrentRow(self._names.index(current) if current in self._names else 0)
        self.list.scrollToItem(self.list.currentItem())
        self.list.setFocus()
        self.resize(360, 460)

    def chosen(self):
        """The name of the selected entry; the first name for the separator."""
        row = self.list.currentRow()
        name = self._names[row] if 0 <= row < len(self._names) else None
        return name if name is not None else self._names[0]

    def _show(self, row):
        self.bar.set_colors(self._colors(self.chosen()))


class _FontDialog(QtWidgets.QDialog):
    """Choose a font family: a combo box with all names, into which a name
    can also be typed (the list then narrows to the names that contain what
    was typed), and a sample of the selected font below it.  Only the family
    is chosen, neither size nor style.

    OK is refused, with a message, while the text is not one of the names
    (upper and lower case do not matter).

    Parameters
    ----------
    parent : QWidget
    families : list of str
    current : str
        The name selected to begin with.
    """

    SAMPLE = u"AaBbCc 0123456789  k\u2080 \u00b1 \u03c3  nm\u207b\u00b9"

    def __init__(self, parent, families, current):
        super(_FontDialog, self).__init__(parent)
        self.setWindowTitle(u"Graph Font Family")
        self._families = list(families)
        self._by_lower = dict((name.lower(), name) for name in self._families)
        layout = QtWidgets.QVBoxLayout(self)
        self.combo = QtWidgets.QComboBox()
        self.combo.setEditable(True)
        self.combo.setInsertPolicy(qt.enum(QtWidgets.QComboBox, "InsertPolicy", "NoInsert"))
        self.combo.addItems(self._families)
        self.combo.setMaxVisibleItems(20)
        # Typing shows the names that contain the text, whatever the case.
        completer = self.combo.completer()
        if completer is not None:
            completer.setCaseSensitivity(qt.qt_enum("CaseSensitivity", "CaseInsensitive"))
            completer.setCompletionMode(qt.enum(QtWidgets.QCompleter, "CompletionMode",
                                                "PopupCompletion"))
            if hasattr(completer, "setFilterMode"):             # Qt 5.2 and later
                completer.setFilterMode(qt.qt_enum("MatchFlag", "MatchContains"))
        layout.addWidget(self.combo)
        self.sample = QtWidgets.QLabel(self.SAMPLE)
        self.sample.setMinimumHeight(48)
        self.sample.setAlignment(qt.qt_enum("AlignmentFlag", "AlignCenter"))
        layout.addWidget(self.sample, 1)

        buttons = QtWidgets.QDialogButtonBox()
        self.ok = buttons.addButton(LABELS["ok"], _ACCEPT_ROLE)
        self.cancel = buttons.addButton(LABELS["cancel"], _REJECT_ROLE)
        self.ok.setDefault(True)                # Enter; Esc cancels any QDialog
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.combo.editTextChanged.connect(self._show)
        self.combo.setCurrentIndex(self._families.index(current) if current in self._families
                                   else 0)
        self._show(self.combo.currentText())
        self.combo.setFocus()
        self.combo.lineEdit().selectAll()       # typing replaces the name at once
        # There is nothing to gain from another size: fixed, at one and a half
        # times the smallest width that holds everything, which leaves room
        # for the sample in a wide font.
        smallest = self.minimumSizeHint()
        self.setFixedSize(int(round(1.5 * smallest.width())), smallest.height())

    def chosen(self):
        """The family named in the box (as it is spelled in the list), or
        ``None`` if the text is not the name of a family."""
        return self._by_lower.get(str(self.combo.currentText()).strip().lower())

    def accept(self):
        if self.chosen() is None:
            self.warn(u"\u201c%s\u201d is not one of the fonts in the list."
                      % str(self.combo.currentText()).strip())
            self.combo.setFocus()
            self.combo.lineEdit().selectAll()
            return
        super(_FontDialog, self).accept()

    def warn(self, message):
        """Tell the user why OK was refused.  (Tests replace this method.)"""
        box = QtWidgets.QMessageBox(self)
        box.setIcon(_WARNING_ICON)
        box.setWindowTitle(self.windowTitle())
        box.setText(message)
        qt.exec_(box)

    def _show(self, text=None):
        """Set the sample in the font that is named, if it is one."""
        family = self.chosen()
        if family is None:
            return
        font = QtGui.QFont(self.sample.font())
        font.setFamily(family)
        font.setPointSizeF(13.0)
        self.sample.setFont(font)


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
        # The path of the image takes the width that is left; buttons and
        # options keep their sizes.
        controls = QtWidgets.QHBoxLayout()
        controls.setSpacing(CONTROL_SPACING)
        self._layout.addLayout(controls)
        self._path = QtWidgets.QLineEdit()
        # Wide enough to be of use in the smallest window (this is what
        # sets the minimum width of the window).
        self._path.setMinimumWidth(PATH_MINIMUM_WIDTH)
        self._path.setReadOnly(True)
        self._path.setPlaceholderText(u"No image")
        # Reached by a click (to select and copy), not by the Tab key, so that
        # the window does not open with the keyboard focus in this field.
        self._path.setFocusPolicy(qt.qt_enum("FocusPolicy", "ClickFocus"))
        # It looks like the other controls (the background of the window, not
        # the white of an input field) but its text can be selected: the
        # text cursor says so.
        palette = self._path.palette()
        role = QtGui.QPalette
        palette.setColor(qt.enum(role, "ColorRole", "Base"),
                         palette.color(qt.enum(role, "ColorRole", "Window")))
        self._path.setPalette(palette)
        self._path.setCursor(QtGui.QCursor(qt.qt_enum("CursorShape", "IBeamCursor")))
        controls.addWidget(self._path, 1)
        self._open = self._button(controls, LABELS["open"], controller.open_dialog, "Ctrl+O",
                                  u"Open a micrograph (Ctrl+O); files can also be dropped here")
        self._full = self._button(controls, LABELS["full"], controller.reset_roi, None,
                                  u"Select everything that is displayed as the region to analyze "
                                  u"(middle click on the image)")
        self._calibrate = self._button(controls, LABELS["calibrate"], controller.calibrate_dialog,
                                       None, u"Check or change the pixel size (not available yet)")
        self._calibrate.setEnabled(False)       # reserved for the calibration dialog
        self._contrast = QtWidgets.QCheckBox(LABELS["contrast"])
        self._contrast.setToolTip(u"Show the image with automatic brightness and contrast "
                                  u"(display only; the analysis always uses the original data)")
        self._contrast.toggled.connect(lambda checked: controller.set_auto_contrast(checked))
        controls.addWidget(self._contrast)
        self._physical = QtWidgets.QCheckBox(LABELS["physical"])
        self._physical.setToolTip(u"Show sizes below the image in nm instead of pixels")
        self._physical.toggled.connect(lambda checked: controller.set_physical_unit(checked))
        controls.addWidget(self._physical)

        # -- text above the image, with the Analyze button -------------------
        # Two lines of two halves: pixel size | scale bar, viewport | original
        # file.  The button stands to their right, as high as both lines; the
        # halves share what is left of the width.
        info = QtWidgets.QGridLayout()
        info.setHorizontalSpacing(8)
        info.setVerticalSpacing(self._layout.spacing())
        self._layout.addLayout(info)
        labels = [self._label(selectable=True) for _ in range(4)]
        self._scale, self._scalebar, self._viewport, self._original = labels
        for index, label in enumerate(labels):
            label.setTextFormat(_RICH_TEXT)
            info.addWidget(label, index // 2, index % 2)
        info.setColumnStretch(0, 1)
        info.setColumnStretch(1, 1)
        self._analyze = self._button(None, LABELS["analyze"], controller.analyze, "Ctrl+Return",
                                     u"Fourier-analyze the selected region (Ctrl+Enter)")
        self._analyze.setDefault(True)
        font = self._analyze.font()
        font.setBold(True)
        self._analyze.setFont(font)
        self._analyze.setSizePolicy(qt.enum(QtWidgets.QSizePolicy, "Policy", "Fixed"), _EXPANDING)
        # No wider than its text needs (a push button asks for much more).
        metrics = self._analyze.fontMetrics()
        self._analyze.setFixedWidth(qt.text_width(metrics, LABELS["analyze"].replace(u"&", u""))
                                    + ANALYZE_PADDING)
        info.addWidget(self._analyze, 0, 2, 2, 1)

        # -- text below the image ---------------------------------------------
        # Region on the left half, measuring line on the right half.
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
    def _button(self, layout, text, callback, shortcut, tip):
        button = QtWidgets.QPushButton(text)
        # ``clicked`` passes a "checked" flag, which the callbacks do not take.
        button.clicked.connect(lambda checked=False: callback())
        if shortcut:
            # A shortcut of the window, not of the button: a button has one
            # shortcut only, and that is the underlined letter of its text.
            # (animateClick does nothing while the button is disabled.)
            key = qt.QShortcut(QtGui.QKeySequence(shortcut), self.window)
            key.activated.connect(button.animateClick)
        button.setToolTip(tip)
        if layout is not None:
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
            label.setTextFormat(_RICH_TEXT)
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

    def set_path(self, path):
        self._path.setText(path)
        self._path.setCursorPosition(0)         # show it from its beginning
        self._path.setToolTip(path)

    # -- canvases ------------------------------------------------------------
    def make_image_canvas(self, figure):
        canvas = qt.FigureCanvas(figure)
        canvas.setMinimumSize(420, 300)
        canvas.setSizePolicy(_EXPANDING, _EXPANDING)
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

    def interface_font(self):
        # The family actually used for the widgets, not the one asked for.
        return QtGui.QFontInfo(QtWidgets.QApplication.font()).family() or None

    def set_busy(self, busy):
        # An application-wide override cursor: over every window and widget,
        # until it is restored (once per override).
        busy = bool(busy)
        if busy == getattr(self, "_busy", False):
            return
        self._busy = busy
        if busy:
            QtWidgets.QApplication.setOverrideCursor(
                QtGui.QCursor(qt.qt_enum("CursorShape", "WaitCursor")))
        else:
            QtWidgets.QApplication.restoreOverrideCursor()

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

    def alt_pressed(self, event):
        # Asked of Qt for the same reason as Shift.
        native = getattr(event, "guiEvent", None)
        if native is not None:
            held = qt.alt_held(native)
            if held is not None:
                return held
        return View.alt_pressed(self, event)

    # -- text ----------------------------------------------------------------
    def set_info(self, scale, scalebar, viewport, original):
        # (Rich text; the texts themselves never contain "<", ">" or "&".)
        self._scale.setText(u"<b>Scale</b>&nbsp; " + scale)
        self._scalebar.setText(u"<b>Scalebar</b>&nbsp; " + scalebar)
        self._viewport.setText(u"<b>Viewport</b>&nbsp; " + viewport)
        self._original.setText(u"<b>Original</b>&nbsp; " + original)

    def set_roi_text(self, text):
        self._roi.setText(u"<b>Region</b>&nbsp; " + text)

    def set_line_text(self, text):
        self._line.setText(u"<b>Line</b>&nbsp; " + text)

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
        return qt.open_file_name(self.window, u"Open Micrograph", directory or "", IMAGE_FILTERS)

    def ask_save_path(self, title, suggestion, formats):
        filters = [u"%s (*.%s)" % (description, extension) for description, extension in formats]
        path, chosen = qt.save_file_name(self._result_window or self.window, title, suggestion,
                                         u";;".join(filters))
        if not path:
            return u"", -1
        extensions = [extension.lower() for _, extension in formats]
        index = filters.index(chosen) if chosen in filters else 0
        typed = os.path.splitext(path)[1].lower().lstrip(".")
        if typed not in extensions:
            path += u"." + extensions[index]    # none (or an unknown one): that of the type
        elif typed != extensions[index]:
            index = extensions.index(typed)     # the extension of another type: that type
        return path, index

    def ask_font(self, families, current):
        dialog = _FontDialog(self._result_window or self.window, families, current)
        chosen = dialog.chosen() if self._exec_dialog(dialog) else None
        dialog.deleteLater()
        return chosen

    def show_error(self, title, message, on_result=False):
        # Shown window-modal instead of with exec(): the box blocks the window
        # but does not start a nested event loop.  (Note for testing: with
        # Qt 5, showing a QMessageBox crashes the *off-screen* platform.)
        # It belongs to the window the problem arose in.
        parent = self._result_window if on_result and self._result_window is not None \
            else self.window
        box = QtWidgets.QMessageBox(parent)
        box.setIcon(_WARNING_ICON)
        box.setWindowTitle(title)
        box.setText(message)
        box.setAttribute(qt.qt_enum("WidgetAttribute", "WA_DeleteOnClose"))
        box.setWindowModality(qt.qt_enum("WindowModality", "WindowModal"))
        self._message = box
        box.show()

    def _exec_dialog(self, dialog):
        """Run a modal dialog; True if it was accepted.  (Tests replace this
        method to answer the dialog without a user.)"""
        qt.exec_(dialog)
        return qt.dialog_accepted(dialog)

    def ask_colormap(self, names, current, colors):
        dialog = _ColormapDialog(self._result_window or self.window, names, current, colors)
        chosen = dialog.chosen() if self._exec_dialog(dialog) else None
        dialog.deleteLater()
        return chosen

    def ask_color(self, title, current, tip):
        dialog = QtWidgets.QColorDialog(QtGui.QColor(current),
                                        self._result_window or self.window)
        dialog.setWindowTitle(title)
        # Qt's own dialog rather than the one of the system: only that can
        # take an extra line of text.  (No transparency: the default.)
        dialog.setOption(qt.enum(QtWidgets.QColorDialog, "ColorDialogOption",
                                 "DontUseNativeDialog"), True)
        label = QtWidgets.QLabel(tip)
        label.setWordWrap(True)
        layout = dialog.layout()
        if layout is not None and hasattr(layout, "insertWidget"):
            layout.insertWidget(max(layout.count() - 1, 0), label)     # above the buttons
        elif layout is not None:
            layout.addWidget(label)
        chosen = str(dialog.selectedColor().name()) if self._exec_dialog(dialog) else None
        dialog.deleteLater()
        return chosen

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
        canvas = _LazyCanvas(figure)            # not redrawn while the window is resized
        # Smaller than this the plots cannot be read (and a figure without
        # any area cannot be laid out at all).
        canvas.setMinimumSize(*RESULT_MINIMUM)
        canvas.setSizePolicy(_EXPANDING, _EXPANDING)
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
        self._result_details.setTextFormat(_RICH_TEXT)
        layout.addWidget(self._result_details)
        self._result_window.setCentralWidget(content)
        self._result_canvas = canvas

        # Single-choice menus; the controller holds the state and tells which
        # entry to mark (set_result_options).
        controller = self.controller
        bar = self._result_window.menuBar()
        self._weighting_actions = self._choice_menu(
            bar.addMenu(LABELS["menu_integration"]), WEIGHTING_CHOICES, controller.set_weighting)
        scale_menu = bar.addMenu(LABELS["menu_scale"])
        self._scale_actions = self._choice_menu(
            scale_menu, SCALE_CHOICES, controller.set_profile_scale)
        # An independent option below the choices: lengths in nm or in pixels.
        scale_menu.addSeparator()
        self._result_physical = scale_menu.addAction(LABELS["physical"])
        self._result_physical.setCheckable(True)
        self._result_physical.triggered.connect(
            lambda checked=False: controller.set_result_physical_unit(checked))
        # Theme: the colour maps ("Other..." opens the list of all of them and
        # is the marked entry while one of those is in use), and the colour
        # of the fit.
        theme_menu = bar.addMenu(LABELS["menu_theme"])
        self._colormap_actions = self._choice_menu(
            theme_menu, COLORMAP_CHOICES, controller.set_colormap,
            other=(LABELS["other_colormap"], controller.choose_colormap))
        theme_menu.addSeparator()
        self._fit_color_action = theme_menu.addAction(LABELS["fit_color"])
        self._fit_color_action.triggered.connect(
            lambda checked=False: controller.choose_fit_color())
        # Graph: three options, the font, and saving the plots or their numbers.
        graph_menu = bar.addMenu(LABELS["menu_graph"])
        self._graph_actions = {}
        for name, callback in (("show_grid", controller.set_show_grid),
                               ("show_legend", controller.set_show_legend),
                               ("full_range", controller.set_full_range)):
            action = graph_menu.addAction(LABELS[name])
            action.setCheckable(True)
            action.triggered.connect(lambda checked=False, callback=callback: callback(checked))
            self._graph_actions[name] = action
        graph_menu.addSeparator()
        for entry in (("font", controller.choose_font), None,
                      ("save_spectrum", lambda: controller.save_plot("spectrum")),
                      ("save_profile", lambda: controller.save_plot("profile"))):
            if entry is None:
                graph_menu.addSeparator()
                continue
            name, callback = entry
            action = graph_menu.addAction(LABELS[name])
            action.triggered.connect(lambda checked=False, callback=callback: callback())
            self._graph_actions[name] = action
        return canvas

    def set_graph_options(self, grid, legend, full_range=False):
        if self._result_window is None:
            return
        self._graph_actions["show_grid"].setChecked(bool(grid))
        self._graph_actions["show_legend"].setChecked(bool(legend))
        self._graph_actions["full_range"].setChecked(bool(full_range))

    def _choice_menu(self, menu, choices, callback, other=None):
        """Fill a menu with mutually exclusive entries.

        Returns a dict ``value -> QAction``; the entry for *other*
        (``(label, callback)``, the last one) has the key ``None``.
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
        # Rich text: a tab separates the parts of a line and becomes a wide
        # gap; the word before the colon that begins a part is bold.  (The
        # texts never contain "<", ">" or "&".)
        lines = []
        for line in details.split("\n"):
            parts = []
            for part in line.split(u"\t"):
                name, colon, rest = part.partition(u":")
                parts.append(u"<b>%s:</b>%s" % (name, rest) if colon and name.isalpha() else part)
            lines.append((u"&nbsp;" * 4).join(parts))
        self._result_details.setText(u"<br>".join(lines))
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

    def set_result_note(self, title, text=None):
        if self._result_canvas is not None:
            self._result_canvas.set_note(title, text)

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

    def process_events(self, user_input=True):
        if user_input:
            self.application.processEvents()
        else:
            self.application.processEvents(_NO_USER_INPUT)

    def double_click_interval(self):
        # Qt knows the platform's setting on Windows, macOS and the usual
        # Linux desktops, and has a default of its own elsewhere.
        hints = getattr(self.application, "styleHints", None)
        if hints is not None:
            return int(hints().mouseDoubleClickInterval())
        return int(QtWidgets.QApplication.doubleClickInterval())   # Qt 4

    def quit(self):
        self.application.quit()
