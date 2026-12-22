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

    [path of the image file....[...]] [Full viewport] [Copy region] [Calibrate...]
                                              [x] Auto contrast [x] Physical unit
    Scale ...                 Scalebar ...                         [         ]
    Viewport ...              Original ...                         [ Analyze ]
    +-----------------------------------------------------------------+
    |                 micrograph with region of interest              |
    +-----------------------------------------------------------------+
    Region ...                Line ...                                 500 nm
                                                                   ==========
    hint / latest result

The result figure appears in a second window, which is reused for every
analysis and has Matplotlib's navigation toolbar (zoom, pan, save) and a menu
bar with three menus: Fitting, Scale and Theme.  Two small dialogs belong
to the Theme menu: a list of all colour maps with a colour bar
(:class:`_ColormapDialog`), and Qt's colour chooser for the colour of the fit.

Buttons, options and menu entries have an underlined letter that works with
Alt (``&`` in :data:`gui_base.LABELS`).
"""

import math
import os

from matplotlib.backend_bases import MouseEvent
from matplotlib.colors import to_hex

import gui_image_panel
import gui_qt_compat
import plotting
from compat import drop_pending_draw, set_toolbar_label, toolbar_label
from gui_base import (COLORMAP_CHOICES, COLORMAP_HINT_NOTE, COLORMAP_HINTS, LABELS, MENU_HINTS,
                      MODEL_CHOICES, MODEL_HINTS, SCALE_CHOICES, SCALE_HINTS, SCHEME_CHOICES, SCHEME_HINTS, SHORTCUTS,
                      WEIGHTING_CHOICES, WEIGHTING_HINTS, WEIGHTING_SHORTCUTS, Backend, View)

if os.name == "nt":
    import gui_win32_compat

__all__ = ["QtBackend", "QtView"]

qt = gui_qt_compat.load()
QtCore, QtGui, QtWidgets, Qt = qt.QtCore, qt.QtGui, qt.QtWidgets, qt.Qt

# Values of Qt enumerations that are used in several places or at every
# repaint (the others are looked up where they are used; ``qt.enum`` keeps
# every value it has looked up).
_RGBA8888 = qt.enum(QtGui.QImage, "Format", "Format_RGBA8888")
_GRAYSCALE8 = qt.enum(QtGui.QImage, "Format", "Format_Grayscale8")
_SMOOTH_PIXMAPS = qt.enum(QtGui.QPainter, "RenderHint", "SmoothPixmapTransform")
_BASE_ROLE = qt.enum(QtGui.QPalette, "ColorRole", "Base")
_WINDOW_ROLE = qt.enum(QtGui.QPalette, "ColorRole", "Window")
_APPLICATION_PALETTE_CHANGE = qt.enum(QtCore.QEvent, "Type", "ApplicationPaletteChange")
_PALETTE_CHANGE = qt.enum(QtCore.QEvent, "Type", "PaletteChange")
_MID_ROLE = qt.enum(QtGui.QPalette, "ColorRole", "Mid")
_RICH_TEXT = qt.qt_enum("TextFormat", "RichText")
_PLAIN_TEXT = qt.qt_enum("TextFormat", "PlainText")
_EXPANDING = qt.enum(QtWidgets.QSizePolicy, "Policy", "Expanding")
_FIXED = qt.enum(QtWidgets.QSizePolicy, "Policy", "Fixed")
_IGNORED = qt.enum(QtWidgets.QSizePolicy, "Policy", "Ignored")
_ACCEPT_ROLE = qt.enum(QtWidgets.QDialogButtonBox, "ButtonRole", "AcceptRole")
_REJECT_ROLE = qt.enum(QtWidgets.QDialogButtonBox, "ButtonRole", "RejectRole")
_WARNING_ICON = qt.enum(QtWidgets.QMessageBox, "Icon", "Warning")
_INFORMATION_ICON = qt.enum(QtWidgets.QMessageBox, "Icon", "Information")
_NO_USER_INPUT = qt.enum(QtCore.QEventLoop, "ProcessEventsFlag", "ExcludeUserInputEvents")
_WAIT_CURSOR = qt.qt_enum("CursorShape", "WaitCursor")

#: Main window: space between the controls of the first row, smallest width
#: of the field with the path of the image, and what the Analyze button is
#: wider than its text, all in pixels.
CONTROL_SPACING = 2
PATH_MINIMUM_WIDTH = 150
ANALYZE_PADDING = 20
#: Thickness of the scalebar of the main window in logical pixels (rounded
#: to half screen pixels).
SCALEBAR_THICKNESS = 2.0
#: Smallest size of the result figure in the result window, in pixels.
RESULT_MINIMUM = (620, 340)
#: Margins (left, top, right, bottom) of the footer of the result window:
#: the toolbar, the headline and the details below the figure.  The figure
#: itself has none: its own padding (``plotting.LAYOUT_PADS``, about as wide)
#: keeps its texts off the edges of the window.
RESULT_FOOTER_MARGINS = (8, 0, 8, 8)
IMAGE_FILTERS = u"Micrographs (*.tif *.tiff *.png *.jpg *.jpeg *.bmp);;All files (*)"

#: The UI mode where Qt cannot be told to draw dark (before Qt 6.8, or a
#: light-only style): the Fusion style with this palette, role -> color
#: (active and inactive), and the colors of disabled widgets.  The window is
#: Windows' own dark gray.
DARK_PALETTE = {"Window": "#1e1e1e", "WindowText": "#e8e8e8", "Base": "#1f1f1f",
                "AlternateBase": "#2a2a2a", "ToolTipBase": "#3a3a3a", "ToolTipText": "#e8e8e8",
                "Text": "#e8e8e8", "Button": "#3a3a3a", "ButtonText": "#e8e8e8",
                "BrightText": "#ff6b6b", "Light": "#4a4a4a", "Midlight": "#404040",
                "Mid": "#2a2a2a", "Dark": "#1a1a1a", "Shadow": "#000000",
                "Highlight": "#2f80ed", "HighlightedText": "#ffffff",
                "Link": "#6aabf1", "LinkVisited": "#9887ef", "PlaceholderText": "#8a8a8a"}
DARK_DISABLED = {"WindowText": "#7a7a7a", "Text": "#7a7a7a", "ButtonText": "#7a7a7a",
                 "Highlight": "#4a4a4a", "HighlightedText": "#9a9a9a"}
#: The same for light, if Fusion's own palette is dark (it follows the system
#: from Qt 6.5): a palette made from this window color.
LIGHT_WINDOW = "#f0f0f0"
#: Fusion draws the frames of these widgets in their window color made darker
#: (about 140 %), and no palette role sets them apart: on a dark window they
#: all but vanish (#1e1e1e gives #151515).  In dark mode with Fusion these
#: classes get the application's palette with this window color instead,
#: which gives frames of about #5a5a5a; they do not paint their background
#: with the window color, so nothing else changes.
FUSION_FRAMED = ("QLineEdit", "QCheckBox", "QComboBox", "QAbstractSpinBox", "QRadioButton")
#: Styles that draw with the Windows theme and therefore only light: under a
#: dark palette their controls stay light (a patchwork).  Styles that draw
#: with whatever palette they are given.  (windows11 follows the color
#: scheme; other styles are left as they are.)
LIGHT_ONLY_STYLES = ("windowsvista", "windowsxp")
PALETTE_STYLES = ("fusion", "windows")
FUSION_FRAME_WINDOW = "#7e7e7e"
#: Property of the text boxes that look read-only (see _looks_read_only).
READ_ONLY_PROPERTY = "nanoperiod_read_only"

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

    def event(self, event):
        # A new application palette: a new UI mode (the system's color scheme
        # changed, or the palette was set).
        if event.type() == _APPLICATION_PALETTE_CHANGE:
            self._view.ui_palette_changed()
        return super(_MainWindow, self).event(event)


class _ResultToolbar(qt.NavigationToolbar):
    """Matplotlib's toolbar without "Configure subplots", and with hints in
    place of the coordinates (:meth:`show_hint`, :meth:`show_menu_hint`).

    That dialog adjusts margins by hand or with ``tight_layout``, both of
    which clash with the constrained layout of the result figure (its
    "Tight layout" button raises an error).
    """

    toolitems = [item for item in qt.NavigationToolbar.toolitems if item[0] != "Subplots"]

    def __init__(self, canvas, parent=None):
        super(_ResultToolbar, self).__init__(canvas, parent)
        # Matplotlib's label for the coordinates goes out of the toolbar
        # altogether when its text is too long; one that cuts the text short
        # takes its place (see _ToolbarLabel).
        old = toolbar_label(self)
        if old is None:
            return
        label = _ToolbarLabel(self)
        label.setAlignment(old.alignment())
        label.setSizePolicy(old.sizePolicy())
        for action in self.actions():
            if self.widgetForAction(action) is old:
                self.insertWidget(action, label)
                self.removeAction(action)
                break
        old.deleteLater()
        set_toolbar_label(self, label)

    _hint = None                                # over the plots: shown instead of the coordinates
    _menu_hint = None                           # on a menu entry: shown instead of both
    _coordinates = u""                          # the last message of Matplotlib

    def _show(self):
        text = self._menu_hint if self._menu_hint is not None else self._hint
        super(_ResultToolbar, self).set_message(self._coordinates if text is None else text)

    def set_message(self, s):
        # Matplotlib writes the coordinates of the pointer here on every move
        # of the mouse, before or after the result panel has set the hint
        # (both listen to the same event): the hint has to win either way.
        self._coordinates = s
        self._show()

    def show_hint(self, text):
        """Show *text* (what a click on the plots would do) where the
        coordinates are, until it is replaced; ``None`` brings the
        coordinates back."""
        self._hint = text
        self._show()

    def show_menu_hint(self, text):
        """Show *text* (what a menu entry does) in place of the coordinates
        or the hint of :meth:`show_hint`; ``None`` brings back whichever of
        them is due.  (A menu can be opened with the keyboard while the
        pointer rests on the plots, where the hint then still holds.)"""
        self._menu_hint = text
        self._show()

    def changeEvent(self, event):
        # Matplotlib colors the icons for the palette once, when the toolbar
        # is built; a new UI mode gives the toolbar a new palette.  (Here,
        # when the toolbar itself has it: after a change of the color scheme
        # the application's palette is new well before the widgets' are.)
        if event.type() == _PALETTE_CHANGE:
            qt.refresh_toolbar_icons(self)
        super(_ResultToolbar, self).changeEvent(event)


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
    #: Pictures of notes kept at most (one for each note, font, resolution
    #: and color scheme that has been shown, see :meth:`_paint_note`); with
    #: one more, the oldest goes.
    NOTE_PICTURES = 8

    def __init__(self, figure):
        super(_LazyCanvas, self).__init__(figure)
        self._picture = None                    # the last picture, while resizing
        self._shown = None                      # renderer of the last drawing (_last_picture)
        self._settle_draw = False               # the drawing _settled asked for is to come
        self._note = None                       # (title, text) over the figure (set_note)
        self._note_pictures = {}                # (note, font, dpi, scheme) -> QImage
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
        the font, at the resolution and in the color scheme of the figure,
        so it looks like the figure's own text; the picture is made once and
        then kept (at most :data:`NOTE_PICTURES` of them)."""
        note = self.PENDING_NOTE if self._picture is not None else self._note
        if note is None:
            return
        fig = self.figure
        dpi = fig.dpi                           # (includes the display scaling)
        scheme = getattr(fig, "nanoperiod_scheme", None)
        key = (note, plotting.current_font(), dpi, scheme)
        image = self._note_pictures.get(key)
        if image is None:
            if len(self._note_pictures) >= self.NOTE_PICTURES:
                # The oldest goes: dicts keep the order of insertion (a rule
                # since Python 3.7, and so in CPython 3.6 already).
                oldest_key = next(iter(self._note_pictures))
                del self._note_pictures[oldest_key]
            pixels = plotting.note_picture(note[0], note[1], dpi, scheme)
            height, width = pixels.shape[:2]
            image = qt.image(pixels.tobytes(), width, height, 4 * width, _RGBA8888)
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
            # (The pixmap has pixels of its own, in the format of the screen.)
            return QtGui.QPixmap.fromImage(
                qt.image(buffer, width, height, 4 * width, _RGBA8888))
        except Exception:
            return None

    def resizeEvent(self, event):
        if self._picture is None and event.size() == event.oldSize():
            # Not a new size of the window but Matplotlib's own resize to the
            # same size, for a new pixel ratio (another screen; with
            # Matplotlib before 3.5 also at the first painting, until which
            # it ignores resizes): no dragging to wait for, so at once,
            # rather than with "Pending redraw..." over the note of the
            # analysis in a result window just shown.
            super(_LazyCanvas, self).resizeEvent(event)
            return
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
            if self._shown is None:
                # Not drawn yet (the result window shown at once for the first
                # analysis, with its note): there is no picture to copy, and
                # Matplotlib before 3.5 then paints nothing, which leaves the
                # opaque canvas black.  The background of the figure instead
                # (in its scheme, see plotting.set_scheme).
                painter = QtGui.QPainter(self)
                painter.fillRect(self.rect(), QtGui.QColor(to_hex(self.figure.get_facecolor())))
                painter.end()
                if getattr(self, "_draw_pending", False):   # a drawing that is due: now
                    super(_LazyCanvas, self).paintEvent(event)
            else:
                super(_LazyCanvas, self).paintEvent(event)
                self._paint_margin()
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

    def _paint_margin(self):
        """Paint what the figure leaves free on the right and at the bottom
        in its background color.  At a scaling such as 125 % the widget can
        be a device pixel wider or higher than the figure's picture, and
        Matplotlib erases what it repaints with the painter's background,
        white, before drawing the picture over it: a white line along the
        edge of a dark figure."""
        ratio = qt.pixel_ratio(self)
        # The picture has whole pixels: Agg truncates the figure's size.
        width = int(self.figure.bbox.width) / ratio
        height = int(self.figure.bbox.height) / ratio
        if width >= self.width() and height >= self.height():
            return
        painter = QtGui.QPainter(self)
        color = QtGui.QColor(to_hex(self.figure.get_facecolor()))
        painter.fillRect(QtCore.QRectF(width, 0.0, self.width() - width, self.height()), color)
        painter.fillRect(QtCore.QRectF(0.0, height, self.width(), self.height() - height), color)
        painter.end()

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
            drop_pending_draw(self)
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
        # A drawing of the figure can take a few tenths of a second (after a
        # resize, another option, another peak): a wait cursor meanwhile,
        # over every window of the program, so that it does not look frozen.
        # (Matplotlib's own wait cursor shows only over the canvas, and not
        # again within a second.)
        QtWidgets.QApplication.setOverrideCursor(QtGui.QCursor(_WAIT_CURSOR))
        try:
            result = super(_LazyCanvas, self).draw(*args, **kwargs)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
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
                x, y = self.mouseEventCoords(qt.event_point(event))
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
        self.cancel.setAutoDefault(False)       # only OK answers Enter
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        _make_default(self.ok)                  # Enter; Esc cancels any QDialog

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


#: A list that drops down from a box is at least this many rows high, even
#: where the screen leaves less room below the box.
DROP_DOWN_ROWS = 3


def _drop_below(popup, anchor, view):
    """Put the pop-up list *popup* (a top-level widget; *view* is the list in
    it) right below *anchor*, never above it, as high as Qt made it but no
    lower than the bottom of the screen (at least :data:`DROP_DOWN_ROWS`
    rows).  Qt itself opens such a list above the box when there is little
    room below, where it would cover what is above the box."""
    below = anchor.mapToGlobal(QtCore.QPoint(0, anchor.height()))
    room = qt.available_geometry(anchor).bottom() + 1 - below.y()
    geometry = popup.geometry()
    margins = popup.contentsMargins()
    frame = 2 * view.frameWidth() + margins.top() + margins.bottom()
    least = DROP_DOWN_ROWS * max(view.sizeHintForRow(0), 1) + frame
    height = min(geometry.height(), max(room, least))
    target = QtCore.QRect(geometry.x(), below.y(), geometry.width(), height)
    if target != geometry:
        popup.setGeometry(target)


class _DropDownCombo(QtWidgets.QComboBox):
    """A combo box whose list always drops down (see :func:`_drop_below`)."""

    def showPopup(self):
        super(_DropDownCombo, self).showPopup()
        _drop_below(self.view().window(), self, self.view())


class _DropDownFilter(QtCore.QObject):
    """Keeps the pop-up list of a completer below its box (see
    :func:`_drop_below`) however Qt places it while the text is typed."""

    def __init__(self, anchor):
        super(_DropDownFilter, self).__init__(anchor)
        self._anchor = anchor
        self._placing = False
        self._placed = tuple(qt.enum(QtCore.QEvent, "Type", name)
                             for name in ("Show", "Move", "Resize"))

    def eventFilter(self, watched, event):
        if event.type() in self._placed and not self._placing and watched.isVisible():
            self._placing = True                # (placing it moves it: no recursion)
            try:
                _drop_below(watched, self._anchor, watched)
            finally:
                self._placing = False
        return False


class _EventHook(QtCore.QObject):
    """Calls *callback* (no arguments) whenever *watched* gets an event of
    one of the types *names* (names of ``QEvent.Type``), after nothing else
    and without taking the event from it."""

    def __init__(self, watched, names, callback):
        super(_EventHook, self).__init__(watched)
        self._types = tuple(qt.enum(QtCore.QEvent, "Type", name) for name in names)
        self._callback = callback
        watched.installEventFilter(self)

    def eventFilter(self, watched, event):
        # (PyQt5 may still pass events while the watched window is being
        # destroyed, when the attributes of this object are gone already.)
        types = getattr(self, "_types", None)
        if types is not None and event.type() in types:
            self._callback()
        return False


class _FontDialog(QtWidgets.QDialog):
    """Choose a font family: a combo box with all names, into which a name
    can also be typed (the list then narrows to the names that contain what
    was typed), and a sample of the selected font above it.  Only the family
    is chosen, neither size nor style.

    The sample shows the family named in the box, or the last one it named
    while the text is no name (half typed).  While a list of names is open,
    it shows the name under the mouse, or the list's current entry (the one
    chosen with the arrow keys) when the mouse is not over the list.  However
    the list closes (a click on a name, Enter, Esc, a click elsewhere), the
    sample shows the family named in the box again.  The lists always drop
    down, so they never cover the sample (see :func:`_drop_below`).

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
        # The sample comes first: the lists drop down from the box below it.
        self.sample = QtWidgets.QLabel(self.SAMPLE)
        self.sample.setMinimumHeight(48)
        self.sample.setAlignment(qt.qt_enum("AlignmentFlag", "AlignCenter"))
        layout.addWidget(self.sample, 1)
        self._named = None                      # the family the box named last
        self._lists = []                        # what _preview_list has to keep
        self.combo = _DropDownCombo()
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
            qt.match_anywhere(completer)
            # Its list of matching names drops down too, and is previewed.
            popup = completer.popup()
            self._completer_filter = _DropDownFilter(self.combo)
            popup.installEventFilter(self._completer_filter)
            self._preview_list(popup, completer.highlighted[str])
        layout.addWidget(self.combo)
        self._preview_list(self.combo.view(), qt.text_highlighted(self.combo))

        buttons = QtWidgets.QDialogButtonBox()
        self.ok = buttons.addButton(LABELS["ok"], _ACCEPT_ROLE)
        self.cancel = buttons.addButton(LABELS["cancel"], _REJECT_ROLE)
        self.cancel.setAutoDefault(False)       # only OK answers Enter
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        _make_default(self.ok)                  # Enter; Esc cancels any QDialog

        self.combo.editTextChanged.connect(self._text_changed)
        self.combo.setCurrentIndex(self._families.index(current) if current in self._families
                                   else 0)
        self._text_changed()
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

    def _text_changed(self, text=None):
        """The text in the box changed (typed, picked, or put in by a list):
        show the family it names, else the one it named last."""
        family = self.chosen()
        if family is not None:
            self._named = family
        self._preview(self._named)

    def _show_named(self):
        """Show the family named in the box (a list was closed)."""
        self._preview(self._named)

    def _preview_list(self, view, highlighted):
        """Preview from the list *view* (in its own pop-up window) while it
        is open: the entry under the mouse, else its current entry (which the
        signal *highlighted* reports with its text), and the named family
        when the list closes, however it closes.

        Whether hovering makes an entry the current one depends on the style
        (Fusion does, the Windows styles only paint it highlighted), so the
        entry under the mouse is taken from ``entered``, which comes with
        mouse tracking in any style.  A list may close without the box
        hearing of it (Esc, a click elsewhere), so the closing is taken from
        the pop-up window itself.  Signals that come while the list is not
        open (as one closes) are ignored.

        The dialog keeps *view* and its window: with PyQt, a garbage
        collection would otherwise disconnect the slots below (see
        gui_qt_compat), and the preview would stop."""
        window = view.window()
        self._lists.append((view, window))

        def current():
            index = view.currentIndex()
            return index.data() if index.isValid() else self._named

        def show(name):
            if window.isVisible():
                self._preview(name)

        view.setMouseTracking(True)
        view.entered.connect(lambda index: show(index.data()))
        highlighted.connect(show)
        _EventHook(view.viewport(), ("Leave",), lambda: show(current()))
        _EventHook(window, ("Hide",), self._show_named)

    def _preview(self, family):
        """Set the sample in *family* (a name of the list), if it is one."""
        family = self._by_lower.get(str(family or u"").strip().lower())
        if family is None:
            return
        font = QtGui.QFont(self.sample.font())
        font.setFamily(family)
        font.setPointSizeF(13.0)
        self.sample.setFont(font)


def _make_default(button):
    """Make *button* the default button of its dialog (Enter).  Only once it
    is inside the dialog: Qt remembers a dialog's main default button only
    if the dialog is among the button's parents when it becomes the default,
    and without that, the button stops being the default for good once it
    has had the focus and lost it again."""
    button.setDefault(False)
    button.setDefault(True)


def _click_on_key(window, name, button, tip, selection_first=False):
    """Have the key ``SHORTCUTS[name]`` click *button* (or toggle a check
    box) while *window* is active, and give the button the tooltip *tip*
    below that key.  A shortcut of the window, not of the button: a button
    has one shortcut only, and that is the underlined letter of its text.
    (animateClick does nothing while the button is disabled.)

    With *selection_first* (a key that copies), a label with text selected
    that has the keyboard focus copies that text instead: a text field
    claims the key for itself, a label does not."""
    shortcut = SHORTCUTS[name]
    key = qt.QShortcut(QtGui.QKeySequence(shortcut), window)
    if selection_first:
        def activated():
            focus = QtWidgets.QApplication.focusWidget()
            if isinstance(focus, QtWidgets.QLabel) and focus.hasSelectedText():
                QtWidgets.QApplication.clipboard().setText(focus.selectedText())
            else:
                button.animateClick()
        key.activated.connect(activated)
    else:
        key.activated.connect(button.animateClick)
    button.setToolTip(shortcut + u"\n" + tip)


def _cursor(shape, widget):
    """The Qt cursor for one of the :data:`gui_base.CURSORS` over *widget*
    (created on first use, cached by shape and scaling)."""
    key = (shape, _scaling(widget))
    if key not in _CURSORS:
        if shape == "rotate":
            try:
                cursor = _rotate_cursor(key[1])
            except Exception:                   # never let a cursor break the program
                cursor = QtGui.QCursor(qt.qt_enum("CursorShape", "PointingHandCursor"))
        else:
            # System cursors are scaled by the system; they are cached
            # under the same kind of key only for uniformity.
            cursor = QtGui.QCursor(qt.qt_enum("CursorShape", _CURSOR_SHAPES[shape]))
        _CURSORS[key] = cursor
    return _CURSORS[key]


def _image_canvas(figure, minimum, focus=True):
    """A Matplotlib canvas for an image panel: expanding, and (with *focus*)
    taking the keyboard focus whenever the mouse enters (Matplotlib only
    receives key events while its widget has the focus, and Shift must be
    noticed).  Without *focus* it never takes it, so that the focus and the
    default button of a dialog stay where they are."""
    canvas = qt.FigureCanvas(figure)
    canvas.setMinimumSize(*minimum)
    canvas.setSizePolicy(_EXPANDING, _EXPANDING)
    # At a scaling such as 125 % Qt may give the widget a screen column (row)
    # more than the picture covers (see ImagePanel._whole_pixels).  Matplotlib
    # declares that its canvas paints all of itself, so that column would
    # keep whatever was there before: let Qt fill the background first, in
    # the figure's colour.
    canvas.setAttribute(qt.qt_enum("WidgetAttribute", "WA_OpaquePaintEvent"), False)
    palette = canvas.palette()
    palette.setColor(_WINDOW_ROLE, QtGui.QColor(to_hex(figure.get_facecolor())))
    canvas.setPalette(palette)
    canvas.setAutoFillBackground(True)
    if focus:
        canvas.setFocusPolicy(qt.qt_enum("FocusPolicy", "StrongFocus"))
        canvas.mpl_connect("figure_enter_event", lambda event: canvas.setFocus())
    else:
        canvas.setFocusPolicy(qt.qt_enum("FocusPolicy", "NoFocus"))
    return canvas


class _CanvasView(object):
    """What an image panel asks of its view (see :class:`ImagePanel`), for a
    canvas of the calibration dialog: the canvas goes into *layout*.  It
    does not take the keyboard focus (see :class:`_CalibrationDialog`)."""

    def __init__(self, view, layout, minimum):
        self._view, self._layout, self._minimum = view, layout, minimum
        self.canvas = None

    def make_image_canvas(self, figure):
        self.canvas = _image_canvas(figure, self._minimum, focus=False)
        self._layout.addWidget(self.canvas, 1)
        return self.canvas

    def set_cursor(self, shape):
        if self.canvas is not None:
            self.canvas.setCursor(_cursor(shape, self.canvas))


    def shift_pressed(self, event):
        return self._view.shift_pressed(event)

    def alt_pressed(self, event):
        return self._view.alt_pressed(event)

    def ctrl_pressed(self, event):
        return self._view.ctrl_pressed(event)

    def interface_font(self):
        return self._view.interface_font()


class _Separator(QtWidgets.QWidget):
    """A horizontal line between groups of controls: etched (a dark and a
    light line, one screen pixel each), or plain in one *color* (one screen
    pixel, on a widget of one logical pixel with the *background*).

    (A sunken ``QFrame`` line is one *logical* pixel of each; at a scaling
    such as 125 % that is 1.25 screen pixels, rounded differently depending
    on where the line falls, so that two of them in one dialog looked
    different.)"""

    HEIGHT = 6                              # logical pixels, the line in the middle
    _LIGHT_ROLE = qt.enum(QtGui.QPalette, "ColorRole", "Light")

    def __init__(self, color=None, background=None):
        super(_Separator, self).__init__()
        self._color = QtGui.QColor(color) if color is not None else None
        self._background = QtGui.QColor(background) if background is not None else None
        self.setFixedHeight(self.HEIGHT if color is None else 1)
        self.setSizePolicy(_EXPANDING, _FIXED)

    def paintEvent(self, event):
        ratio = qt.pixel_ratio(self)
        painter = QtGui.QPainter(self)
        try:
            if self._background is not None:
                painter.fillRect(self.rect(), self._background)
            painter.scale(1.0 / ratio, 1.0 / ratio)         # in screen pixels
            width = int(round(self.width() * ratio))
            if self._color is not None:
                painter.fillRect(0, 0, width, 1, self._color)
                return
            row = int(round(0.5 * self.height() * ratio)) - 1
            for offset, role in ((0, _MID_ROLE),
                                 (1, self._LIGHT_ROLE)):
                painter.fillRect(0, row + offset, width, 1, self.palette().color(role))
        finally:
            painter.end()


class _WrappedLabel(QtWidgets.QLabel):
    """A label that wraps its words within a fixed *width*, and is exactly as
    high as its text needs there, without telling the layout that its height
    depends on its width.

    (A word-wrapping QLabel does tell it, which makes the whole window's
    layout "height for width"; Qt 5 then takes that height, computed from
    the preferred heights of everything, canvases included, as the minimum
    height on the first resize, and the window jumps taller and cannot be
    made lower again.)"""

    def __init__(self, width):
        super(_WrappedLabel, self).__init__()
        self._width = int(width)
        self.setWordWrap(True)
        self.setFixedWidth(self._width)

    def hasHeightForWidth(self):
        return False

    def setText(self, text):
        super(_WrappedLabel, self).setText(text)
        # (Measured without the height fixed before, which would bound it.)
        self.setMinimumHeight(0)
        self.setMaximumHeight(16777215)                 # QWIDGETSIZE_MAX
        self.setFixedHeight(max(0, self.heightForWidth(self._width)))


def _elided(label, text, room):
    """*text* as *label* can show it in *room* logical pixels: every line
    that is too long cut short at its end with an ellipsis (no wrapping)."""
    metrics = label.fontMetrics()
    elide = qt.qt_enum("TextElideMode", "ElideRight")
    return u"\n".join(metrics.elidedText(line, elide, room) for line in text.split(u"\n"))


class _ToolbarLabel(QtWidgets.QLabel):
    """The line at the right of Matplotlib's toolbar (coordinates, hints),
    cut short at the end of each line where the toolbar is too narrow.

    Matplotlib's own label is a plain QLabel, whose minimum width is that of
    its text: a text too long for the room left makes the toolbar move the
    whole label into its overflow menu, and only a new size of the toolbar
    brings it back, even after a short text.  This one never asks for more
    width than it gets.  :meth:`setText` (what Matplotlib calls) and
    :meth:`text` deal in the whole text; :meth:`shown_text` is what fits.
    """

    def __init__(self, parent=None):
        super(_ToolbarLabel, self).__init__(u"", parent)
        self._full = u""

    def setText(self, text):
        self._full = text
        self._fit()

    def text(self):
        return self._full

    def shown_text(self):
        return super(_ToolbarLabel, self).text()

    def minimumSizeHint(self):
        return QtCore.QSize(0, super(_ToolbarLabel, self).minimumSizeHint().height())

    def sizeHint(self):
        return QtCore.QSize(0, super(_ToolbarLabel, self).sizeHint().height())

    def resizeEvent(self, event):
        super(_ToolbarLabel, self).resizeEvent(event)
        self._fit()

    def _fit(self):
        super(_ToolbarLabel, self).setText(
            _elided(self, self._full, max(0, self.contentsRect().width())))


class _Tip(QtWidgets.QLabel):
    """A line or two of help under a picture, in its colors (bright on its
    dark background), always exactly *lines* lines high: it never wraps.
    With *elide*, a text too long for its width is cut short with "...", and
    its width never pushes the layout; without, the whole text is always
    shown, and the window is never narrower than that."""

    PADDING = (8, 4, 8, 5)                  # left, top, right, bottom (logical pixels)

    def __init__(self, text, lines, elide=True):
        super(_Tip, self).__init__()
        self._elide = elide
        palette = self.palette()
        palette.setColor(_WINDOW_ROLE, QtGui.QColor(PICTURE_BACKGROUND))
        palette.setColor(qt.enum(QtGui.QPalette, "ColorRole", "WindowText"),
                         QtGui.QColor(TIP_COLOR))
        self.setPalette(palette)
        self.setAutoFillBackground(True)
        self.setContentsMargins(*self.PADDING)
        self.setWordWrap(False)
        self.setTextFormat(qt.qt_enum("TextFormat", "PlainText"))
        self.setSizePolicy(_IGNORED if elide
                           else qt.enum(QtWidgets.QSizePolicy, "Policy", "Preferred"), _FIXED)
        left, top, right, bottom = self.PADDING
        self.setFixedHeight(lines * self.fontMetrics().lineSpacing() + top + bottom)
        self._full = u""
        self.show_text(text)

    def show_text(self, text):
        """Show *text* (cut short to the width if need be)."""
        self._full = text
        self._fit()

    def text_shown(self):
        """The whole text, also where it is cut short on the screen."""
        return self._full

    def resizeEvent(self, event):
        super(_Tip, self).resizeEvent(event)
        self._fit()

    def _fit(self):
        if not self._elide:
            self.setText(self._full)
            return
        left, top, right, bottom = self.PADDING
        self.setText(_elided(self, self._full, max(0, self.width() - left - right)))


class _Line(QtWidgets.QLabel):
    """A line of text in the main window that never wraps: too long for
    the width, it is cut short with "..." at its end and the whole text is
    its tooltip; its width never pushes the layout.  Its text can be
    selected with the mouse (and copied: what is shown).  A *heading*
    (:meth:`show_text`) goes before the text, in bold; only the text is cut
    short, which is why the heading is not simply part of a rich text
    (cutting that short could cut a tag).  :meth:`text` is the whole text,
    :meth:`shown_text` what fits."""

    def __init__(self):
        super(_Line, self).__init__()
        self.setWordWrap(False)
        self.setTextInteractionFlags(qt.qt_enum("TextInteractionFlag", "TextSelectableByMouse"))
        self.setSizePolicy(_IGNORED, _FIXED)
        self.setFixedHeight(self.fontMetrics().lineSpacing())
        self._full = u""
        self._heading = None
        self.show_text(u"")

    def show_text(self, text, heading=None):
        """Show *text* (cut short to the width if need be), after *heading*
        in bold if there is one."""
        self._full, self._heading = text, heading
        self.setTextFormat(_RICH_TEXT if heading else _PLAIN_TEXT)
        self._fit()

    def text(self):
        """The whole text with its heading (as rich text, if there is a
        heading), also where it is cut short on the screen."""
        return self._composed(self._full)

    def shown_text(self):
        """What is shown: :meth:`text` as cut short to the width."""
        return super(_Line, self).text()

    def resizeEvent(self, event):
        super(_Line, self).resizeEvent(event)
        self._fit()

    def _composed(self, text):
        if not self._heading:
            return text
        # (Neither contains "<", ">" or "&".)
        return u"<b>%s</b>&nbsp; %s" % (self._heading, text)

    def _fit(self):
        room = self.contentsRect().width()
        if self._heading:
            bold = QtGui.QFont(self.font())
            bold.setBold(True)
            room -= qt.text_width(QtGui.QFontMetrics(bold), self._heading) + \
                qt.text_width(self.fontMetrics(), u"\u00a0 ")
        shown = _elided(self, self._full, max(0, room))
        super(_Line, self).setText(self._composed(shown))
        self.setToolTip(self.text() if shown != self._full else u"")

class _Scalebar(QtWidgets.QLabel):
    """The scalebar of the main window, *width* logical pixels wide: what
    the bar stands for in bold at the top right, on a line *line_height*
    high (that of the line beside it), and the bar itself
    (:data:`SCALEBAR_THICKNESS`) drawn by the label below it, ending at the
    right too, in the middle of the *gap* below that line.  Nothing without
    a text.  The mouse goes through it (to what lies under the bar)."""

    def __init__(self, width, line_height, gap):
        super(_Scalebar, self).__init__()
        self.setFixedWidth(width)
        self.setAttribute(qt.qt_enum("WidgetAttribute", "WA_TransparentForMouseEvents"))
        font = self.font()
        font.setBold(True)
        self.setFont(font)
        self.setWordWrap(False)
        self.setAlignment(qt.qt_enum("AlignmentFlag", "AlignRight") |
                          qt.qt_enum("AlignmentFlag", "AlignTop"))
        self._line_height = line_height
        self._gap = gap
        self._length = 0.0

    def set_bar(self, text, length):
        """Show a bar *length* logical pixels long with *text*; none if
        *text* is None."""
        self.setText(text or u"")
        self._length = float(length) if text is not None else 0.0
        self.update()

    def length(self):
        """How long the bar is, in logical pixels (0 without one)."""
        return self._length

    def paintEvent(self, event):
        super(_Scalebar, self).paintEvent(event)            # the text
        if self._length <= 0.0:
            return
        ratio = qt.pixel_ratio(self)
        # Screen pixels: the thickness to half ones, the top to whole ones.
        thickness = max(1.0, math.floor(2.0 * SCALEBAR_THICKNESS * ratio + 0.5) / 2.0)
        middle = (self._line_height + 0.5 * self._gap) * ratio
        top = math.floor(middle - 0.5 * thickness + 0.5)
        painter = QtGui.QPainter(self)
        painter.setRenderHint(qt.enum(QtGui.QPainter, "RenderHint", "Antialiasing"))
        painter.setPen(qt.qt_enum("PenStyle", "NoPen"))
        painter.setBrush(self.palette().color(qt.enum(QtGui.QPalette, "ColorRole",
                                                      "WindowText")))
        painter.drawRect(QtCore.QRectF(self.width() - self._length, top / ratio,
                                       self._length, thickness / ratio))
        painter.end()


def _picture_group(tip):
    """A picture with its tip below it, as one dark group: the canvas (added
    by the image panel to the layout that is returned), a plain line, and
    the tip.  Returns ``(widget, layout for the canvas)``."""
    group = QtWidgets.QWidget()
    palette = group.palette()
    palette.setColor(_WINDOW_ROLE, QtGui.QColor(PICTURE_BACKGROUND))
    group.setPalette(palette)
    group.setAutoFillBackground(True)
    column = QtWidgets.QVBoxLayout(group)
    column.setContentsMargins(0, 0, 0, 0)
    column.setSpacing(0)
    canvas_place = QtWidgets.QVBoxLayout()
    canvas_place.setContentsMargins(0, 0, 0, 0)
    column.addLayout(canvas_place, 1)
    column.addWidget(_Separator(TIP_LINE_COLOR, PICTURE_BACKGROUND))
    column.addWidget(tip)
    return group, canvas_place


class _PathField(QtWidgets.QLineEdit):
    """The path of the image, with the button that opens another image (its
    *button*) inside it at its right end, within its frame.  The text stops
    short of the button."""

    def __init__(self, button):
        super(_PathField, self).__init__()
        self.button = button
        button.setParent(self)
        # (A child takes the cursor of its parent, the text cursor here.)
        button.setCursor(QtGui.QCursor(qt.qt_enum("CursorShape", "ArrowCursor")))

    def resizeEvent(self, event):
        super(_PathField, self).resizeEvent(event)
        self._place_button()

    def changeEvent(self, event):
        super(_PathField, self).changeEvent(event)
        self._place_button()                # (another font or style: another size)

    def _place_button(self):
        frame = self.style().pixelMetric(
            qt.enum(QtWidgets.QStyle, "PixelMetric", "PM_DefaultFrameWidth"), None, self)
        width = self.button.sizeHint().width()
        height = max(0, self.height() - 2 * frame)
        self.button.setGeometry(self.width() - frame - width, frame, width, height)
        self.setTextMargins(0, 0, width, 0)


def _looks_read_only(box):
    """Give a read-only text box the window's background, as the path of the main window has,
    so that it does not look as if it could be typed in. Also sets the cursor.
    The box is marked (READ_ONLY_PROPERTY) so that a new UI mode gives it the
    new window color (QtView.ui_palette_changed)."""
    palette = box.palette()
    palette.setColor(_BASE_ROLE, QtWidgets.QApplication.palette().color(_WINDOW_ROLE))
    box.setPalette(palette)
    box.setProperty(READ_ONLY_PROPERTY, True)
    box.setCursor(QtGui.QCursor(qt.qt_enum("CursorShape", "IBeamCursor")))


def _palette(colors, disabled=None):
    """A ``QPalette`` from *colors* (role name -> color, for the active and
    inactive groups) and *disabled* (the same for disabled widgets).  Roles
    this Qt does not have are left out."""
    palette = QtGui.QPalette()
    group = qt.enum(QtGui.QPalette, "ColorGroup", "Disabled")
    for name, color in colors.items():
        try:
            palette.setColor(qt.enum(QtGui.QPalette, "ColorRole", name), QtGui.QColor(color))
        except AttributeError:                  # PlaceholderText came with Qt 5.12
            continue
    for name, color in (disabled or {}).items():
        palette.setColor(group, qt.enum(QtGui.QPalette, "ColorRole", name), QtGui.QColor(color))
    return palette


def is_dark_palette(palette):
    """Whether a palette is a dark one (its window color)."""
    return palette.color(_WINDOW_ROLE).lightness() < 128


def style_chosen():
    """Whether the user chose the Qt style (``QT_STYLE_OVERRIDE``), which is
    then kept.  WARNING: a ``-style`` argument is not looked at; the program
    never passes one to the toolkit."""
    return bool(os.environ.get("QT_STYLE_OVERRIDE", "").strip())


def fusion_for_dark(application):
    """Following a dark system (Qt 6): a light-only style of Qt's choosing
    draws light (Qt 6 keeps windowsvista light) or a patchwork, so switch to
    Fusion.  Fusion normally gets Qt's dark palette, which is kept, so that
    a later change of the system's mode still reaches the program; if it
    does not, or Qt's palette was light, it gets the program's own
    (ui_palette).  A style the user chose is kept.  Returns whether the
    style was switched."""
    if (style_chosen() or qt.style_name(application.style()) not in LIGHT_ONLY_STYLES
            or not qt.system_dark(application)):
        return False
    palette = QtGui.QPalette(QtWidgets.QApplication.palette())
    if application.setStyle("Fusion") is None:
        return False
    if not is_dark_palette(QtWidgets.QApplication.palette()):
        application.setPalette(palette if is_dark_palette(palette)
                               else ui_palette(True, application.style()))
    return True


def ui_palette(dark, style):
    """The palette for the UI mode where Qt is not asked for a color scheme
    (see ``QtBackend.set_ui_mode``), to go with the Fusion *style*:
    DARK_PALETTE; for light, the style's own, or one made from LIGHT_WINDOW
    if that is dark (Fusion's follows the system from Qt 6.5)."""
    if dark:
        return _palette(DARK_PALETTE, DARK_DISABLED)
    palette = style.standardPalette()
    if is_dark_palette(palette):
        palette = QtGui.QPalette(QtGui.QColor(LIGHT_WINDOW))
    return palette


class _DarkTitleBars(QtCore.QObject):
    """Windows: a dark title bar for each window of the program, given before
    the window first appears (see dark_title_bars)."""

    def __init__(self, parent):
        super(_DarkTitleBars, self).__init__(parent)
        self._show = qt.enum(QtCore.QEvent, "Type", "Show")
        # Windows and dialogs, not menus or tooltips (Popup and ToolTip).
        self._kinds = (qt.qt_enum("WindowType", "Window"), qt.qt_enum("WindowType", "Dialog"))
        self._done = set()

    def eventFilter(self, watched, event):
        # The show event comes before Windows shows the window, which by then
        # exists (its handle is known).
        if (event.type() == self._show and isinstance(watched, QtWidgets.QWidget)
                and watched.isWindow() and watched.windowType() in self._kinds):
            handle = int(watched.winId())
            if handle not in self._done:
                self._done.add(handle)
                gui_win32_compat.darken_title_bar(handle)
        return False


def dark_title_bars(application):
    """Have Windows draw the title bars of all windows shown from now on dark
    (gui_win32_compat), for the program's own dark palette: Windows draws
    the title bars, and on a light system it keeps them light.  Only on
    Windows, with Qt's Windows platform; nothing changes the windows already
    shown.  Returns whether it was set up."""
    if (os.name != "nt" or application.platformName() != "windows"
            or not gui_win32_compat.dark_title_bars_possible()):
        return False
    gui_win32_compat.prefer_dark()
    application.installEventFilter(_DarkTitleBars(application))
    return True


#: The style of radio_menus, made once and kept here: a widget does not own
#: the style it is given.
_RADIO_MENU_STYLE = []


def radio_menus(menus, renew=False):
    """Where the application's style is windows11 (Windows only), give the
    *menus* a windows11 that marks the chosen entry of a single-choice group
    with a dot rather than its check mark (gui_win32_compat.radio_menu_style);
    with any other style, the application's again.  Only the menus get it:
    each thing a style draws costs a call into Python with it.  (A widget's
    own style is not passed on to its children: each menu, submenus too.)

    windows11 takes some of its colors (the text's) from the UI mode when it
    is made, and Qt renews only the application's style when the mode
    changes; so after a change, *renew* makes a new one for the menus.
    Returns whether the menus have the style with dots."""
    dots = (os.name == "nt"
            and qt.style_name(QtWidgets.QApplication.style()) == "windows11")
    old = list(_RADIO_MENU_STYLE)               # alive until no menu has it
    if dots and (renew or not old):
        _RADIO_MENU_STYLE[:] = [gui_win32_compat.radio_menu_style(qt, "windows11")]
    for menu in menus:
        menu.setStyle(_RADIO_MENU_STYLE[0] if dots else None)
    return dots


#: The tips under the two pictures of the calibration dialog, and their
#: colors: those of the pictures (gui_image_panel), with a plain line above.
FRAME_TIP = (u"Drag: in the margin for the panel to crop; on the image for the scalebar region. "
             u"Wheel: zoom.")
BAR_TIP = u"Drag along the scalebar to mark it. Wheel: zoom."
PICTURE_BACKGROUND = gui_image_panel.BACKGROUND
TIP_COLOR = gui_image_panel.HINT_COLOR
TIP_LINE_COLOR = "#5a5a5a"


class _CalibrationDialog(QtWidgets.QDialog):
    """The calibration dialog (see :mod:`gui_calibration`): the whole frame
    on the left, with a line of help below it; on the right the scalebar
    region enlarged, the three text boxes, the pixel size of the metadata
    (read-only) and the list of pixel sizes on offer, what the crop and the
    pixel size will be, a line of feedback and the buttons.

    The text boxes take numbers only: digits and one decimal point (always
    a point, whatever the system's language), no sign, no exponent.  Only
    OK is ever the default button (Enter): no other button takes that role
    when it has the focus.  The two pictures never take the keyboard focus,
    so that the focus stays in the text box it was in and OK stays the
    default; Esc cancels a gesture in progress in them, else the dialog.
    """

    #: Initial size, and the smallest sizes of the two pictures.
    SIZE = (1120, 640)
    FRAME_MINIMUM = (420, 320)
    BAR_MINIMUM = (300, 110)
    #: Width of the right column.  (Its height: the info takes what it
    #: needs, the enlarged region the rest.)
    SIDE_WIDTH = 360

    def __init__(self, parent, view, editor):
        super(_CalibrationDialog, self).__init__(parent)
        self.setWindowTitle(u"%s - NanoPeriod Image Calibration Editor" % editor.image.name)
        self.editor = editor
        layout = QtWidgets.QHBoxLayout(self)
        frame_tip = _Tip(FRAME_TIP, 1, elide=False)
        frame_group, frame_place = _picture_group(frame_tip)
        layout.addWidget(frame_group, 1)
        self.info = _WrappedLabel(self.SIDE_WIDTH)
        self.info.setTextFormat(qt.qt_enum("TextFormat", "RichText"))
        self.info.setTextInteractionFlags(qt.qt_enum("TextInteractionFlag",
                                                     "TextSelectableByMouse"))
        side = QtWidgets.QWidget()
        side.setFixedWidth(self.SIDE_WIDTH)
        right = QtWidgets.QVBoxLayout(side)
        right.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(side)
        self.bar_tip = _Tip(BAR_TIP, 1)
        bar_group, bar_place = _picture_group(self.bar_tip)

        # One grid for boxes, separators and list, so that both separators
        # are laid out (and drawn) alike.
        self.fields = {}
        grid = QtWidgets.QGridLayout()
        validator = QtGui.QDoubleValidator(0.0, 1e12, 9, self)
        validator.setNotation(qt.enum(QtGui.QDoubleValidator, "Notation", "StandardNotation"))
        locale = QtCore.QLocale.c()             # always a decimal point
        locale.setNumberOptions(qt.enum(QtCore.QLocale, "NumberOption", "RejectGroupSeparator"))
        validator.setLocale(locale)

        def row(label, box):
            caption = QtWidgets.QLabel(LABELS[label])
            caption.setBuddy(box)               # Alt + the underlined letter
            at = grid.rowCount()
            grid.addWidget(caption, at, 0)
            grid.addWidget(box, at, 1)

        def whole_row(widget):
            grid.addWidget(widget, grid.rowCount(), 0, 1, 2)

        for name, label in (("px", "bar_px"), ("nm", "bar_nm"), ("pixel", "pixel_size")):
            box = QtWidgets.QLineEdit()
            box.setValidator(validator)
            box.textEdited.connect(lambda text, name=name: self.editor.field_edited(name,
                                                                                    str(text)))
            row(label, box)
            self.fields[name] = box

        box.setToolTip(u"Pixel size (in nanometers) directly from user input "
                       u"or calculated from scalebar") # last textbox
        whole_row(_Separator())
        metadata = QtWidgets.QLineEdit()
        metadata.setReadOnly(True)
        metadata.setToolTip(u"Pixel size from image metadata (readonly)")
        _looks_read_only(metadata)
        row("metadata", metadata)
        self.fields["metadata"] = metadata
        self.sources = QtWidgets.QComboBox()
        self.sources.setSizeAdjustPolicy(qt.enum(QtWidgets.QComboBox, "SizeAdjustPolicy",
                                                 "AdjustToMinimumContentsLengthWithIcon"))
        self.sources.activated.connect(lambda index: self.editor.source_chosen(int(index)))
        self.sources.setToolTip(u"Choose the source of the pixel size "
                                u"for physical unit conversion")
        caption = QtWidgets.QLabel(LABELS["use_source"])
        caption.setBuddy(self.sources)
        whole_row(caption)
        whole_row(self.sources)
        whole_row(_Separator())

        # Auto on its own at the left, OK and Cancel where the system puts them.
        buttons_row = QtWidgets.QHBoxLayout()
        self.auto = QtWidgets.QPushButton(LABELS["auto"])
        buttons_row.addWidget(self.auto)
        self.crop = QtWidgets.QCheckBox(LABELS["crop"])
        self.crop.setChecked(True)
        self.crop.toggled.connect(lambda checked: self.editor.crop_changed(bool(checked)))
        buttons_row.addWidget(self.crop)
        buttons = QtWidgets.QDialogButtonBox()
        buttons_row.addWidget(buttons, 1)
        self.ok = buttons.addButton(LABELS["ok"], _ACCEPT_ROLE)
        self.cancel = buttons.addButton(LABELS["cancel"], _REJECT_ROLE)
        # Only OK answers Enter: buttons of a dialog become the default
        # while they have the focus unless told otherwise.
        for button in (self.auto, self.cancel):
            button.setAutoDefault(False)
        self.ok.setAutoDefault(True)
        self.auto.clicked.connect(lambda checked=False: self.editor.auto())
        _click_on_key(self, "auto", self.auto,
                      u"Reset the image zoom and the crop border line, and\n"
                      u"redo the scalebar measurement in the selected region\n"
                      u"Note: For better auto scalebar measurement, select\n"
                      u"the region containing the scalebar only, not its label")
        _click_on_key(self, "crop", self.crop,
                      u"Crop out the annotation panel beyond the border line in the main "
                      u"window.\nUntick for a scalebar drawn over the image itself.")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        frame_view = _CanvasView(view, frame_place, self.FRAME_MINIMUM)
        bar_view = _CanvasView(view, bar_place, self.BAR_MINIMUM)
        right.addWidget(bar_group, 1)
        editor.attach(frame_view, bar_view, self)
        # A message of the editor stands in the bar's tip until the mouse
        # moves over that picture again.
        bar_view.canvas.mpl_connect("motion_notify_event",
                                    lambda event: self.bar_tip.show_text(BAR_TIP))
        right.addLayout(grid)
        right.addWidget(self.info)
        right.addLayout(buttons_row)
        _make_default(self.ok)                  # Enter; Esc cancels any QDialog
        self.resize(*self.SIZE)
        self.ok.setFocus()

    # -- what the editor calls -------------------------------------------------
    def set_text(self, name, text):
        self.fields[name].setText(text)         # (no textEdited: that is the user's)
        self.fields[name].setCursorPosition(0)

    def set_message(self, text):
        self.bar_tip.show_text(text or BAR_TIP)

    def set_crop(self, checked):
        self.crop.blockSignals(True)            # (no toggled: that is the user's)
        try:
            self.crop.setChecked(bool(checked))
        finally:
            self.crop.blockSignals(False)

    def set_info(self, items):
        # One line per (title, text); the title in bold.  (Rich text: the
        # program's own texts never contain "<", ">" or "&".)
        self.info.setText(u"<br>".join(
            u"<b>%s</b> %s" % (title, text) if title else text
            for title, text in items))

    def set_sources(self, entries, index):
        combo = self.sources
        combo.blockSignals(True)
        try:
            combo.clear()
            combo.addItems(list(entries))
            combo.setCurrentIndex(index)
        finally:
            combo.blockSignals(False)
        combo.setEnabled(bool(entries))
        # The list itself as wide as its longest entry, even where the box
        # has to cut it short.
        view = combo.view()
        view.setMinimumWidth(view.sizeHintForColumn(0) + 2 * view.frameWidth() + 4)

    # -- keys ------------------------------------------------------------------
    def keyPressEvent(self, event):
        # The pictures do not take the focus, so Esc arrives here: it ends a
        # gesture in progress in them first, and only then the dialog.
        if event.key() == qt.qt_enum("Key", "Key_Escape") and self.editor.cancel_gesture():
            event.accept()
            return
        super(_CalibrationDialog, self).keyPressEvent(event)

    def accept(self):
        problem = self.editor.check()
        if problem is not None:
            self.warn(problem)
            self.fields["pixel"].setFocus()
            self.fields["pixel"].selectAll()
            return
        super(_CalibrationDialog, self).accept()

    def reject(self):
        # Cancel, Esc and the window's close button: asked first if what
        # the dialog began with would be lost (see editor.leave_question).
        question = self.editor.leave_question()
        if question is not None and not self.confirm(*question):
            return
        super(_CalibrationDialog, self).reject()

    def warn(self, message):
        """Tell the user why OK was refused.  (Tests replace this method.)"""
        box = QtWidgets.QMessageBox(self)
        box.setIcon(_WARNING_ICON)
        box.setWindowTitle(self.windowTitle())
        box.setText(message)
        qt.exec_(box)

    def confirm(self, question, warning):
        """Ask *question*, Yes / No (Esc: No): with *warning*, as a warning
        with No as the default, else as information with Yes as the
        default.  True for Yes.  (Tests replace this method.)"""
        box = QtWidgets.QMessageBox(self)
        box.setIcon(_WARNING_ICON if warning else _INFORMATION_ICON)
        box.setWindowTitle(self.windowTitle())
        box.setText(question)
        yes = box.addButton(qt.enum(QtWidgets.QMessageBox, "StandardButton", "Yes"))
        no = box.addButton(qt.enum(QtWidgets.QMessageBox, "StandardButton", "No"))
        box.setDefaultButton(no if warning else yes)
        box.setEscapeButton(no)
        qt.exec_(box)
        return box.clickedButton() is yes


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
        self._ui_state = None                   # (window color, style) of the last refresh
        self._result_menus = ()                 # the menus of the result window (radio_menus)
        self._ui_refresh_pending = False
        self._framed = False                    # class palettes set for Fusion's frames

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
        # The button that opens an image is inside the field, at its right.
        self._open = QtWidgets.QToolButton()
        self._open.setText(LABELS["open"])
        self._open.clicked.connect(lambda checked=False: controller.open_dialog())
        _click_on_key(self.window, "open", self._open,
                      u"Open a micrograph; files can also be dropped here")
        self._path = _PathField(self._open)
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
        _looks_read_only(self._path)
        controls.addWidget(self._path, 1)
        self._full = self._button(controls, "full", controller.reset_roi,
                                  u"Select everything that is displayed as the region to analyze\n"
                                  u"A click with the middle mouse button on the image does the "
                                  u"same")
        self._copy = self._button(controls, "copy", controller.copy_region,
                                  u"Copy the image in the region to the clipboard",
                                  selection_first=True)
        self._calibrate = self._button(controls, "calibrate", controller.calibrate_dialog,
                                       u"Check or change where the annotation panel is "
                                       u"cut off and the pixel size")
        self._contrast = QtWidgets.QCheckBox(LABELS["contrast"])
        self._contrast.toggled.connect(lambda checked: controller.set_auto_contrast(checked))
        _click_on_key(self.window, "contrast", self._contrast,
                      u"Show the image with automatic brightness and contrast\n"
                      u"(display only; the analysis always uses the original data)")
        controls.addWidget(self._contrast)
        self._physical = QtWidgets.QCheckBox(LABELS["physical"])
        self._physical.toggled.connect(lambda checked: controller.set_physical_unit(checked))
        _click_on_key(self.window, "physical", self._physical,
                      u"Display lengths in physical units (e.g., nanometers) instead of pixels")
        controls.addWidget(self._physical)

        # -- text above the image, with the Analyze button -------------------
        # Two lines of two halves: pixel size | scale bar, viewport | original
        # file.  The button stands to their right, as high as both lines; the
        # halves share what is left of the width.
        info = QtWidgets.QGridLayout()
        info.setHorizontalSpacing(8)
        info.setVerticalSpacing(self._layout.spacing())
        self._layout.addLayout(info)
        labels = [_Line() for _ in range(4)]
        self._scale, self._scalebar, self._viewport, self._original = labels
        for index, label in enumerate(labels):
            info.addWidget(label, index // 2, index % 2)
        info.setColumnStretch(0, 1)
        info.setColumnStretch(1, 1)
        self._analyze = self._button(None, "analyze", controller.analyze,
                                     u"Fourier-analyze the selected region")
        self._analyze.setDefault(True)
        font = self._analyze.font()
        font.setBold(True)
        self._analyze.setFont(font)
        self._analyze.setSizePolicy(_FIXED, _EXPANDING)
        # No wider than its text needs (a push button asks for much more).
        metrics = self._analyze.fontMetrics()
        self._analyze.setFixedWidth(qt.text_width(metrics, LABELS["analyze"].replace(u"&", u""))
                                    + ANALYZE_PADDING)
        info.addWidget(self._analyze, 0, 2, 2, 1)

        # -- text below the image ---------------------------------------------
        # Region on the left half, measuring line on the right half.
        self._image_row = self._layout.count()           # the canvas is inserted here
        # The columns of the lines above: the region, the measuring line
        # (under Scalebar and Original), and under Analyze the scalebar; the
        # status line below them all.  The bar lies between the two lines
        # (its widget spans both, letting the mouse through to the status).
        below = QtWidgets.QGridLayout()
        below.setHorizontalSpacing(info.horizontalSpacing())
        below.setVerticalSpacing(self._layout.spacing())
        self._layout.addLayout(below)
        self._roi, self._line, self._status = _Line(), _Line(), _Line()
        below.addWidget(self._roi, 0, 0)
        below.addWidget(self._line, 0, 1)
        below.addWidget(self._status, 1, 0, 1, 3)
        self._bar = _Scalebar(self._analyze.minimumWidth(), self._line.height(),
                              below.verticalSpacing())
        below.addWidget(self._bar, 0, 2, 2, 1)
        below.setColumnStretch(0, 1)
        below.setColumnStretch(1, 1)

        screen = QtWidgets.QApplication.primaryScreen()
        available = screen.availableGeometry() if screen is not None else None
        width, height = 1040, 860
        if available is not None:
            width = min(width, available.width() - 40)
            height = min(height, available.height() - 80)
        self.window.resize(width, height)

        # A new UI mode while the program runs (rare): the windows' palette
        # changes, which the main window hears of; from Qt 6.5 the color
        # scheme also says so itself.  The first refresh sets up Fusion's
        # frames for the mode the program starts in.
        changed = qt.color_scheme_changed(QtWidgets.QApplication.instance())
        if changed is not None:
            changed.connect(lambda *scheme: self.ui_palette_changed())
        self._refresh_ui_mode()

    # -- UI mode -----------------------------------------------------------
    def ui_palette_changed(self):
        """The application's palette changed (a new UI mode, or a class
        palette set by :meth:`_refresh_ui_mode` itself): refresh once, after
        the events of the change have been handled."""
        if not self._ui_refresh_pending:
            self._ui_refresh_pending = True
            QtCore.QTimer.singleShot(0, self._refresh_ui_mode)

    def _refresh_ui_mode(self):
        """Bring what does not follow a new palette by itself in line with
        the application's palette, if its window color or the style changed
        since the last time (the toolbar's icons see to themselves, see
        _ResultToolbar):

        * Fusion's frames (FUSION_FRAMED) in dark mode, by class palettes;
          the application's palette again otherwise, once they were set;
        * the read-only text boxes (_looks_read_only): the window color as
          their background;
        * the plots, which follow the UI mode unless their scheme was chosen
          (``Controller.ui_mode_changed``; not at the first refresh, when
          the controller set its scheme from the mode itself).

        The class palettes come first: what follows reads the application's
        window color, not a widget's.  Setting them changes palettes again;
        the state compared then shows nothing new, so this ends there."""
        self._ui_refresh_pending = False
        application = QtWidgets.QApplication.instance()
        # Following the system, which turned dark: Fusion instead of a
        # light-only style (this changes the style, which the state shows).
        backend = getattr(self.controller, "backend", None)
        if qt.follows_system_live and getattr(backend, "ui_mode", None) is None:
            fusion_for_dark(application)
        palette = QtWidgets.QApplication.palette()
        window = palette.color(_WINDOW_ROLE)
        style = qt.style_name(application.style())
        state = (window.name(), style)
        if state == self._ui_state:
            return
        first = self._ui_state is None
        if not first:
            # A new windows11 for the mode, or none with another style.
            radio_menus(self._result_menus, renew=True)
        self._ui_state = state
        dark = is_dark_palette(palette)
        fusion_dark = dark and style == "fusion"
        if fusion_dark or self._framed:
            framed = QtGui.QPalette(palette)
            if fusion_dark:
                framed.setColor(_WINDOW_ROLE, QtGui.QColor(FUSION_FRAME_WINDOW))
            for name in FUSION_FRAMED:
                QtWidgets.QApplication.setPalette(framed, name)
            self._framed = True
        for widget in QtWidgets.QApplication.allWidgets():
            if widget.property(READ_ONLY_PROPERTY):
                box = widget.palette()
                box.setColor(_BASE_ROLE, window)
                widget.setPalette(box)
        if not first:
            self.controller.ui_mode_changed(dark)

    # -- construction helpers ----------------------------------------------
    def _button(self, layout, name, callback, tip, selection_first=False):
        """A push button ``LABELS[name]`` with the key ``SHORTCUTS[name]``
        (*selection_first*: see :func:`_click_on_key`)."""
        button = QtWidgets.QPushButton(LABELS[name])
        # ``clicked`` passes a "checked" flag, which the callbacks do not take.
        button.clicked.connect(lambda checked=False: callback())
        _click_on_key(self.window, name, button, tip, selection_first)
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
        canvas = _image_canvas(figure, (420, 300))
        self._layout.insertWidget(self._image_row, canvas, 1)
        self.canvas = canvas
        return canvas

    def set_cursor(self, shape):
        if self.canvas is None:
            return
        self._cursor_shape = shape
        self.canvas.setCursor(_cursor(shape, self.canvas))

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
            QtWidgets.QApplication.setOverrideCursor(QtGui.QCursor(_WAIT_CURSOR))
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

    def ctrl_pressed(self, event):
        # Asked of Qt for the same reason as Shift.
        native = getattr(event, "guiEvent", None)
        if native is not None:
            held = qt.ctrl_held(native)
            if held is not None:
                return held
        return View.ctrl_pressed(self, event)

    # -- text ----------------------------------------------------------------
    def set_info(self, scale, scalebar, viewport, original):
        self._scale.show_text(scale, u"Scale")
        self._scalebar.show_text(scalebar, u"Scalebar")
        self._viewport.show_text(viewport, u"Viewport")
        self._original.show_text(original, u"Original")

    def set_roi_text(self, text):
        self._roi.show_text(text, u"Region")

    def set_line_text(self, text):
        self._line.show_text(text, u"Line")

    def set_status(self, text):
        self._status.show_text(text)

    def scalebar_room(self):
        return self._bar.width()

    def set_scalebar(self, text, length=0.0):
        self._bar.set_bar(text, length)

    # -- controls ------------------------------------------------------------
    def set_image_loaded(self, loaded):
        for widget in (self._full, self._copy, self._calibrate, self._contrast, self._analyze):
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

    def show_message(self, title, message, on_result=False, warning=True):
        # Shown window-modal instead of with exec(): the box blocks the window
        # but does not start a nested event loop.  (Note for testing: with
        # Qt 5, showing a QMessageBox crashes the *off-screen* platform.)
        # It belongs to the window the message arose in.
        parent = self._result_window if on_result and self._result_window is not None \
            else self.window
        box = QtWidgets.QMessageBox(parent)
        box.setIcon(_WARNING_ICON if warning else _INFORMATION_ICON)
        box.setWindowTitle(title)
        box.setText(message)
        box.setAttribute(qt.qt_enum("WidgetAttribute", "WA_DeleteOnClose"))
        box.setWindowModality(qt.qt_enum("WindowModality", "WindowModal"))
        self._message = box
        box.show()

    def copy_picture(self, picture):
        rows, columns = picture.shape
        # (A copy: the clipboard may ask for the image long after this.)
        image = qt.image(picture.tobytes(), columns, rows, columns, _GRAYSCALE8).copy()
        QtWidgets.QApplication.clipboard().setImage(image)

    def _exec_dialog(self, dialog):
        """Run a modal dialog; True if it was accepted.  (Tests replace this
        method to answer the dialog without a user.)"""
        qt.without_help_button(dialog)
        qt.exec_(dialog)
        return qt.dialog_accepted(dialog)

    def ask_calibration(self, editor):
        dialog = _CalibrationDialog(self.window, self, editor)
        accepted = self._exec_dialog(dialog)
        dialog.deleteLater()
        return bool(accepted)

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
        # The figure reaches the edges of the window and the menu bar: no
        # strip of the window's color around it (with a white menu bar above
        # and a white figure, as in some styles, that made four bands of
        # alternating colors).  The figure's own padding keeps its texts off
        # the edges, in its background color.  The footer keeps a margin.
        outer = QtWidgets.QVBoxLayout(content)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        canvas = _LazyCanvas(figure)            # not redrawn while the window is resized
        # Smaller than this the plots cannot be read (and a figure without
        # any area cannot be laid out at all).
        canvas.setMinimumSize(*RESULT_MINIMUM)
        canvas.setSizePolicy(_EXPANDING, _EXPANDING)
        outer.addWidget(canvas, 1)
        layout = QtWidgets.QVBoxLayout()
        layout.setContentsMargins(*RESULT_FOOTER_MARGINS)
        outer.addLayout(layout)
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
        # The minimum height follows the width (see _fit_result_minimum).
        self._result_minimum_hook = _EventHook(self._result_window, ("Resize",),
                                               self._fit_result_minimum)

        # Single-choice menus; the controller holds the state and tells which
        # entry to mark (set_result_options).
        controller = self.controller
        bar = self._result_window.menuBar()
        # Processing: the two corrections of the analysis, each an option,
        # and below a separator whether the processed region is shown over
        # the image in the main window.
        processing_menu = bar.addMenu(LABELS["menu_processing"])
        self._processing_actions = {}
        for name, callback in (("high_pass_filter", controller.set_flat_field),
                               ("spectral_subtraction", controller.set_spectral_subtraction),
                               ("show_processed", controller.set_show_processed)):
            if name == "show_processed":
                processing_menu.addSeparator()
            action = processing_menu.addAction(LABELS[name])
            action.setCheckable(True)
            action.setShortcut(QtGui.QKeySequence(SHORTCUTS[name]))
            qt.connect_checked(action.triggered, callback)
            self._processing_actions[name] = action
        fitting_menu = bar.addMenu(LABELS["menu_fitting"])
        self._weighting_actions = self._choice_menu(
            fitting_menu, WEIGHTING_CHOICES, controller.set_weighting)
        # (Shown in the menu next to the names, as all shortcuts of the menus;
        # they work while the result window is active.)
        for value, action in self._weighting_actions.items():
            action.setShortcut(QtGui.QKeySequence(WEIGHTING_SHORTCUTS[value]))
        # Below a separator: the model fitted to the peak.
        fitting_menu.addSeparator()
        self._model_actions = self._choice_menu(
            fitting_menu, MODEL_CHOICES, controller.set_fit_model)
        scale_menu = bar.addMenu(LABELS["menu_scale"])
        self._scale_actions = self._choice_menu(
            scale_menu, SCALE_CHOICES, controller.set_profile_scale)
        # An independent option below the choices: lengths in nm or in pixels.
        scale_menu.addSeparator()
        self._result_physical = scale_menu.addAction(LABELS["physical"])
        self._result_physical.setCheckable(True)
        self._result_physical.setShortcut(QtGui.QKeySequence(SHORTCUTS["physical"]))
        self._result_physical.triggered.connect(
            lambda checked=False: controller.set_result_physical_unit(checked))
        # Theme: light or dark figure (the windows stay as they are), the
        # colour maps ("Other..." opens the list of all of them and is the
        # marked entry while one of those is in use), and the colour of the fit.
        theme_menu = bar.addMenu(LABELS["menu_theme"])
        self._scheme_actions = self._choice_menu(
            theme_menu, SCHEME_CHOICES, controller.set_result_scheme)
        theme_menu.addSeparator()
        self._colormap_actions = self._choice_menu(
            theme_menu, COLORMAP_CHOICES, controller.set_colormap,
            other=(LABELS["other_colormap"], controller.choose_colormap))
        theme_menu.addSeparator()
        self._fit_color_action = theme_menu.addAction(LABELS["fit_color"])
        self._fit_color_action.setShortcut(QtGui.QKeySequence(SHORTCUTS["fit_color"]))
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
            action.setShortcut(QtGui.QKeySequence(SHORTCUTS[name]))
            qt.connect_checked(action.triggered, callback)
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
            if name in SHORTCUTS:
                action.setShortcut(QtGui.QKeySequence(SHORTCUTS[name]))
            action.triggered.connect(lambda checked=False, callback=callback: callback())
            self._graph_actions[name] = action
        self._result_menus = (processing_menu, fitting_menu, scale_menu, theme_menu, graph_menu)
        radio_menus(self._result_menus)
        self._add_menu_hints()
        return canvas

    def _add_menu_hints(self):
        """Have the entries of the result window's menus tell what they do in
        the line of the toolbar while they are highlighted (by the pointer
        or the keyboard), rather than in tooltips: the same place as the
        hints over the plots.  Leaving a menu brings back what was there."""
        toolbar = self._result_toolbar
        hints = [(self._processing_actions[name], MENU_HINTS[name])
                 for name in self._processing_actions]
        hints += [(action, WEIGHTING_HINTS[value])
                  for value, action in self._weighting_actions.items()]
        hints += [(action, MODEL_HINTS[value]) for value, action in self._model_actions.items()]
        hints += [(action, SCALE_HINTS[value]) for value, action in self._scale_actions.items()]
        hints += [(action, SCHEME_HINTS[value]) for value, action in self._scheme_actions.items()]
        hints += [(action, COLORMAP_HINTS[value] + COLORMAP_HINT_NOTE if value is not None
                   else MENU_HINTS["other_colormap"])
                  for value, action in self._colormap_actions.items()]
        hints += [(self._result_physical, MENU_HINTS["physical"]),
                  (self._fit_color_action, MENU_HINTS["fit_color"])]
        hints += [(action, MENU_HINTS[name]) for name, action in self._graph_actions.items()]
        for action, text in hints:
            action.hovered.connect(lambda text=text: toolbar.show_menu_hint(text))
        for menu in self._result_menus:
            menu.aboutToHide.connect(lambda: toolbar.show_menu_hint(None))

    def set_processing_options(self, filtered, subtracted, processed_shown=True):
        if self._result_window is None:
            return
        self._processing_actions["high_pass_filter"].setChecked(bool(filtered))
        self._processing_actions["spectral_subtraction"].setChecked(bool(subtracted))
        processed = bool(filtered or subtracted)
        self._processing_actions["show_processed"].setChecked(bool(processed_shown) and processed)
        self._processing_actions["show_processed"].setEnabled(processed)

    def set_graph_options(self, grid, legend, full_range=False, fit=True):
        if self._result_window is None:
            return
        self._graph_actions["show_grid"].setChecked(bool(grid))
        self._graph_actions["show_legend"].setChecked(bool(legend) and fit)
        self._graph_actions["full_range"].setChecked(bool(full_range) or not fit)
        for action in (self._graph_actions["show_legend"], self._graph_actions["full_range"],
                       self._fit_color_action):
            action.setEnabled(bool(fit))

    @staticmethod
    def _move_step_key(actions, shortcut):
        """Put *shortcut* on the entry after the checked one of a
        single-choice menu (after the last: the first), where the menu shows
        it, and take it off the others: the key steps through the entries,
        and moves on with the mark."""
        entries = next(iter(actions.values())).actionGroup().actions()
        checked = [index for index, action in enumerate(entries) if action.isChecked()]
        following = (checked[0] + 1) % len(entries) if checked else 0
        for index, action in enumerate(entries):
            action.setShortcut(QtGui.QKeySequence(shortcut if index == following else u""))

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
                           physical_available=True, scheme=None, model=None):
        if self._result_window is None:
            return
        self._result_physical.setChecked(bool(physical_unit))
        self._result_physical.setEnabled(bool(physical_available))
        for actions, value in ((self._weighting_actions, weighting),
                               (self._scale_actions, scale),
                               (self._colormap_actions, colormap),
                               (self._scheme_actions, scheme),
                               (self._model_actions, model)):
            # A value without an entry of its own belongs to "Other...".
            # (Clicking an entry checks it at once; this puts the mark back
            # where the controller says it belongs.)
            action = actions.get(value, actions.get(None))
            if action is not None:
                action.setChecked(True)
        # Ctrl+G, Ctrl+L, Ctrl+T and Ctrl+M: the next model, scale, scheme and
        # colormap (after Inferno: "Other...", which opens the list of all of them).
        self._move_step_key(self._model_actions, SHORTCUTS["next_model"])
        self._move_step_key(self._scale_actions, SHORTCUTS["next_scale"])
        self._move_step_key(self._scheme_actions, SHORTCUTS["next_scheme"])
        self._move_step_key(self._colormap_actions, SHORTCUTS["next_colormap"])

    def show_result(self, title, headline, lines, front=True):
        self._result_headline.setText(headline)
        # Rich text: the titles in bold, a wide gap between the parts of a
        # line.  (The texts never contain "<", ">" or "&".)
        self._result_details.setText(u"<br>".join(
            (u"&nbsp;" * 4).join(u"<b>%s</b> %s" % part for part in line) for line in lines))
        self._fit_result_minimum()
        # A text of another number of lines changes the room left for the
        # canvas.  Lay the window out now, before the figure is drawn: the
        # canvas then has its new size first, and the drawing that follows
        # comes at once at that size (see _LazyCanvas.draw), instead of the
        # last picture stretched under "Pending redraw..." until the size has
        # settled, which is meant for resizing the window by hand.
        self._result_window.centralWidget().layout().activate()
        self._result_window.setWindowTitle(title)
        # The figure was redrawn from scratch: forget the zoom history of the
        # previous result.
        self._result_toolbar.update()
        self._result_canvas.draw_idle()
        if front:
            self._front_result_window()
        handle = self._result_window.windowHandle()
        if handle is not None and not self._watching_result_screen:
            handle.screenChanged.connect(self._result_icon)
            self._watching_result_screen = True

    def show_result_window(self, title=None):
        if self._result_window is None:
            return
        if title is not None:
            self._result_window.setWindowTitle(title)
        self._front_result_window()

    def _fit_result_minimum(self):
        """Make the result window's minimum height what its column needs
        at its present width.  Qt takes the minimum from the labels below
        the figure as wide as they like to be; narrower, they wrap into more
        lines, and at that minimum height the canvas (which never gets
        smaller than RESULT_MINIMUM) would reach under the toolbar and the
        labels.  Called when the window changes its size and when the text
        changes."""
        window = self._result_window
        hint = window.minimumSizeHint()
        left, _, right, _ = RESULT_FOOTER_MARGINS
        width = max(window.width(), hint.width()) - left - right
        extra = sum(max(0, label.heightForWidth(width) - label.minimumSizeHint().height())
                    for label in (self._result_headline, self._result_details))
        minimum = QtCore.QSize(hint.width(), hint.height() + extra)
        if window.minimumSize() != minimum:
            window.setMinimumSize(minimum)

    def _front_result_window(self):
        """Show the result window in front, with the focus, restored if it
        was minimized (raising a minimized window only gives it the focus; a
        maximized one that was minimized comes back maximized)."""
        window = self._result_window
        minimized = qt.qt_enum("WindowState", "WindowMinimized")
        if window.windowState() & minimized:
            window.setWindowState(window.windowState() & ~minimized)
        window.show()
        window.raise_()
        window.activateWindow()
        self._result_icon()

    def set_result_note(self, title, text=None):
        if self._result_canvas is not None:
            self._result_canvas.set_note(title, text)

    def set_result_hint(self, text):
        if self._result_toolbar is not None:
            self._result_toolbar.show_hint(text)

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

    def __init__(self, arguments=(), ui_mode=None):
        """WARNING: *arguments* must not hold ``-style`` or ``-platform``
        (see ``QtBinding.application``)."""
        self.qt = qt
        self.ui_mode = ui_mode                  # see set_ui_mode
        if os.name == "nt":
            # Without an identity of its own the program shares the task-bar
            # button (and icon) of the Python interpreter.
            try:
                import ctypes
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(u"NanoPeriod")
            except Exception:
                pass
        # "Ctrl" in the shortcuts is the Control key on macOS too, as the
        # tooltips and menus say, rather than Command (for which Qt takes it
        # there by default).  To be set before the application object exists.
        QtCore.QCoreApplication.setAttribute(
            qt.qt_enum("ApplicationAttribute", "AA_MacDontSwapCtrlAndMeta"))
        self.application = qt.application(["NanoPeriod"] + list(arguments), ui_mode)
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

    def dark_mode(self):
        """The palette tells, however the mode came about: the system's color
        scheme, a scheme or palette the program set, or a light-only style
        (which stays light in a dark color scheme). Old method by the color
        scheme only (Qt 6.5+): self.application.styleHints().colorScheme() ==
        QtCore.Qt.ColorScheme.Dark"""
        return is_dark_palette(QtWidgets.QApplication.palette())

    def set_ui_mode(self, mode):
        """Fix the UI mode (``"light"`` or ``"dark"``), or follow the system
        (None).  (The platform option ``darkmode`` was set when the
        application was made, see ``QtBinding.dark_mode_arguments``.)

        Qt 6:

        * The system's: Qt's own mode, with Fusion instead of a light-only
          style of Qt's choosing if the system is dark (fusion_for_dark).
        * Light or dark: from Qt 6.8 Qt is asked for that color scheme and
          does the rest (title bars included).  If the windows are then not
          drawn that way (Qt could not be asked, or the style does not
          follow), they get the program's own palette (ui_palette, see
          _own_palette).

        Qt 5 (see QtBinding.follows_system_live): the mode is fixed now,
        and dark is always the program's own palette, with Fusion (Qt 5's
        dark palette leaves disabled buttons unreadable); see _fix_ui_mode.

        Dark where Qt cannot be asked for it (before Qt 6.8): Windows is
        asked for dark title bars (dark_title_bars), which it otherwise
        keeps light on a light system.  To be called before the first window
        is shown.

        Returns None if done, else why not (see gui_base.Backend)."""
        problem = self._set_ui_mode(mode)
        if (mode == "dark" and problem is None and self.dark_mode()
                and not qt.can_request_color_scheme(self.application)):
            dark_title_bars(self.application)
        return problem

    def _set_ui_mode(self, mode):
        """set_ui_mode, but the title bars."""
        self.ui_mode = mode
        application = self.application
        if not qt.follows_system_live:
            return self._fix_ui_mode(mode)
        if mode is None:
            fusion_for_dark(application)
            return None
        dark = mode == "dark"
        qt.request_color_scheme(application, dark)
        if self.dark_mode() == dark:
            fusion_for_dark(application)
            return None
        return self._own_palette(dark)

    def _own_palette(self, dark):
        """Give the windows the program's own palette for the mode (ui_palette)
        with the Fusion style; a style the user chose (QT_STYLE_OVERRIDE) is
        kept if it draws with a palette, and otherwise nothing is changed.
        Returns None if done, else why not."""
        application = self.application
        style = qt.style_name(application.style())
        if style_chosen():
            if style not in PALETTE_STYLES:
                return "not possible with the %s style" % style
        elif style != "fusion" and application.setStyle("Fusion") is None:
            return "not possible with the %s style (this Qt has no Fusion)" % style
        application.setPalette(ui_palette(dark, application.style()))
        return None

    def _fix_ui_mode(self, mode):
        """Qt 5: settle the UI mode at the start, for good.  Dark (asked for,
        or the system's, which Qt 5 shows with ``darkmode=2`` as a dark
        palette) is the program's own palette (_own_palette); following a
        dark system with a style the user chose that cannot draw with a
        palette, Qt's is left as it is.  Then the palette is set explicitly,
        which keeps Qt 5 from changing it when the system's mode changes.
        (The title bars may still follow: Windows draws them.)"""
        dark = mode == "dark" or (mode is None and self.dark_mode())
        problem = self._own_palette(True) if dark else None
        if mode is None:
            problem = None                      # the system's mode, as Qt draws it
        self.application.setPalette(QtGui.QPalette(QtWidgets.QApplication.palette()))
        return problem

    def double_click_interval(self):
        # Qt knows the platform's setting on Windows, macOS and the usual
        # Linux desktops, and has a default of its own elsewhere.
        return qt.double_click_interval(self.application)

    def quit(self):
        self.application.quit()
