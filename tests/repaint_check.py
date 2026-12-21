# -*- coding: utf-8 -*-
"""Check partial repaints at a given screen scaling (run by test_gui.py in a
process of its own, since Qt takes the scaling only at its start).

Every rectangle a canvas asks Qt to repaint is rendered into one persistent
picture, as a screen keeps what was painted.  After dragging a region in the
main window, and after turning the wheel over the spectrum of the result
window, that picture must equal a full drawing of the canvas.  At 125 % a
repainted rectangle whose edges fall between physical pixels leaves a light
line along its edge, which this finds.

Usage: python repaint_check.py SCALE IMAGE
Prints one line per canvas, ``<name> <number of differing pixels>``.
"""

import os
import sys

#: The scaling to check.  Qt 5's off-screen screen says it has 100 DPI, not
#: 96, and Qt scales by that as well (125 % came out as 130 %, where no
#: grid of whole pixels exists); a second run then asks for that much less
#: (``REPAINT_CHECK_FACTOR``, see below).
WANTED = float(sys.argv[1])
os.environ["QT_SCALE_FACTOR"] = os.environ.get("REPAINT_CHECK_FACTOR", sys.argv[1])
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.name == "nt":
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"),
                                                         "Fonts"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np  # noqa: E402
from matplotlib.backend_bases import MouseEvent  # noqa: E402

import gui_base  # noqa: E402
from compat import pause_layout  # noqa: E402
from gui_controller import Controller  # noqa: E402

backend = gui_base.load_backend("qt")
from gui_qt import QtCore, QtGui, QtWidgets, qt  # noqa: E402


def array(picture):
    """A QImage as an array of RGBA values."""
    picture = picture.convertToFormat(qt.enum(QtGui.QImage, "Format", "Format_RGBA8888"))
    data = picture.constBits()
    data = data.asstring(picture.sizeInBytes()) if hasattr(data, "asstring") else bytes(data)
    return np.frombuffer(data, np.uint8).reshape(picture.height(), -1, 4).astype(int)


def keep_repaints(canvas):
    """Render every repaint the canvas asks for into one persistent picture,
    which is returned (it is updated in place)."""
    screen = canvas.grab().toImage()

    def repaint(*args):
        rect = QtCore.QRect(*args) if len(args) == 4 else args[0]
        painter = QtGui.QPainter(screen)
        canvas.render(painter, rect.topLeft(), QtGui.QRegion(rect))
        painter.end()

    canvas.repaint = repaint
    return screen


def differing(canvas, screen):
    """Pixels where the persistent picture differs from a full drawing in
    the same layout (a new layout may move things by a pixel)."""
    pause_layout(canvas.figure)
    canvas.draw()
    full = array(canvas.grab().toImage())
    return int((np.abs(full - array(screen)).max(axis=2) > 8).sum())


controller = Controller(backend)
view = controller.view
view.window.resize(1000, 760)
screen_ratio = qt.pixel_ratio(view.window)
if abs(screen_ratio - WANTED) > 1e-3 and "REPAINT_CHECK_FACTOR" not in os.environ:
    import subprocess
    factor = float(os.environ["QT_SCALE_FACTOR"]) * WANTED / screen_ratio
    sys.stdout.flush()
    sys.exit(subprocess.call([sys.executable] + sys.argv,
                             env=dict(os.environ, REPAINT_CHECK_FACTOR=repr(factor))))
view.window.show()
controller.open_image(sys.argv[2])
backend.process_events()

# Main window: a new region, grown towards the lower right and shrunk again,
# then the pointer over it (the bold frame) and away.
canvas = controller.panel.canvas
canvas.draw()
backend.process_events()
screen = keep_repaints(canvas)
none = qt.qt_enum("MouseButton", "NoButton")
left = qt.qt_enum("MouseButton", "LeftButton")
plain = qt.qt_enum("KeyboardModifier", "NoModifier")


def send(kind, x, y, button, buttons):
    point = QtCore.QPointF(x, y)
    QtWidgets.QApplication.sendEvent(canvas, QtGui.QMouseEvent(
        qt.enum(QtCore.QEvent, "Type", kind), point,
        QtCore.QPointF(canvas.mapToGlobal(point.toPoint())), button, buttons, plain))


send("MouseButtonPress", 60, 60, left, left)
for i in list(range(0, 150, 3)) + list(range(150, 20, -3)):
    send("MouseMove", 60 + i, 60 + 0.8 * i, none, left)
send("MouseButtonRelease", 80, 76, left, none)
for x in range(30, 160, 7):
    send("MouseMove", x, 76, none, none)
print("main", differing(canvas, screen))

# Result window: narrow the color range, move it, widen it a little.
controller.reset_roi()                          # the whole view, not the small region
view._analyze.click()
view._result_window.show()
backend.process_events()
canvas = view._result_canvas
canvas.draw()
backend.process_events()
screen = keep_repaints(canvas)
image, bar = controller.result_panel.figure.nanoperiod_spectrum
on_map = tuple(image.axes.bbox.get_points().mean(axis=0))
on_bar = tuple(bar.ax.bbox.get_points().mean(axis=0))
for where, step, shift in [(on_map, 1, False)] * 10 + [(on_bar, 1, True)] * 5 \
        + [(on_map, -1, False)] * 4 + [(on_bar, -1, True)] * 2:
    try:
        event = MouseEvent("scroll_event", canvas, where[0], where[1], step=step,
                           modifiers=frozenset(["shift"]) if shift else frozenset())
    except TypeError:                           # Matplotlib before 3.7
        event = MouseEvent("scroll_event", canvas, where[0], where[1], step=step,
                           key="shift" if shift else None)
    canvas.callbacks.process("scroll_event", event)
    backend.process_events()
print("result", differing(canvas, screen))
