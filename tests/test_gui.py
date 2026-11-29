# -*- coding: utf-8 -*-
"""The graphical program, driven without a screen (pytest-qt, off-screen Qt).

Mouse gestures are simulated in two ways: as real Qt mouse events on the
canvas widget (which exercises the whole chain Qt -> Matplotlib -> image
panel -> ROI logic), and as Matplotlib events (toolkit-independent, and able
to carry modifier keys during a move).
"""

import os

import numpy as np
import pytest
from matplotlib.backend_bases import KeyEvent, MouseEvent

pytest.importorskip("pytestqt")

import gui_base  # noqa: E402
import synthetic  # noqa: E402
from roi import RotatedRect  # noqa: E402

Q0 = 0.08                                   # ring of the test texture, cycles/px
NM_PER_PIXEL = 2.0
MICRO_SHAPE = (300, 420)


@pytest.fixture(scope="module")
def frame_path(tmp_path_factory):
    """A Zeiss-like palette TIFF: texture + data zone + metadata."""
    micro = synthetic.to_uint8(synthetic.ring_texture(MICRO_SHAPE, Q0, 0.008, seed=11))
    panel = synthetic.render_panel(MICRO_SHAPE[1], 70, label=u"100 nm", bar_pixels=50)
    frame = synthetic.compose(micro, panel)
    # The preamble refers to a 1024-pixel-wide frame.
    tag = synthetic.zeiss_tag(NM_PER_PIXEL * 1e-9 * MICRO_SHAPE[1] / 1024.0, "2.000 nm",
                              store=(MICRO_SHAPE[1], frame.shape[0]))
    path = str(tmp_path_factory.mktemp("frames") / "texture.tif")
    synthetic.save_tiff(path, frame, tag)
    return path


@pytest.fixture
def program(qtbot):
    """A running program: ``(controller, view, panel)``."""
    from gui_controller import Controller
    backend = gui_base.load_backend("qt")
    controller = Controller(backend)
    view = controller.view
    qtbot.addWidget(view.window)
    view.window.resize(900, 760)
    view.show()
    qtbot.waitExposed(view.window)
    yield controller, view, controller.panel
    backend.process_events()                 # let pending redraws finish before the widgets go
    view.close()


@pytest.fixture
def loaded(program, frame_path):
    controller, view, panel = program
    assert controller.open_image(frame_path)
    panel.canvas.draw()                      # make the transforms current
    return program


# -- helpers -----------------------------------------------------------------
def widget_point(panel, x, y):
    """Position inside the canvas widget of an image point."""
    from gui_qt import QtCore
    dx, dy = panel.ax.transData.transform((x, y))
    ratio = float(getattr(panel.canvas, "device_pixel_ratio", 1) or 1)
    return QtCore.QPoint(int(round(dx / ratio)),
                         int(round((panel.figure.bbox.height - dy) / ratio)))


def mouse(panel, name, x, y, shift=False, button=1):
    """Deliver a Matplotlib mouse event at an image point."""
    dx, dy = panel.ax.transData.transform((x, y))
    try:
        event = MouseEvent(name, panel.canvas, dx, dy, button=button,
                           modifiers=["shift"] if shift else [])
    except TypeError:                        # Matplotlib without the modifiers argument
        event = MouseEvent(name, panel.canvas, dx, dy, button=button,
                           key="shift" if shift else None)
    panel.canvas.callbacks.process(name, event)


def drag(panel, start, end, shift=False):
    mouse(panel, "button_press_event", start[0], start[1], shift)
    mouse(panel, "motion_notify_event", 0.5 * (start[0] + end[0]), 0.5 * (start[1] + end[1]), shift)
    mouse(panel, "motion_notify_event", end[0], end[1], shift)
    mouse(panel, "button_release_event", end[0], end[1], shift)


def keys():
    from gui_qt import qt
    return (qt.qt_enum("MouseButton", "LeftButton"),
            qt.qt_enum("KeyboardModifier", "NoModifier"),
            qt.qt_enum("KeyboardModifier", "ShiftModifier"))


# -- tests -------------------------------------------------------------------
def test_start_without_image(program):
    controller, view, panel = program
    assert controller.image is None and panel.roi is None
    assert not view._analyze.isEnabled() and not view._contrast.isEnabled()
    assert view._open.isEnabled()
    assert controller.analyze() is None       # nothing to do, and no crash
    controller.reset_roi()
    controller.set_auto_contrast(True)
    assert view._contrast.isChecked()


def test_open_crops_calibrates_and_selects_everything(loaded):
    controller, view, panel = loaded
    assert controller.gray.shape == MICRO_SHAPE
    assert controller.layout.content.as_tuple() == (0, 0, MICRO_SHAPE[1], MICRO_SHAPE[0])
    assert controller.calibration.source == "metadata"
    assert controller.calibration.nm_per_pixel == pytest.approx(NM_PER_PIXEL, rel=1e-6)
    assert controller.calibration.scalebar.label.text == "100 nm"
    assert panel.roi == RotatedRect.full(MICRO_SHAPE)
    assert view._analyze.isEnabled()
    assert "texture.tif" in view.window.windowTitle()
    info = view._info.text()
    assert "removed bottom panel" in info and "2 nm/px" in info and "Scale bar check" in info
    assert "whole image" in view._roi.text() and "420" in view._roi.text()
    # The displayed picture is the cropped micrograph, in grey, as saved.
    assert panel._image.get_array().shape == MICRO_SHAPE
    assert panel._image.get_cmap().name == "gray"
    assert tuple(panel._image.get_clim()) == (0.0, 255.0)


def test_auto_contrast_changes_the_display_only(loaded, qtbot):
    controller, view, panel = loaded
    before = controller.gray.copy()
    view._contrast.click()                    # as the user would
    low, high = panel._image.get_clim()
    assert controller.auto_contrast and 0 < low < high < 255
    assert (low, high) == pytest.approx(__import__("display").auto_contrast_limits(controller.gray))
    assert np.array_equal(controller.gray, before)
    view._contrast.click()
    assert tuple(panel._image.get_clim()) == (0.0, 255.0)


def test_real_mouse_events_create_a_region(loaded, qtbot):
    """Qt mouse events on the canvas widget reach the ROI logic."""
    controller, view, panel = loaded
    left, none, shift = keys()
    qtbot.mousePress(panel.canvas, left, none, widget_point(panel, 60, 50))
    assert panel.interaction.active and panel.interaction.mode == "create"
    qtbot.mouseMove(panel.canvas, widget_point(panel, 200, 150))
    qtbot.mouseRelease(panel.canvas, left, none, widget_point(panel, 300, 200))
    rect = panel.roi
    assert not panel.interaction.active and rect.is_upright
    assert rect.pixel_bounds() == pytest.approx((60, 50, 300, 200), abs=2)
    assert "whole image" not in view._roi.text()
    assert "%d" % rect.width in view._roi.text()

    # With Shift held at release the region is a square.
    qtbot.mousePress(panel.canvas, left, shift, widget_point(panel, 100, 60))
    qtbot.mouseRelease(panel.canvas, left, shift, widget_point(panel, 250, 140))
    assert panel.roi.width == pytest.approx(panel.roi.height)
    assert panel.roi.width == pytest.approx(150, abs=2)

    # Shift + drag on a corner resizes to a square (the nw corner stays put).
    panel.set_roi(RotatedRect.from_bounds(100, 60, 300, 160))
    qtbot.mousePress(panel.canvas, left, shift,
                     widget_point(panel, *panel.roi.handle_point("se")))
    assert panel.interaction.mode == "resize"
    qtbot.mouseRelease(panel.canvas, left, shift, widget_point(panel, 280, 200))
    assert panel.roi.pixel_bounds() == pytest.approx((100, 60, 280, 240), abs=2)
    assert panel.roi.width == pytest.approx(panel.roi.height)

    # Shift + drag on a side rotates about the centre.
    centre = (panel.roi.cx, panel.roi.cy)
    qtbot.mousePress(panel.canvas, left, shift,
                     widget_point(panel, *panel.roi.handle_point("e")))
    assert panel.interaction.mode == "rotate"
    qtbot.mouseRelease(panel.canvas, left, shift,
                       widget_point(panel, centre[0] + 90 * np.cos(np.radians(30)),
                                    centre[1] + 90 * np.sin(np.radians(30))))
    assert panel.roi.angle == pytest.approx(30, abs=1.5)     # east side dragged 30 deg clockwise
    assert panel.roi.width == pytest.approx(panel.roi.height)
    assert u"rotated" in view._roi.text()


def test_resize_rotate_and_live_feedback(loaded):
    controller, view, panel = loaded
    drag(panel, (100, 80), (300, 200))
    assert panel.roi.pixel_bounds() == (100, 80, 300, 200)

    # Dragging the east side moves only that side.
    drag(panel, panel.roi.handle_point("e"), (350, 20))
    assert panel.roi.pixel_bounds() == (100, 80, 350, 200)

    # The size shown follows the mouse while it is still down.
    mouse(panel, "button_press_event", *panel.roi.handle_point("se"))
    mouse(panel, "motion_notify_event", 380, 260)
    assert panel.interaction.active and u"280 × 180 px" in view._roi.text()
    assert panel.roi.pixel_bounds() == (100, 80, 350, 200)   # not committed yet
    mouse(panel, "button_release_event", 380, 260)
    assert panel.roi.pixel_bounds() == (100, 80, 380, 260)

    # Shift + drag on a side rotates about the centre.
    panel.set_roi(RotatedRect.from_bounds(120, 90, 300, 210))
    centre = (panel.roi.cx, panel.roi.cy)
    start = panel.roi.handle_point("e")
    radius = start[0] - centre[0]
    angle = np.radians(20)
    drag(panel, start, (centre[0] + radius * np.cos(angle), centre[1] + radius * np.sin(angle)),
         shift=True)
    # (Mouse positions are whole screen pixels, hence the tolerance.)
    assert panel.roi.angle == pytest.approx(20, abs=0.5)
    assert (panel.roi.width, panel.roi.height) == pytest.approx((180, 120), abs=0.5)
    assert u"rotated %.1f° clockwise" % panel.roi.angle in view._roi.text()

    # A region too large to turn inside the image shrinks instead of leaving it.
    panel.set_roi(RotatedRect.from_bounds(20, 20, 400, 280))
    centre = (panel.roi.cx, panel.roi.cy)
    start = panel.roi.handle_point("e")
    radius = start[0] - centre[0]
    drag(panel, start, (centre[0] + radius * np.cos(angle), centre[1] + radius * np.sin(angle)),
         shift=True)
    assert panel.roi.angle == pytest.approx(20, abs=0.5)
    assert panel.roi.inside(MICRO_SHAPE) and panel.roi.width < 380
    assert panel.roi.width / panel.roi.height == pytest.approx(380 / 260.0, rel=1e-6)

    controller.reset_roi()
    assert panel.roi == RotatedRect.full(MICRO_SHAPE) and "whole image" in view._roi.text()


def test_cursor_tells_what_a_click_would_do(loaded):
    controller, view, panel = loaded
    drag(panel, (100, 80), (300, 200))
    shapes = []
    original = view.set_cursor
    view.set_cursor = lambda shape: (shapes.append(shape), original(shape))
    try:
        mouse(panel, "motion_notify_event", 200, 140)                       # inside
        mouse(panel, "motion_notify_event", *panel.roi.handle_point("e"))   # east side
        mouse(panel, "motion_notify_event", *panel.roi.handle_point("se"))  # corner
        # On a corner Shift keeps the gesture a resize (constrained to a square) ...
        mouse(panel, "motion_notify_event", *panel.roi.handle_point("se"), shift=True)
        # ... on a side it turns it into a rotation.
        mouse(panel, "motion_notify_event", *panel.roi.handle_point("e"), shift=True)
        # Releasing Shift without moving the mouse switches back to resizing.
        panel.canvas.callbacks.process("key_release_event",
                                       KeyEvent("key_release_event", panel.canvas, "shift"))
        panel.canvas.callbacks.process("key_press_event",
                                       KeyEvent("key_press_event", panel.canvas, "shift"))
    finally:
        view.set_cursor = original
    assert shapes == ["cross", "resize_ew", "resize_nwse", "rotate", "resize_ew", "rotate"]
    # Every cursor name of the contract can be shown.
    for shape in gui_base.CURSORS:
        view.set_cursor(shape)


def test_shift_key_squares_a_corner_drag_live(loaded):
    """Pressing Shift in the middle of a corner drag snaps to a square at
    once (no mouse movement needed); releasing it restores the rectangle."""
    controller, view, panel = loaded
    panel.set_roi(RotatedRect.from_bounds(100, 60, 300, 160))
    mouse(panel, "button_press_event", *panel.roi.handle_point("se"))
    mouse(panel, "motion_notify_event", 320, 180)
    assert panel.interaction.current.pixel_bounds() == pytest.approx((100, 60, 320, 180), abs=1)
    panel.canvas.callbacks.process("key_press_event",
                                   KeyEvent("key_press_event", panel.canvas, "shift"))
    square = panel.interaction.current
    assert square.width == pytest.approx(square.height) and square.width == pytest.approx(220, abs=1)
    assert u"220 × 220 px" in view._roi.text()
    panel.canvas.callbacks.process("key_release_event",
                                   KeyEvent("key_release_event", panel.canvas, "shift"))
    assert panel.interaction.current.pixel_bounds() == pytest.approx((100, 60, 320, 180), abs=1)
    mouse(panel, "button_release_event", 320, 180)
    assert panel.roi.pixel_bounds() == pytest.approx((100, 60, 320, 180), abs=1)


def test_escape_cancels_a_gesture(loaded):
    controller, view, panel = loaded
    before = panel.roi.copy()
    mouse(panel, "button_press_event", 50, 50)
    mouse(panel, "motion_notify_event", 200, 200)
    panel.canvas.callbacks.process("key_press_event",
                                   KeyEvent("key_press_event", panel.canvas, "escape"))
    assert not panel.interaction.active and panel.roi == before


def test_analyze_shows_the_result(loaded, qtbot):
    controller, view, panel = loaded
    view._analyze.click()
    result = controller.result
    assert result is not None
    assert result.spacing == pytest.approx(NM_PER_PIXEL / Q0, rel=0.015)   # 25 nm
    assert result.length_unit[0] == "nm"
    window = view._result_window
    assert window is not None and window.isVisible()
    assert result.summary() in window.windowTitle()
    assert view._status.text() == u"Result: " + result.summary()
    figure = view._result_canvas.figure
    assert len(figure.get_axes()) == 3        # spectrum, colour bar, profile
    assert view._result_headline.text() == "S" + result.summary()[1:]      # capitalised
    assert "Peak position" in view._result_details.text()

    # A second analysis (of a rotated region) redraws the same window and figure.
    panel.set_roi(RotatedRect(210, 150, 240, 180, 30.0))
    second = controller.analyze()
    assert view._result_window is window and view._result_canvas.figure is figure
    assert len(figure.get_axes()) == 3
    assert second.summary() in window.windowTitle()
    assert "rotated 30.0" in view._result_details.text()
    assert second.shape == (180, 240)
    assert second.spacing == pytest.approx(result.spacing, rel=0.03)


def test_failed_analysis_is_reported_not_raised(program, tmp_path):
    controller, view, panel = program
    path = str(tmp_path / "noise.tif")
    synthetic.save_tiff(path, synthetic.noise((200, 260), seed=12))
    assert controller.open_image(path)
    assert controller.calibration.source == "none" and "uncalibrated" in view._info.text()
    assert controller.analyze() is None
    assert view._status.text().startswith("Analysis failed")
    assert view._result_window is None


def test_unreadable_file_keeps_the_previous_image(loaded, tmp_path):
    from gui_qt import qt, QtWidgets
    if qt.major < 6 and QtWidgets.QApplication.platformName() == "offscreen":
        pytest.skip("Qt 5 crashes when a QMessageBox is shown on the off-screen platform; "
                    "run with QT_QPA_PLATFORM=windows to include this test")
    controller, view, panel = loaded
    name = controller.image.name
    broken = tmp_path / "broken.tif"
    broken.write_bytes(b"this is not an image")
    assert not controller.open_image(str(broken))
    assert controller.image.name == name
    assert view._message is not None and view._message.isVisible()         # shown, not blocking
    assert "broken.tif" in view._message.text()
    view._message.close()


def test_user_pixel_size_overrides(qtbot, frame_path):
    from gui_controller import Controller
    controller = Controller(gui_base.load_backend("qt"), user_nm_per_pixel=5.0)
    qtbot.addWidget(controller.view.window)
    assert controller.open_image(frame_path)
    assert controller.calibration.source == "user"
    assert controller.analyze().spacing == pytest.approx(5.0 / Q0, rel=0.015)
    controller.backend.process_events()
    controller.view.close()


def test_snapshot_hook(loaded, tmp_path):
    controller, view, panel = loaded
    target = str(tmp_path / "window.png")
    assert view.snapshot(target) == [target]
    controller.analyze()
    written = view.snapshot(target)
    assert written == [target, str(tmp_path / "window_result.png")]
    assert all(os.path.getsize(path) > 2000 for path in written)


def test_backend_contract():
    with pytest.raises(gui_base.BackendUnavailable):
        gui_base.load_backend("no such toolkit")
    assert gui_base.load_backend("auto").name == "qt"
    view = gui_base.View()
    for method, arguments in (("show", ()), ("set_title", ("x",)), ("set_cursor", ("arrow",)),
                              ("ask_open_path", ("",)), ("make_result_canvas", (None,)),
                              ("show_result", ("", "")), ("snapshot", ("x.png",))):
        with pytest.raises(NotImplementedError):
            getattr(view, method)(*arguments)

    class Event(object):
        def __init__(self, **attributes):
            self.__dict__.update(attributes)

    assert view.shift_pressed(Event(modifiers=frozenset(["shift"])))
    assert not view.shift_pressed(Event(modifiers=frozenset()))
    assert view.shift_pressed(Event(key="shift")) and view.shift_pressed(Event(key="ctrl+shift"))
    assert not view.shift_pressed(Event(key=None))
