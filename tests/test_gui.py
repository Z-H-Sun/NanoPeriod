# -*- coding: utf-8 -*-
"""The graphical program, driven without a screen (pytest-qt, off-screen Qt).

Mouse gestures are simulated in two ways: as real Qt mouse events on the
canvas widget (which exercises the whole chain Qt -> Matplotlib -> image
panel -> ROI logic), and as Matplotlib events (toolkit-independent, and able
to carry modifier keys during a move).
"""

import os
import sys
import time

import numpy as np
import pytest
from matplotlib.backend_bases import KeyEvent, MouseEvent

pytest.importorskip("pytestqt")

import gui_base  # noqa: E402
import synthetic  # noqa: E402
import units  # noqa: E402
from compat import pixel_ratio  # noqa: E402
from roi import RotatedRect  # noqa: E402

Q0 = 0.08                                   # ring of the test texture, cycles/px
NM_PER_PIXEL = 2.0
MICRO_SHAPE = (300, 420)
#: A settling time that does not end during a test.
NEVER_MS = 600000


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
    # No test may wait for a person: modal dialogs are cancelled at once unless
    # a test answers them itself (see ``answer``).
    view._exec_dialog = lambda dialog: False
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
def show_result(view, qtbot):
    """Analyze, and wait until the result window has its final size: its
    canvas stretches the old picture while the size changes and draws again
    only once it has settled (``gui_qt._LazyCanvas``), and a test that clicks
    earlier may find the figure laid out anew under the pointer.  Returns
    the result canvas."""
    view._analyze.click()
    canvas = view._result_canvas
    canvas.draw()
    # Settled: no stretched picture, no countdown, and no drawing pending
    # (Matplotlib's own resize asks for one when idle).
    qtbot.waitUntil(lambda: canvas._picture is None and not canvas._settle.isActive()
                    and not getattr(canvas, "_draw_pending", False), timeout=5000)
    qtbot.wait(50)
    canvas.draw()
    return canvas


def widget_point(panel, x, y):
    """Position inside the canvas widget of an image point."""
    from gui_qt import QtCore
    dx, dy = panel.ax.transData.transform((x, y))
    ratio = pixel_ratio(panel.canvas)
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


def drag(panel, start, end, shift=False, button=1):
    mouse(panel, "button_press_event", start[0], start[1], shift, button)
    mouse(panel, "motion_notify_event", 0.5 * (start[0] + end[0]), 0.5 * (start[1] + end[1]), shift,
          button)
    mouse(panel, "motion_notify_event", end[0], end[1], shift, button)
    mouse(panel, "button_release_event", end[0], end[1], shift, button)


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
    assert not view._copy.isEnabled()
    assert view._open.isEnabled()
    controller.copy_region()                  # nothing to do, and no box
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
    assert view._scale.text() == u"<b>Scale</b>&nbsp; 2.00 nm/px (from Zeiss metadata)"
    assert view._scalebar.text() == u"<b>Scalebar</b>&nbsp; 100 nm over 50 px (+0.0% error)"
    assert view._viewport.text() == u"<b>Viewport</b>&nbsp; (840,600) nm (full image)"
    assert view._original.text() == u"<b>Original</b>&nbsp; (840,740) nm with bottom panel"
    view._physical.click()
    assert view._viewport.text() == u"<b>Viewport</b>&nbsp; (420,300) px (full image)"
    assert view._original.text() == u"<b>Original</b>&nbsp; (420,370) px with bottom panel"
    view._physical.click()
    assert view._roi.text() == u"<b>Region</b>&nbsp; (840,600) nm | +0.0\u00b0"
    assert view._line.text() == u"<b>Line</b>&nbsp; \u2013"
    assert view._physical.isChecked() and view._physical.isEnabled()
    assert view._status.text() == \
        "Left drag: select a region; right drag: measure a line. Wheel: zoom."
    # The displayed picture is the cropped micrograph, in grey, with
    # automatic contrast (on by default).
    assert panel._image.get_array().shape == MICRO_SHAPE
    assert panel._image.get_cmap().name == "gray"
    assert controller.auto_contrast and view._contrast.isChecked()
    assert tuple(panel._image.get_clim()) == pytest.approx(
        __import__("display").auto_contrast_limits(controller.gray))


def test_auto_contrast_changes_the_display_only(loaded, qtbot):
    controller, view, panel = loaded
    before = controller.gray.copy()
    assert controller.auto_contrast           # on by default
    low, high = panel._image.get_clim()
    assert 0 < low < high < 255
    assert (low, high) == pytest.approx(__import__("display").auto_contrast_limits(controller.gray))
    view._contrast.click()                    # off, as the user would
    assert not controller.auto_contrast and tuple(panel._image.get_clim()) == (0.0, 255.0)
    assert np.array_equal(controller.gray, before)
    view._contrast.click()
    assert controller.auto_contrast and tuple(panel._image.get_clim()) == (low, high)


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
    assert "(%.0f,%.0f) nm | +0.0" % (2 * rect.width, 2 * rect.height) in view._roi.text()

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
    assert u"| %+.1f\u00b0" % panel.roi.angle in view._roi.text()         # clockwise is positive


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
    assert panel.interaction.active
    assert panel.interaction.current.pixel_bounds() == pytest.approx((100, 80, 380, 260), abs=1)
    assert view._roi.text().endswith(controller._region_readout(panel.interaction.current))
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
    assert u"| %+.1f\u00b0" % panel.roi.angle in view._roi.text()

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
    assert panel.roi == RotatedRect.full(MICRO_SHAPE)
    assert "(840,600) nm | +0.0" in view._roi.text()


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
    # Away from the handles the outline moves the region, with or without Shift.
    shapes = []
    view.set_cursor = lambda shape: (shapes.append(shape), original(shape))
    try:
        mouse(panel, "motion_notify_event", 300, 110)
        mouse(panel, "motion_notify_event", 300, 110, shift=True)
    finally:
        view.set_cursor = original
    assert shapes == ["move"]
    # The whole viewport again under a resting pointer (Ctrl+A): the cursor
    # shows what is under it now, not the handle that was there.
    mouse(panel, "motion_notify_event", *panel.roi.handle_point("e"))
    shapes = []
    view.set_cursor = lambda shape: (shapes.append(shape), original(shape))
    try:
        controller.reset_roi()
    finally:
        view.set_cursor = original
    assert shapes == ["cross"]                                # inside: a new region
    # Every cursor name of the contract can be shown.
    for shape in gui_base.CURSORS:
        view.set_cursor(shape)


def test_dragging_the_outline_moves_the_region_within_the_viewport(loaded):
    controller, view, panel = loaded
    panel.set_roi(RotatedRect.from_bounds(100, 60, 300, 160))
    drag(panel, (150, 60), (180, 100))                      # the top side, off its handle
    assert panel.roi.pixel_bounds() == pytest.approx((130, 100, 330, 200), abs=1)
    drag(panel, (330, 180), (2000, 180))                    # far beyond the right border
    width = controller.gray.shape[1]
    assert panel.roi.pixel_bounds() == pytest.approx((width - 200, 100, width, 200), abs=1)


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
    assert view._roi.text().endswith(controller._region_readout(square))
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
    assert window.windowTitle() == u"texture.tif - NanoPeriod Results"
    assert window.parent() is None            # not kept in front of the main window
    assert "Subplots" not in [a.text() for a in view._result_toolbar.actions()]
    assert "Save" in [a.text() for a in view._result_toolbar.actions()]
    # The status line names the corrections applied, without numbers (by
    # default the spectral subtraction alone).
    assert view._status.text() == (u"Result: " + result.summary() + u", Gaussian fit to kI(k) at "
                                   u"the primary peak, with spectral subtraction applied")
    figure = view._result_canvas.figure
    # Spectrum and profile; the color bar belongs to the spectrum and is as high as it.
    assert len(figure.get_axes()) == 2 and len(figure.get_axes()[0].child_axes) == 1
    view._result_canvas.draw()
    bar, picture = figure.get_axes()[0].child_axes[0], figure.get_axes()[0]
    assert bar.get_window_extent().height == pytest.approx(picture.get_window_extent().height)
    assert bar.get_window_extent().y0 == pytest.approx(picture.get_window_extent().y0)
    assert view._result_headline.text() == result.summary()
    # Below: the region in the unit of the result, then what the fit gave; then the
    # corrections made; notes follow.
    details = view._result_details.text()
    assert details.startswith(u"<b>Region:</b> (840, 600) nm (full image)" + u"&nbsp;" * 4
                              + u"<b>Result:</b> Gaussian fitted to kI(k) at the primary peak: "
                              + u"k\u2080 (\u00b1\u03c3) = (")
    first = details.split(u"<br>")[0]
    # The formulas, not the numbers: those are in the headline right above.
    assert u"nm\u207b\u00b9; L\u2080 = 1/k\u2080, SD = \u03c3/k\u2080\u00b2; " in first
    assert u"fit uncertainty \u03b4L\u2080 = \u00b1" in first and "pixel size" not in details
    filtered, noise = result.corrections()
    assert details.split(u"<br>")[1] == (u"<b>Field:</b> %s" % filtered + u"&nbsp;" * 4
                                         + u"<b>Noise:</b> %s" % noise)
    assert filtered == u"Gaussian high-pass filter off"                   # (off by default)
    assert noise.startswith(u"spectral subtraction, by the median above k = ")
    assert all(line.startswith(u"<b>Note:</b> ") for line in details.split(u"<br>")[2:])

    # A second analysis (of a rotated region) redraws the same window and figure.
    panel.set_roi(RotatedRect(210, 150, 240, 180, 30.0))
    second = controller.analyze()
    assert view._result_window is window and view._result_canvas.figure is figure
    assert len(figure.get_axes()) == 2
    assert view._result_details.text().startswith(u"<b>Region:</b> (480, 360) nm" + u"&nbsp;")
    view._result_physical.trigger()                           # pixels: the region follows
    assert view._result_details.text().startswith(u"<b>Region:</b> (240, 180) px")
    assert u"px\u207b\u00b9; L\u2080 = 1/k\u2080" in view._result_details.text()
    view._result_physical.trigger()
    assert second.shape == (180, 240)
    assert second.spacing == pytest.approx(result.spacing, rel=0.03)


def test_region_without_a_peak_is_shown_without_a_fit(program, tmp_path):
    """No peak: the result window still shows the whole spectrum and profile,
    with the reason; "Full range" is checked, "Show legend" unchecked, both
    and "Fitted line..." disabled.  A later result with a fit gets the menus
    back as they were set; a region too small gives only a message."""
    import plotting
    from gui_base import LABELS
    controller, view, panel = program
    path = str(tmp_path / "noise.tif")
    synthetic.save_tiff(path, synthetic.noise((200, 260), seed=12))
    assert controller.open_image(path)
    assert controller.calibration.source == "none" and "uncalibrated" in view._scale.text()
    result = controller.analyze()
    assert result is not None and not result.has_fit and result.problem
    assert result.spacing is None and result.notes == []
    assert view._result_window is not None and view._result_window.isVisible()
    assert view._status.text() == u"No result: " + result.problem
    assert view._result_headline.text() == u"No result"
    assert u"No Gaussian fitted to kI(k): " + result.problem in view._result_details.text()
    figure = view._result_canvas.figure
    assert plotting.fit_artists(figure) == []
    assert figure.nanoperiod_heading.get_text() == u"noise.tif: no peak found"
    assert all(ax.get_legend() is None or not ax.get_legend().get_visible()
               for ax in figure.nanoperiod_axes)
    profile = figure.nanoperiod_axes[1]
    assert profile.get_xlim()[1] == pytest.approx(result.frequency[-1])      # full range
    actions = view._graph_actions
    assert actions["full_range"].isChecked() and not actions["full_range"].isEnabled()
    assert not actions["show_legend"].isChecked() and not actions["show_legend"].isEnabled()
    assert not view._fit_color_action.isEnabled()
    assert controller.show_legend and not controller.full_range              # kept for later
    # Another weighting: still no fit, still shown.
    assert not controller.set_weighting(2)
    assert controller.result.weighting == 2 and not controller.result.has_fit
    # The numbers can be saved; the fit columns stay empty.
    target = str(tmp_path / "numbers.csv")
    view.ask_save_path = lambda title, suggestion, formats: (target, 0)
    actions["save_profile"].trigger()
    lines = open(target, encoding="ascii").read().split("\n")
    assert any(line.startswith("# No Gaussian fitted: ") for line in lines)
    rows = [line.split(",") for line in lines if line and not line.startswith("#")][1:]
    assert rows and all(row[-1] == "" and row[-2] == "" for row in rows)

    # A periodic image: the fit, and the menus as they were set.
    controller.set_weighting(0)
    periodic = str(tmp_path / "rings.tif")
    synthetic.save_tiff(periodic, synthetic.ring_texture((200, 260), 0.08, 0.008, seed=3))
    assert controller.open_image(periodic)
    assert controller.analyze().has_fit
    assert not actions["full_range"].isChecked() and actions["full_range"].isEnabled()
    assert actions["show_legend"].isChecked() and actions["show_legend"].isEnabled()
    assert view._fit_color_action.isEnabled() and plotting.fit_artists(figure)
    assert view._status.text().startswith(u"Result: Spacing")

    # Too small to analyze at all: a message, and the result stays.
    from roi import RotatedRect
    panel.set_roi(RotatedRect.from_bounds(10, 10, 20, 20))
    assert controller.analyze() is None
    assert view._status.text().startswith("Analysis failed")
    assert controller.result.has_fit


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


def test_note_pictures_follow_the_scheme_and_the_oldest_goes(qtbot):
    """The canvas keeps a picture of each note it has shown, in the color
    scheme of its figure; beyond ``NOTE_PICTURES`` of them the oldest goes,
    while the others stay."""
    import gui_qt
    import plotting
    canvas = gui_qt._LazyCanvas(plotting.new_figure())
    qtbot.addWidget(canvas)
    canvas.resize(400, 300)
    canvas.show()
    qtbot.waitExposed(canvas)
    qtbot.waitUntil(lambda: canvas._picture is None and not canvas._settle.isActive(),
                    timeout=5000)
    count = canvas.NOTE_PICTURES

    def show(title):
        canvas.set_note(title)
        canvas.grab()                           # paints it, note and all, at once
        return [(key[0][0], key[3]) for key in canvas._note_pictures]

    for number in range(count + 1):
        shown = show(u"Note %d" % number)
    # (A new figure is in the light scheme, plotting.new_figure.)
    assert shown == [(u"Note %d" % number, "light") for number in range(1, count + 1)]
    canvas.figure.nanoperiod_scheme = "dark"
    shown = show(u"Note %d" % count)
    assert len(shown) == count and shown[0] == (u"Note 2", "light")
    assert shown[-2:] == [(u"Note %d" % count, "light"), (u"Note %d" % count, "dark")]
    light, dark = list(canvas._note_pictures.values())[-2:]
    assert light.size() == dark.size() and light != dark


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
                              ("show_result", ("", "", [])), ("set_result_note", (None,)),
                              ("snapshot", ("x.png",)), ("show_message", ("x", "y")),
                              ("scalebar_room", ()), ("set_scalebar", (None,)),
                              ("set_busy", (True,))):
        with pytest.raises(NotImplementedError):
            getattr(view, method)(*arguments)
    assert gui_base.Backend().double_click_interval() == 500

    class Event(object):
        def __init__(self, **attributes):
            self.__dict__.update(attributes)

    assert view.shift_pressed(Event(modifiers=frozenset(["shift"])))
    assert not view.shift_pressed(Event(modifiers=frozenset()))
    assert view.shift_pressed(Event(key="shift")) and view.shift_pressed(Event(key="ctrl+shift"))
    assert not view.shift_pressed(Event(key=None))
    assert view.alt_pressed(Event(modifiers=frozenset(["alt", "shift"])))
    assert not view.alt_pressed(Event(modifiers=frozenset(["shift"])))
    assert view.alt_pressed(Event(key="alt+shift")) and not view.alt_pressed(Event(key="shift"))
    assert view.ctrl_pressed(Event(modifiers=frozenset(["ctrl"])))
    assert not view.ctrl_pressed(Event(modifiers=frozenset(["shift"])))
    assert view.ctrl_pressed(Event(key="ctrl+shift")) and view.ctrl_pressed(Event(key="control"))
    assert not view.ctrl_pressed(Event(key="shift"))


def test_ctrl_on_release_snaps_the_region_in_the_main_window(loaded, monkeypatch):
    """The main window's region takes a good size when the button goes up
    with Ctrl held (as Qt tells it: ctrl_pressed of the view)."""
    import roi as roi_module
    controller, view, panel = loaded
    assert panel.interaction.snap
    held = {"ctrl": False}
    monkeypatch.setattr(panel.view, "ctrl_pressed", lambda event: held["ctrl"])
    height, width = panel.interaction.shape
    start = (0.1 * width + 0.3, 0.1 * height + 0.3)         # inside, away from the outline
    end = (start[0] + 0.77 * min(width, height), start[1] + 0.61 * min(width, height))
    for ctrl in (False, True):
        held["ctrl"] = ctrl
        panel.interaction.reset()
        drag(panel, start, end)
        rect = panel.interaction.roi
        sizes = (int(round(rect.width)), int(round(rect.height)))
        good = [roi_module.good_length(n) == n for n in sizes]
        assert all(good) == ctrl, (ctrl, sizes)


def test_hints_while_dragging(loaded):
    """While dragging, the status line tells what the keys do in that drag:
    Shift and Ctrl for a new region or a corner, Ctrl for a side, Shift for
    a new line or an end of it, only Esc otherwise; the hover hint comes back
    on release."""
    import gui_controller
    controller, view, panel = loaded
    hints = gui_controller.HINTS
    height, width = panel.interaction.shape

    def during(press, button=1):
        mouse(panel, "motion_notify_event", *press)
        mouse(panel, "button_press_event", press[0], press[1], button=button)
        shown = view._status.text()
        end = (press[0] + 0.05 * width, press[1] + 0.05 * height)
        mouse(panel, "motion_notify_event", end[0], end[1], button=button)
        assert view._status.text() == shown                  # for the whole drag
        mouse(panel, "button_release_event", end[0], end[1], button=button)
        assert view._status.text() != shown                  # the hover hint again
        return shown

    assert during((0.1 * width + 0.3, 0.1 * height + 0.3)) == hints["drawing"]
    rect = panel.interaction.roi
    assert during(rect.handle_point("se")) == hints["drawing"]
    rect = panel.interaction.roi
    assert during(rect.handle_point("e")) == hints["resizing"]
    rect = panel.interaction.roi
    x0, y0, x1, y1 = rect.bounds()
    assert during((x0 + 0.25 * (x1 - x0), y0)) == hints["dragging"]          # the outline
    assert during((0.6 * width, 0.7 * height), button=3) == hints["drawing_line"]


# -- loading -------------------------------------------------------------------
def _watch_loading(view, panel):
    """Record what the program shows while loading."""
    shown = []
    view_busy, clear = view.set_busy, panel.clear

    def set_busy(busy):
        shown.append(("busy", busy))
        view_busy(busy)

    def clear_canvas(*text):
        shown.append(("canvas",) + text)
        clear(*text)

    view.set_busy, panel.clear = set_busy, clear_canvas
    return shown


def _slowly(monkeypatch, seconds, fail=False):
    """Make loading an image take *seconds* (and fail, with *fail*)."""
    import gui_controller
    load = gui_controller.SEMImage.load

    def slow_load(path):
        time.sleep(seconds)
        if fail:
            raise gui_controller.ImageLoadError("Cannot read it.")
        return load(path)
    monkeypatch.setattr(gui_controller.SEMImage, "load", staticmethod(slow_load))


def _canvas_texts(panel):
    return [t.get_text() for t in panel.ax.texts]


def test_quick_loading_shows_nothing(program, frame_path):
    """A placeholder flashing up for a moment would look like a glitch."""
    controller, view, panel = program
    shown = _watch_loading(view, panel)
    assert controller.open_image(frame_path)
    assert shown == []
    assert controller.backend.double_click_interval() > 0


def test_slow_loading_says_so(program, frame_path, monkeypatch):
    """After half the double-click interval the old image is gone, the
    window looks as at the start with "Loading micrograph..." on the canvas,
    and the wait cursor shows; then the new image is there."""
    import gui_controller
    controller, view, panel = program
    assert controller.open_image(frame_path)
    panel.set_roi(RotatedRect.from_bounds(10, 10, 100, 80))
    seen = {}
    shown = _watch_loading(view, panel)
    process_events = controller.backend.process_events

    def look_while_waiting(user_input=True):
        if not user_input and not seen:             # the window as it is first painted
            seen.update(image=controller.image, panel_image=panel._image,
                        title=view.window.windowTitle(), path=view._path.text(),
                        analyze=view._analyze.isEnabled(), region=view._roi.text(),
                        texts=_canvas_texts(panel))
        process_events(user_input)
    monkeypatch.setattr(controller.backend, "process_events", look_while_waiting)
    _slowly(monkeypatch, 0.5e-3 * controller.backend.double_click_interval() + 0.3)
    assert controller.open_image(frame_path)
    assert shown[0] == ("busy", True) and shown[-1] == ("busy", False)
    assert seen == dict(image=None, panel_image=None, title=u"NanoPeriod", path=u"", analyze=False,
                        region=u"<b>Region</b>&nbsp; " + gui_controller.NO_LINE,
                        texts=[gui_controller.LOADING_TEXT])
    # The new image, with the whole of it selected.
    assert controller.image is not None and panel._image is not None
    assert panel.roi == RotatedRect.full(controller.micrograph.shape)
    assert _canvas_texts(panel) == []


def test_slow_failure_returns_to_the_start_screen(program, frame_path, monkeypatch):
    """The old image was dropped while waiting; if the new one cannot be read,
    the start screen remains."""
    import gui_image_panel
    controller, view, panel = program
    assert controller.open_image(frame_path)
    errors = []
    view.show_message = lambda title, message, on_result=False, warning=True: \
        errors.append(message)
    shown = _watch_loading(view, panel)
    _slowly(monkeypatch, 0.5e-3 * controller.backend.double_click_interval() + 0.3, fail=True)
    assert not controller.open_image(frame_path)
    assert errors == ["Cannot read it."] and shown[-1] == ("canvas",)
    assert controller.image is None and panel._image is None and panel.roi is None
    assert _canvas_texts(panel) == [gui_image_panel.EMPTY_HINT]
    assert not view._analyze.isEnabled()
    monkeypatch.undo()
    assert controller.open_image(frame_path)                  # and the next one works


def test_canvas_texts_use_the_interface_font(program):
    """The start screen and the loading text are written in the font of the
    widgets, if Matplotlib has it, else in Matplotlib's default."""
    import plotting
    controller, view, panel = program
    family = view.interface_font()
    assert family                                             # Qt always knows one
    if family in plotting.font_families():                    # (off-screen it may not be)
        assert panel.ax.texts[0].get_fontfamily()[0] == family
    view.interface_font = lambda: u"DejaVu Sans Mono"         # shipped with Matplotlib
    panel.clear(u"Loading micrograph...")
    assert panel.ax.texts[0].get_fontfamily()[0] == u"DejaVu Sans Mono"
    view.interface_font = lambda: u"No Such Font"
    panel.clear()
    assert u"No Such Font" not in panel.ax.texts[0].get_fontfamily()


# -- viewport ------------------------------------------------------------------
def double_click(panel, x, y, button=1):
    dx, dy = panel.ax.transData.transform((x, y))
    for name, options in (("button_press_event", {}), ("button_release_event", {}),
                          ("button_press_event", {"dblclick": True}),
                          ("button_release_event", {})):
        event = MouseEvent(name, panel.canvas, dx, dy, button=button, **options)
        panel.canvas.callbacks.process(name, event)


def test_image_fills_the_canvas_in_one_direction(loaded):
    """No margin: the image touches the canvas on two opposite sides."""
    controller, view, panel = loaded
    (x0, y0), (x1, y1) = panel.ax.transData.transform([(0, 0), (MICRO_SHAPE[1], MICRO_SHAPE[0])])
    box = panel.figure.bbox
    spans = (abs(x1 - x0) / box.width, abs(y1 - y0) / box.height)
    assert max(spans) == pytest.approx(1.0, abs=1e-6) and min(spans) <= 1.0 + 1e-6


def test_white_handles_mark_the_direction(loaded):
    controller, view, panel = loaded
    drag(panel, (100, 80), (300, 200))
    mouse(panel, "motion_notify_event", *panel.roi.handle_point("e"))
    assert panel._roi_mark.get_visible() and panel._roi_mark.get_markerfacecolor() == "#ffffff"
    # (On the frame as drawn, which lies on the outermost pixels of the region.)
    assert tuple(np.ravel(panel._roi_mark.get_data())) == pytest.approx(
        panel.roi.handle_point("n"), abs=1.0)
    mouse(panel, "motion_notify_event", 200, 140)
    assert not panel._roi_mark.get_visible()
    drag(panel, (120, 100), (220, 150), button=3)
    mouse(panel, "motion_notify_event", panel.line.x1, panel.line.y1)
    assert panel._line_mark.get_visible()
    assert tuple(np.ravel(panel._line_mark.get_data())) == pytest.approx((panel.line.x0,
                                                                         panel.line.y0))


def test_double_click_zooms_in_and_out(loaded):
    controller, view, panel = loaded
    whole = controller.gray
    double_click(panel, 200, 150)                             # nothing to reset yet
    assert controller.viewport is None and controller.gray is whole
    drag(panel, (100, 80), (300, 200))
    drag(panel, (120, 100), (220, 150), button=3)             # a line, to see it dropped
    double_click(panel, *panel.roi.handle_point("e"))         # on the outline: zoom in
    assert controller.viewport == RotatedRect.from_bounds(100, 80, 300, 200)
    assert np.array_equal(controller.gray, whole[80:200, 100:300])
    assert panel._image.get_array().shape == (120, 200)
    assert panel.roi == RotatedRect.full((120, 200)) and panel.line is None
    assert view._viewport.text() == u"<b>Viewport</b>&nbsp; (400,240) nm"
    assert view._original.text() == u"<b>Original</b>&nbsp; (840,740) nm with bottom panel"
    assert view._roi.text() == u"<b>Region</b>&nbsp; (400,240) nm | +0.0\u00b0"
    assert view._status.text().endswith("Double-click: back to the whole image.")
    panel.canvas.draw()

    # Double-clicking the outline of the full view changes nothing.
    double_click(panel, *panel.roi.handle_point("s"))
    assert controller.viewport == RotatedRect.from_bounds(100, 80, 300, 200)

    # Everything works in the zoomed view, including zooming in further.
    drag(panel, (20, 10), (120, 70))
    assert panel.roi.pixel_bounds() == pytest.approx((20, 10, 120, 70), abs=1)
    inner = panel.roi.pixel_bounds()
    result = controller.analyze()
    assert result is not None and result.shape == (inner[3] - inner[1], inner[2] - inner[0])
    double_click(panel, *panel.roi.handle_point("nw"))
    x0, y0, x1, y1 = inner
    assert controller.viewport == RotatedRect.from_bounds(100 + x0, 80 + y0, 100 + x1, 80 + y1)
    assert np.array_equal(controller.gray, whole[80 + y0:80 + y1, 100 + x0:100 + x1])
    panel.canvas.draw()

    # A double click elsewhere shows the whole micrograph, the former viewport selected.
    double_click(panel, 0.5 * (x1 - x0), 0.5 * (y1 - y0))
    assert controller.viewport is None and controller.gray is whole
    assert panel.roi == RotatedRect.from_bounds(100 + x0, 80 + y0, 100 + x1, 80 + y1)
    assert view._viewport.text() == u"<b>Viewport</b>&nbsp; (840,600) nm (full image)"


def test_crop_scalebar_and_region_given(program, frame_path):
    """--crop, --no-crop and --scalebar decide how an image is cut and
    calibrated; --roi selects a region given in pixels of the file."""
    from geometry import Rect
    controller, view, panel = program
    controller.crop = ("bottom", 80)
    assert controller.open_image(frame_path)
    assert controller.layout.content == Rect(0, 0, 420, 290)
    controller.crop, controller.scalebar_region = ("bottom", 0), Rect(0, 300, 420, 370)
    assert controller.open_image(frame_path)
    assert controller.layout.content == Rect(0, 0, 420, 370)
    assert controller.calibration.scalebar is not None
    # --roi: in pixels of the file, here the micrograph's own (nothing cut off).
    turned = RotatedRect(200, 150, 120, 80, 30.0)
    assert controller.select_region(turned) and panel.roi == turned
    assert not controller.select_region(RotatedRect(400, 150, 120, 80, 0.0))
    assert panel.roi == turned


def test_overview_of_a_zoomed_view(loaded):
    """Zoomed in, the top left of the image shows where the view lies in the
    whole micrograph (turned with it); only there does the picture change."""
    import gui_image_panel
    controller, view, panel = loaded
    assert panel._overview is None                          # the whole micrograph
    tilted = RotatedRect(240, 160, 160, 100, 25.0)
    assert controller.zoom(panel.set_roi(tilted))
    shape, shown = panel._overview
    assert shape == controller.micrograph.shape and shown == controller.viewport

    def picture():
        panel.canvas.draw()
        return np.asarray(panel.canvas.buffer_rgba())[:, :, :3].astype(int)

    with_overview = picture()
    panel.show_overview(shape, None)
    without = picture()
    rows, columns = np.nonzero(np.abs(with_overview - without).sum(axis=2))
    assert rows.size
    # Within the corner: margin and size from the painted corner of the image.
    ratio = panel._device_ratio()
    low, high, painted_low, painted_high = panel._painted_image()
    reach = (gui_image_panel.OVERVIEW_MARGIN + gui_image_panel.OVERVIEW_SIZE) * ratio
    height = with_overview.shape[0]
    assert columns.min() >= painted_low[0] + gui_image_panel.OVERVIEW_MARGIN * ratio - 1
    assert columns.max() <= painted_low[0] + reach
    assert rows.min() >= (height - painted_high[1]) + gui_image_panel.OVERVIEW_MARGIN * ratio - 1
    assert rows.max() <= (height - painted_high[1]) + reach
    # Back to the whole micrograph: none.
    assert controller.zoom(None) and panel._overview is None
    # None at all after set_overview(False) (--no-overview), also when zoomed.
    assert controller.zoom(panel.set_roi(tilted)) and panel._overview is not None
    controller.set_overview(False)
    assert panel._overview is None
    assert controller.zoom(panel.set_roi(RotatedRect(80, 60, 60, 40, 0.0)))
    assert panel._overview is None
    controller.set_overview(True)
    assert panel._overview[1] == controller.viewport


def test_zoom_into_a_rotated_region(loaded):
    controller, view, panel = loaded
    whole = controller.gray
    tilted = panel.set_roi(RotatedRect(210, 150, 200, 120, 30.0))
    assert controller.zoom(tilted)
    assert controller.gray.shape == (120, 200)
    assert np.allclose(controller.gray, __import__("roi").extract(whole, tilted))
    assert u"+0.0\u00b0" in view._roi.text()                  # upright in the new view
    # A region of the rotated view is cut out of the micrograph in one step.
    inner = panel.set_roi(RotatedRect(100, 60, 100, 64, -30.0))
    absolute = controller._absolute(inner)
    assert absolute.angle == pytest.approx(0) and (absolute.cx, absolute.cy) == pytest.approx(
        (210, 150), abs=0.51)
    result = controller.analyze()
    assert result is not None, view._status.text()
    assert result.shape == (64, 100)
    assert controller.zoom(inner) and controller.viewport.quarter_turns == 0
    assert controller.zoom(None) and controller.viewport is None
    # A quarter turn shows the region with its top side up.
    side = panel.set_roi(RotatedRect(200, 150, 100, 60, 90.0))
    assert controller._region_readout(side) == u"(200,120) nm | +90.0\u00b0"
    assert controller.zoom(side)
    assert np.array_equal(controller.gray, np.rot90(whole[100:200, 170:230]))


def test_physical_units_adapt(loaded):
    import units
    # Three significant digits; nm, \u00b5m or mm; whole numbers from 1000 on.
    assert units.format_compact([952.74, 714.56]) == (["953", "715"], "nm")
    assert units.format_compact([1905.4, 1306.2]) == (["1.91", "1.31"], u"\u00b5m")
    assert units.format_compact([0.8175283]) == (["0.818"], "nm")
    assert units.format_compact([11.53677]) == (["11.5"], "nm")
    assert units.format_compact([30.07, 6.17]) == (["30.1", "6.17"], "nm")
    assert units.format_compact([2.5e9, 4.0e5]) == (["2500", "0.400"], "mm")
    assert [units.format_significant(v) for v in (1234.56, 999.4, 56.34, 0)] \
        == ["1235", "999", "56.3", "0"]
    controller, view, panel = loaded
    controller.calibration.nm_per_pixel = 20.0                # a low magnification
    controller.set_physical_unit(True)
    assert view._viewport.text() == u"<b>Viewport</b>&nbsp; (8.40,6.00) µm (full image)"
    assert view._roi.text() == u"<b>Region</b>&nbsp; (8.40,6.00) \u00b5m | +0.0\u00b0"
    drag(panel, (100, 100), (200, 100), button=3)
    assert u" \u00b5m | " in view._line.text() and view._line.text().startswith(u"<b>Line</b>&nbsp; 2.0")


def test_physical_unit_choice_is_kept(loaded, frame_path, tmp_path):
    """The checkbox "Physical unit" of the main window keeps its choice
    through images without a pixel size (unchecked and disabled meanwhile)
    and through another pixel size or crop."""
    import calibration
    controller, view, panel = loaded
    bare = str(tmp_path / "noise.tif")
    synthetic.save_tiff(bare, synthetic.noise((200, 260), seed=32))
    box = view._physical
    assert controller.physical_unit_choice and box.isChecked() and box.isEnabled()
    for choice in (False, True):
        box.setChecked(choice)                              # (as a click does)
        assert controller.physical_unit_choice == choice
        assert (u" px " not in view._roi.text()) == choice
        assert controller.open_image(bare)                  # no pixel size
        assert not box.isChecked() and not box.isEnabled() and u" px " in view._roi.text()
        assert controller.physical_unit_choice == choice
        assert controller.open_image(frame_path)
        assert box.isChecked() == choice and box.isEnabled()
        controller._apply_calibration(controller.layout,
                                      calibration.Calibration(4.0, "user", u"4 nm/px"))
        assert box.isChecked() == choice and controller.physical_unit == choice
        controller._apply_calibration(controller.layout, calibration.Calibration(None, "none", u""))
        assert not box.isChecked() and not box.isEnabled() and not controller.physical_unit
        controller._apply_calibration(controller.layout,
                                      calibration.Calibration(4.0, "user", u"4 nm/px"))
        assert box.isChecked() == choice


def test_double_right_click_zooms_too(loaded):
    controller, view, panel = loaded
    drag(panel, (100, 80), (300, 200))
    double_click(panel, *panel.roi.handle_point("e"), button=3)
    assert controller.viewport == RotatedRect.from_bounds(100, 80, 300, 200)
    assert panel.line is None and not panel.ruler.active
    panel.canvas.draw()
    double_click(panel, 100, 60, button=3)
    assert controller.viewport is None and panel.line is None


def view_spans(panel, shape):
    (x0, y0), (x1, y1) = panel.ax.transData.transform([(0, 0), (shape[1], shape[0])])
    box = panel.figure.bbox
    return abs(x1 - x0) / box.width, abs(y1 - y0) / box.height


def test_resizing_never_leaves_margins_on_all_sides(loaded, qtbot):
    controller, view, panel = loaded
    for size in ((1200, 600), (600, 900), (1000, 500), (700, 760), (1300, 640)):
        view.window.resize(*size)
        qtbot.wait(30)
        panel.canvas.draw()
        spans = view_spans(panel, MICRO_SHAPE)
        assert max(spans) == pytest.approx(1.0, abs=1e-6), size
        assert min(spans) <= 1.0 + 1e-6
        # Equal scale in both directions, within a screen pixel over the
        # image (the image covers whole screen pixels each way).
        box = panel.figure.bbox
        across, down = spans[0] * box.width, spans[1] * box.height
        assert abs(across * MICRO_SHAPE[0] / MICRO_SHAPE[1] - down) <= 1.0
        for extent in (across, down):
            assert abs(extent - round(extent)) < 1e-4


def test_large_image_is_simplified_while_resizing(program, tmp_path, qtbot):
    import gui_image_panel
    controller, view, panel = program
    path = str(tmp_path / "large.tif")
    synthetic.save_tiff(path, synthetic.noise((1100, 1300), seed=3))
    assert controller.open_image(path)
    panel.canvas.draw()
    full = panel._image.get_array()
    assert full.shape == (1100, 1300) and not panel._previewing
    smoothing = panel._image.get_interpolation()
    panel._settle_timer.interval = NEVER_MS                     # however slow the computer is
    view.window.resize(1000, 700)
    qtbot.wait(30)
    assert panel._previewing and panel._image.get_interpolation() == "nearest"
    assert panel._image.get_array().size <= gui_image_panel.PREVIEW_PIXELS
    assert view_spans(panel, (1100, 1300))[0] <= 1.0 + 1e-6     # same extent as the full image
    panel._settle_timer.interval = 1                            # now the size has settled
    panel._settle_timer.start()
    qtbot.waitUntil(lambda: not panel._previewing, timeout=5000)
    assert panel._image.get_array().shape == (1100, 1300)
    assert panel._image.get_interpolation() == smoothing
    assert controller.gray.shape == (1100, 1300)                # the data were never touched


def test_large_image_is_simplified_while_zooming_its_view(program, tmp_path, qtbot):
    """zoom_view (the panels of the calibration dialog) draws a large image
    the quick way until the wheel rests, as resizing does: only the part in
    view, thinned out as far as needed, so a view far zoomed in stays sharp."""
    import gui_image_panel
    controller, view, panel = program
    path = str(tmp_path / "large.tif")
    synthetic.save_tiff(path, synthetic.noise((1100, 1300), seed=3))
    assert controller.open_image(path)
    panel.canvas.draw()
    smoothing = panel._image.get_interpolation()
    panel.zoom_view(1, 650.0, 550.0)                          # a little: thinned out
    assert panel._previewing and panel._image.get_interpolation() == "nearest"
    assert panel._image.get_array().size <= gui_image_panel.PREVIEW_PIXELS
    panel.zoom_view(20, 650.0, 550.0)                         # far in: the part, whole
    x0, y0, x1, y1 = panel.visible_rect()
    part = panel._image.get_array()
    assert part.shape[0] >= int(y1 - y0) and part.shape[1] >= int(x1 - x0)
    assert part.size < 1100 * 1300 // 4
    left, right, bottom, top = panel._image.get_extent()
    assert left <= x0 and right >= x1 and top <= y0 and bottom >= y1    # covers the view
    qtbot.wait(gui_image_panel.SETTLE_MS + 200)
    assert not panel._previewing and panel._image.get_array().shape == (1100, 1300)
    assert tuple(panel._image.get_extent()) == (0, 1300, 1100, 0)
    assert panel._image.get_interpolation() == smoothing


def test_small_image_is_not_simplified(loaded, qtbot):
    controller, view, panel = loaded
    view.window.resize(1000, 700)
    qtbot.wait(30)
    assert not panel._previewing


# -- menus of the result window -------------------------------------------------
def test_result_menus(loaded, qtbot):
    import plotting
    from gui_qt import qt
    controller, view, panel = loaded
    assert (controller.weighting, controller.profile_scale, controller.colormap) \
        == (1, "log-linear", "Default")
    assert controller.result_scheme == "light"                # (off-screen: no dark mode)
    controller.set_colormap("Viridis")                        # before any result: remembered
    view._analyze.click()
    window, figure = view._result_window, view._result_canvas.figure
    # (Axes of the figure: spectrum, profile, colour bar.)
    titles = [action.text().replace("&", "") for action in window.menuBar().actions()]
    assert titles == ["Processing", "Fitting", "Scale", "Theme", "Graph"]
    processing = view._result_menus[0].actions()
    assert [a.text() for a in processing] == [u"&High-pass filter", u"&Spectral subtraction",
                                              u"", u"Show &processed"]
    del processing[2]                                               # (the separator)
    assert all(a.isCheckable() for a in processing)
    assert [a.isChecked() for a in processing] == [False, True, True]   # the defaults
    assert [a.text() for a in view._result_menus[1].actions()] \
        == [u"&Averaged", u"2D &Lorentz", u"&Kratky", u"2D &Porod", u"",
            u"&Gaussian fit", u"Para&crystal model"]
    # (Ctrl+G sits on the model not chosen.)
    assert [a.shortcut().toString() for a in view._result_menus[1].actions()] \
        == ["Ctrl+0", "Ctrl+1", "Ctrl+2", "Ctrl+3", "", "", "Ctrl+G"]
    assert [a.text() for a in view._result_menus[2].actions()] \
        == ["Log-lo&g", "&Log-linear", "L&inear-linear", "", "&Physical unit"]
    assert view._result_physical.shortcut().toString() == "Ctrl+U"
    # No line before "Other...", one after it; three full stops, not an ellipsis.
    assert [a.text() for a in view._result_menus[3].actions()] \
        == ["&Light", "D&ark", "", "&Default", "&Grayscale", "&Viridis", "&Inferno", "&Other...",
            "", "&Fitted line..."]
    assert [a.text() for a in view._result_menus[4].actions()] \
        == ["Show &grid", "Show &legend", "Full &range", "", "&Font...", "",
            "Save &2D...", "Save &1D..."]
    assert [a.shortcut().toString() for a in view._result_menus[4].actions()] \
        == ["F3", "F4", "Ctrl+A", "", "Ctrl+F", "", "Ctrl+D", "Ctrl+S"]
    assert [a.shortcut().toString() for a in view._result_menus[0].actions()] \
        == ["Ctrl+B", "Ctrl+R", "", "F2"]
    assert view._fit_color_action.shortcut().toString() == "Ctrl+I"
    # Every menu has its own letter for Alt, and so has every entry within a menu.
    for menu in (None,) + view._result_menus:
        texts = [a.text() for a in (menu.actions() if menu else window.menuBar().actions())]
        letters = [t[t.index("&") + 1].lower() for t in texts if t]
        assert len(letters) == len(set(letters)) == len([t for t in texts if t])

    def checked(actions):
        return [key for key, action in actions.items() if action.isChecked()]

    assert checked(view._weighting_actions) == [1]
    assert checked(view._scale_actions) == ["log-linear"]
    assert checked(view._colormap_actions) == ["Viridis"]

    # Ctrl+L, Ctrl+T, Ctrl+M sit on the entry after the checked one, and move on.
    def keyed(actions):
        return [(key, action.shortcut().toString()) for key, action in actions.items()
                if not action.shortcut().isEmpty()]

    assert keyed(view._scale_actions) == [("linear-linear", "Ctrl+L")]
    assert keyed(view._scheme_actions) == [("dark", "Ctrl+T")]
    assert keyed(view._colormap_actions) == [("Inferno", "Ctrl+M")]
    window.activateWindow()
    control = qt.qt_enum("KeyboardModifier", "ControlModifier")
    qtbot.keyClick(window, qt.qt_enum("Key", "Key_L"), control)
    assert controller.profile_scale == "linear-linear"
    assert keyed(view._scale_actions) == [("log-log", "Ctrl+L")]
    qtbot.keyClick(window, qt.qt_enum("Key", "Key_L"), control)
    assert controller.profile_scale == "log-log" and keyed(view._scale_actions) == [
        ("log-linear", "Ctrl+L")]
    qtbot.keyClick(window, qt.qt_enum("Key", "Key_M"), control)
    assert controller.colormap == "Inferno" and keyed(view._colormap_actions) == [(None, "Ctrl+M")]
    asked = []
    view.ask_colormap = lambda names, current, colors: asked.append(current)      # cancelled
    qtbot.keyClick(window, qt.qt_enum("Key", "Key_M"), control)
    assert asked == ["Inferno"] and controller.colormap == "Inferno"
    assert checked(view._colormap_actions) == ["Inferno"]
    controller.set_colormap("magma")                          # another: Default comes next
    assert keyed(view._colormap_actions) == [("Default", "Ctrl+M")]
    controller.set_colormap("Viridis")
    qtbot.keyClick(window, qt.qt_enum("Key", "Key_T"), control)
    assert controller.result_scheme == "dark" and keyed(view._scheme_actions) == [("light", "Ctrl+T")]
    controller.set_result_scheme("light")
    controller.set_profile_scale("log-linear")
    spectrum_axes, profile_axes = figure.get_axes()[0], figure.get_axes()[1]
    # A preset on a light figure: much power is dark.
    assert spectrum_axes.images[0].get_cmap().name == "viridis_r"
    assert (profile_axes.get_yscale(), profile_axes.get_xscale()) == ("log", "linear")

    # Fitting: the fit is redone for the weighted curve; everything follows.
    plain = controller.result
    view._weighting_actions[2].trigger()
    weighted = controller.result
    assert controller.weighting == weighted.weighting == 2 and checked(view._weighting_actions) == [2]
    assert weighted.profile is plain.profile and weighted.fit.center != plain.fit.center
    assert weighted.spacing == pytest.approx(plain.spacing, rel=0.05)
    assert view._result_canvas.figure is figure and len(figure.get_axes()) == 2
    assert plotting.weighting_label(2) in figure.get_axes()[1].get_ylabel()
    assert u"Gaussian fitted to k\u00b2I(k)" in view._result_details.text()
    assert view._result_headline.text() == weighted.summary()
    assert view._status.text().startswith(u"Result: " + weighted.summary()
                                          + u", Gaussian fit to k\u00b2I(k) at the primary peak, with ")

    # Scale: only the profile changes.
    view._scale_actions["log-log"].trigger()
    axes = figure.get_axes()
    assert (axes[1].get_yscale(), axes[1].get_xscale()) == ("log", "log")
    assert controller.result is weighted and axes[0].images[0].get_cmap().name == "viridis_r"
    view._scale_actions["linear-linear"].trigger()
    assert (figure.get_axes()[1].get_yscale(), figure.get_axes()[1].get_xscale()) \
        == ("linear", "linear")

    # Colormap: only the spectrum changes.
    view._colormap_actions["Grayscale"].trigger()
    assert figure.get_axes()[0].images[0].get_cmap().name == "gray_r"
    assert controller.result is weighted and checked(view._colormap_actions) == ["Grayscale"]
    # "Other..." opens a dialog; cancelled, the choice stays as it was.
    view._colormap_actions[None].trigger()
    assert controller.colormap == "Grayscale" and checked(view._colormap_actions) == ["Grayscale"]

    # The choices hold for the next analysis, of another region.
    panel.set_roi(RotatedRect.from_bounds(40, 30, 380, 270))
    again = controller.analyze()
    assert again.weighting == 2 and again.shape == (240, 340)
    assert figure.get_axes()[0].images[0].get_cmap().name == "gray_r"
    assert figure.get_axes()[1].get_yscale() == "linear"
    view._weighting_actions[0].trigger()
    assert controller.result.weighting == 0 and "Gaussian fitted to I(k)" in view._result_details.text()

    # Any colour map of Matplotlib can be set by name; the menu marks "Other...".
    controller.set_colormap("plasma")
    assert figure.get_axes()[0].images[0].get_cmap().name == "plasma"
    assert checked(view._colormap_actions) == [None]
    # A small initial is the colour map as it is, not the preset.
    controller.set_colormap("viridis")
    assert figure.get_axes()[0].images[0].get_cmap().name == "viridis"
    assert checked(view._colormap_actions) == [None]
    view._colormap_actions["Default"].trigger()
    assert controller.colormap == "Default" and checked(view._colormap_actions) == ["Default"]
    assert figure.get_axes()[0].images[0].get_cmap().name == "default"

    for call, bad in ((controller.set_weighting, 5), (controller.set_profile_scale, "linear-log"),
                      (controller.set_colormap, "no such map")):
        with pytest.raises(ValueError):
            call(bad)


def test_result_options_without_a_result(program):
    controller, view, panel = program
    controller.set_weighting(1)                               # no window, no image: no crash
    controller.set_profile_scale("log-log")
    assert not controller.choose_colormap() and not controller.choose_fit_color()   # cancelled
    assert (controller.weighting, controller.profile_scale) == (1, "log-log")
    assert view._result_window is None


# -- hiding and showing the fit ---------------------------------------------------
def result_mouse(canvas, name, x, y, button=None):
    options = {} if button is None else {"button": button}
    canvas.callbacks.process(name, MouseEvent(name, canvas, x, y, **options))


def test_fit_parts_can_be_hidden_and_shown(loaded, monkeypatch, qtbot):
    import plotting
    from matplotlib.backend_tools import cursors
    controller, view, panel = loaded
    canvas = show_result(view, qtbot)
    results = controller.result_panel
    shown = []
    # (Before Matplotlib 3.5 the canvas has no set_cursor; the result panel
    # then uses this one rather than the toolbar's.)
    monkeypatch.setattr(canvas, "set_cursor", shown.append, raising=False)

    def parts():
        return dict((name, (ax, artists)) for name, ax, artists
                    in plotting.fit_artists(results.figure))

    assert tuple(sorted(parts())) == tuple(sorted(plotting.FIT_PARTS))
    assert len(parts()["center"][1]) == 2                     # the line and its band
    assert parts()["center"][1][0].get_linestyle() != "-"     # dotted (a custom dash pattern)

    def on_line(name):
        """A display point on the line of a part, away from the other parts."""
        ax, artists = parts()[name]
        points = artists[0].get_transform().transform(artists[0].get_xydata())
        return tuple(points[{"circle": 45, "fit": 110, "center": 0, "background": 110}[name]]
                     + {"center": (0, 12)}.get(name, (0, 0)))

    def on_legend(name):
        ax, artists = parts()[name]
        text = [t for t in ax.get_legend().get_texts() if t.get_text() == artists[0].get_label()]
        box = text[0].get_window_extent()
        return 0.5 * (box.x0 + box.x1), 0.5 * (box.y0 + box.y1)

    for index, name in enumerate(plotting.FIT_PARTS):
        ax, artists = parts()[name]
        assert all(artist.get_visible() for artist in artists)
        # Away from everything: no hand, and a click does nothing.
        result_mouse(canvas, "motion_notify_event", 3, 3)
        result_mouse(canvas, "button_press_event", 3, 3, 1)
        # The legend entry is a switch whether the part is visible or not.
        result_mouse(canvas, "motion_notify_event", *on_legend(name))
        assert shown[-1] == cursors.HAND and results.target_at(*on_legend(name)) == name
        result_mouse(canvas, "button_press_event", *(on_legend(name) + (1,)))
        assert not any(artist.get_visible() for artist in artists) and shown[-1] == cursors.HAND
        result_mouse(canvas, "button_press_event", *(on_legend(name) + (3,)))
        assert all(artist.get_visible() for artist in artists)
        canvas.draw()
        result_mouse(canvas, "motion_notify_event", 3, 3)
        # Near the line: a hand, and a click (either button) hides the part.
        x, y = on_line(name)
        result_mouse(canvas, "motion_notify_event", x + 2, y)
        assert shown[-1] == cursors.HAND and results.target_at(x + 2, y) == name
        result_mouse(canvas, "button_press_event", x + 2, y, 1 if index % 2 else 3)
        assert not any(artist.get_visible() for artist in artists) and name in results.hidden
        assert shown[-1] == cursors.POINTER                   # nothing left to click here
        assert results.target_at(x + 2, y) is None
        # The legend stays, and now shows the part again.
        canvas.draw()
        assert ax.get_legend().get_visible()
        result_mouse(canvas, "motion_notify_event", *on_legend(name))
        assert shown[-1] == cursors.HAND
        result_mouse(canvas, "button_press_event", *(on_legend(name) + (3 if index % 2 else 1,)))
        assert all(artist.get_visible() for artist in artists) and name not in results.hidden
        canvas.draw()

    # What is hidden stays hidden when the figure is redrawn.
    results.set_visible("background", False)
    results.set_visible("circle", False)
    view._scale_actions["linear-linear"].trigger()
    view._weighting_actions[1].trigger()
    assert not parts()["background"][1][0].get_visible() and not parts()["circle"][1][0].get_visible()
    assert parts()["fit"][1][0].get_visible()
    controller.analyze()
    assert results.hidden == {"background", "circle"}
    assert not parts()["background"][1][0].get_visible()
    with pytest.raises(ValueError):
        results.set_visible("data", False)

    # While a toolbar tool (zoom, pan) is active, a drag belongs to the tool,
    # but a click still hides or shows a part, and the hand still says so.
    results.set_visible("background", True)
    canvas.draw()
    toolbar = view._result_toolbar
    profile = results.figure.nanoperiod_axes[1]
    # (Matplotlib takes a motion for a drag until it has seen a release.)
    result_mouse(canvas, "button_release_event", 3, 3, 3)

    def on_fit():
        """A point on a flank of the Gaussian, well inside the plot, away from
        the line at the fitted k0 (Matplotlib before 3.5 hands over whole
        pixels, rounded down: a point at the edge of the plot, where the
        background may run, can fall outside it)."""
        line = parts()["fit"][1][0]
        box = profile.bbox
        inside = [(px, py) for px, py in line.get_transform().transform(line.get_xydata())
                  if box.x0 + 10 < px < box.x1 - 10 and box.y0 + 10 < py < box.y1 - 10]
        return inside[len(inside) // 4]

    for tool, cursor in ((toolbar.zoom, cursors.SELECT_REGION), (toolbar.pan, cursors.MOVE)):
        tool()
        x, y = on_fit()
        # A point on the profile, near the line but clear of every part
        # (events come in whole pixels: a few pixels to spare).
        box = profile.bbox
        clear = [(px, py) for px in np.linspace(box.x0 + 10, box.x1 - 10, 15)
                 for py in np.linspace(box.y0 + 10, box.y1 - 10, 15)
                 if all(results.target_at(px + i, py + j) is None
                        for i in (-3, 0, 3) for j in (-3, 0, 3))]
        away = min(clear, key=lambda point: np.hypot(point[0] - x, point[1] - y))
        result_mouse(canvas, "motion_notify_event", *away)
        result_mouse(canvas, "motion_notify_event", x, y)
        assert shown[-1] == cursors.HAND
        result_mouse(canvas, "motion_notify_event", *away)
        assert shown[-1] == cursor                            # the tool's own cursor again
        limits = profile.get_xlim(), profile.get_ylim()
        result_mouse(canvas, "button_press_event", x, y, 1)
        result_mouse(canvas, "button_release_event", x + 2, y - 2, 1)
        assert "fit" in results.hidden
        assert profile.get_xlim() == pytest.approx(limits[0], rel=0.02)   # (pan: hardly moved)
        x, y = on_legend("fit")
        result_mouse(canvas, "button_press_event", x, y, 3)
        result_mouse(canvas, "button_release_event", x, y, 3)
        assert "fit" not in results.hidden
        canvas.draw()
        # A drag from a line is the tool's: nothing is hidden.
        x, y = on_fit()
        result_mouse(canvas, "button_press_event", x, y, 1)
        result_mouse(canvas, "motion_notify_event", x + 30, y + 30, 1)
        result_mouse(canvas, "button_release_event", x + 30, y + 30, 1)
        assert "fit" not in results.hidden
        toolbar.home()
        tool()                                                # off again
        canvas.draw()


def test_circle_is_a_customizable_line_with_a_stroke(loaded):
    import plotting
    from matplotlib.colors import to_hex
    controller, view, panel = loaded
    view._analyze.click()
    figure = view._result_canvas.figure
    for name in ("Default", "Grayscale", "Viridis", "Inferno", "default", "gray_r"):
        controller.set_colormap(name)
        ax = figure.get_axes()[0]
        # Matplotlib's "Customize" dialog offers the labelled lines of the axes.
        lines = [line for line in ax.get_lines() if not line.get_label().startswith("_")]
        assert [line.get_label() for line in lines] == [u"Fitted $k_0$"]
        # Always the colour of the fit, with a translucent outline in the
        # background colour of the figure.
        assert to_hex(lines[0].get_color()) == plotting.SERIES_FIT
        (stroke,) = lines[0].get_path_effects()
        assert to_hex(stroke._gc["foreground"]) == plotting.PALETTES[controller.result_scheme]["surface"]
        assert stroke._gc["alpha"] == plotting.RING_STROKE_ALPHA and 0 < plotting.RING_STROKE_ALPHA < 1
        assert stroke._gc["linewidth"] == pytest.approx(
            lines[0].get_linewidth() + 2.0 * plotting.RING_STROKE_WIDTH)
        assert ax.get_xlim()[0] == pytest.approx(-ax.get_xlim()[1], rel=0.05)   # view unchanged
    figure.canvas.draw()                                      # the stroke can be rendered
    labels = [line.get_label() for line in figure.get_axes()[1].get_lines()
              if not line.get_label().startswith("_")]
    assert labels == [u"$k\\,I(k)$ profile", u"Fitted peak", u"Fitted $k_0$ ($\\pm\\sigma$)",
                      u"Background"]
    # The legend lists them with the background before the fitted k0.
    assert [t.get_text() for t in figure.get_axes()[1].get_legend().get_texts()] \
        == [labels[0], labels[1], labels[3], labels[2]]


def test_hints_replace_the_coordinates(loaded, qtbot):
    """Over something to click, the line of the toolbar says what a click
    does instead of the coordinates, whichever of the two writes last on a
    move; over the color bar it says what the wheel does; over the spectrum
    the coordinates stay, with the value and the wheel in the second line.
    Leaving the figure brings the coordinates back."""
    import plotting
    from gui_result_panel import COLOR_BAR_HINT, HIDE_HINTS, SHOW_HINTS, SPECTRUM_VALUE
    from matplotlib.backend_bases import LocationEvent
    controller, view, panel = loaded
    canvas = show_result(view, qtbot)
    results = controller.result_panel
    toolbar = view._result_toolbar
    label = toolbar.locLabel

    def middle(box):
        return 0.5 * (box.x0 + box.x1), 0.5 * (box.y0 + box.y1)

    def on_legend(name):
        ax, artists = [(ax, artists) for part, ax, artists in plotting.fit_artists(results.figure)
                       if part == name][0]
        text = [t for t in ax.get_legend().get_texts() if t.get_text() == artists[0].get_label()]
        return middle(text[0].get_window_extent())

    result_mouse(canvas, "motion_notify_event", *on_legend("fit"))
    assert label.text() == HIDE_HINTS["fit"]
    toolbar.set_message(u"x=1 y=2")             # Matplotlib after the panel: the hint stays
    assert label.text() == HIDE_HINTS["fit"]
    results.set_visible("fit", False)
    canvas.draw()
    result_mouse(canvas, "motion_notify_event", *on_legend("fit"))
    assert label.text() == SHOW_HINTS["fit"]
    results.set_visible("fit", True)
    canvas.draw()

    image, bar = results.figure.nanoperiod_spectrum
    result_mouse(canvas, "motion_notify_event", *middle(bar.ax.bbox))
    assert label.text() == COLOR_BAR_HINT
    x, y = image.axes.transData.transform((0.0, 0.0))
    event = MouseEvent("motion_notify_event", canvas, x + 7, y + 5)
    canvas.callbacks.process("motion_notify_event", event)
    lines = label.text().split(u"\n")
    assert len(lines) == 2 and lines[0].startswith(u"k = (")
    assert lines[1] == SPECTRUM_VALUE % image.get_cursor_data(event)
    assert lines[1].startswith(u"log₁₀ power = +") or lines[1].startswith(u"log₁₀ power = -")

    # (The legend of the profile lies on the profile: Matplotlib has written
    # its coordinates there, under the hint.)
    point = on_legend("background")
    result_mouse(canvas, "motion_notify_event", *point)
    assert label.text() == HIDE_HINTS["background"]
    profile = results.figure.nanoperiod_axes[1]
    coordinates = profile.format_coord(*profile.transData.inverted().transform(point))
    canvas.callbacks.process("figure_leave_event",
                             LocationEvent("figure_leave_event", canvas, 3, 3))
    assert label.text() == coordinates.rstrip()


def test_fit_model_choice(loaded, qtbot):
    """Gaussian fit or paracrystal model, in the Fitting menu below a
    separator; Ctrl+G takes the other one, and the fit is redone.  The
    texts name the model; the paracrystal model's gives L0 (+-SD) first."""
    from gui_qt import qt
    controller, view, panel = loaded
    show_result(view, qtbot)
    gaussian, window = controller.result, view._result_window
    assert controller.fit_model == gaussian.model == "gaussian"
    assert [key for key, action in view._model_actions.items() if action.isChecked()] \
        == ["gaussian"]
    window.activateWindow()
    control = qt.qt_enum("KeyboardModifier", "ControlModifier")
    qtbot.keyClick(window, qt.qt_enum("Key", "Key_G"), control)
    result = controller.result
    assert controller.fit_model == result.model == result.fit.model == "paracrystal"
    assert view._model_actions["paracrystal"].isChecked()
    assert view._model_actions["gaussian"].shortcut().toString() == "Ctrl+G"
    assert view._model_actions["paracrystal"].shortcut().isEmpty()
    assert result.profile is gaussian.profile and result.spacing_sd > gaussian.spacing_sd
    assert view._result_headline.text() == result.summary()
    assert view._status.text().startswith(u"Result: " + result.summary() + u", paracrystal "
                                          u"model fit to kI(k) at the primary peak")
    details = view._result_details.text()
    assert u"<b>Result:</b> Paracrystal model fitted to kI(k) at the primary peak: " \
        u"L\u2080 (\u00b1SD) = (" in details
    assert u"k\u2080 = 1/L\u2080, \u03c3 = SD/L\u2080\u00b2; fit uncertainty" in details
    # Kept for the next analysis.
    panel.set_roi(RotatedRect.from_bounds(40, 30, 380, 270))
    assert controller.analyze().model == "paracrystal"
    qtbot.keyClick(window, qt.qt_enum("Key", "Key_G"), control)
    assert controller.fit_model == controller.result.model == "gaussian"
    assert view._model_actions["paracrystal"].shortcut().toString() == "Ctrl+G"
    assert u"Gaussian fitted to kI(k)" in view._result_details.text()
    with pytest.raises(ValueError):
        controller.set_fit_model("lorentzian")


def test_menu_entries_tell_what_they_do_in_the_toolbar(loaded, qtbot):
    """Every entry of the result window's menus has a hint, shown in the line
    of the toolbar while it is highlighted, over the coordinates and over a
    hint of the plots; leaving the menu brings back what was there."""
    controller, view, panel = loaded
    show_result(view, qtbot)
    toolbar = view._result_toolbar
    label = toolbar.locLabel
    toolbar.show_hint(u"plot hint")
    menus = view._result_menus
    seen = []
    for menu in menus:
        for action in menu.actions():
            if action.isSeparator():
                continue
            action.hover()
            assert label.text() not in (u"plot hint", u""), action.text()
            seen.append(label.text())
        menu.aboutToHide.emit()
        assert label.text() == u"plot hint"
    assert len(seen) == len(set(seen)) == 27      # one hint each, all different
    toolbar.show_hint(None)
    assert label.text() == toolbar._coordinates


def test_toolbar_line_cut_short_rather_than_hidden(loaded, qtbot):
    """A text too long for the toolbar's line is cut short at the end of each
    line; the line never goes into the toolbar's overflow menu, and a short
    text after it shows whole at once."""
    controller, view, panel = loaded
    show_result(view, qtbot)
    window, toolbar = view._result_window, view._result_toolbar
    window.resize(window.minimumWidth(), window.height())
    qtbot.waitUntil(lambda: window.width() == window.minimumWidth())
    label = toolbar.locLabel
    long_text = u"k = 0.00123 " + u"x" * 300 + u"\nsecond " + u"y" * 300
    toolbar.set_message(long_text)
    qtbot.wait(50)
    assert label.isVisible() and label.text() == long_text
    shown = label.shown_text().split(u"\n")
    # (Qt writes the ellipsis as three full stops in a font without it.)
    assert len(shown) == 2 and all(line.endswith((u"\u2026", u"...")) for line in shown)
    assert shown[0].startswith(u"k = 0.00123 x") and shown[1].startswith(u"second y")
    toolbar.set_message(u"short")
    qtbot.wait(50)
    assert label.isVisible() and label.shown_text() == u"short"


def test_data_legend_entry_is_not_a_switch(loaded):
    controller, view, panel = loaded
    view._analyze.click()
    results, canvas = controller.result_panel, view._result_canvas
    canvas.draw()
    legend = results.figure.get_axes()[1].get_legend()
    box = legend.get_texts()[0].get_window_extent()           # "Azimuthal average"
    assert results.target_at(0.5 * (box.x0 + box.x1), 0.5 * (box.y0 + box.y1)) is None


# -- results in pixels ------------------------------------------------------------
def test_result_physical_unit_option(loaded):
    controller, view, panel = loaded
    assert controller.result_physical_unit
    view._analyze.click()
    option, figure = view._result_physical, view._result_canvas.figure
    assert option.isCheckable() and option.isChecked() and option.isEnabled()
    calibrated = controller.result
    assert " nm" in view._result_headline.text() and "nm$^{-1}$" in figure.get_axes()[1].get_xlabel()

    option.trigger()                                          # as the user would
    assert not controller.result_physical_unit and not option.isChecked()
    assert controller.result is calibrated                    # the result itself keeps its pixel size
    in_pixels = calibrated.with_pixel_size(None)
    assert in_pixels.spacing == pytest.approx(calibrated.spacing / NM_PER_PIXEL)
    assert view._result_headline.text() == in_pixels.summary()
    assert " px" in view._result_headline.text() and " nm" not in view._result_headline.text()
    assert "px$^{-1}$" in figure.get_axes()[1].get_xlabel()
    assert "px$^{-1}$" in figure.get_axes()[0].get_xlabel()
    assert view._status.text().startswith(u"Result: " + in_pixels.summary()
                                          + u", Gaussian fit to kI(k) at the primary peak, with ")
    # The choice holds for other options and for the next analysis ...
    view._weighting_actions[1].trigger()
    assert " px" in view._result_headline.text() and controller.result.is_calibrated
    controller.analyze()
    assert " px" in view._result_headline.text() and not option.isChecked()
    # ... and is independent of the checkbox of the main window.
    assert view._physical.isChecked() and " nm" in view._roi.text()
    option.trigger()
    assert controller.result_physical_unit and " nm" in view._result_headline.text()
    assert calibrated.with_pixel_size(calibrated.nm_per_pixel) is calibrated


def test_scalebar_of_the_main_window(loaded, qtbot, tmp_path):
    """A round length that fits in the room under Analyze, right-aligned,
    in a physical unit with "Physical unit", else in pixels, as for an
    uncalibrated image; it follows the zoom."""
    controller, view, panel = loaded
    bar = view._bar

    def shown():
        panel.canvas.draw()
        qtbot.wait(10)
        return bar.text(), bar.length()

    def box(widget):
        corner = widget.mapTo(view.window, widget.rect().topLeft())
        return corner.x(), corner.y(), corner.x() + widget.width(), corner.y() + widget.height()

    text, length = shown()
    number, unit = text.split()
    assert number[0] in "12345" and set(number[1:]) <= set("0") and unit != "px"
    room = view.scalebar_room()
    assert 0 < length <= room and room == view._analyze.width()
    # It stands for its text: the length in image pixels times the pixel size,
    # the longest that fits.
    scale = panel.screen_scale()
    size = dict(units.SCALEBAR_UNITS)[unit]
    assert length / scale * controller.calibration.nm_per_pixel == pytest.approx(int(number) * size)
    assert units.scalebar_length(room / scale * controller.calibration.nm_per_pixel)[0] == text
    # In pixels with "Physical unit" off.
    controller.set_physical_unit(False)
    pixels = shown()
    assert pixels[0].endswith(" px") and pixels[0] == units.scalebar_length(
        room / panel.screen_scale(), (("px", 1.0),))[0]
    controller.set_physical_unit(True)
    assert shown() == (text, length)
    # Beside the measuring line, which is under Scalebar and Original; at the right
    # of the window, as Analyze is.
    assert box(view._line)[0] == box(view._scalebar)[0] == box(view._original)[0]
    assert box(bar)[1] == box(view._line)[1] and box(bar)[2] == box(view._analyze)[2]
    assert box(view._status)[2] == box(bar)[2]                # (the status line goes on below)
    # Zoomed in: shorter in the image, so another length or number.
    controller.zoom(RotatedRect.from_bounds(20, 20, 140, 110))
    zoomed = shown()
    assert zoomed != (text, length) and 0 < zoomed[1] <= room
    controller.zoom(None)
    assert shown() == (text, length)
    # Uncalibrated: pixels.
    micro = synthetic.to_uint8(synthetic.ring_texture((300, 420), 0.08, 0.008, seed=4))
    path = str(tmp_path / "bare.tif")
    synthetic.save_tiff(path, micro)
    assert controller.open_image(path) and not controller.calibration.is_calibrated
    text, length = shown()
    assert text.endswith(" px")
    assert length == pytest.approx(float(text.split()[0]) * panel.screen_scale())


def test_result_physical_unit_needs_a_calibration(program, tmp_path):
    controller, view, panel = program
    micro = synthetic.to_uint8(synthetic.ring_texture((300, 420), 0.08, 0.008, seed=4))
    path = str(tmp_path / "bare.tif")
    synthetic.save_tiff(path, micro)
    assert controller.open_image(path) and not controller.calibration.is_calibrated
    assert controller.analyze() is not None
    assert not view._result_physical.isEnabled() and not view._result_physical.isChecked()
    assert " px" in view._result_headline.text()
    assert controller.result_physical_unit                    # the wish is kept for calibrated images


# -- the frame of the region --------------------------------------------------------
def frame_on_screen(panel):
    """Corners of the frame as drawn, in display pixels: (x0, y0, x1, y1)."""
    points = panel.ax.transData.transform(panel._roi_outline.get_xy()[:4])
    return (points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max())


def test_frame_lies_on_the_outermost_pixels(loaded, qtbot):
    import gui_image_panel
    controller, view, panel = loaded
    assert (gui_image_panel.HOT_WIDTH, gui_image_panel.HOT_BORDER_WIDTH) == (2, 4)
    for size in ((900, 760), (1200, 600), (640, 820), (1041, 861)):
        view.window.resize(*size)
        qtbot.wait(30)
        panel.canvas.draw()
        box = panel.figure.bbox
        # The picture has as many pixels as the widget (no column is lost to rounding).
        ratio = pixel_ratio(panel.canvas)
        assert (int(box.width), int(box.height)) == (round(panel.canvas.width() * ratio),
                                                     round(panel.canvas.height() * ratio))
        # Where the image is painted: from the rounded lower corner, its size
        # rounded up to whole pixels.
        image = panel.ax.transData.transform([(0, 0), (MICRO_SHAPE[1], MICRO_SHAPE[0])])
        low = np.floor(image.min(axis=0) + 0.5)
        high = low + np.ceil(image.max(axis=0) - image.min(axis=0) - 1e-6)
        # Quiet: the line runs through the first and the last screen pixel of the
        # region (here the whole image), wherever that is: no margin on any side.
        buffer = np.asarray(panel.canvas.buffer_rgba())[:, :, :3].astype(int)
        shown = np.argwhere((buffer != (46, 46, 46)).any(axis=2))       # not the surround
        assert tuple(shown.min(axis=0)[::-1]) == (low[0], buffer.shape[0] - high[1])
        assert tuple(shown.max(axis=0)[::-1] + 1) == (high[0], buffer.shape[0] - low[1])
        half = 0.5 * panel._line_unit()         # half a pixel at 100 % scaling
        assert frame_on_screen(panel) == pytest.approx(
            (low[0] + half, low[1] + half, high[0] - half, high[1] - half))
        assert min(low) == 0 and (high[0] == int(box.width) or high[1] == int(box.height))
        # Bold: 2 px of orange inside 4 px of dark, centred half a pixel farther
        # out, so that the inner orange pixel is the pixel of the quiet frame.
        mouse(panel, "motion_notify_event", MICRO_SHAPE[1] / 2.0, 0.2)
        pixel = panel._line_unit() * 72.0 / panel.figure.dpi
        assert panel._roi_outline.get_linewidth() == pytest.approx(2 * pixel)
        assert panel._roi_border.get_linewidth() == pytest.approx(4 * pixel)
        assert frame_on_screen(panel) == pytest.approx((low[0], low[1], high[0], high[1]))
        mouse(panel, "motion_notify_event", MICRO_SHAPE[1] / 2.0, MICRO_SHAPE[0] / 2.0)

    # What is actually painted, pixel by pixel (the surround is #2e2e2e).
    def painted(hot):
        if hot:
            mouse(panel, "motion_notify_event", MICRO_SHAPE[1] / 2.0, 0.2)
        else:
            mouse(panel, "motion_notify_event", MICRO_SHAPE[1] / 2.0, MICRO_SHAPE[0] / 2.0)
        panel.canvas.draw()
        return np.asarray(panel.canvas.buffer_rgba())[:, :, :3].astype(int)

    def kind(value):
        value = tuple(value)
        return {(255, 176, 0): "orange", (16, 16, 16): "dark", (46, 46, 46): "surround",
                (255, 255, 255): "frame", (0, 0, 0): "frame"}.get(value, "image")

    view.window.resize(1200, 600)                              # the image touches top and bottom
    qtbot.wait(30)
    quiet = painted(False)
    rows, columns = quiet.shape[:2]
    image = panel.ax.transData.transform([(0, 0), (MICRO_SHAPE[1], MICRO_SHAPE[0])])
    left, right = int(np.floor(image[:, 0].min() + 0.5)), int(np.floor(image[:, 0].max() + 0.5))
    row, column = rows // 3, columns // 2 + 20
    # Top and bottom: the very first and last row of the picture, nothing beyond.
    # (Of three neighbouring columns: a boundary between a black and a white
    # dash may fall on a pixel, which is then grey.)
    for edge, inside in ((0, 1), (-1, -2)):
        assert any(kind(quiet[edge, c]) == "frame" and kind(quiet[inside, c]) == "image"
                   for c in range(column, column + 3)), edge
    # Left and right: the first and last column of the image, the surround next
    # to it.  (Of three neighbouring rows, for the same reason.)
    assert any([kind(v) for v in quiet[r, left - 1:left + 2]] == ["surround", "frame", "image"]
               for r in range(row, row + 3))
    assert any([kind(v) for v in quiet[r, right - 2:right + 1]] == ["image", "frame", "surround"]
               for r in range(row, row + 3))
    hot = painted(True)
    assert [kind(v) for v in hot[row, left - 2:left + 3]] == ["dark", "orange", "orange", "dark", "image"]
    assert [kind(v) for v in hot[row, right - 3:right + 2]] == ["image", "dark", "orange", "orange", "dark"]
    # At the border of the canvas one orange and one dark pixel remain in view.
    assert [kind(v) for v in hot[:3, column]] == ["orange", "dark", "image"]
    assert [kind(v) for v in hot[-3:, column]] == ["image", "dark", "orange"]

    # A rotated region: half a screen pixel inside all round, and still a rectangle.
    mouse(panel, "motion_notify_event", MICRO_SHAPE[1] / 2.0, MICRO_SHAPE[0] / 2.0)
    tilted = panel.set_roi(RotatedRect(200, 150, 160, 100, 30.0))
    corners = panel.ax.transData.transform(panel._roi_outline.get_xy()[:4])
    scale = abs(np.diff(panel.ax.transData.transform([(0, 0), (1, 0)])[:, 0])[0])
    sides = np.hypot(*(np.roll(corners, -1, axis=0) - corners).T)
    # (x and y may differ in scale by less than a screen pixel over the image,
    # see ImagePanel._fit_view: a few hundredths of a pixel here.)
    assert sides == pytest.approx([160 * scale - 1, 100 * scale - 1] * 2, abs=0.1)


def test_hand_cursor_survives_the_redraw_after_a_click(loaded, qtbot):
    """Matplotlib resets the cursor when it redraws; the hand must come back."""
    from gui_qt import qt
    controller, view, panel = loaded
    canvas = show_result(view, qtbot)
    results = controller.result_panel
    hand = qt.qt_enum("CursorShape", "PointingHandCursor")
    legend = results.figure.get_axes()[1].get_legend()
    assert legend.get_texts()[2].get_text() == "Background"
    box = legend.get_texts()[2].get_window_extent()
    x, y = 0.5 * (box.x0 + box.x1), 0.5 * (box.y0 + box.y1)
    result_mouse(canvas, "motion_notify_event", x, y)
    assert canvas.cursor().shape() == hand
    for visible in (False, True, False):
        result_mouse(canvas, "button_press_event", x, y, 1)
        controller.backend.process_events()                   # pending redraws, if any
        assert ("background" in results.hidden) == (not visible)
        assert canvas.cursor().shape() == hand                # still a hand, without moving
    # Also after a redraw from elsewhere, as soon as the mouse moves again.
    view._scale_actions["log-log"].trigger()
    controller.backend.process_events()
    canvas.draw()
    box = results.figure.get_axes()[1].get_legend().get_texts()[3].get_window_extent()
    x, y = 0.5 * (box.x0 + box.x1), 0.5 * (box.y0 + box.y1)
    result_mouse(canvas, "motion_notify_event", x, y)
    assert canvas.cursor().shape() == hand


# -- the Theme menu: colour map dialog and colour of the fit ----------------------
def answer(view, action):
    """Let *action(dialog)* answer the next modal dialogs instead of a user;
    it returns True to accept.  The dialogs seen are collected."""
    seen = []

    def run(dialog):
        seen.append(dialog)
        accepted = bool(action(dialog))
        (dialog.accept if accepted else dialog.reject)()
        return accepted

    view._exec_dialog = run
    return seen


def test_colormap_names_and_colors():
    import plotting
    names = plotting.colormap_names()
    assert names[:5] == ["Default", "Grayscale", "Viridis", "Inferno", None]
    rest = names[5:]
    assert None not in rest and len(rest) == len(set(rest)) > 50
    # The colour maps as they are, those of the presets among them.
    for name in ("viridis", "inferno", "gray", "gray_r", "plasma", "default", "default_dark"):
        assert name in rest
    # The reverses of our own ramps are not listed, but can be given by name.
    assert "default_r" not in rest and "default_dark_r" not in rest
    assert rest == sorted(rest, key=lambda name: (name.lower(), name))
    assert all(plotting.colormap_exists(name) for name in names if name)
    for name in ("Default", "default", "grayscale", "plasma", "magma_r"):
        colors = plotting.colormap_colors(name)
        assert colors.shape == (256, 3) and colors.dtype == np.uint8

    def ends(name, scheme="light"):
        colors = plotting.colormap_colors(name, 2, scheme)
        return tuple(colors[0]), tuple(colors[-1])

    # Presets: little power close to the background, much power dark on a
    # light figure and bright on a dark one.
    assert ends("Grayscale") == ((255, 255, 255), (0, 0, 0))
    assert ends("Grayscale", "dark") == ((0, 0, 0), (255, 255, 255))
    assert ends("Viridis") == ends("viridis_r") and ends("Viridis", "dark") == ends("viridis")
    assert ends("Inferno") == ends("inferno_r") and ends("Inferno", "dark") == ends("inferno")
    assert ends("Default") == ((255, 255, 255), (8, 42, 92))
    assert ends("Default", "dark") == ((46, 46, 46), (204, 227, 253))
    # Small initials: as they are, in either scheme; "_r" is the exact reverse.
    assert ends("grayscale", "dark") == ends("grayscale") == ((0, 0, 0), (255, 255, 255))
    assert ends("default", "dark") == ends("default") == ends("Default")
    assert ends("default_r") == ends("default")[::-1]
    assert ends("default_dark") == ends("Default", "dark")
    assert ends("default_dark_r") == ends("default_dark")[::-1]
    assert not plotting.colormap_exists("VIRIDIS") and not plotting.colormap_exists("Plasma")


def test_colormap_dialog(loaded):
    import plotting
    from gui_qt import _ColormapDialog, qt
    controller, view, panel = loaded
    view._analyze.click()
    figure = view._result_canvas.figure
    controller.set_colormap("Inferno")

    def look(dialog):
        assert isinstance(dialog, _ColormapDialog) and dialog.parent() is view._result_window
        rows = [dialog.list.item(i).text() for i in range(dialog.list.count())]
        assert rows[:6] == ["Default", "Grayscale", "Viridis", "Inferno", "---", rows[5]]
        assert rows[5:] == plotting.colormap_names()[5:]
        assert dialog.list.currentItem().text() == "Inferno" and dialog.chosen() == "Inferno"
        # The lower-case colour maps are listed too (as they are).
        assert "inferno" in rows[5:] and "viridis" in rows[5:]
        assert (dialog.ok.text(), dialog.cancel.text()) == ("&OK", "&Cancel")
        assert dialog.ok.isDefault() and not dialog.cancel.isDefault()
        # The bar shows the selected colour map, its high end at the top.
        dialog.resize(360, 460)
        dialog.list.setCurrentRow(rows.index("plasma"))
        picture = dialog.bar.grab().toImage()
        top, bottom = picture.pixelColor(30, 3), picture.pixelColor(30, picture.height() - 4)
        colors = plotting.colormap_colors("plasma").tolist()    # (plain numbers: uint8 wraps)
        high, low = colors[-1], colors[0]
        assert (top.red(), top.green(), top.blue()) == pytest.approx(tuple(high), abs=6)
        assert (bottom.red(), bottom.green(), bottom.blue()) == pytest.approx(tuple(low), abs=6)
        return True

    seen = answer(view, look)
    view._colormap_actions[None].trigger()                    # "Other..."
    assert len(seen) == 1 and controller.colormap == "plasma"
    assert figure.get_axes()[0].images[0].get_cmap().name == "plasma"
    assert view._colormap_actions[None].isChecked()           # not one of the four: "Other..."

    # The separator stands for the default colour map.
    def separator(dialog):
        assert dialog.chosen() == "plasma"                    # opens on the current one
        dialog.list.setCurrentRow(4)
        assert dialog.list.currentItem().text() == "---" and dialog.chosen() == "Default"
        return True

    answer(view, separator)
    assert controller.choose_colormap() and controller.colormap == "Default"
    assert view._colormap_actions["Default"].isChecked()

    # One of the first four chosen in the dialog marks its own menu entry.
    answer(view, lambda dialog: dialog.list.setCurrentRow(1) or True)
    view._colormap_actions[None].trigger()
    assert controller.colormap == "Grayscale" and view._colormap_actions["Grayscale"].isChecked()

    # Cancel (or Esc): nothing changes, and the mark returns to where it was.
    answer(view, lambda dialog: dialog.list.setCurrentRow(9) and False)
    view._colormap_actions[None].trigger()
    assert controller.colormap == "Grayscale" and view._colormap_actions["Grayscale"].isChecked()
    assert not view._colormap_actions[None].isChecked()

    # A double click on a name is the same as selecting it and pressing OK.
    dialog = _ColormapDialog(view._result_window, plotting.colormap_names(), "Default",
                             plotting.colormap_colors)
    dialog.list.setCurrentRow(2)
    dialog.list.itemDoubleClicked.emit(dialog.list.item(2))
    assert qt.dialog_accepted(dialog)
    assert dialog.chosen() == "Viridis"
    dialog.deleteLater()


def test_fit_color(loaded):
    import plotting
    from matplotlib.colors import to_hex
    from gui_controller import FIT_COLOR_TIP
    from gui_qt import QtGui, QtWidgets
    controller, view, panel = loaded
    assert controller.fit_color == plotting.SERIES_FIT
    view._analyze.click()
    figure = view._result_canvas.figure

    def colors():
        found = [to_hex(artists[0].get_color()) for name, ax, artists
                 in plotting.fit_artists(figure)]
        band = [artists[1] for name, ax, artists in plotting.fit_artists(figure)
                if name == "center"][0]
        return set(found + [to_hex(band.get_facecolor())])

    assert colors() == {plotting.SERIES_FIT}

    def pick(dialog):
        assert isinstance(dialog, QtWidgets.QColorDialog)
        assert dialog.windowTitle() == "Fitted Line Color"
        assert to_hex(dialog.currentColor().name()) == plotting.SERIES_FIT
        # The hint about the toolbar's dialog is part of the colour chooser.
        assert FIT_COLOR_TIP in [label.text() for label in dialog.findChildren(QtWidgets.QLabel)]
        alpha = getattr(QtWidgets.QColorDialog, "ColorDialogOption", QtWidgets.QColorDialog)
        assert not dialog.testOption(alpha.ShowAlphaChannel)
        dialog.setCurrentColor(QtGui.QColor("#3366cc"))
        return True

    seen = answer(view, pick)
    view._fit_color_action.trigger()                          # "Fitted Line..."
    assert len(seen) == 1 and controller.fit_color == "#3366cc"
    assert colors() == {"#3366cc"}                            # circle, fitted peak, centre, band, background
    assert to_hex(figure.get_axes()[1].get_lines()[0].get_color()) == plotting.SERIES_DATA

    # The colour holds for other options and for the next analysis.
    view._scale_actions["log-log"].trigger()
    controller.analyze()
    assert colors() == {"#3366cc"}
    # Cancelled: unchanged.
    answer(view, lambda dialog: False)
    assert not controller.choose_fit_color() and controller.fit_color == "#3366cc"
    # Any Matplotlib colour can be set by program; transparency is dropped.
    controller.set_fit_color((0.0, 0.5, 0.0, 0.3))
    assert controller.fit_color == "#008000" and colors() == {"#008000"}
    with pytest.raises(ValueError):
        controller.set_fit_color("no such colour")


def test_dark_and_light_result_figure(loaded, tmp_path):
    """Theme > Light / Dark recolor the result figure only; the mark starts at
    the program's own dark mode."""
    import plotting
    from matplotlib.colors import to_hex
    from PIL import Image
    controller, view, panel = loaded
    start = "dark" if controller.backend.dark_mode() else "light"
    assert controller.result_scheme == start
    view._analyze.click()
    figure = view._result_canvas.figure
    # Light and Dark come first, then a separator, then the colour maps.
    from gui_base import LABELS
    theme = [menu for menu in view._result_menus if menu.title() == LABELS["menu_theme"]][0]
    entries = theme.actions()
    assert [entry.text() for entry in entries[:2]] == [u"&Light", u"D&ark"]
    assert entries[:2] == [view._scheme_actions["light"], view._scheme_actions["dark"]]
    assert entries[2].isSeparator()
    assert entries[3] is view._colormap_actions["Default"]
    assert view._scheme_actions[start].isChecked()

    def looks(scheme):
        colors = plotting.PALETTES[scheme]
        spectrum, profile = figure.nanoperiod_axes
        assert to_hex(figure.get_facecolor()) == colors["surface"]
        assert to_hex(profile.get_facecolor()) == colors["surface"]
        assert to_hex(profile.nanoperiod_title.get_color()) == colors["ink"]
        assert to_hex(profile.xaxis.label.get_color()) == colors["ink_secondary"]
        assert to_hex(profile.get_lines()[0].get_color()) == colors["data"]
        assert to_hex(figure.nanoperiod_heading.get_color()) == colors["ink"]
        # The Default preset: the light ramp, or the dark one from the surface.
        image = figure.nanoperiod_spectrum[0]
        assert image.get_cmap().name == ("default_dark" if scheme == "dark" else "default")

    view._scheme_actions["dark"].trigger()
    assert controller.result_scheme == "dark" and view._scheme_actions["dark"].isChecked()
    looks("dark")
    # The fit keeps the user's colour; hidden entries are faint in this scheme too.
    assert to_hex(plotting.fit_artists(figure)[1][2][0].get_color()) == controller.fit_color
    controller.result_panel.set_visible("background", False)
    texts = dict((text.get_text(), to_hex(text.get_color()))
                 for text in figure.nanoperiod_axes[1].get_legend().get_texts())
    assert texts["Background"] == plotting.PALETTES["dark"]["ink_hidden"]
    controller.result_panel.set_visible("background", True)
    # The scheme holds for other options and the next analysis.
    view._scale_actions["log-log"].trigger()
    controller.analyze()
    looks("dark")
    # The presets follow the scheme; colour maps as they are do not.
    controller.set_colormap("Viridis")
    assert figure.nanoperiod_spectrum[0].get_cmap().name == "viridis"
    controller.set_colormap("viridis_r")
    assert figure.nanoperiod_spectrum[0].get_cmap().name == "viridis_r"
    view._scheme_actions["light"].trigger()
    assert figure.nanoperiod_spectrum[0].get_cmap().name == "viridis_r"
    controller.set_colormap("Viridis")
    assert figure.nanoperiod_spectrum[0].get_cmap().name == "viridis_r"
    controller.set_colormap("Default")
    looks("light")
    # Saved plots have a transparent background in either scheme.
    for scheme in ("light", "dark"):
        controller.set_result_scheme(scheme)
        path = str(tmp_path / (scheme + ".png"))
        plotting.save_plot(figure, "profile", path, dpi=50)
        assert Image.open(path).convert("RGBA").getpixel((0, 0))[3] == 0
    # The main window is not affected.
    assert to_hex(panel.figure.get_facecolor()) == "#2e2e2e"
    with pytest.raises(ValueError):
        controller.set_result_scheme("sepia")


def test_dark_mode_follows_the_toolkit(loaded):
    from gui_qt import QtCore, QtGui
    controller, view, panel = loaded
    hints = QtGui.QGuiApplication.styleHints()
    if not hasattr(hints, "setColorScheme"):
        pytest.skip("Qt cannot choose its color scheme before 6.8")
    before = hints.colorScheme()
    try:
        hints.setColorScheme(QtCore.Qt.ColorScheme.Dark)
        if hints.colorScheme() != QtCore.Qt.ColorScheme.Dark:
            pytest.skip("this platform ignores the requested color scheme")
        assert controller.backend.dark_mode()
        hints.setColorScheme(QtCore.Qt.ColorScheme.Light)
        assert not controller.backend.dark_mode()
    finally:
        hints.setColorScheme(before)


def _settle_events(application):
    for _ in range(5):
        application.processEvents()


def test_ui_mode_followed_while_running(loaded):
    """A new UI mode (here a dark palette, as the off-screen platform has no
    color scheme to change): the read-only path box takes the new window
    color, Fusion's frames get lighter class palettes (only with Fusion and
    dark), the toolbar's icons are colored anew, and the plots follow unless
    their scheme was chosen."""
    import gui_qt
    from gui_qt import QtGui, QtWidgets, qt
    controller, view, panel = loaded
    application = QtWidgets.QApplication.instance()
    window_role = qt.enum(QtGui.QPalette, "ColorRole", "Window")
    base_role = qt.enum(QtGui.QPalette, "ColorRole", "Base")
    light = QtGui.QPalette(QtWidgets.QApplication.palette())
    fusion = qt.style_name(application.style()) == "fusion"
    view._analyze.click()
    toolbar = view._result_toolbar
    home = [action for action in toolbar.actions() if action.text() == "Home"][0]

    def icon_lightness():
        image = home.icon().pixmap(24, 24).toImage()
        opaque = [image.pixelColor(x, y).lightness() for x in range(24) for y in range(24)
                  if image.pixelColor(x, y).alpha() > 200]
        return max(opaque)

    def line_edit_window():
        return QtWidgets.QApplication.palette(view._path).color(window_role).name()

    assert controller.result_scheme == "light" and controller.result_scheme_follows_ui
    assert view._path.palette().color(base_role) == light.color(window_role)
    before = (home.icon().cacheKey(), icon_lightness())
    try:
        application.setPalette(gui_qt.ui_palette(True, application.style()))
        _settle_events(application)
        assert controller.backend.dark_mode()
        assert view._path.palette().color(base_role).name() == "#1e1e1e"
        assert line_edit_window() == (gui_qt.FUSION_FRAME_WINDOW if fusion else "#1e1e1e")
        assert home.icon().cacheKey() != before[0] and icon_lightness() > 200   # light icons
        assert controller.result_scheme == "dark"
        assert view._result_canvas.figure.get_facecolor()[0] < 0.5

        # Chosen in the menu: the plots no longer follow.
        view._scheme_actions["dark"].trigger()
        assert not controller.result_scheme_follows_ui
        application.setPalette(light)
        _settle_events(application)
        assert not controller.backend.dark_mode()
        assert view._path.palette().color(base_role) == light.color(window_role)
        assert line_edit_window() == light.color(window_role).name()   # class palettes back
        assert icon_lightness() < 60                                   # dark icons again
        assert controller.result_scheme == "dark"
    finally:
        application.setPalette(light)
        _settle_events(application)


def test_set_ui_mode(loaded, monkeypatch):
    """--ui-mode: Qt is asked for the color scheme; where that does not make
    the windows dark (here: the off-screen platform), Fusion with the
    program's own palette, unless the user chose a style that cannot draw
    with a palette (QT_STYLE_OVERRIDE): then nothing changes and the reason
    is returned.  None (the system's) turns a light-only style of Qt's
    choosing into Fusion if the palette is dark, keeping that palette."""
    import gui_qt
    from gui_qt import QtGui, QtWidgets, qt
    if not qt.follows_system_live:
        pytest.skip("Qt 5 settles the mode at the start (test_qt5_fixes_the_ui_mode_...)")
    controller, view, panel = loaded
    backend = controller.backend
    application = QtWidgets.QApplication.instance()
    style = qt.style_name(application.style())
    palette = QtGui.QPalette(QtWidgets.QApplication.palette())
    dark = gui_qt.ui_palette(True, application.style())
    vista = "windowsvista" in [name.lower() for name in QtWidgets.QStyleFactory.keys()]

    def restore():
        application.setStyle(style)
        application.setPalette(palette)
        _settle_events(application)

    monkeypatch.delenv("QT_STYLE_OVERRIDE", raising=False)
    try:
        assert backend.set_ui_mode(None) is None
        assert qt.style_name(application.style()) == style and not backend.dark_mode()
        assert backend.set_ui_mode("dark") is None and backend.dark_mode()
        assert backend.set_ui_mode("light") is None and not backend.dark_mode()
        assert backend.ui_mode == "light"
        restore()
        if vista:
            # A style the user chose that cannot draw dark: kept, and why not.
            application.setStyle("windowsvista")
            monkeypatch.setenv("QT_STYLE_OVERRIDE", "windowsvista")
            problem = backend.set_ui_mode("dark")
            assert problem == "not possible with the windowsvista style"
            assert qt.style_name(application.style()) == "windowsvista"
            assert not backend.dark_mode()
            # ... but one that draws with a palette gets the dark palette.
            application.setStyle("windows")
            monkeypatch.setenv("QT_STYLE_OVERRIDE", "windows")
            assert backend.set_ui_mode("dark") is None
            assert qt.style_name(application.style()) == "windows" and backend.dark_mode()
            restore()
            # Following the system, which is dark, with Qt's light-only style:
            # Fusion, with the system's (dark) palette kept.
            monkeypatch.delenv("QT_STYLE_OVERRIDE")
            application.setStyle("windowsvista")
            application.setPalette(dark)
            assert backend.set_ui_mode(None) is None
            assert qt.style_name(application.style()) == "fusion" and backend.dark_mode()
            assert QtWidgets.QApplication.palette().color(
                qt.enum(QtGui.QPalette, "ColorRole", "Window")).name() == "#1e1e1e"
            restore()
            # ... but not if the user chose it.
            monkeypatch.setenv("QT_STYLE_OVERRIDE", "windowsvista")
            application.setStyle("windowsvista")
            application.setPalette(dark)
            assert backend.set_ui_mode(None) is None
            assert qt.style_name(application.style()) == "windowsvista"
    finally:
        backend.ui_mode = None
        restore()


def test_toolkit_without_ui_modes_says_so():
    import gui_base
    assert gui_base.Backend().set_ui_mode(None) is None
    assert gui_base.Backend().set_ui_mode("dark") == "not supported with this toolkit"


def test_qt5_fixes_the_ui_mode_with_the_own_palette(loaded, monkeypatch):
    """Where the windows cannot follow the system live (Qt 5), the mode is
    settled at the start: dark (asked for, or the system's dark palette) is
    always the program's own palette with Fusion, whose disabled texts can
    be read; light leaves Qt's palette.  The palette is then set explicitly."""
    import gui_qt
    from gui_qt import QtGui, QtWidgets, qt
    controller, view, panel = loaded
    backend = controller.backend
    application = QtWidgets.QApplication.instance()
    style = qt.style_name(application.style())
    palette = QtGui.QPalette(QtWidgets.QApplication.palette())
    roles = dict((name, qt.enum(QtGui.QPalette, "ColorRole", name))
                 for name in ("Window", "ButtonText"))
    disabled = qt.enum(QtGui.QPalette, "ColorGroup", "Disabled")
    # A dark palette as Qt 5 makes it with darkmode=2: no care for disabled texts.
    qt5_dark = QtGui.QPalette(QtGui.QColor("#202020"))
    monkeypatch.setattr(qt, "follows_system_live", False)
    monkeypatch.delenv("QT_STYLE_OVERRIDE", raising=False)

    def window():
        return QtWidgets.QApplication.palette().color(roles["Window"]).name()

    try:
        for mode, start in ((None, qt5_dark), ("dark", palette), ("dark", qt5_dark)):
            application.setPalette(start)
            assert backend.set_ui_mode(mode) is None
            assert window() == "#1e1e1e" and qt.style_name(application.style()) == "fusion"
            assert QtWidgets.QApplication.palette().color(disabled, roles["ButtonText"]).name() \
                == gui_qt.DARK_DISABLED["ButtonText"]
            application.setStyle(style)
        for mode in (None, "light"):                # light: Qt's palette as it is
            application.setPalette(palette)
            assert backend.set_ui_mode(mode) is None
            assert window() == palette.color(roles["Window"]).name()
            assert qt.style_name(application.style()) == style
    finally:
        backend.ui_mode = None
        application.setStyle(style)
        application.setPalette(palette)
        _settle_events(application)


def test_light_only_style_turns_fusion_when_the_system_turns_dark(loaded, monkeypatch):
    import gui_qt
    from gui_qt import QtGui, QtWidgets, qt
    controller, view, panel = loaded
    application = QtWidgets.QApplication.instance()
    if not qt.follows_system_live:
        pytest.skip("Qt 5 does not follow the system's mode while running")
    if "windowsvista" not in [name.lower() for name in QtWidgets.QStyleFactory.keys()]:
        pytest.skip("no windowsvista style here")
    monkeypatch.delenv("QT_STYLE_OVERRIDE", raising=False)
    style = qt.style_name(application.style())
    palette = QtGui.QPalette(QtWidgets.QApplication.palette())
    try:
        assert controller.backend.ui_mode is None               # following the system
        application.setStyle("windowsvista")
        _settle_events(application)
        assert qt.style_name(application.style()) == "windowsvista"     # light: kept
        application.setPalette(gui_qt.ui_palette(True, application.style()))
        _settle_events(application)
        assert qt.style_name(application.style()) == "fusion" and controller.backend.dark_mode()
        assert controller.result_scheme == "dark"
    finally:
        application.setStyle(style)
        application.setPalette(palette)
        _settle_events(application)


def test_dark_mode_arguments(monkeypatch):
    """The darkmode option of Qt's Windows platform plugin, for a new
    application: 0 for light (any Qt), 2 for dark or the system's (Qt 5
    only); nothing if QT_QPA_PLATFORM is set or outside Windows."""
    from gui_qt import qt
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    major = qt.major
    try:
        for qt.major, mode, expected in ((5, None, 2), (5, "dark", 2), (5, "light", 0),
                                         (6, None, None), (6, "dark", None), (6, "light", 0),
                                         (4, "light", None)):
            arguments = qt.dark_mode_arguments(mode)
            assert arguments == ([] if expected is None
                                 else ["-platform", "windows:darkmode=%d" % expected])
        qt.major = 5
        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")       # the user's platform wins
        assert qt.dark_mode_arguments("light") == []
        monkeypatch.delenv("QT_QPA_PLATFORM")
        monkeypatch.setattr(sys, "platform", "linux")
        assert qt.dark_mode_arguments("light") == []
    finally:
        qt.major = major


def test_underlined_letters_and_shortcuts(loaded, qtbot):
    """Alt+letter for every button and option; Ctrl+... still work."""
    from gui_qt import qt
    controller, view, panel = loaded
    texts = [view._full.text(), view._copy.text(), view._calibrate.text(), view._contrast.text(),
             view._physical.text(), view._analyze.text()]
    assert texts == ["&Full viewport", "Copy &region", "Ca&librate...", "Auto &contrast",
                     "&Physical unit", "&Analyze"]
    assert view._open.text() == "..."                         # (no letter: Ctrl+O only)
    letters = [t[t.index("&") + 1].lower() for t in texts]
    assert len(set(letters)) == len(letters)
    # The letter is the button's own shortcut (it was not replaced by Ctrl+...).
    assert view._analyze.shortcut().toString().lower() == "alt+a"
    assert view._copy.shortcut().toString().lower() == "alt+r"
    opened = []
    controller.open_dialog = lambda: opened.append(True)
    view.window.activateWindow()
    control = qt.qt_enum("KeyboardModifier", "ControlModifier")

    def press(letter):
        qtbot.keyClick(view.window, qt.qt_enum("Key", "Key_" + letter), control)

    # Ctrl+B and Ctrl+U toggle the two options.
    contrast, physical = controller.auto_contrast, controller.physical_unit_choice
    press("B")
    qtbot.waitUntil(lambda: controller.auto_contrast != contrast, timeout=2000)
    press("U")
    qtbot.waitUntil(lambda: controller.physical_unit_choice != physical, timeout=2000)
    assert view._contrast.isChecked() != contrast and view._physical.isChecked() != physical
    # Ctrl+A selects the whole viewport again.
    panel.set_roi(RotatedRect.from_bounds(40, 30, 200, 150))
    press("A")
    qtbot.waitUntil(lambda: panel.roi == RotatedRect.full(MICRO_SHAPE), timeout=2000)
    # Ctrl+O opens an image, Ctrl+C copies the region.
    press("O")
    qtbot.waitUntil(lambda: bool(opened), timeout=2000)
    copied = []
    view.show_message = lambda title, message, on_result=False, warning=True: \
        copied.append((title, warning))
    press("C")
    qtbot.waitUntil(lambda: bool(copied), timeout=2000)
    # ... unless a label with selected text has the focus: that text is copied.
    from gui_qt import QtWidgets
    view._scale.setFocus()
    view._scale.setSelection(0, 5)
    qtbot.waitUntil(lambda: QtWidgets.QApplication.focusWidget() is view._scale, timeout=2000)
    QtWidgets.QApplication.clipboard().setText("before")
    qtbot.keyClick(view._scale, qt.qt_enum("Key", "Key_C"), control)
    qtbot.waitUntil(lambda: QtWidgets.QApplication.clipboard().text() == "Scale", timeout=2000)
    assert copied == [("Copy Region", False)]
    view.canvas.setFocus()
    # Ctrl+L opens the calibration dialog.
    shown = []
    view._exec_dialog = lambda dialog: shown.append(dialog) and False
    press("L")
    qtbot.waitUntil(lambda: bool(shown), timeout=2000)
    # (Last: the result window, which then opens, has keys of its own.)
    qtbot.keyClick(view.window, qt.qt_enum("Key", "Key_Return"), control)
    qtbot.waitUntil(lambda: controller.result is not None, timeout=5000)


def test_result_is_not_redrawn_while_resizing(loaded, qtbot):
    """While the result window changes its size the last picture is scaled to fit;
    Matplotlib draws once, when the size has settled."""
    from gui_qt import _LazyCanvas
    controller, view, panel = loaded
    canvas, window = show_result(view, qtbot), view._result_window   # just shown
    figure = canvas.figure
    assert isinstance(canvas, _LazyCanvas)
    assert canvas._picture is None
    draws = []
    # Whether each drawing is the one the result panel adds at once when the
    # title of the spectrum has to change its line (part of the same drawing).
    # (A bound method of a list cannot be connected before Matplotlib 3.4.)
    canvas.mpl_connect("draw_event",
                       lambda event: draws.append(controller.result_panel._redrawing))
    before = tuple(figure.bbox.size)
    ratio = pixel_ratio(canvas)
    canvas.SETTLE_MS = NEVER_MS                               # however slow the computer is

    for size in ((1300, 700), (1000, 620), (1250, 680)):
        window.resize(*size)
        qtbot.wait(40)
        assert canvas._picture is not None                    # the old picture stands in
        assert tuple(figure.bbox.size) == before              # Matplotlib knows nothing yet
        picture = canvas.grab()                               # painting works, without a draw
        assert picture.width() > 0
        # The old picture keeps its proportions: as large as fits, in the middle.
        shown = canvas._picture_rect()
        old = canvas._picture
        assert shown.width() / float(shown.height()) == pytest.approx(
            old.width() / float(old.height()), rel=0.01)
        assert shown.width() <= canvas.width() and shown.height() <= canvas.height()
        assert shown.width() >= canvas.width() - 1 or shown.height() >= canvas.height() - 1
        assert shown.center().x() == pytest.approx(canvas.width() / 2.0, abs=2)
        assert shown.center().y() == pytest.approx(canvas.height() / 2.0, abs=2)
    assert draws == []
    canvas._settle.start(1)                                   # now the size has settled
    qtbot.waitUntil(lambda: canvas._picture is None and False in draws, timeout=5000)
    qtbot.wait(100)
    assert draws.count(False) == 1, draws
    assert tuple(figure.bbox.size) == pytest.approx(
        (canvas.width() * ratio, canvas.height() * ratio), abs=1)

    # New contents during a resize are shown at once, at the new size.
    window.resize(1100, 640)
    qtbot.wait(40)
    assert canvas._picture is not None
    view._scale_actions["log-log"].trigger()
    canvas.draw()
    assert canvas._picture is None
    assert tuple(figure.bbox.size) == pytest.approx(
        (canvas.width() * ratio, canvas.height() * ratio), abs=1)
    assert figure.get_axes()[1].get_xscale() == "log"


def test_matplotlibs_own_resize_is_not_delayed(loaded, qtbot):
    """A resize to the same size (Matplotlib's own, for a new pixel ratio, and
    with Matplotlib before 3.5 at the first painting) resizes the figure at
    once: no stretched picture with "Pending redraw...", as for a window
    being resized."""
    from gui_qt import QtGui
    from compat import pixel_ratio
    controller, view, panel = loaded
    canvas = show_result(view, qtbot)
    canvas.figure.dpi = 1.25 * canvas.figure.dpi     # as Matplotlib does for a new pixel ratio
    canvas.resizeEvent(QtGui.QResizeEvent(canvas.size(), canvas.size()))
    assert canvas._picture is None
    expected = (canvas.width() * pixel_ratio(canvas) / canvas.figure.dpi,
                canvas.height() * pixel_ratio(canvas) / canvas.figure.dpi)
    assert tuple(canvas.figure.get_size_inches()) == pytest.approx(expected)


def test_resizing_on_after_the_size_settled(loaded, qtbot):
    """The size settles while the window is still being resized (the button
    held at the smallest size, say), and the resize goes on before the
    figure has been drawn: the canvas shows the last drawing, not the empty
    renderer the layout made for the new size, and the drawing asked for
    at the settled size is skipped; only the next settling draws."""
    controller, view, panel = loaded
    canvas, window = show_result(view, qtbot), view._result_window
    draws = []
    canvas.mpl_connect("draw_event",
                       lambda event: draws.append(controller.result_panel._redrawing))
    canvas.SETTLE_MS = NEVER_MS             # however slow the computer is
    window.resize(1180, 500)
    qtbot.wait(40)
    assert canvas._picture is not None
    canvas._settle.stop()
    canvas._settled()                       # as the countdown does
    # Measuring text at the new size (as the layout does) gives the canvas
    # a new, empty renderer.
    assert canvas.get_renderer() is not canvas._shown
    window.resize(1180, 700)                # before the drawing it asked for
    picture = canvas._picture.toImage()
    middle = picture.copy(picture.width() // 4, picture.height() // 4,
                          picture.width() // 2, picture.height() // 2)
    colors = set(middle.pixel(x, y) for x in range(0, middle.width(), 7)
                 for y in range(0, middle.height(), 7))
    assert len(colors) > 20                 # the drawing, not a blank picture
    qtbot.wait(40)
    assert draws == [] and canvas._picture is not None
    canvas._settle.start(1)                 # now the size has settled
    qtbot.waitUntil(lambda: canvas._picture is None and False in draws, timeout=5000)
    qtbot.wait(100)
    assert draws.count(False) == 1, draws

    # New contents during a resize: drawn once, not once more when idle.
    window.resize(1180, 560)
    qtbot.wait(40)
    del draws[:]
    canvas.draw()
    qtbot.wait(100)
    assert draws.count(False) == 1, draws


def test_settling_lays_out_and_draws_once(loaded, qtbot):
    """When the size settles, the layout runs in the drawing that follows
    (not before it), and the title of the spectrum is put on the right line
    beforehand, from what the last drawing measured: one drawing, also when
    the title changes its line between a tall, narrow window and a wide
    one."""
    controller, view, panel = loaded
    canvas, window = show_result(view, qtbot), view._result_window
    figure = canvas.figure
    draws = []
    canvas.mpl_connect("draw_event",
                       lambda event: draws.append(controller.result_panel._redrawing))
    lines = []
    for size in ((660, 800), (1400, 700), (660, 800)):
        window.resize(*size)
        del draws[:]
        qtbot.waitUntil(lambda: canvas._picture is None and False in draws, timeout=5000)
        qtbot.wait(100)
        assert draws == [False], (size, draws)            # no second drawing for the title
        assert not getattr(figure, "nanoperiod_deferred", False)  # the layout is kept
        lines.append(figure.nanoperiod_title_raised)
    assert lines == [True, False, True]                   # the title did change its line


def test_corrected_region_is_shown_over_the_analyzed_region(loaded, frame_path):
    """After an analysis the region as the analysis corrected it is shown
    over the image, in gray and 8 bits, on the region (also a turned one);
    its contrast follows Auto contrast, and the region's frame is blue
    instead of orange when hot.  Like the note of a stale result it goes
    with another region or image and comes back with the analyzed region."""
    from matplotlib.colors import to_hex
    import display
    import gui_image_panel
    controller, view, panel = loaded
    blue, orange = gui_image_panel.REGION_IMAGE_COLOR, gui_image_panel.HOT_COLOR
    panel.set_roi(RotatedRect(210, 150, 240, 180, 30.0))
    controller.analyze()
    assert panel.region_image_shown
    image = panel._region_image
    data = image.get_array()
    assert data.dtype == np.uint8 and data.shape == (180, 240)
    # The picture's corners lie on the region's: nw, ne and sw.
    placed = image.get_transform().transform([(0, 0), (240, 0), (0, 180)])
    corners = panel.ax.transData.transform(panel.roi.corners()[[0, 1, 3]])
    assert placed == pytest.approx(corners, abs=1e-6)
    assert image.get_cmap().name == "gray" and image.get_zorder() < 5   # under the frame
    assert image.get_clim() == pytest.approx(display.auto_contrast_limits(data))
    controller.set_auto_contrast(False)
    assert panel._region_image is image and image.get_clim() == (0.0, 255.0)
    controller.set_auto_contrast(True)
    assert image.get_clim() == pytest.approx(display.auto_contrast_limits(data))
    # At rest the frame is bold and blue, without handles; hot, as always.
    panel._hot_roi = False
    panel._place_overlay()
    assert to_hex(panel._roi_outline.get_edgecolor()) == blue
    assert panel._roi_outline.get_linestyle() in ("-", "solid")
    assert not panel._roi_handles.get_visible()
    assert not panel._roi_mark.get_visible()
    panel._hot_roi = True
    panel._place_overlay()
    assert to_hex(panel._roi_outline.get_edgecolor()) == orange
    assert panel._roi_handles.get_visible() and panel._roi_mark.get_visible()
    panel._hot_roi = False
    # Zoomed in with the wheel around a small region, the region stays the
    # same: the picture follows it.  (A region that does not fit in the new
    # view is cut down, a change: the picture goes.)
    panel.set_roi(RotatedRect(210, 150, 100, 80, 30.0))
    controller.analyze()
    small = panel._region_data
    assert controller.wheel(2, 210, 150) and controller.viewport is not None
    assert panel.region_image_shown and panel._region_data is small
    placed = panel._region_image.get_transform().transform([(0, 0), (100, 0), (0, 80)])
    corners = panel.ax.transData.transform(panel.roi.corners()[[0, 1, 3]])
    assert placed == pytest.approx(corners, abs=1e-6)
    controller.zoom(None)

    # The whole view analyzed; another region takes the picture away, the
    # analyzed one brings it back, and a view zoomed into keeps it on the region.
    controller.reset_roi()
    controller.analyze()
    picture = panel._region_data
    assert panel.region_image_shown and picture.shape == controller.gray.shape
    drag(panel, (60, 50), (300, 200))
    assert not panel.region_image_shown and not panel.region_marked
    panel._hot_roi = False                                  # at rest: the usual dashes again
    panel._place_overlay()
    assert panel._roi_outline.get_linestyle() not in ("-", "solid")
    controller.reset_roi()
    assert panel.region_image_shown and panel._region_data is picture and panel.region_marked
    controller.zoom(RotatedRect.from_bounds(100, 80, 300, 220))
    assert not panel.region_image_shown                     # (the region is a part of it)
    controller.zoom(None)                                   # the whole again: the analyzed region?
    controller.reset_roi()
    assert panel.region_image_shown and panel._region_data is picture
    # Another image (the same file read again) takes it away.
    assert controller.open_image(frame_path)
    assert not panel.region_image_shown
    controller.reset_roi()
    assert not panel.region_image_shown


def test_processing_menu_switches_the_corrections(loaded):
    """The options of the "Processing" menu switch the corrections of the
    result on display without a new analysis: the spectral subtraction adds
    the measured floor back or takes it off; the high-pass filter shows the
    second pass, made from the analyzed region the first time and kept
    after that.  The status line, the menu marks and the corrected region
    follow."""
    controller, view, panel = loaded
    view._analyze.click()
    filtered, subtracted = (view._processing_actions[name]
                            for name in ("high_pass_filter", "spectral_subtraction"))
    plain = controller.result
    assert plain.flat_field is None and plain.filter_off and plain.noise_floor is not None
    assert view._status.text().endswith(u", with spectral subtraction applied")
    calls = []
    import spectrum
    original = spectrum.flat_fielded
    spectrum.flat_fielded = lambda *arguments: calls.append(1) or original(*arguments)
    try:
        filtered.trigger()                                      # on: the second pass
        assert controller.flat_field and filtered.isChecked() and calls == [1]
        on = controller.result
        assert on.flat_field is not None and on.first_pass is not None
        assert view._status.text().endswith(u", with Gaussian high-pass filter and spectral "
                                            u"subtraction applied")
        assert panel.region_image_shown and panel._region_data is not None
        filtered.trigger()                                      # off: the first result
        assert controller.result.flat_field is None and controller.result.filter_off
        assert controller.result.spacing == plain.spacing
        filtered.trigger()                                      # on again: kept, not redone
        assert calls == [1] and controller.result.flat_field == on.flat_field
    finally:
        spectrum.flat_fielded = original
    subtracted.trigger()                                        # off: the floor added back
    off = controller.result
    assert not controller.spectral_subtraction and not subtracted.isChecked()
    assert off.noise_floor is None and off.subtraction_off
    assert np.allclose(off.profile, on.profile + on.noise_floor)
    assert view._status.text().endswith(u", with Gaussian high-pass filter applied")
    assert controller.result.corrections()[1] == u"spectral subtraction off"
    subtracted.trigger()
    assert np.allclose(controller.result.profile, on.profile)
    filtered.trigger()
    subtracted.trigger()                                        # neither: nothing named
    assert view._status.text() == u"Result: " + controller.result.summary() + \
        u", Gaussian fit to kI(k) at the primary peak"


def test_show_processed_switches_the_corrected_region(loaded, monkeypatch):
    """"Show processed" (below a separator in the "Processing" menu, on by
    default) shows the corrected region over the image or takes it away.
    Its picture is made only when it is to be shown: not while the option
    is off, and never without a correction (it would be the region as it
    is), while which the entry is disabled and unchecked; enabled again, it
    is checked as the option was set."""
    import spectrum
    controller, view, panel = loaded
    made = []
    original = spectrum.corrected_region
    monkeypatch.setattr(spectrum, "corrected_region",
                        lambda *arguments: made.append(1) or original(*arguments))
    view._analyze.click()
    shown, subtracted, filtered = (view._processing_actions[name] for name in
                                   ("show_processed", "spectral_subtraction", "high_pass_filter"))
    actions = view._result_menus[0].actions()
    assert actions[2].isSeparator() and actions[3] is shown
    assert controller.show_processed and shown.isChecked()
    assert panel.region_image_shown and made == [1]
    shown.trigger()                                             # off: taken away
    assert not controller.show_processed and not shown.isChecked()
    assert not panel.region_image_shown
    # The frame still marks the analyzed region: bold and blue at rest.
    from matplotlib.colors import to_hex
    import gui_image_panel
    panel._hot_roi = False
    panel._place_overlay()
    assert panel.region_marked
    assert to_hex(panel._roi_outline.get_edgecolor()) == gui_image_panel.REGION_IMAGE_COLOR
    filtered.trigger()                                          # (not made while off)
    assert made == [1] and not panel.region_image_shown
    shown.trigger()                                             # on: made now, then kept
    assert panel.region_image_shown and made == [1, 1]
    filtered.trigger()
    assert panel.region_image_shown and made == [1, 1]
    assert shown.isEnabled()
    subtracted.trigger()                                        # no correction: nothing to show
    assert not panel.region_image_shown and made == [1, 1]
    assert not shown.isEnabled() and not shown.isChecked()      # (disabled, unchecked)
    assert controller.show_processed and panel.region_marked    # (the setting stays)
    controller.set_show_processed(False)
    controller.set_show_processed(True)
    assert not panel.region_image_shown and made == [1, 1]
    # A new analysis without a correction, or with the option off, makes none.
    panel.set_roi(RotatedRect(210, 150, 240, 180, 0.0))
    controller.analyze()
    assert not panel.region_image_shown and made == [1, 1]
    controller.set_show_processed(False)                        # (the entry is disabled)
    subtracted.trigger()
    assert shown.isEnabled() and not shown.isChecked()          # (enabled again)
    panel.set_roi(RotatedRect(200, 150, 240, 180, 0.0))
    controller.analyze()
    assert not panel.region_image_shown and made == [1, 1]
    shown.trigger()
    assert panel.region_image_shown and made == [1, 1, 1]
    # Disabled and enabled again, checked as the setting says.
    subtracted.trigger()
    assert not shown.isEnabled() and not shown.isChecked()
    subtracted.trigger()
    assert shown.isEnabled() and shown.isChecked() and panel.region_image_shown


def test_status_line_says_when_the_result_is_stale(loaded, frame_path):
    """While the result no longer belongs to the region selected (or the
    image), the status line says so in place of the result's line, which
    comes back with the analyzed region.  A correction switched meanwhile
    asks to analyze again to reapply the processing, with "Show processed"
    only; the result window switches all the same.  A failure stays."""
    controller, view, panel = loaded
    status = view._status
    view._analyze.click()
    line = status.text()
    assert line.startswith(u"Result: ")
    drag(panel, (60, 50), (300, 200))                           # another region
    controller._context_changed(None)                           # (the pointer off its edge)
    assert status.text() == u"Region changed: Analyze again to show updated results"
    controller.zoom(RotatedRect.from_bounds(20, 20, 380, 280))  # (the view changes: still)
    assert status.text() == u"Region changed: Analyze again to show updated results"
    controller.zoom(None)
    filtered = view._processing_actions["high_pass_filter"]
    filtered.trigger()
    assert controller.result.flat_field is not None             # (switched all the same)
    assert status.text() == u"Region changed: Analyze again to reapply the processing"
    filtered.trigger()
    controller.set_show_processed(False)
    filtered.trigger()
    assert status.text() == u"Region changed: Analyze again to show updated results"
    filtered.trigger()
    controller.set_show_processed(True)
    controller.reset_roi()                                      # the analyzed region again
    assert status.text() == line
    # A failed analysis says so, whatever the state of the result.
    panel.set_roi(RotatedRect(100, 100, 4, 4, 0.0))
    assert controller.analyze() is None
    assert status.text().startswith(u"Analysis failed: ")
    # Another image: the image changed.
    assert controller.open_image(frame_path)
    assert status.text() == u"Image changed: Analyze again to show updated results"


def test_status_message_gives_way_to_the_hint(loaded):
    """A message of the status line stays MESSAGE_HOLD seconds whatever the
    pointer does, and after that as long as the pointer does not move over
    the image; then the hint for what is under the pointer comes back."""
    from gui_controller import HINTS, MESSAGE_HOLD
    controller, view, panel = loaded
    status = view._status
    view._analyze.click()
    line = status.text()
    assert line.startswith(u"Result: ")
    mouse(panel, "motion_notify_event", 150, 120)               # held
    assert status.text() == line
    controller._message_time -= MESSAGE_HOLD                    # (as if that long ago)
    assert status.text() == line                                # (nothing moved yet)
    mouse(panel, "motion_notify_event", 160, 120)
    assert status.text() == HINTS["image"] and controller._message == u""
    # A new message is held again.
    drag(panel, (60, 50), (300, 200))
    controller._context_changed(None)                           # (the pointer off its edge)
    stale = u"Region changed: Analyze again to show updated results"
    assert status.text() == stale
    mouse(panel, "motion_notify_event", 150, 120)
    assert controller._message == stale


def test_turned_region_kept_until_the_image_changes(loaded, frame_path, monkeypatch):
    """A freely turned region is kept as cut out for the analysis, so that
    switching the corrections does not resample it again; an upright or
    quarter-turned one is cut out again (a mere view).  The kept region
    stays with another crop and goes with another image."""
    import gui_controller
    controller, view, panel = loaded
    cut = []
    original = gui_controller.roi.extract
    monkeypatch.setattr(gui_controller.roi, "extract",
                        lambda *arguments, **options: cut.append(1) or original(*arguments,
                                                                                **options))
    for angle, kept in ((30.0, True), (90.0, False), (0.0, False)):
        panel.set_roi(RotatedRect(210, 150, 200, 150, angle))
        controller.analyze()
        assert cut == [1] and (controller._turned_pixels is not None) == kept, angle
        controller.set_flat_field(True)                     # (needs the region again)
        controller.set_spectral_subtraction(False)
        controller.set_spectral_subtraction(True)
        # (Else cut out again for the filter's pass and its picture, and for
        # the picture without subtraction.)
        assert len(cut) == (1 if kept else 4), angle
        controller.set_flat_field(False)
        del cut[:]
    panel.set_roi(RotatedRect(210, 150, 200, 150, 30.0))
    controller.analyze()
    pixels = controller._turned_pixels
    assert pixels is not None and controller._analyzed_pixels() is pixels
    # Another crop changes no pixel of it: kept, and still the one used.
    controller._apply_calibration(cropped(controller, 10, 20), controller.calibration)
    assert controller._turned_pixels is pixels and controller._analyzed_pixels() is pixels
    assert controller.open_image(frame_path)                # another image
    assert controller._turned_pixels is None


def test_copy_region(loaded, monkeypatch):
    """Copy region: the region upright, one pixel per pixel, in 8 bits; the
    picture shown over it if processed, else the levels of the file; a box
    says what was copied."""
    import gui_controller
    controller, view, panel = loaded
    copied, boxes = [], []
    view.copy_picture = copied.append
    view.show_message = lambda title, message, on_result=False, warning=True: \
        boxes.append((message, warning))
    controller.set_auto_contrast(True)                      # (not used for the copy)
    # Upright: the slice as it is (an 8-bit file).
    panel.set_roi(RotatedRect.from_bounds(40, 30, 240, 180))
    picture = controller.copy_region()
    assert copied[-1] is picture and picture.dtype == np.uint8
    assert np.array_equal(picture, controller.micrograph[30:180, 40:240])
    scale = controller.calibration.nm_per_pixel
    (value,), unit = gui_controller.units.format_compact([scale])
    assert boxes[-1] == (u"Copied the region to clipboard (200\u00d7150 px at %s %s/px)\n"
                         u"as an unprocessed image." % (value, unit), False)
    # A quarter turn: its top side is the top row.
    panel.set_roi(RotatedRect(140, 105, 200, 150, 90.0))
    picture = controller.copy_region()
    assert picture.shape == (150, 200)
    assert np.array_equal(picture, gui_controller.roi.extract(
        controller.micrograph, controller._absolute(panel.roi)))
    # Processed, as shown over the region: that very picture.
    controller.set_flat_field(True)
    controller.set_spectral_subtraction(True)
    controller.set_show_processed(True)
    controller.analyze()
    shown = controller._region_images[gui_controller._corrections(controller.result)][0]
    assert controller.copy_region() is shown
    assert boxes[-1][0].endswith(u"\nas a processed image (high-pass filter; "
                                 u"spectral subtraction).")
    # Not with Show processed off, nor for another region.
    controller.set_show_processed(False)
    assert controller.copy_region() is not shown
    assert boxes[-1][0].endswith(u"unprocessed image.")
    controller.set_show_processed(True)
    panel.set_roi(RotatedRect.from_bounds(40, 30, 240, 180))
    assert controller.copy_region().shape == (150, 200)
    assert boxes[-1][0].endswith(u"unprocessed image.")
    # Freely turned: resampled for each copy, except the analyzed region,
    # which is at hand (see test_turned_region_kept_until_the_image_changes).
    cut = []
    original = gui_controller.roi.extract
    monkeypatch.setattr(gui_controller.roi, "extract",
                        lambda *arguments, **options: cut.append(1) or original(*arguments,
                                                                                **options))
    controller.set_show_processed(False)
    panel.set_roi(RotatedRect(210, 150, 200, 150, 30.0))
    first = controller.copy_region()
    assert first.shape == (150, 200) and cut == [1]
    controller.analyze()
    assert cut == [1, 1]
    assert np.array_equal(controller.copy_region(), first) and cut == [1, 1]


def cropped(controller, left=0, top=0, bottom=None):
    """The layout of the image on display with the micrograph from *left*
    and *top* to the right edge and *bottom* (by default the bottom edge,
    the panel included: what Crop off hands over), as the calibration
    dialog hands it over."""
    import databar
    from geometry import Rect
    height, width = controller.layout.shape
    return databar.Layout(controller.layout.shape, controller.layout.panels,
                          Rect(left, top, width, height if bottom is None else bottom))


def absolute(controller, rect):
    """A region of the current view in frame coordinates."""
    content = controller.layout.content
    region = controller._absolute_raw(rect)
    return RotatedRect(region.cx + content.x0, region.cy + content.y0, region.width,
                       region.height, region.angle)


def test_another_crop_keeps_the_region_and_the_result(loaded, monkeypatch):
    """Another crop changes no pixel: the view, the region and the line stay
    where they are on the frame, and so does the result of the region,
    without "Image changed" and without a new analysis; "(full image)" is
    what the analyzed region now is."""
    import spectrum
    controller, view, panel = loaded
    original = controller.layout
    assert original.content.y1 < original.shape[0]          # (a panel was cut off)
    panel.set_roi(RotatedRect(210, 170, 160, 120, 30.0))    # (inside every crop below)
    import ruler
    panel.set_line(ruler.Ruler(100, 100, 300, 200))
    result = controller.analyze()
    region, line = absolute(controller, panel.roi), panel.line
    ends = [absolute(controller, RotatedRect(x, y, 0, 0)) for x, y in
            (line.point(end) for end in ruler.ENDS)]
    analyses = []
    monkeypatch.setattr(spectrum, "analyze", lambda *a, **k: analyses.append(1))
    for layout in (cropped(controller), cropped(controller, 10, 20), original):
        controller._apply_calibration(layout, controller.calibration)
        assert absolute(controller, panel.roi) == region
        assert [absolute(controller, RotatedRect(x, y, 0, 0)) for x, y in
                (panel.line.point(end) for end in ruler.ENDS)] == ends
        assert controller.result is result and controller._stale is None
        assert panel.region_marked and panel.region_image_shown
        assert controller.analyze() is result and analyses == []
        assert view._result_canvas._note is None
    monkeypatch.undo()
    # The whole micrograph analyzed: "(full image)" while it is the whole.
    controller.reset_roi()
    controller.analyze()
    assert controller._result_context[3]
    controller._apply_calibration(cropped(controller), controller.calibration)
    assert not controller._result_context[3] and controller._stale is None
    assert u"(full image)" not in view._result_details.text()
    controller._apply_calibration(original, controller.calibration)
    assert controller._result_context[3] and controller._stale is None
    assert u"(full image)" in view._result_details.text()
    # A zoomed view stays where it is on the frame if it is in the new
    # micrograph, else all of it is shown.
    controller.zoom(RotatedRect.from_bounds(50, 40, 250, 200))
    shown = absolute(controller, RotatedRect.full(controller.gray.shape))
    controller._apply_calibration(cropped(controller, 10, 20), controller.calibration)
    assert absolute(controller, RotatedRect.full(controller.gray.shape)) == shown
    controller._apply_calibration(cropped(controller, 60, 0, original.content.y1),
                                  controller.calibration)
    assert controller.viewport is None


def test_another_crop_cuts_the_region_down(loaded):
    """A region that reaches beyond the new crop is cut down to the part
    inside it (a turned one is replaced by the whole view), and the result
    window says "Region changed"; the result can then take another
    correction only if its region was kept (a turned one)."""
    from gui_controller import STALE_NOTE
    controller, view, panel = loaded
    original = controller.layout
    bottom = original.content.y1
    controller._apply_calibration(cropped(controller), controller.calibration)
    # Upright, across the border of the panel: cut down to the micrograph.
    panel.set_roi(RotatedRect.from_bounds(100, bottom - 100, 300, bottom + 40))
    controller.analyze()
    controller._apply_calibration(original, controller.calibration)
    assert panel.roi == RotatedRect.from_bounds(100, bottom - 100, 300, bottom)
    assert controller._stale == u"Region" and not panel.region_marked
    assert view._result_canvas._note == (STALE_NOTE[0] % u"Region", STALE_NOTE[1])
    controller.set_flat_field(True)
    assert view._status.text() == u"Region changed: Analyze again to reapply the processing; " \
        u"the analyzed region is no longer inside the cropped image"
    # (The option goes back to what the result shows.)
    assert controller.result.flat_field is None and not controller.flat_field
    assert not view._processing_actions["high_pass_filter"].isChecked()
    # Turned, across the border: the whole view; its region was kept.
    controller._apply_calibration(cropped(controller), controller.calibration)
    panel.set_roi(RotatedRect(200, bottom - 30, 160, 120, 30.0))
    controller.analyze()
    controller._apply_calibration(original, controller.calibration)
    assert panel.roi == RotatedRect.full(controller.gray.shape)
    assert controller._stale == u"Region"
    controller.set_flat_field(True)
    assert controller.result.flat_field is not None


def test_another_pixel_size_relabels_the_result(loaded, monkeypatch):
    """Another pixel size only scales the lengths: the result stays, in the
    new size (also the analysis with the other filter setting), without a
    note and without a new analysis; without a size it is in pixels.  The
    result window is redrawn where it is, not brought to the front (nor by
    another crop)."""
    import calibration
    import spectrum
    controller, view, panel = loaded
    original = controller.layout
    controller.set_flat_field(True)
    result = controller.analyze()
    assert result.nm_per_pixel == pytest.approx(NM_PER_PIXEL)
    monkeypatch.setattr(spectrum, "analyze", lambda *a, **k: pytest.fail("analyzed again"))
    fronted = []                                # (the main window stays in front)
    monkeypatch.setattr(view, "_front_result_window", lambda: fronted.append(1))
    controller._apply_calibration(controller.layout,
                                  calibration.Calibration(4.0, "user", u"4 nm/px"))
    controller._apply_calibration(cropped(controller), controller.calibration)
    controller._apply_calibration(original, controller.calibration)
    assert fronted == []
    assert controller.result.nm_per_pixel == 4.0 and controller._stale is None
    assert controller.result.spacing_px == result.spacing_px
    assert controller.result.first_pass.nm_per_pixel == 4.0
    assert all(other.nm_per_pixel == 4.0 for other in controller._results.values())
    assert controller.analyze() is controller.result
    controller.set_flat_field(False)
    assert controller.result.nm_per_pixel == 4.0
    controller._apply_calibration(controller.layout, calibration.Calibration(None, "none", u""))
    assert not controller.result.is_calibrated and controller._stale is None
    assert not view._result_physical.isEnabled()


def test_analysis_shows_a_pending_note(loaded, monkeypatch, qtbot):
    """While an analysis runs, the result window is shown with an empty
    figure and "Pending analysis..." over it, besides "Analyzing..." in the
    status line; the note goes with the result.  Analyze on the region of
    the result shown only brings the window back."""
    from gui_controller import PENDING_ANALYSIS_NOTE, STALE_NOTE
    import spectrum
    controller, view, panel = loaded
    seen = []
    original = spectrum.analyze

    corners = []

    def watched(*arguments, **options):
        canvas = view._result_canvas
        seen.append((view._result_window.isVisible(), canvas._note,
                     len(canvas.figure.get_axes()), view._status.text()))
        # What the canvas shows meanwhile: the figure's background around the
        # note (before its first drawing too, not black).
        picture = canvas.grab().toImage()
        corners.append(picture.pixelColor(3, 3).name())
        return original(*arguments, **options)

    monkeypatch.setattr(spectrum, "analyze", watched)
    view._analyze.click()                                       # the first: an empty window
    assert seen[-1] == (True, PENDING_ANALYSIS_NOTE, 0, u"Analyzing...")
    from matplotlib.colors import to_hex
    assert corners[-1] == to_hex(view._result_canvas.figure.get_facecolor())
    assert view._result_canvas._note is None
    assert len(view._result_canvas.figure.get_axes()) == 2
    # The same region again: nothing computed, the window brought back
    # (restored from the task bar).
    result, status = controller.result, view._status.text()
    view._result_window.showMinimized()
    assert view._result_window.isMinimized()
    panel.set_roi(panel.roi)
    view._status.setText(u"")
    view._analyze.click()
    assert len(seen) == 1 and controller.result is result and view._status.text() == status
    assert view._result_window.isVisible() and not view._result_window.isMinimized()
    from gui_qt import QtWidgets
    view.window.activateWindow()                                # the focus back in the main window
    qtbot.waitUntil(lambda: QtWidgets.QApplication.activeWindow() is view.window, timeout=2000)
    view._analyze.click()
    qtbot.waitUntil(lambda: QtWidgets.QApplication.activeWindow() is view._result_window,
                    timeout=2000)
    # Another region: the figure cleared first.
    panel.set_roi(RotatedRect.from_bounds(20, 20, 400, 280))
    view._analyze.click()
    assert seen[-1] == (True, PENDING_ANALYSIS_NOTE, 0, u"Analyzing...")
    assert view._result_canvas._note is None and controller.result.has_fit
    # A failed analysis leaves the result shown as it was, with its note.
    def failing(*arguments, **options):
        raise spectrum.AnalysisError("too small")
    monkeypatch.setattr(spectrum, "analyze", failing)
    panel.set_roi(RotatedRect.from_bounds(30, 30, 300, 200))
    view._analyze.click()
    assert view._status.text() == u"Analysis failed: too small"
    assert view._result_canvas._note == (STALE_NOTE[0] % u"Region", STALE_NOTE[1])
    # Another image (which drops the result, but not the window's picture):
    # the figure is cleared before the note shows, too.
    monkeypatch.setattr(spectrum, "analyze", watched)
    view._analyze.click()
    assert controller.result.has_fit
    assert controller.open_image(controller.image.path) and controller.result is None
    assert len(view._result_canvas.figure.get_axes()) == 2
    view._analyze.click()
    assert seen[-1] == (True, PENDING_ANALYSIS_NOTE, 0, u"Analyzing...")


def test_result_says_when_it_is_stale(loaded, frame_path, qtbot):
    """The result window says so over its plots when the main window shows
    another region or image than the analyzed one, and while it waits to be
    redrawn after a resize; the figure is not redrawn for that."""
    from gui_controller import STALE_NOTE
    from gui_qt import QtGui, _LazyCanvas, qt
    controller, view, panel = loaded
    canvas = show_result(view, qtbot)                       # the whole view
    region = (STALE_NOTE[0] % u"Region", STALE_NOTE[1])
    image = (STALE_NOTE[0] % u"Image", STALE_NOTE[1])
    assert canvas._note is None

    def picture():
        shot = canvas.grab().toImage().convertToFormat(
            qt.enum(QtGui.QImage, "Format", "Format_RGBA8888"))
        data = shot.constBits()
        data = data.asstring(shot.sizeInBytes()) if hasattr(data, "asstring") else bytes(data)
        return np.frombuffer(data, np.uint8).reshape(shot.height(), -1, 4)[:, :shot.width(), :3]

    def note_box(shot, plain):
        """Where the text of the note in *shot* is, the pixels darker than in
        *plain*: (left, top, right, bottom), and the mean brightness there
        (0 ... 255) in both.  (The box itself, the figure's background a
        little translucent, only brightens what it covers, and changes
        nothing where the figure is white.)"""
        darker = (plain.astype(np.int16) - shot.astype(np.int16)).max(axis=2) > 60
        rows, columns = np.nonzero(darker)
        part = (slice(rows.min(), rows.max() + 1), slice(columns.min(), columns.max() + 1))
        return ((columns.min(), rows.min(), columns.max(), rows.max()),
                shot[part].mean(), plain[part].mean())

    plain = picture()
    draws = []
    canvas.mpl_connect("draw_event", lambda event: draws.append(event))
    drag(panel, (60, 50), (300, 200))
    assert canvas._note == region
    (left, top, right, bottom), noted, before = note_box(picture(), plain)
    height, width = plain.shape[:2]
    # Dark text on a light box, in the middle, two lines of moderate size.
    assert noted > 200                                      # (the dark text included)
    assert 0.5 * (left + right) == pytest.approx(0.5 * width, abs=2)
    assert 0.5 * (top + bottom) == pytest.approx(0.5 * height, abs=4)
    assert 0.1 * width < right - left < 0.8 * width and 20 < bottom - top < 0.5 * height
    two_lines = bottom - top
    assert draws == []
    controller.reset_roi()                                  # the analyzed region again
    assert canvas._note is None and (picture() == plain).all()
    # Another view: the same region in micrograph coordinates is not a change.
    controller.zoom(RotatedRect.from_bounds(100, 80, 300, 220))
    assert canvas._note == region                           # the whole of a smaller view
    controller.zoom(None)
    assert canvas._note == region                           # the former view is selected
    controller.reset_roi()
    assert canvas._note is None
    drag(panel, (60, 50), (300, 200))
    view._analyze.click()                                   # analyzed: up to date
    assert canvas._note is None
    assert controller.open_image(frame_path)                # (the same file, read again)
    assert canvas._note == image
    controller.reset_roi()
    assert canvas._note == image

    # While the size settles the old picture says that it waits to be redrawn.
    view._analyze.click()
    show_result(view, qtbot)
    assert canvas._note is None
    view._result_window.resize(1250, 700)
    qtbot.wait(40)
    assert canvas._picture is not None
    waiting = picture()
    canvas.PENDING_NOTE = None                              # (the same, without the note)
    (left, top, right, bottom), noted, before = note_box(waiting, picture())
    del canvas.PENDING_NOTE
    assert noted > 150 and bottom - top < two_lines         # one line, bold
    qtbot.wait(_LazyCanvas.SETTLE_MS + 250)
    assert canvas._picture is None and canvas._note is None


def test_result_window_has_a_minimum_size(loaded, qtbot):
    import gui_qt
    import plotting
    controller, view, panel = loaded
    view._analyze.click()
    window, canvas = view._result_window, view._result_canvas
    canvas.draw()
    window.resize(50, 40)                                     # far too small
    qtbot.wait(gui_qt._LazyCanvas.SETTLE_MS + 250)
    assert canvas.width() >= gui_qt.RESULT_MINIMUM[0] and canvas.height() >= gui_qt.RESULT_MINIMUM[1]
    canvas.draw()                                             # and it can still be drawn
    # A figure without any area is left alone instead of dividing by its width.
    figure = plotting.result_figure(controller.result)
    figure.set_size_inches(0.0, 0.0)
    plotting.adapt_layout(figure)


# -- mouse wheel -------------------------------------------------------------------
def wheel(panel, x, y, step):
    """Turn the mouse wheel by *step* notches with the pointer at an image point."""
    dx, dy = panel.ax.transData.transform((x, y))
    event = MouseEvent("scroll_event", panel.canvas, dx, dy, step=step)
    panel.canvas.callbacks.process("scroll_event", event)
    panel.canvas.draw()                                       # make the transforms current


def view_bounds(controller):
    """The view in micrograph pixels: (x0, y0, x1, y1)."""
    if controller.viewport is None:
        return (0, 0, MICRO_SHAPE[1], MICRO_SHAPE[0])
    return controller.viewport.pixel_bounds()


def test_wheel_zooms_around_the_pointer(loaded):
    controller, view, panel = loaded
    whole = controller.gray
    wheel(panel, 300, 100, -1)                                # out: the whole image is the limit
    assert controller.viewport is None and controller.gray is whole

    # One notch in: 1.1 times larger, the point under the pointer stays where it is.
    where = panel.ax.transData.transform((300, 100))
    wheel(panel, 300, 100, 1)
    x0, y0, x1, y1 = view_bounds(controller)
    assert (x1 - x0, y1 - y0) == (round(420 / 1.1), round(300 / 1.1))
    assert np.array_equal(controller.gray, whole[y0:y1, x0:x1])
    assert panel.ax.transData.transform((300 - x0, 100 - y0)) == pytest.approx(where, abs=2.5)
    assert view._viewport.text() == u"<b>Viewport</b>&nbsp; (764,546) nm"
    assert view._status.text().endswith("Double-click: back to the whole image.")

    # Several notches at once, around a point of the zoomed view.
    wheel(panel, 100, 100, 3)
    a0, b0, a1, b1 = view_bounds(controller)
    assert (a1 - a0) == pytest.approx((x1 - x0) / 1.1 ** 3, abs=1)
    assert x0 <= a0 and a1 <= x1 and y0 <= b0 and b1 <= y1    # a part of the former view
    assert a0 <= x0 + 100 <= a1 and b0 <= y0 + 100 <= b1      # which contains the point

    # Out again, notch by notch, back to the whole image and no further.
    for _ in range(12):
        wheel(panel, 50, 50, -1)
        bounds = view_bounds(controller)
        assert bounds[0] >= 0 and bounds[1] >= 0 and bounds[2] <= 420 and bounds[3] <= 300
    assert controller.viewport is None and controller.gray is whole

    # At the border the view is moved inwards instead of leaving the image.
    wheel(panel, 0, 0, 2)
    assert view_bounds(controller)[:2] == (0, 0)
    wheel(panel, *reversed(controller.gray.shape), step=-1)   # out, at the far corner of the view
    assert view_bounds(controller)[:2] == (0, 0)
    controller.zoom(None)
    wheel(panel, 420, 300, 4)
    assert view_bounds(controller)[2:] == (420, 300)
    wheel(panel, 0, 0, -2)
    assert view_bounds(controller)[2:] == (420, 300)

    # As close as it gets: 8 pixels.
    controller.zoom(None)
    for _ in range(60):
        wheel(panel, controller.gray.shape[1] / 2.0, controller.gray.shape[0] / 2.0, 1)
    x0, y0, x1, y1 = view_bounds(controller)
    assert min(x1 - x0, y1 - y0) == 8 and controller.gray.shape == (y1 - y0, x1 - x0)
    assert (x1 - x0) / float(y1 - y0) == pytest.approx(420 / 300.0, rel=0.15)   # proportions kept
    last = controller.viewport
    wheel(panel, 2, 2, 1)
    assert controller.viewport == last


def test_wheel_adds_up_small_steps(loaded):
    """Touch pads report fractions of a notch; they count once they add up."""
    controller, view, panel = loaded
    seen = []
    panel.on_wheel = lambda notches, x, y: seen.append((notches, round(x), round(y)))

    def turn(step):
        dx, dy = panel.ax.transData.transform((200, 150))
        panel.canvas.callbacks.process(
            "scroll_event", MouseEvent("scroll_event", panel.canvas, dx, dy, step=step))

    for step in (0.4, 0.4):
        turn(step)
    assert seen == [] and panel._wheel == pytest.approx(0.8)
    turn(0.4)                                                 # 1.2: one notch, 0.2 left over
    # (Mouse events come in whole screen pixels: the point within a pixel.)
    assert len(seen) == 1 and seen[0][0] == 1 and panel._wheel == pytest.approx(0.2)
    assert seen[0][1:] == pytest.approx((200, 150), abs=1.0)
    turn(2.9)                                                 # 3.1: three at once
    assert seen[-1][0] == 3 and seen[-1][1:] == pytest.approx((200, 150), abs=1.0)
    assert panel._wheel == pytest.approx(0.1)
    # The other way: the leftover is forgotten, not subtracted.
    turn(0.8)
    turn(-0.5)
    assert len(seen) == 2 and panel._wheel == pytest.approx(-0.5)
    turn(-0.6)
    assert seen[-1][0] == -1 and seen[-1][1:] == pytest.approx((200, 150), abs=1.0)
    assert panel._wheel == pytest.approx(-0.1)
    # So it is when the pointer leaves the canvas.
    turn(-0.7)
    panel.canvas.callbacks.process("figure_leave_event",
                                   MouseEvent("figure_leave_event", panel.canvas, 0, 0))
    assert panel._wheel == 0.0
    turn(-0.7)
    assert len(seen) == 3
    # Nothing while a button is held down in a gesture.
    turn(0.7)                                                 # direction changed: starts at 0.7
    mouse(panel, "button_press_event", 100, 100)
    turn(5.0)
    mouse(panel, "button_release_event", 100, 100)
    assert len(seen) == 3


def test_wheel_keeps_region_and_line(loaded):
    controller, view, panel = loaded
    drag(panel, (150, 100), (250, 180))                       # region, in image pixels
    drag(panel, (160, 110), (240, 110), button=3)             # a line inside it
    panel.canvas.draw()
    region = controller._absolute(panel.roi).pixel_bounds()

    # Zooming in a little around its middle keeps both, at the same place of the image.
    wheel(panel, 200, 140, 2)
    assert controller._absolute(panel.roi).pixel_bounds() == pytest.approx(region, abs=1)
    line = panel.line
    assert line is not None and line.length == pytest.approx(80, abs=1.5)
    start = controller._absolute_point(line.x0, line.y0)
    assert start == pytest.approx((160, 110), abs=1.5)
    assert " nm | " in view._roi.text() and view._line.text() != u"<b>Line</b>&nbsp; \u2013"

    # Further in: the region no longer fits and is cut down to the view; the
    # line, with an end outside, goes.
    for _ in range(14):
        wheel(panel, controller.gray.shape[1] / 2.0, controller.gray.shape[0] / 2.0, 1)
    x0, y0, x1, y1 = view_bounds(controller)
    assert (x1 - x0) < 100
    inside = controller._absolute(panel.roi).pixel_bounds()
    assert inside == (max(x0, region[0]), max(y0, region[1]), min(x1, region[2]), min(y1, region[3]))
    assert panel.line is None and view._line.text() == u"<b>Line</b>&nbsp; \u2013"

    # Out again: the region stays what it has become, in the larger view.
    wheel(panel, 10, 10, -3)
    assert controller._absolute(panel.roi).pixel_bounds() == pytest.approx(inside, abs=1)
    # A region that has nothing in the new view is replaced by the whole view.
    controller.zoom(None)
    panel.set_roi(RotatedRect.from_bounds(10, 10, 60, 50))
    wheel(panel, 400, 280, 6)
    assert panel.roi == RotatedRect.full(controller.gray.shape)
    # The analysis works on what the wheel has put on the screen.
    controller.zoom(None)
    wheel(panel, 210, 150, 1)
    controller.reset_roi()
    result = controller.analyze()
    assert result is not None and result.shape == controller.gray.shape


def test_wheel_in_a_turned_view(loaded):
    controller, view, panel = loaded
    tilted = panel.set_roi(RotatedRect(210, 150, 200, 120, 30.0))
    assert controller.zoom(tilted)
    panel.canvas.draw()
    wheel(panel, 100, 60, 2)                                  # in: a part of the turned view
    inner = controller.viewport
    assert inner.angle == pytest.approx(30) and inner.width == pytest.approx(200 / 1.21, abs=1)
    assert (inner.cx, inner.cy) == pytest.approx((210, 150), abs=1)
    assert inner.inside(MICRO_SHAPE)
    for _ in range(40):                                       # out: ends at the whole image
        wheel(panel, 10, 10, -1)
        if controller.viewport is None:
            break
        assert controller.viewport.inside(MICRO_SHAPE, tolerance=1e-3)
    assert controller.viewport is None


def test_wheel_shows_a_large_image_quickly_first(program, tmp_path, qtbot):
    """Like resizing: thinned out and unsmoothed while the wheel turns, the
    real picture once it has come to rest."""
    import gui_image_panel
    controller, view, panel = program
    path = str(tmp_path / "large.tif")
    synthetic.save_tiff(path, synthetic.noise((1500, 1900), seed=3))
    assert controller.open_image(path)
    panel.canvas.draw()
    assert not panel._previewing                              # opening shows the real picture
    smoothing = panel._image.get_interpolation()
    for _ in range(3):                                        # three quick notches
        dx, dy = panel.ax.transData.transform((900, 700))
        panel.canvas.callbacks.process(
            "scroll_event", MouseEvent("scroll_event", panel.canvas, dx, dy, step=1))
        assert panel._previewing and panel._image.get_interpolation() == "nearest"
        assert panel._image.get_array().size <= gui_image_panel.PREVIEW_PIXELS
        panel.canvas.draw()
    shape = controller.gray.shape
    assert shape[0] * shape[1] > gui_image_panel.LARGE_PIXELS
    qtbot.wait(gui_image_panel.SETTLE_MS + 250)
    assert not panel._previewing and panel._image.get_array().shape == shape
    assert panel._image.get_interpolation() == smoothing
    # A view that is small enough is drawn properly at once ...
    controller.zoom_by(4.0, 500, 400)
    assert controller.gray.size <= gui_image_panel.LARGE_PIXELS and not panel._previewing
    # ... and so is a double click, which is a single step.
    controller.zoom(None)
    assert not panel._previewing and panel._image.get_array().shape == (1500, 1900)


# -- the color range of the spectrum ---------------------------------------------------
def result_wheel(canvas, x, y, step, shift=False):
    """Turn the wheel by *step* notches at the display point ``(x, y)`` of the
    result canvas."""
    options = {"modifiers": frozenset(["shift"])} if shift else {}
    try:
        event = MouseEvent("scroll_event", canvas, x, y, step=step, **options)
    except TypeError:                                   # Matplotlib before 3.7
        event = MouseEvent("scroll_event", canvas, x, y, step=step,
                           key="shift" if shift else None)
    canvas.callbacks.process("scroll_event", event)


@pytest.fixture
def spectrum(loaded, qtbot):
    """The result window after one analysis: ``(controller, results, canvas, places)``
    with *places* the display points in the middle of the spectrum, of its
    color bar and of the profile."""
    controller, view, panel = loaded
    canvas = show_result(view, qtbot)
    results = controller.result_panel
    image, bar = results.figure.nanoperiod_spectrum
    places = [tuple(ax.bbox.get_points().mean(axis=0))
              for ax in (image.axes, bar.ax, results.figure.nanoperiod_axes[1])]
    return controller, results, canvas, places


def test_wheel_narrows_and_widens_the_color_range(spectrum):
    from gui_result_panel import RANGE_ZOOM, RANGE_NARROWEST
    controller, results, canvas, (on_map, on_bar, on_profile) = spectrum
    low, high = widest = results.color_range
    width, middle = high - low, 0.5 * (low + high)

    def shown():
        low, high = results.color_range
        return high - low, 0.5 * (low + high)

    result_wheel(canvas, *on_map, step=1)                       # away from the user: narrower
    assert shown() == pytest.approx((width / RANGE_ZOOM, middle))
    result_wheel(canvas, *on_bar, step=2)                       # the color bar does the same
    assert shown() == pytest.approx((width / RANGE_ZOOM ** 3, middle))
    result_wheel(canvas, *on_profile, step=5)                   # the profile does nothing
    assert shown() == pytest.approx((width / RANGE_ZOOM ** 3, middle))
    result_wheel(canvas, *on_map, step=40)                      # no narrower than a quarter
    assert shown() == pytest.approx((RANGE_NARROWEST * width, middle))
    result_wheel(canvas, *on_map, step=-1)
    assert shown() == pytest.approx((RANGE_NARROWEST * width * RANGE_ZOOM, middle))
    result_wheel(canvas, *on_bar, step=-40)                     # no wider than at first, exactly
    assert results.color_range == widest
    # Fractions of a notch (touch pads) add up; the other way starts afresh.
    result_wheel(canvas, *on_map, step=0.5)
    assert results.color_range == widest
    result_wheel(canvas, *on_map, step=0.5)
    assert shown() == pytest.approx((width / RANGE_ZOOM, middle))
    result_wheel(canvas, *on_map, step=0.6)
    result_wheel(canvas, *on_map, step=-0.6)
    assert shown() == pytest.approx((width / RANGE_ZOOM, middle))


def test_shift_wheel_moves_the_color_range(spectrum):
    from gui_result_panel import RANGE_ZOOM, RANGE_SHIFT
    controller, results, canvas, (on_map, on_bar, on_profile) = spectrum
    widest_low, widest_high = results.color_range
    result_wheel(canvas, *on_map, step=5)
    low, high = results.color_range
    width = high - low
    result_wheel(canvas, *on_map, step=1, shift=True)            # up by a tenth of the range
    assert results.color_range == pytest.approx((low + RANGE_SHIFT * width, high + RANGE_SHIFT * width))
    result_wheel(canvas, *on_bar, step=-2, shift=True)           # down
    assert results.color_range == pytest.approx((low - RANGE_SHIFT * width, high - RANGE_SHIFT * width))
    result_wheel(canvas, *on_profile, step=1, shift=True)
    assert results.color_range == pytest.approx((low - RANGE_SHIFT * width, high - RANGE_SHIFT * width))
    result_wheel(canvas, *on_map, step=50, shift=True)           # not past the top of the widest range
    assert results.color_range == pytest.approx((widest_high - width, widest_high))
    # At the top the range cannot widen around its middle: it grows downwards.
    result_wheel(canvas, *on_map, step=-1)
    assert results.color_range == pytest.approx((widest_high - width * RANGE_ZOOM, widest_high))
    result_wheel(canvas, *on_map, step=-50, shift=True)          # nor past the bottom
    assert results.color_range[0] == pytest.approx(widest_low)
    # Pressing or releasing Shift starts the count of a notch afresh.
    before = results.color_range
    result_wheel(canvas, *on_map, step=0.5)
    result_wheel(canvas, *on_map, step=0.5, shift=True)
    assert results.color_range == before


def test_color_range_stays_for_the_same_spectrum(spectrum, qtbot):
    controller, results, canvas, (on_map, _, _) = spectrum
    result_wheel(canvas, *on_map, step=3)
    result_wheel(canvas, *on_map, step=1, shift=True)
    chosen = results.color_range
    controller.set_colormap("gray")                              # a menu redraws the figure
    controller.set_result_physical_unit(False)
    from spectrum import WEIGHTINGS
    controller.set_weighting(next(w for w in WEIGHTINGS if w != controller.weighting))
    assert results.color_range == pytest.approx(chosen)
    controller.view._analyze.click()                             # the same region: kept
    assert results.color_range == pytest.approx(chosen)
    controller.panel.set_roi(RotatedRect.from_bounds(20, 20, 400, 280))
    controller.view._analyze.click()                             # a new spectrum: its own range
    assert results.color_range == pytest.approx(results._widest)
    assert results.color_range != pytest.approx(chosen)


def test_qt_wheel_changes_the_color_range(spectrum):
    """Real Qt wheel events: upright ones, and sideways ones (a tilted wheel,
    a touch pad, Shift+wheel on macOS), which move the range like Shift+wheel."""
    from gui_qt import QtCore, QtGui, QtWidgets, qt
    from gui_result_panel import RANGE_ZOOM, RANGE_SHIFT
    controller, results, canvas, (on_map, _, _) = spectrum
    ratio = pixel_ratio(canvas)
    where = QtCore.QPointF(on_map[0] / ratio, (canvas.figure.bbox.height - on_map[1]) / ratio)

    def turn(x, y, shift=False):
        modifiers = qt.qt_enum("KeyboardModifier", "ShiftModifier" if shift else "NoModifier")
        event = QtGui.QWheelEvent(where, QtCore.QPointF(canvas.mapToGlobal(where.toPoint())),
                                  QtCore.QPoint(0, 0), QtCore.QPoint(x, y),
                                  qt.qt_enum("MouseButton", "NoButton"), modifiers,
                                  qt.qt_enum("ScrollPhase", "NoScrollPhase"), False)
        QtWidgets.QApplication.sendEvent(canvas, event)

    low, high = results.color_range
    turn(0, 120)
    assert results.color_range[1] - results.color_range[0] == pytest.approx((high - low) / RANGE_ZOOM)
    for _ in range(5):
        turn(0, 120)                                             # room to move in
    low, high = results.color_range
    # Shift+wheel, a sideways scroll, Shift with a sideways scroll, a mostly
    # sideways one: all move the range.
    for delta, shift, notches in (((0, 120), True, 1), ((120, 0), False, 1),
                                  ((-120, 0), True, -1), ((-240, 30), False, -2)):
        turn(*delta, shift=shift)
        step = notches * RANGE_SHIFT * (high - low)
        assert results.color_range == pytest.approx((low + step, high + step)), delta
        low, high = results.color_range


def test_spectrum_title_never_runs_into_its_legend(spectrum, qtbot):
    """The title of the spectrum moves above its legend whenever the two would
    run into each other as drawn (a zoom with the toolbar, a narrow window,
    a wide font), and comes back when they fit side by side."""
    import plotting
    controller, results, canvas, _ = spectrum
    figure = results.figure
    ax = figure.nanoperiod_axes[0]
    window = controller.view._result_window

    def drawn():
        """Title and legend as on the screen: ``(overlap, raised)``."""
        canvas.draw()
        renderer = canvas.get_renderer()
        title = plotting._spectrum_title(ax).get_window_extent(renderer)
        legend = ax.get_legend().get_window_extent(renderer)
        assert title.width > 20                              # the real title
        return (bool(title.x1 > legend.x0 and title.y0 < legend.y1),
                bool(title.y0 >= legend.y1 - 1))

    # A window with room for both on one line in any font (off-screen, the
    # canvas of a 640 px high window can be too low for that).
    window.resize(1180, 760)
    qtbot.waitUntil(lambda: canvas._picture is None, timeout=5000)
    assert drawn() == (False, False)                          # side by side
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    for scale in (0.6, 0.45, 0.3, 0.15):                      # narrower and narrower
        ax.set_xlim(scale * x0, scale * x1)
        overlap, raised = drawn()
        assert not overlap
    assert raised
    ax.set_xlim(x0, x1)
    assert drawn() == (False, False)
    # The tick labels of a zoomed-in view are longer, which a guess from the
    # size of the figure alone cannot know.
    ax.set_xlim(0.05 * x0, 0.05 * x1)
    ax.set_ylim(0.05 * y0, 0.05 * y1)
    assert drawn()[0] is False
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    # Narrow windows, at every width in between.
    for width in range(1180, 560, -80):
        window.resize(width, 640)
        qtbot.wait(canvas.SETTLE_MS + 50)
        assert drawn()[0] is False, width
    # Without the legend the title stays on its line.
    controller.view.show_message = \
        lambda title, message, on_result=False, warning=True: None    # (its warning)
    controller.set_show_legend(False)
    canvas.draw()
    assert getattr(figure, "nanoperiod_title_raised") is False


def test_spectrum_tick_labels_never_run_into_each_other(spectrum, qtbot):
    """However narrow the spectrum (a zoom with the toolbar, a narrow window),
    its tick labels stand apart; the full view keeps its usual ticks."""
    controller, results, canvas, _ = spectrum
    ax = results.figure.nanoperiod_axes[0]
    window = controller.view._result_window

    def labels(axis):
        """Display boxes of the tick labels inside the view, in order."""
        canvas.draw()
        renderer = canvas.get_renderer()
        low, high = sorted(axis.get_view_interval())
        boxes = [tick.label1.get_window_extent(renderer) for tick in axis.get_major_ticks()
                 if tick.label1.get_visible() and tick.label1.get_text()
                 and low <= tick.get_loc() <= high]
        assert boxes                                          # never none at all
        return boxes

    def apart(axis):
        boxes = labels(axis)
        if axis is ax.xaxis:
            return all(a.x1 <= b.x0 for a, b in zip(boxes, boxes[1:]))
        boxes.sort(key=lambda box: box.y0)
        return all(a.y1 <= b.y0 for a, b in zip(boxes, boxes[1:]))

    assert len(labels(ax.xaxis)) >= 4 and len(labels(ax.yaxis)) >= 4
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    for scale in (0.7, 0.5, 0.3, 0.2, 0.12, 0.07, 0.03):     # narrow strips, then small squares
        ax.set_xlim(scale * x0, scale * x1)
        assert apart(ax.xaxis) and apart(ax.yaxis), scale
        ax.set_ylim(scale * y0, scale * y1)
        assert apart(ax.xaxis) and apart(ax.yaxis), scale
        ax.set_ylim(y0, y1)
    ax.set_xlim(x0, x1)
    for width in range(1180, 560, -60):
        window.resize(width, 640)
        qtbot.wait(canvas.SETTLE_MS + 50)
        assert apart(ax.xaxis) and apart(ax.yaxis), width


def test_color_bar_keeps_its_decimals(spectrum):
    """However the range is narrowed, widened or moved, the labels of the color
    bar keep the number of decimals the narrowest range needs."""
    controller, results, canvas, (on_map, _, _) = spectrum
    bar = results.figure.nanoperiod_spectrum[1]

    def decimals():
        canvas.draw()
        texts = [t.get_text() for t in bar.ax.get_yticklabels() if t.get_text()]
        assert len(texts) >= 2
        return set(len(t.partition(".")[2]) for t in texts)

    seen = decimals()
    assert len(seen) == 1
    for step, shift in [(1, False)] * 16 + [(1, True)] * 4 + [(-1, False)] * 16 + [(-1, True)] * 8:
        result_wheel(canvas, *on_map, step=step, shift=shift)
        assert decimals() == seen, results.color_range
    # Narrowest: the ticks need these decimals (they are not all zeros there).
    result_wheel(canvas, *on_map, step=20)
    canvas.draw()
    values = [float(t.get_text().replace(u"−", u"-")) for t in bar.ax.get_yticklabels()
              if t.get_text()]
    places = seen.pop()
    assert any(abs(v * 10 ** (places - 1) - round(v * 10 ** (places - 1))) > 1e-6 for v in values)


@pytest.mark.parametrize("scale", ["1.25", "1.5"])
def test_partial_repaints_leave_no_lines(frame_path, scale):
    """Dragging a region and turning the wheel over the spectrum repaint only
    parts of their canvases; at a scaling like 125 % those parts must still
    match a full drawing exactly (no light lines along their edges).  Run in
    a process of its own, since Qt takes the scaling only at its start."""
    import subprocess
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "repaint_check.py")
    environment = dict(os.environ, PYTHONIOENCODING="utf-8")
    environment.pop("QT_SCALE_FACTOR", None)
    output = subprocess.run([sys.executable, script, scale, frame_path], env=environment,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True, timeout=300)
    assert output.returncode == 0, output.stderr
    counts = dict(line.split() for line in output.stdout.splitlines() if line.strip())
    assert counts == {"main": "0", "result": "0"}, output.stdout


# -- layout of the main window, middle click -----------------------------------------
def test_main_window_layout(program, frame_path, qtbot):
    import os
    controller, view, panel = program
    # Before an image: an empty read-only path, and Calibrate is disabled.
    assert view._path.isReadOnly() and view._path.text() == "" and not view._calibrate.isEnabled()
    assert controller.open_image(frame_path)
    assert view._path.text() == os.path.abspath(frame_path) == view._path.toolTip()
    assert view._path.cursorPosition() == 0                   # shown from its beginning
    # It has the background of the window and the text cursor.
    from gui_qt import QtGui, qt
    roles = QtGui.QPalette
    assert view._path.palette().color(qt.enum(roles, "ColorRole", "Base")) == \
        view.window.palette().color(qt.enum(roles, "ColorRole", "Window"))
    assert view._path.cursor().shape() == qt.qt_enum("CursorShape", "IBeamCursor")
    # The button that opens an image: inside the field at its right end, with
    # an arrow, and the text stops short of it.
    button = view._open.geometry()
    assert view._open.parent() is view._path and view._path.rect().contains(button)
    assert view._path.width() - button.right() - 1 < 6 and button.left() > 0
    assert abs(button.center().y() - view._path.rect().center().y()) <= 1
    assert view._open.cursor().shape() == qt.qt_enum("CursorShape", "ArrowCursor")
    assert view._path.textMargins().right() == button.width()
    assert view._copy.isEnabled()
    # The painted background is checked with the text taken out for a moment:
    # how far the path reaches depends on its length (the temporary folder)
    # and on the font, which off-screen is whatever the font folder offers.
    path = view._path.text()
    view._path.setText("")
    picture = view._path.grab().toImage()
    view._path.setText(path)
    view._path.setCursorPosition(0)
    assert picture.pixelColor(button.left() - 6, picture.height() // 2) == \
        view.window.palette().color(qt.enum(roles, "ColorRole", "Window"))
    assert view._calibrate.isEnabled()                        # with an image: the dialog
    # Even the smallest window leaves the path a useful width.
    import gui_qt
    view.window.resize(100, 100)
    qtbot.wait(30)
    assert view._path.width() >= gui_qt.PATH_MINIMUM_WIDTH
    # The lines below never wrap: too long, they are cut short at the end,
    # the heading kept, and the whole text is the tooltip.
    height = view._status.height()
    view.set_status(u"A long status line " * 20)
    view.set_roi_text(u"a long region text " * 10)
    for label in (view._status, view._roi):
        assert label.shown_text().endswith((u"…", u"..."))
        assert label.toolTip() == label.text() and label.height() == height
    assert view._roi.shown_text().startswith(u"<b>Region</b>&nbsp; a long")
    assert view._roi.text() == u"<b>Region</b>&nbsp; " + u"a long region text " * 10
    view.set_status(u"Short")
    assert view._status.shown_text() == u"Short" and view._status.toolTip() == u""
    # No wider than its text needs.  (Compared with the text itself, not with
    # another button: with a wide fallback font both can come out equal.)
    metrics = view._analyze.fontMetrics()
    assert view._analyze.width() == gui_qt.qt.text_width(
        metrics, view._analyze.text().replace("&", "")) + gui_qt.ANALYZE_PADDING
    controller.calibrate_dialog()                             # does nothing, and does not fail
    assert view._full.toolTip().startswith("Ctrl+A\nSelect everything")
    assert view._full.toolTip().endswith("\nA click with the middle mouse button on the image "
                                         "does the same")
    assert view._analyze.toolTip() == "Ctrl+Return\nFourier-analyze the selected region"
    view.window.resize(1000, 800)
    qtbot.wait(30)

    def box(widget):
        corner = widget.mapTo(view.window, widget.rect().topLeft())
        return corner.x(), corner.y(), corner.x() + widget.width(), corner.y() + widget.height()

    # One row: path, Full viewport, Copy region, Calibrate, Auto contrast, Physical unit.
    row = [box(w) for w in (view._path, view._full, view._copy, view._calibrate, view._contrast,
                            view._physical)]
    assert all(a[2] <= b[0] for a, b in zip(row, row[1:]))    # left to right, no overlap
    assert len(set((a[1] + a[3]) // 2 for a in row)) <= 2     # on one line (centers agree)
    # The path takes the width that is left; the others keep theirs.
    widths = [b[2] - b[0] for b in row]
    view.window.resize(1300, 800)
    qtbot.wait(30)
    wider = [box(w)[2] - box(w)[0] for w in (view._path, view._full, view._copy, view._calibrate,
                                             view._contrast, view._physical)]
    assert wider[0] == widths[0] + 300 and wider[1:] == widths[1:]

    # Analyze: right of the two lines of labels and as high as both.
    scale, scalebar, viewport, original, analyze = [
        box(w) for w in (view._scale, view._scalebar, view._viewport, view._original, view._analyze)]
    assert analyze[0] >= max(scalebar[2], original[2]) and analyze[1] <= scale[1] + 1
    assert analyze[3] >= viewport[3] - 1 and (analyze[3] - analyze[1]) > 1.6 * (scale[3] - scale[1])
    assert analyze[1] > row[0][3] - 1                         # below the row of controls
    # The two halves share what is left of the width.
    assert scale[0] == viewport[0] and scalebar[0] == original[0]
    assert (scale[2] - scale[0]) == pytest.approx(scalebar[2] - scalebar[0], abs=2)
    assert analyze[2] - analyze[0] < 0.2 * (scale[2] - scale[0] + scalebar[2] - scalebar[0])


def test_middle_click_selects_the_whole_view(loaded):
    controller, view, panel = loaded
    drag(panel, (100, 80), (300, 200))
    assert panel.roi != RotatedRect.full(MICRO_SHAPE)
    mouse(panel, "motion_notify_event", 200, 150)             # inside, away from the outline
    hint = view._status.text()
    mouse(panel, "button_press_event", 200, 150, button=2)
    mouse(panel, "button_release_event", 200, 150, button=2)
    assert panel.roi == RotatedRect.full(MICRO_SHAPE) and not panel.interaction.active
    assert "(840,600) nm" in view._roi.text() and view._status.text() == hint
    # In a zoomed view it is that view which is selected, as with the button.
    drag(panel, (100, 80), (300, 200))
    controller.zoom(panel.roi)
    panel.canvas.draw()
    drag(panel, (20, 10), (120, 70))
    mouse(panel, "button_press_event", 50, 50, button=2)
    assert panel.roi == RotatedRect.full((120, 200)) and controller.viewport is not None
    # Not in the middle of a drag.
    mouse(panel, "button_press_event", 30, 30)
    mouse(panel, "motion_notify_event", 90, 60)
    mouse(panel, "button_press_event", 60, 40, button=2)
    assert panel.interaction.active
    mouse(panel, "button_release_event", 90, 60)
    assert panel.roi.pixel_bounds() == pytest.approx((30, 30, 90, 60), abs=1)


# -- the Graph menu -------------------------------------------------------------------
def test_graph_options(loaded):
    import plotting
    from matplotlib.colors import to_hex
    from gui_controller import LEGEND_OFF_WARNING
    controller, view, panel = loaded
    shown = []
    view.show_message = lambda title, message, on_result=False, warning=True: shown.append(
        (title, message, on_result))
    view._analyze.click()
    results, canvas = controller.result_panel, view._result_canvas
    figure = results.figure
    grid, legend = view._graph_actions["show_grid"], view._graph_actions["show_legend"]
    assert grid.isCheckable() and grid.isChecked() and legend.isCheckable() and legend.isChecked()
    canvas.draw()

    def grid_lines():
        return [line for line in figure.get_axes()[1].get_xgridlines() if line.get_visible()]

    def legends():
        return [ax.get_legend() for ax in figure.get_axes()]

    assert grid_lines() and all(l.get_visible() for l in legends())

    # Show grid: the grid of the profile, nothing else.
    grid.trigger()
    canvas.draw()
    assert not controller.show_grid and not grid.isChecked() and not grid_lines()
    assert all(l.get_visible() for l in legends()) and shown == []
    grid.trigger()
    canvas.draw()
    assert controller.show_grid and grid_lines()

    # A hidden line: its legend entry is written fainter, the others are not.
    results.set_visible("background", False)
    texts = dict((t.get_text(), to_hex(t.get_color())) for t in legends()[1].get_texts())
    assert texts["Background"] == plotting.INK_HIDDEN
    assert texts["Fitted peak"] == plotting.INK_SECONDARY
    results.set_visible("circle", False)
    assert to_hex(legends()[0].get_texts()[0].get_color()) == plotting.INK_HIDDEN
    results.set_visible("circle", True)
    assert to_hex(legends()[0].get_texts()[0].get_color()) == plotting.INK_SECONDARY
    # Also after the legend has been made anew (a resize does that).
    plotting.adapt_layout(figure)
    texts = dict((t.get_text(), to_hex(t.get_color())) for t in legends()[1].get_texts())
    assert texts["Background"] == plotting.INK_HIDDEN

    # Show legend off: both legends go, with a warning about hidden lines.
    legend.trigger()
    canvas.draw()
    assert not controller.show_legend and not legend.isChecked()
    assert not any(l.get_visible() for l in legends())
    # (The message belongs to the result window, where the menu is.)
    assert shown == [(u"Show Legend", LEGEND_OFF_WARNING, True)]
    # Without a legend there is no entry to click: the hidden line stays hidden ...
    assert "background" in results.hidden
    box = legends()[1].get_texts()[2].get_window_extent(canvas.get_renderer())
    assert results.target_at(0.5 * (box.x0 + box.x1), 0.5 * (box.y0 + box.y1)) != "background"
    # ... and the choice holds for the next drawing and across a resize.
    view._scale_actions["log-log"].trigger()
    plotting.adapt_layout(figure)
    assert not any(l.get_visible() for l in legends())
    # On again: no warning, the entries are back, and a click restores the line.
    legend.trigger()
    canvas.draw()
    assert controller.show_legend and all(l.get_visible() for l in legends()) and len(shown) == 1
    entry = [t for t in legends()[1].get_texts() if t.get_text() == "Background"][0]
    assert to_hex(entry.get_color()) == plotting.INK_HIDDEN
    box = entry.get_window_extent(canvas.get_renderer())
    result_mouse(canvas, "button_press_event", 0.5 * (box.x0 + box.x1), 0.5 * (box.y0 + box.y1), 1)
    assert "background" not in results.hidden
    entry = [t for t in legends()[1].get_texts() if t.get_text() == "Background"][0]
    assert to_hex(entry.get_color()) == plotting.INK_SECONDARY


def test_save_plots(loaded, tmp_path):
    import plotting
    from PIL import Image
    controller, view, panel = loaded
    assert controller.save_plot("spectrum") is None           # no result yet: nothing happens
    view._analyze.click()
    canvas = view._result_canvas
    canvas.draw()
    asked = []

    def choose(path, index=0):
        def ask(title, suggestion, formats):
            asked.append((title, suggestion, formats))
            return path, index
        view.ask_save_path = ask

    sizes = {}
    for which, action in (("spectrum", "save_spectrum"), ("profile", "save_profile")):
        first = 1 if which == "spectrum" else 2           # the pictures come after the data types
        # PNG: 300 dpi, transparent background, only that plot.
        target = str(tmp_path / (which + ".png"))
        choose(target, first)
        view._graph_actions[action].trigger()
        picture = Image.open(target)
        assert picture.mode == "RGBA" and picture.getpixel((2, 2))[3] == 0     # transparent
        dpi = picture.info["dpi"]
        assert dpi[0] == pytest.approx(300, abs=1) and dpi[1] == pytest.approx(300, abs=1)
        sizes[which] = picture.size
        box = controller.result_panel.figure.nanoperiod_axes[plotting.PLOTS.index(which)] \
            .get_tightbbox(canvas.get_renderer())
        assert picture.size[0] == pytest.approx(3 * box.width + 2 * 0.05 * 300, rel=0.03)
        assert picture.size[1] == pytest.approx(3 * box.height + 2 * 0.05 * 300, rel=0.03)
        assert view._status.text() == u"Saved %s" % target
        # The second type: the same picture at 96 dpi.
        small = str(tmp_path / (which + "_96.png"))
        choose(small, first + 1)
        view._graph_actions[action].trigger()
        low = Image.open(small)
        assert low.info["dpi"][0] == pytest.approx(96, abs=1)
        assert low.size[0] == pytest.approx(picture.size[0] * 96 / 300.0, abs=2)
        # SVG with the text as outlines: no text elements at all.
        shapes = str(tmp_path / (which + "_outlines.svg"))
        choose(shapes, first + 3)
        view._graph_actions[action].trigger()
        assert "<text" not in open(shapes, encoding="utf-8").read()
        # SVG: the texts are text, not outlines.
        target = str(tmp_path / (which + ".svg"))
        choose(target, first + 2)
        view._graph_actions[action].trigger()
        drawing = open(target, encoding="utf-8").read()
        assert "<text" in drawing and "<svg" in drawing
        title = "Power spectrum" if which == "spectrum" else "Azimuthal profile"
        other = "Azimuthal profile" if which == "spectrum" else "Power spectrum"
        assert title in drawing and "texture.tif" not in drawing               # not the heading
        assert other not in drawing                           # and nothing of the other plot
    assert sizes["spectrum"] != sizes["profile"]
    # The dialog proposes a name next to the image and offers the numbers
    # first, then the pictures.
    pictures = [("PNG image, 300 DPI", "png"), ("PNG image, 96 DPI", "png"),
                ("SVG, editable texts", "svg"), ("SVG, text as outlines", "svg")]
    title, suggestion, formats = asked[0]
    assert title == "Save Power Spectrum" and suggestion.endswith("texture_spectrum.npz")
    assert os.path.dirname(suggestion) == os.path.dirname(controller.image.path)
    assert formats == [("NumPy archive, whole spectrum", "npz")] + pictures
    title, suggestion, formats = asked[4]
    assert title == "Save Azimuthal Profile" and suggestion.endswith("texture_profile.csv")
    assert formats == [("Comma-separated values", "csv"), ("Tab-separated values", "tsv")] + pictures
    # The figure on screen is as before (the heading is back, the resolution too).
    figure = controller.result_panel.figure
    assert figure.nanoperiod_heading.get_visible() and figure.dpi == pytest.approx(100, rel=0.5)
    assert all(ax.get_visible() for ax in figure.get_axes())
    # Saving leaves the layout as settled (plotting.settle_layout): no
    # automatic layout is switched on again.
    engine = getattr(figure, "get_layout_engine", None)
    assert engine is None or type(engine()).__name__ == "PlaceHolderLayoutEngine"
    # Cancelled, or a type that cannot be written: nothing is saved.
    choose(u"", -1)
    assert controller.save_plot("profile") is None
    errors = []
    view.show_message = lambda title, message, on_result=False, warning=True: \
        errors.append((message, on_result))
    assert controller.save_plot("profile", str(tmp_path / "profile.pdf")) is None
    assert errors[0][1] is True
    assert len(errors) == 1 and not (tmp_path / "profile.pdf").exists()
    # What is hidden on screen is hidden in the file.
    controller.result_panel.set_visible("circle", False)
    with_circle = open(str(tmp_path / "spectrum.svg"), encoding="utf-8").read()
    controller.save_plot("spectrum", str(tmp_path / "bare.svg"))
    assert len(open(str(tmp_path / "bare.svg"), encoding="utf-8").read()) < len(with_circle)


def test_save_data(loaded, tmp_path):
    controller, view, panel = loaded
    controller.set_flat_field(True)               # (both corrections in the files)
    controller.set_weighting(0)                   # (unweighted: no column for the curve)
    view._analyze.click()
    result = controller.result
    target = str(tmp_path / "numbers.csv")
    view.ask_save_path = lambda title, suggestion, formats: (target, 0)     # the first type
    view._graph_actions["save_profile"].trigger()
    assert view._status.text() == u"Saved %s" % target
    lines = open(target, encoding="ascii").read().split("\n")
    head = [line[2:] for line in lines if line.startswith("# ")]
    # (The image with its full path.)
    assert head[0].startswith("NanoPeriod")
    assert "Image: %s" % os.path.abspath(controller.image.path) in head
    assert any(line.startswith("Fitted k0 = ") for line in head)
    assert any("Spacing L0 = 1/k0 = %.8g nm" % result.spacing in line for line in head)
    # The corrections made: the flat field, and the floor taken off the I column.
    assert "Flat field: a Gaussian blur of sigma = %.8g px subtracted from the region before " \
        "the FFT" % result.flat_field in head
    # (No commas but in the path of the image: a spreadsheet keeps each line in one cell.)
    assert not any("," in line for line in head if not line.startswith("Image: "))
    assert any(line.startswith("Spectral subtraction from I: a noise floor of %.8g (a.u.); "
                               "the median" % result.noise_floor)
               for line in head)
    body = [line for line in lines if line and not line.startswith("#")]
    assert body[0] == ("k (1/nm),spacing (nm),I (a.u.),raw I (a.u.),pixels,fit (a.u.),"
                       "background (a.u.)")
    rows = [line.split(",") for line in body[1:]]
    assert len(rows) == len(result.frequency) and all(len(row) == 7 for row in rows)
    k = np.array([float(row[0]) for row in rows])
    assert k == pytest.approx(result.frequency / NM_PER_PIXEL)
    assert np.array([float(row[2]) for row in rows]) == pytest.approx(result.profile, rel=1e-6)
    # Raw: as measured on the region as it was (the first pass, with its floor).
    raw = result.first_pass.profile + result.first_pass.noise_floor
    assert np.array([float(row[3]) for row in rows]) == pytest.approx(raw, rel=1e-6)
    assert rows[0][1] == "" and float(rows[5][1]) == pytest.approx(1.0 / k[5])
    fitted = [i for i, row in enumerate(rows) if row[5]]
    assert fitted == list(range(result.fit.first, result.fit.last + 1))
    peak = result.peak.index
    assert float(rows[peak][5]) == pytest.approx(float(result.fit(result.frequency[peak])), rel=1e-6)
    assert float(rows[peak][6]) < float(rows[peak][5])

    # Tab-separated, with a weighting and in pixels: one more column, other units.
    view._weighting_actions[2].trigger()
    view._result_physical.trigger()
    tsv = controller.save_plot("profile", str(tmp_path / "numbers.tsv"))
    lines = open(tsv, encoding="ascii").read().split("\n")
    body = [line for line in lines if line and not line.startswith("#")]
    assert body[0].split("\t") == ["k (1/px)", "spacing (px)", "I (a.u.)", "raw I (a.u.)",
                                   "k^2I(k) (a.u.)", "pixels", "fit (a.u.)", "background (a.u.)"]
    assert any("fitted to $k^2I(k)$ between" in line for line in lines)
    assert any("Unit of length: px" in line for line in lines)
    row = body[1 + controller.result.peak.index].split("\t")
    assert float(row[4]) == pytest.approx(float(row[2]) * (float(row[0])) ** 2, rel=1e-5)
    view.ask_save_path = lambda title, suggestion, formats: (u"", -1)
    assert controller.save_plot("profile") is None            # cancelled

    # The whole 2-D spectrum, whatever part is shown, as it was analyzed,
    # with its axes, the pixel size and the fit.
    target = str(tmp_path / "spectrum.npz")
    view.ask_save_path = lambda title, suggestion, formats: (target, 0)
    view._graph_actions["save_spectrum"].trigger()
    assert view._status.text() == u"Saved %s" % target
    result = controller.result                    # (in pixels on screen; the file has the size)
    saved = np.load(target)                       # (no pickled objects: allow_pickle stays off)
    assert sorted(saved.files) == ["fit_model", "fitted_to", "flat_field_sigma", "is_primary", "k0",
                                   "k_extent", "length_unit", "noise_floor", "pixel_size", "power",
                                   "sigma"]
    assert saved["is_primary"].dtype == bool and bool(saved["is_primary"])
    power = saved["power"]
    height, width = result.shape
    assert power.shape == (height, width) and power.dtype == np.float32
    assert np.array_equal(power, result.whole())
    # The extent: minimum and maximum of k_x, then of k_y, at the outer edges
    # of the outer cells; zero frequency in the middle of cell [h // 2, w // 2].
    x_min, x_max, y_min, y_max = saved["k_extent"]
    assert (x_max - x_min) == pytest.approx(1.0) and (y_max - y_min) == pytest.approx(1.0)
    assert x_min + (width // 2 + 0.5) / width == pytest.approx(0.0, abs=1e-12)
    assert y_min + (height // 2 + 0.5) / height == pytest.approx(0.0, abs=1e-12)
    # The shown center is the middle of it.
    rows, cols = result.view.shape
    assert np.array_equal(power[height // 2 - rows // 2:height // 2 + rows // 2,
                                width // 2 - cols // 2:width // 2 + cols // 2], result.view)
    unit, per_pixel = result.length_unit
    assert str(saved["length_unit"]) == unit == "nm" and float(saved["pixel_size"]) == per_pixel
    assert float(saved["k0"]) == result.fit.center and float(saved["sigma"]) == result.fit.sigma
    assert str(saved["fitted_to"]) == "k^2I(k)"           # the weighting chosen above
    assert str(saved["fit_model"]) == "gaussian"
    assert float(saved["flat_field_sigma"]) == result.flat_field
    assert float(saved["noise_floor"]) == result.noise_floor
    saved.close()
    # Not a type on offer: refused.  (Written directly, another name stays
    # as it is, which np.savez alone would not do.)  An uncalibrated result
    # has no pixel size.
    errors = []
    view.show_message = lambda title, message, on_result=False, warning=True: errors.append(title)
    assert controller.save_plot("spectrum", str(tmp_path / "plain.dat")) is None
    assert errors == ["Save Power Spectrum"] and not (tmp_path / "plain.dat").exists()
    import spectrum
    spectrum.write_spectrum(result.with_pixel_size(None), str(tmp_path / "plain.dat"))
    with np.load(str(tmp_path / "plain.dat")) as plain:
        assert str(plain["length_unit"]) == "px" and float(plain["pixel_size"]) == 1.0
        assert np.array_equal(plain["power"], power)
    # Micrometers are written in plain ASCII, and the pixel size in them.
    spectrum.write_spectrum(result.with_pixel_size(2000.0), str(tmp_path / "large.npz"))
    with np.load(str(tmp_path / "large.npz")) as large:
        assert str(large["length_unit"]) == "um" and float(large["pixel_size"]) == pytest.approx(2.0)


def test_full_range(loaded):
    import plotting
    controller, view, panel = loaded
    controller.set_weighting(0)                   # (the profile itself is plotted)
    view._analyze.click()
    figure, canvas = view._result_canvas.figure, view._result_canvas
    option = view._graph_actions["full_range"]
    assert option.isCheckable() and not option.isChecked() and not controller.full_range
    result = controller.result
    k = result.frequency / NM_PER_PIXEL
    canvas.draw()
    ax = figure.get_axes()[1]
    assert ax.get_xlim()[1] < 0.9 * k[-1]                     # the neighborhood of the peak

    option.trigger()
    canvas.draw()
    ax = figure.get_axes()[1]
    assert controller.full_range and option.isChecked()
    # All frequencies up to the Nyquist limit, and the whole curve from ring 1 on.
    assert ax.get_xlim() == pytest.approx((0.0, k[-1]))
    low, high = ax.get_ylim()
    # (Less the noise floor, the profile scatters about zero at high k: the
    # logarithmic axis reaches down to the weak positive values, not to the
    # smallest, nor to a fixed number of decades below the top; every peak in
    # view lies above it.)
    positive = result.profile[1:][result.profile[1:] > 0]
    assert high >= result.profile[1:].max()
    assert low == pytest.approx(min([0.6 * np.percentile(positive, plotting.LOG_BOTTOM_PERCENTILE)]
                                    + [0.5 * result.profile[peak.index] for peak in result.peaks
                                       if result.profile[peak.index] > 0]))
    data = ax.get_lines()[0]
    assert len(data.get_xdata()) == len(k) - 1 and data.get_xdata()[0] == pytest.approx(k[1])
    # Also with a logarithmic frequency axis, which cannot start at zero.
    view._scale_actions["log-log"].trigger()
    ax = figure.get_axes()[1]
    assert ax.get_xlim() == pytest.approx((k[1], k[-1])) and option.isChecked()
    option.trigger()
    assert not controller.full_range and figure.get_axes()[1].get_xlim()[1] < 0.9 * k[-1]


def test_full_range_spectrum(loaded):
    """"Full range" also shows the whole 2-D spectrum, in the same colors
    (the color range, also one set with the wheel, stays).  The full
    spectrum is kept while it is shown, and only then."""
    controller, view, panel = loaded
    view._analyze.click()
    figure, canvas = view._result_canvas.figure, view._result_canvas
    result = controller.result
    spectrum_axes = figure.nanoperiod_axes[0]
    nyquist_x = 0.5 / NM_PER_PIXEL
    assert spectrum_axes.get_xlim()[1] < 0.9 * nyquist_x      # the center only
    image = figure.nanoperiod_spectrum[0]
    assert image.get_array().shape == result.view.shape
    assert result._kept[0] is None                            # only the half is kept
    controller.result_panel.zoom_range(1)                     # a narrower color range
    narrowed = controller.result_panel.color_range

    view._graph_actions["full_range"].trigger()
    canvas.draw()
    spectrum_axes = figure.nanoperiod_axes[0]
    image = figure.nanoperiod_spectrum[0]
    assert image.get_array().shape == result.shape
    kept = result.whole()
    assert kept is not None and kept is result.whole()        # kept, not made anew
    assert spectrum_axes.get_xlim() == pytest.approx((-nyquist_x, nyquist_x), rel=0.01)
    assert abs(spectrum_axes.get_ylim()[0]) == pytest.approx(0.5 / NM_PER_PIXEL, rel=0.01)
    assert controller.result_panel.color_range == pytest.approx(narrowed)
    view._weighting_actions[1].trigger()                      # still kept for the new fit
    assert controller.result.whole() is kept
    assert controller.result_panel.color_range == pytest.approx(narrowed)

    view._graph_actions["full_range"].trigger()
    image = figure.nanoperiod_spectrum[0]
    assert image.get_array().shape == result.view.shape
    assert controller.result_panel.color_range == pytest.approx(narrowed)
    assert result._kept[0] is None and controller.result.whole() is not kept      # let go


def test_font(loaded):
    import matplotlib
    import plotting
    from gui_qt import _FontDialog
    controller, view, panel = loaded
    before = dict((key, matplotlib.rcParams[key]) for key in ("font.family", "mathtext.fontset"))
    families = plotting.font_families()
    assert "DejaVu Sans" in families and families == sorted(families, key=lambda n: (n.lower(), n))
    assert plotting.current_font() == "DejaVu Sans"
    view._analyze.click()
    figure, canvas = view._result_canvas.figure, view._result_canvas
    other = [name for name in ("DejaVu Serif", "DejaVu Sans Mono") if name in families][0]

    def fonts():
        texts = [figure.nanoperiod_heading, figure.get_axes()[1].xaxis.label,
                 figure.get_axes()[0].get_legend().get_texts()[0]]
        texts += figure.get_axes()[1].get_xticklabels()[:2]
        return set(text.get_fontproperties().get_name() for text in texts)

    try:
        def pick(dialog):
            assert isinstance(dialog, _FontDialog) and dialog.parent() is view._result_window
            assert dialog.windowTitle() == "Graph Font Family" and dialog.chosen() == "DejaVu Sans"
            box = dialog.combo
            assert box.isEditable() and box.currentText() == "DejaVu Sans"
            # A fixed size: the smallest that holds everything.
            assert dialog.minimumSize() == dialog.maximumSize()
            assert dialog.width() == round(1.5 * dialog.minimumSizeHint().width())
            assert dialog.height() == dialog.minimumSizeHint().height()
            assert [box.itemText(i) for i in range(box.count())] == families
            assert (dialog.ok.text(), dialog.cancel.text()) == ("&OK", "&Cancel")
            assert dialog.ok.isDefault()
            # A text that is no font: OK is refused with a message, the dialog stays.
            refused = []
            dialog.warn = refused.append
            box.setEditText(u"No Such Font At All")
            assert dialog.chosen() is None
            dialog.accept()
            assert len(refused) == 1 and "No Such Font At All" in refused[0]
            assert dialog.result() == 0 and box.count() == len(families)   # nothing was added
            sample = dialog.sample.font().family()
            # Typing a name finds it, whatever the case; the sample follows.
            box.setEditText(other.upper() + "  ")
            assert dialog.chosen() == other and dialog.sample.font().family() == other
            assert sample != other
            # So does picking it from the list.
            box.setCurrentIndex(families.index("DejaVu Sans"))
            assert dialog.chosen() == "DejaVu Sans"
            box.setCurrentIndex(families.index(other))
            return True

        seen = answer(view, pick)
        view._graph_actions["font"].trigger()                 # "Font..."
        canvas.draw()
        assert len(seen) == 1 and controller.font == other
        assert fonts() == {other} and plotting.current_font() == other
        size = figure.nanoperiod_heading.get_fontsize()
        assert size == 11                                     # only the family changes
        # It holds for the next drawings; the dialog then opens on it.
        view._scale_actions["log-log"].trigger()
        canvas.draw()
        assert fonts() == {other}
        answer(view, lambda dialog: dialog.chosen() == other and False)
        assert not controller.choose_font() and controller.font == other      # cancelled
        # Back to the default.
        assert controller.set_font(None)
        canvas.draw()
        assert fonts() == {"DejaVu Sans"}
        with pytest.raises(ValueError):
            controller.set_font("No Such Font At All")
    finally:
        plotting.use_font(None)
    assert dict((key, matplotlib.rcParams[key]) for key in before) == before


def test_font_dialog_previews_and_drops_down(loaded, qtbot):
    """The sample shows the family named in the box (or named last); while a
    list is open, the name under the mouse, else the list's current entry;
    however a list closes, the named family again.  The sample is above the
    box, and the lists always drop down, no lower than the screen allows.
    All that also after a garbage collection while the dialog is open."""
    import gc
    import plotting
    from gui_qt import DROP_DOWN_ROWS, QtCore, QtWidgets, _drop_below, _FontDialog, qt
    controller, view, panel = loaded
    view._analyze.click()
    families = plotting.font_families()
    serif = [name for name in ("DejaVu Serif", "DejaVu Sans Mono") if name in families][0]
    mono = [name for name in ("DejaVu Sans Mono", "Courier New") if name in families
            and name != serif][0]
    dialog = _FontDialog(view._result_window, families, "DejaVu Sans")
    leave = qt.enum(QtCore.QEvent, "Type", "Leave")

    def sample():
        return dialog.sample.font().family()

    try:
        box = dialog.combo
        assert dialog.layout().indexOf(dialog.sample) < dialog.layout().indexOf(box)
        dialog.show()
        gc.collect()                                    # (before the test refers to the lists)
        list_view = box.view()
        highlighted = qt.text_highlighted(box)
        # Signals from a list that is not open change nothing.
        list_view.entered.emit(box.model().index(families.index(serif), 0))
        highlighted.emit(serif)
        assert sample() == "DejaVu Sans"

        # The box's list: the name under the mouse (in any style: hovering
        # need not make it the current entry), the one chosen with the arrow
        # keys, the current entry when the mouse leaves the list.
        box.showPopup()
        assert list_view.window().isVisible() and list_view.hasMouseTracking()
        list_view.entered.emit(box.model().index(families.index(serif), 0))
        assert sample() == serif and dialog.chosen() == "DejaVu Sans"
        highlighted.emit(mono)
        assert sample() == mono
        list_view.setCurrentIndex(box.model().index(families.index(mono), 0))
        list_view.entered.emit(box.model().index(families.index(serif), 0))
        QtWidgets.QApplication.sendEvent(list_view.viewport(), QtCore.QEvent(leave))
        assert sample() == mono
        # Closed without a choice (hidePopup here; Esc or a click elsewhere
        # close the pop-up window without the box's hidePopup): the named one.
        box.hidePopup()
        assert sample() == "DejaVu Sans"
        box.showPopup()
        list_view.entered.emit(box.model().index(families.index(serif), 0))
        list_view.window().hide()
        assert sample() == "DejaVu Sans" and dialog.chosen() == "DejaVu Sans"

        # Half typed: the sample keeps the family named last.
        box.setEditText(u"dej")
        assert dialog.chosen() is None and sample() == "DejaVu Sans"
        box.setEditText(serif.lower())
        assert sample() == serif
        box.setEditText(u"dej")
        assert sample() == serif
        # The list of names matching what is typed, likewise.
        popup = box.completer().popup()
        assert popup.hasMouseTracking()
        box.lineEdit().setFocus()
        box.lineEdit().selectAll()
        qtbot.keyClicks(box.lineEdit(), u"dejavu")
        if not popup.isVisible():                       # (a platform may not show it)
            box.completer().complete()
        assert popup.isVisible()
        named = dialog.chosen() or serif
        match = popup.model().index(1, 0)
        popup.entered.emit(match)
        assert sample() == match.data()
        popup.hide()
        assert sample() == named

        # Placing a list: right below the box, as high as Qt made it but no
        # lower than the bottom of the screen, at least DROP_DOWN_ROWS rows.
        popup = box.view().window()
        screen = qt.available_geometry(box)
        below = box.mapToGlobal(QtCore.QPoint(0, box.height())).y()
        row = list_view.sizeHintForRow(0)
        for top, height in ((below - 300, 200), (below + 50, 4000), (below - 40, 30)):
            popup.setGeometry(10, top, 250, height)
            _drop_below(popup, box, list_view)
            geometry = popup.geometry()
            assert geometry.top() == below and geometry.left() == 10
            room = screen.bottom() + 1 - below
            assert geometry.height() == min(height, max(room, geometry.height()))
            if height >= 4000 and room > DROP_DOWN_ROWS * row + 20:
                assert geometry.bottom() == screen.bottom()       # cut at the bottom of the screen
    finally:
        dialog.deleteLater()


def test_dialogs_have_no_help_button(loaded):
    """No "?" in the title bar of a dialog (Qt 5 adds it on Windows)."""
    from gui_qt import QtWidgets, qt
    controller, view, panel = loaded
    hint = qt.qt_enum("WindowType", "WindowContextHelpButtonHint")
    dialog = QtWidgets.QDialog(view.window)
    dialog.setWindowFlags(dialog.windowFlags() | hint)       # as Qt 5 makes them
    assert dialog.windowFlags() & hint
    qt.without_help_button(dialog)
    assert not dialog.windowFlags() & hint
    qt.without_help_button(dialog)                            # nothing to do: unchanged
    assert not dialog.windowFlags() & hint
    # Every dialog of the program runs through _exec_dialog, which takes it off.
    seen = []
    original = qt.exec_
    try:
        qt.exec_ = lambda target: seen.append(bool(target.windowFlags() & hint))
        other = QtWidgets.QDialog(view.window)
        other.setWindowFlags(other.windowFlags() | hint)
        type(view)._exec_dialog(view, other)
    finally:
        qt.exec_ = original
    assert seen == [False]
    dialog.deleteLater()
    other.deleteLater()


def test_result_figure_has_no_margin(loaded):
    """The result figure reaches the edges of the window and the menu bar;
    its own padding keeps its texts about as far from the edges as the
    footer (toolbar and texts) is kept by its margins."""
    import plotting
    from gui_qt import RESULT_FOOTER_MARGINS
    controller, view, panel = loaded
    view._analyze.click()
    canvas, content = view._result_canvas, view._result_window.centralWidget()
    canvas.draw()
    assert canvas.geometry().left() == canvas.geometry().top() == 0
    assert canvas.width() == content.width()
    assert view._result_toolbar.geometry().left() >= RESULT_FOOTER_MARGINS[0]
    figure = canvas.figure
    ratio = figure.dpi / 100.0                                # device pixels per screen pixel
    pad = plotting.LAYOUT_PADS["w_pad"] * 100.0              # in screen pixels
    assert pad == pytest.approx(RESULT_FOOTER_MARGINS[0], abs=1)
    # What is drawn keeps about that distance from every edge of the canvas.
    pixels = np.asarray(canvas.buffer_rgba())[:, :, :3].astype(int)
    rows, cols = np.nonzero(np.abs(pixels - 255).sum(axis=2) > 60)
    height, width = pixels.shape[:2]
    for gap in (cols.min(), rows.min(), width - 1 - cols.max(), height - 1 - rows.max()):
        assert pad - 3 <= gap / ratio <= pad + 4


def test_messages_belong_to_the_window_they_arise_in(loaded):
    from gui_qt import qt, QtWidgets
    if qt.major < 6 and QtWidgets.QApplication.platformName() == "offscreen":
        pytest.skip("Qt 5 crashes when a QMessageBox is shown on the off-screen platform")
    controller, view, panel = loaded
    view._analyze.click()
    view.show_message(u"Test", u"in the result window", on_result=True)
    assert view._message.parent() is view._result_window
    view._message.close()
    view.show_message(u"Test", u"in the main window")
    assert view._message.parent() is view.window
    view._message.close()


def test_save_dialog_tells_the_chosen_type(loaded, monkeypatch):
    from gui_qt import qt
    controller, view, panel = loaded
    formats = [("PNG image, 300 DPI", "png"), ("PNG image, 96 DPI", "png"),
               ("SVG, editable texts", "svg"), ("SVG, text as outlines", "svg")]
    filters = [u"%s (*.%s)" % pair for pair in formats]
    answers = []
    monkeypatch.setattr(qt, "save_file_name",
                        lambda parent, caption, directory, offered: (
                            answers.append(offered), reply)[1])
    reply = ("C:/x/plot.png", filters[1])
    assert view.ask_save_path("t", "C:/x/plot.png", formats) == ("C:/x/plot.png", 1)
    assert answers[0] == u";;".join(filters)
    reply = ("C:/x/plot", filters[3])                         # no extension typed: it is added
    assert view.ask_save_path("t", "", formats) == ("C:/x/plot.svg", 3)
    reply = ("C:/x/plot.svg", filters[0])                     # the extension of another type
    assert view.ask_save_path("t", "", formats) == ("C:/x/plot.svg", 2)
    reply = ("C:/x/plot.v2", filters[1])                      # a dot in the name is no extension
    assert view.ask_save_path("t", "", formats) == ("C:/x/plot.v2.png", 1)
    reply = ("", "")
    assert view.ask_save_path("t", "", formats) == ("", -1)


def test_clicking_a_peak_marker_fits_that_peak(program, tmp_path, monkeypatch, qtbot):
    """The marker of a peak that is not fitted is a switch: a hand over it,
    and a click fits that peak instead, in the plots, the text, the status
    line and the saved table; the primary peak then has a marker of its own
    (in the color of the data), which goes back.  The choice stays through
    another weighting and the "Processing" menu; a new analysis starts with
    the primary peak.  Every peak but the one fitted has a marker, also
    outside the view."""
    import plotting
    from matplotlib.backend_tools import cursors
    from matplotlib.colors import to_hex
    controller, view, panel = program
    image = synthetic.ring_texture((300, 420), 0.06, 0.006, seed=3) + synthetic.ring_texture(
        (300, 420), 0.13, 0.008, seed=4, contrast=12.0, mean=0.0, noise_sigma=0.0)
    path = str(tmp_path / "two rings.tif")
    synthetic.save_tiff(path, synthetic.to_uint8(image))
    assert controller.open_image(path)
    panel.canvas.draw()
    canvas = show_result(view, qtbot)
    first = controller.result
    assert len(first.peaks) == 2 and first.selected == first.primary == 0
    results = controller.result_panel
    colors = plotting.PALETTES[results.figure.nanoperiod_scheme]
    shown = []
    monkeypatch.setattr(canvas, "set_cursor", shown.append, raising=False)

    def markers():
        return [(index, (to_hex(marker.get_color()), to_hex(marker.get_markeredgecolor())),
                 tuple(marker.get_transform().transform(marker.get_xydata())[0]))
                for index, marker in plotting.peak_markers(results.figure)]

    other = (colors["ink_secondary"], colors["surface"])
    primary = (colors["primary_marker"], colors["ink_secondary"])

    def click(index):
        point = [where for number, _, where in markers() if number == index][0]
        result_mouse(canvas, "motion_notify_event", *point)
        assert shown[-1] == cursors.HAND and results.target_at(*point) == index
        result_mouse(canvas, "button_press_event", *(point + (1,)))

    assert [(index, color) for index, color, _ in markers()] == [(1, other)]
    click(1)
    chosen = controller.result
    assert chosen.selected == 1 and chosen.fit.center == pytest.approx(0.13, rel=0.04)
    assert view._status.text().startswith(u"Result: " + chosen.summary() +
                                          u", Gaussian fit to kI(k) at the selected peak, with ")
    assert u"Gaussian fitted to kI(k) at the selected peak: " in view._result_details.text()
    assert u"The primary peak (\u25bd) is at spacing " in view._result_details.text()
    assert [(index, color) for index, color, _ in markers()] == [(0, primary)]
    # Larger where the plot has room for the normal legend, smaller where not.
    marker = plotting.peak_markers(results.figure)[0][1]
    assert marker.get_markersize() == plotting.PEAK_MARKER_SIZE
    profile_axes = results.figure.nanoperiod_axes[1]
    profile_axes.nanoperiod_place_legend(1.0, 1.0)
    assert marker.get_markersize() == plotting.COMPACT_MARKER_SIZE
    profile_axes.nanoperiod_place_legend(5.0, 3.5)
    # Both peaks in view; the circle of the peak fitted in the spectrum.
    spectrum_axes, profile_axes = results.figure.nanoperiod_axes
    low, high = profile_axes.get_xlim()
    assert low <= first.peak.frequency and 1.3 * chosen.fit.center < high
    circle = [artists[0] for name, _, artists in plotting.fit_artists(results.figure)
              if name == "circle"][0]
    assert np.hypot(*circle.get_xydata().T).max() == pytest.approx(chosen.fit.center)
    # Another weighting, and the corrections: the same peak; back: the same fit.
    assert controller.set_weighting(2) and controller.result.selected == 1
    controller.set_weighting(chosen.weighting)
    assert controller.result.selected == 1 and controller.result.fit.center == chosen.fit.center
    controller.set_spectral_subtraction(False)
    assert controller.result.selected == 1 and controller.result.noise_floor is None
    controller.set_spectral_subtraction(True)
    assert controller.result.selected == 1 and controller.result.fit.center == chosen.fit.center
    # The table is of the peak fitted.
    target = str(tmp_path / "two rings.csv")
    assert controller.save_plot("profile", target) == target
    head = [line[2:].rstrip("\n") for line in open(target, encoding="ascii")
            if line.startswith("# ")]
    assert any(line.startswith("Peak fitted: a selected one in place of the primary peak")
               for line in head)
    assert "Fitted k0 = %.8g 1/px; standard deviation sigma = %.8g 1/px" % (
        chosen.fit.center, chosen.fit.sigma) in head
    # Back to the primary peak: the result as analyzed.
    canvas.draw()
    click(0)
    assert controller.result.selected == 0 and controller.result.fit.center == first.fit.center
    assert view._status.text().startswith(u"Result: " + first.summary() + u", Gaussian fit to "
                                          u"kI(k) at the primary peak, with ")
    assert [(index, color) for index, color, _ in markers()] == [(1, other)]
    # A marker outside the view is there too, for a pan to bring in.
    spectrum_axes, profile_axes = results.figure.nanoperiod_axes
    profile_axes.set_xlim(0.0, 0.1)
    canvas.draw()
    assert [index for index, _, _ in markers()] == [1]
    assert results.target_at(*markers()[0][2]) is None        # (not clickable outside)
    profile_axes.set_xlim(0.0, 0.2)
    canvas.draw()
    click(1)
    assert controller.result.selected == 1
    # Analyze on the same region: nothing is computed again, the choice stays.
    kept = controller.result
    view._analyze.click()
    assert controller.result is kept
    # A new analysis (of another region): the primary peak.
    controller.panel.set_roi(RotatedRect.from_bounds(20, 20, 400, 280))
    view._analyze.click()
    assert controller.result is not kept
    assert controller.result.selected == controller.result.primary


def test_new_text_below_the_result_is_laid_out_before_drawing(loaded, qtbot):
    """A text below the figure with more lines takes room from the canvas
    at once, so that the figure is drawn at its new size, not stretched
    under "Pending redraw..." until the size has settled (that is for
    resizing the window by hand)."""
    controller, view, panel = loaded
    canvas = show_result(view, qtbot)
    height = canvas.height()
    headline, lines = controller._result_text(controller._shown_result())
    view.show_result(u"test", headline, lines + [[(u"Note:", u"One more line.")]] * 3)
    assert canvas.height() < height             # laid out already
    canvas.draw()
    assert canvas._picture is None              # drawn at the new size, nothing stretched
    qtbot.wait(50)
    assert canvas._picture is None and not canvas._settle.isActive()


def test_redrawing_shows_the_wait_cursor(loaded, qtbot, monkeypatch):
    """Every drawing of the result figure, and computing a result anew,
    happen under the wait cursor over all windows: after a resize, another
    option, another peak."""
    from gui_qt import QtWidgets
    from matplotlib.figure import Figure
    controller, view, panel = loaded
    canvas = show_result(view, qtbot)
    seen = []
    draw = Figure.draw

    def watched(figure, renderer):
        cursor = QtWidgets.QApplication.overrideCursor()
        seen.append(cursor.shape() if cursor is not None else None)
        return draw(figure, renderer)

    monkeypatch.setattr(Figure, "draw", watched)
    wait = __import__("gui_qt").qt.qt_enum("CursorShape", "WaitCursor")
    controller.set_full_range(True)
    canvas.draw()
    view._result_window.resize(view._result_window.width() + 40, view._result_window.height())
    qtbot.waitUntil(lambda: canvas._picture is None and not canvas._settle.isActive(),
                    timeout=5000)
    canvas.draw()
    assert seen and all(shape == wait for shape in seen)
    assert QtWidgets.QApplication.overrideCursor() is None          # restored afterwards
    # Computing: the view's busy cursor (nesting blocks share it).
    busy = []
    monkeypatch.setattr(view, "set_busy", busy.append)
    controller.set_spectral_subtraction(False)
    assert busy == [True, False]


def test_result_window_minimum_height_follows_the_text(loaded, qtbot):
    """The text below the figure wraps into more lines in a narrow window;
    the window's minimum height grows with it, so that at that height the
    canvas (never smaller than its minimum) does not reach under the
    toolbar and the text."""
    import gui_qt
    controller, view, panel = loaded
    show_result(view, qtbot)
    window, canvas, toolbar = view._result_window, view._result_canvas, view._result_toolbar
    content = window.centralWidget()
    heights = {}
    for width in (gui_qt.RESULT_MINIMUM[0], 1400):
        window.resize(width, window.height())
        qtbot.wait(20)
        heights[width] = window.minimumHeight()
        window.resize(width, window.minimumHeight())        # (off-screen Qt does not hold it)
        qtbot.wait(20)
        toolbar_top = toolbar.mapTo(content, toolbar.rect().topLeft()).y()
        details = view._result_details
        assert canvas.height() >= gui_qt.RESULT_MINIMUM[1]
        assert canvas.geometry().bottom() < toolbar_top
        assert details.mapTo(content, details.rect().bottomLeft()).y() <= content.height()
    assert heights[gui_qt.RESULT_MINIMUM[0]] > heights[1400]  # more lines when narrow


def test_whole_pixels_also_when_only_a_trace_is_missing(loaded):
    """A width converted to inches and back may come out a trace short
    (994.9999999999999), which Matplotlib's picture cuts down by a whole
    pixel: the last column of the canvas would show nothing (and the right
    side of a frame there would be missing).  The panel adds it back."""
    controller, view, panel = loaded
    figure, dpi = panel.figure, panel.figure.dpi
    height = figure.get_size_inches()[1]
    lossy = []
    for width in range(400, 2000):
        figure.set_size_inches(width / dpi, height, forward=False)
        if int(figure.bbox.width) != width:
            lossy.append(width)
    if not lossy:
        pytest.skip("no width at %g dpi comes back short" % dpi)
    for width in lossy[:20]:
        figure.set_size_inches(width / dpi, height, forward=False)
        panel._whole_pixels()
        # (The picture itself: Matplotlib 3.11 forgives the missing trace.)
        assert int(panel.canvas.get_renderer().width) == width


def test_pending_note_in_the_scheme_of_the_plots(loaded, monkeypatch):
    """The first analysis in the dark scheme: the empty figure, the canvas
    around the note and the note itself are dark before anything is drawn."""
    import plotting
    import spectrum
    controller, view, panel = loaded
    controller.set_result_scheme("dark")
    seen = {}
    original = spectrum.analyze

    def watched(*arguments, **options):
        canvas = view._result_canvas
        seen["scheme"] = canvas.figure.nanoperiod_scheme
        seen["corner"] = canvas.grab().toImage().pixelColor(3, 3).name()
        return original(*arguments, **options)

    monkeypatch.setattr(spectrum, "analyze", watched)
    view._analyze.click()
    assert seen == dict(scheme="dark", corner=plotting.PALETTES["dark"]["surface"])


def test_whole_pixel_helpers():
    """A size within a few units in the last place of a whole number
    is that number, a real fraction is truncated; the inches chosen make
    exactly the whole pixels asked for, and the picture Matplotlib makes has
    them (the probe agrees with what Agg allocates)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from compat import picture_size
    from gui_image_panel import fit_to_whole_pixels, inches_for, whole_pixels
    assert whole_pixels(994.9999999999999) == 995 and whole_pixels(995.0000000000001) == 995
    assert whole_pixels(633.75) == 633 and whole_pixels(1000.0) == 1000
    assert whole_pixels(999.9) == 999                         # a real fraction
    for dpi in (96.0, 100.0, 120.0, 125.0, 150.0, 100.0 * 100.0 / 96.0):
        figure = Figure(dpi=dpi)
        canvas = FigureCanvasAgg(figure)
        for width in range(300, 2001, 7):
            figure.set_size_inches(inches_for(width, dpi), inches_for(width - 100, dpi))
            assert int(figure.bbox.width) == width and int(figure.bbox.height) == width - 100
            assert figure.bbox.width - width <= 4 * np.spacing(float(width))
            assert picture_size(canvas) == (width, width - 100)
        # A size a trace short, and a real fraction: both sized to whole pixels.
        for asked, expected in ((float(np.nextafter(995.0, 0.0)), 995), (633.75, 633)):
            figure.set_size_inches(asked / dpi, 400.0 / dpi)
            assert fit_to_whole_pixels(figure) == (expected, 400)
            canvas.draw()
            assert canvas.buffer_rgba().shape[:2] == (400, expected)    # what Agg made


def test_dark_title_bars_asked_only_where_qt_cannot(loaded, monkeypatch):
    """--ui-mode dark where Qt cannot be asked for a color scheme: Windows is
    asked for dark title bars (Qt is asked otherwise, and the system's mode
    and light leave them to Windows); not off Qt's Windows platform."""
    import gui_qt
    from gui_qt import QtGui, QtWidgets, qt
    controller, view, panel = loaded
    backend = controller.backend
    application = QtWidgets.QApplication.instance()
    style = qt.style_name(application.style())
    palette = QtGui.QPalette(QtWidgets.QApplication.palette())
    asked = []
    monkeypatch.setattr(gui_qt, "dark_title_bars", lambda app: asked.append(app))
    monkeypatch.delenv("QT_STYLE_OVERRIDE", raising=False)
    try:
        for can_ask, mode, expected in ((False, "dark", 1), (False, "light", 0), (False, None, 0),
                                        (True, "dark", 0)):
            monkeypatch.setattr(qt, "can_request_color_scheme",
                                lambda app, can_ask=can_ask: can_ask)
            del asked[:]
            assert backend.set_ui_mode(mode) is None
            assert len(asked) == expected, (can_ask, mode)
            application.setStyle(style)
            application.setPalette(palette)
        monkeypatch.undo()
        if application.platformName() != "windows":
            assert gui_qt.dark_title_bars(application) is False
    finally:
        backend.ui_mode = None
        application.setStyle(style)
        application.setPalette(palette)
        _settle_events(application)


def test_windows_versions_with_dark_title_bars():
    import gui_win32_compat
    support = gui_win32_compat._support
    assert support((6, 1, 7601)) == (False, False)              # Windows 7
    assert support((10, 0, 17134)) == (False, False)            # Windows 10 1803
    assert support((10, 0, 17763)) == (True, False)             # 1809
    assert support((10, 0, 18362)) == (True, True)              # 1903
    assert support((10, 0, 26100)) == (True, True)              # Windows 11
    assert support((10, 1, 100)) == (True, True)                # a later Windows


def _menu_item_picture(style, checked, exclusive, text_color, width=200, height=32):
    """A single menu entry as *style* draws it, on gray, with *text_color*."""
    from gui_qt import QtCore, QtGui, QtWidgets, qt
    item = QtWidgets.QStyleOptionMenuItem
    option = item()
    option.rect = QtCore.QRect(0, 0, width, height)
    option.text = "Entry"
    option.checked = checked
    option.checkType = qt.enum(item, "CheckType", "Exclusive" if exclusive else "NonExclusive")
    option.menuItemType = qt.enum(item, "MenuItemType", "Normal")
    option.menuHasCheckableItems = True
    option.state = qt.enum(QtWidgets.QStyle, "StateFlag", "State_Enabled")
    palette = QtGui.QPalette(QtWidgets.QApplication.palette())
    palette.setColor(qt.enum(QtGui.QPalette, "ColorRole", "Text"), QtGui.QColor(text_color))
    option.palette = palette
    option.font = QtWidgets.QApplication.font()
    option.fontMetrics = QtGui.QFontMetrics(option.font)
    picture = QtGui.QImage(width, height, qt.enum(QtGui.QImage, "Format", "Format_ARGB32"))
    picture.fill(QtGui.QColor("#808080"))
    painter = QtGui.QPainter(picture)
    style.drawControl(qt.enum(QtWidgets.QStyle, "ControlElement", "CE_MenuItem"), option, painter, None)
    painter.end()
    return picture


def _changed_box(first, second):
    """(left, right, top, bottom) of the pixels that differ, or None."""
    changed = [(x, y) for y in range(first.height()) for x in range(first.width())
               if first.pixel(x, y) != second.pixel(x, y)]
    if not changed:
        return None
    xs, ys = [x for x, y in changed], [y for x, y in changed]
    return min(xs), max(xs), min(ys), max(ys)


def _windows11():
    from gui_qt import QtWidgets
    if os.name != "nt" or "windows11" not in [k.lower() for k in QtWidgets.QStyleFactory.keys()]:
        pytest.skip("no windows11 style here")
    return QtWidgets.QStyleFactory.create("windows11")


def test_radio_menu_style_puts_a_dot_where_the_check_mark_was(loaded):
    """The windows11 style inside gui_win32_compat.radio_menu_style: the
    chosen entry of a single-choice group gets a dot in the text color, in
    the box where windows11 puts its check mark (which this Qt must still
    put there); everything else is drawn as windows11 draws it."""
    import gui_win32_compat as win32
    from gui_qt import qt
    base = _windows11()
    style = win32.radio_menu_style(qt)
    height = 32
    box = (2 + win32.CHECK_OFFSET, 2 + win32.CHECK_OFFSET + 16, 2, height - 2)
    for text in ("#000000", "#ffffff"):
        # Where windows11's own check mark is.
        left, right, top, bottom = _changed_box(_menu_item_picture(base, True, False, text),
                                                _menu_item_picture(base, False, False, text))
        assert box[0] <= left and right < box[1] and box[2] <= top and bottom < box[3]
        # Not single-choice, or not chosen: as windows11.
        for checked, exclusive in ((True, False), (False, True)):
            assert _changed_box(_menu_item_picture(style, checked, exclusive, text),
                                _menu_item_picture(base, checked, exclusive, text)) is None
        # Chosen: the entry without its mark, and a round dot in the box.
        dot = _menu_item_picture(style, True, True, text)
        left, right, top, bottom = _changed_box(dot, _menu_item_picture(base, False, True, text))
        assert box[0] <= left and right < box[1] and box[2] <= top and bottom < box[3]
        assert abs((right - left) - (bottom - top)) <= 1
        center = dot.pixelColor((left + right) // 2, (top + bottom) // 2).name()
        assert center == text


def test_radio_menus_only_with_windows11(loaded):
    """radio_menus: with the windows11 style, the menus given (only those)
    get the style with dots, which still goes by its name; with another
    style, the application's again."""
    import gui_qt
    from gui_qt import QtWidgets, qt
    _windows11()
    application = QtWidgets.QApplication.instance()
    style = qt.style_name(application.style())
    menus = (QtWidgets.QMenu(), QtWidgets.QMenu())
    other = QtWidgets.QMenu()
    try:
        application.setStyle("windows11")
        assert gui_qt.radio_menus(menus)
        for menu in menus:
            assert isinstance(menu.style(), QtWidgets.QProxyStyle)
            assert qt.style_name(menu.style()) == "windows11"
        assert menus[0].style() is menus[1].style()             # one style for all
        assert other.style() is application.style()
        application.setStyle("Fusion")
        assert not gui_qt.radio_menus(menus)
        assert all(menu.style() is application.style() for menu in menus)
    finally:
        application.setStyle(style)
        _settle_events(application)


def test_new_ui_mode_renews_the_style_of_the_menus(loaded):
    """windows11 takes some colors from the UI mode when it is made: after a
    new mode the result window's menus get a new style with dots."""
    import gui_qt
    from gui_qt import QtGui, QtWidgets, qt
    controller, view, panel = loaded
    _windows11()
    application = QtWidgets.QApplication.instance()
    style = qt.style_name(application.style())
    palette = QtGui.QPalette(QtWidgets.QApplication.palette())
    menus = (QtWidgets.QMenu(),)
    kept = view._result_menus
    try:
        application.setStyle("windows11")
        view._result_menus = menus
        view._refresh_ui_mode()
        before = menus[0].style()
        assert isinstance(before, QtWidgets.QProxyStyle)
        application.setPalette(gui_qt.ui_palette(not gui_qt.is_dark_palette(palette),
                                                 application.style()))
        view._refresh_ui_mode()
        assert isinstance(menus[0].style(), QtWidgets.QProxyStyle)
        assert menus[0].style() is not before
    finally:
        view._result_menus = kept
        application.setStyle(style)
        application.setPalette(palette)
        _settle_events(application)
