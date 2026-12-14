# -*- coding: utf-8 -*-
"""The measuring line: geometry and mouse logic, and its use in the window."""

import numpy as np
import pytest
from matplotlib.backend_bases import KeyEvent, MouseEvent

import ruler
from ruler import Ruler, RulerInteraction

SHAPE = (300, 400)          # height, width
TOL = 6.0


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ends, length, angle", [
    ((10, 20, 110, 20), 100.0, 0.0),
    ((110, 20, 10, 20), 100.0, 180.0),          # the line is directed: start -> end
    ((10, 20, 10, 70), 50.0, -90.0),            # pointing down on screen
    ((10, 70, 10, 20), 50.0, 90.0),             # pointing up
    ((0, 100, 100, 0), 141.42136, 45.0),        # rising to the right on screen
    ((0, 0, 100, 100), 141.42136, -45.0),       # falling to the right
    ((100, 100, 0, 0), 141.42136, 135.0),
    ((5, 5, 5, 5), 0.0, 0.0),
])
def test_length_and_angle(ends, length, angle):
    line = Ruler(*ends)
    assert line.length == pytest.approx(length, abs=1e-4)
    assert line.angle == pytest.approx(angle)


def test_hit_test():
    line = Ruler(100, 100, 200, 100)
    assert ruler.hit_test(line, 102, 103, TOL) == "start"
    assert ruler.hit_test(line, 197, 99, TOL) == "end"
    assert ruler.hit_test(line, 150, 104, TOL) == "body"
    assert ruler.hit_test(line, 150, 110, TOL) is None
    assert ruler.hit_test(line, 215, 100, TOL) is None       # beyond the end
    assert ruler.hit_test(None, 150, 100, TOL) is None


# ---------------------------------------------------------------------------
# gestures
# ---------------------------------------------------------------------------
def test_drag_draws_a_line_on_release():
    interaction = RulerInteraction(SHAPE)
    assert interaction.line is None and interaction.current is None
    assert interaction.press(50, 60, TOL, new=True) == "create"
    preview = interaction.drag(150, 110, False)
    assert preview == Ruler(50, 60, 150, 110) and interaction.line is None
    line, changed = interaction.release(170, 120, False)
    assert changed and line == Ruler(50, 60, 170, 120) and not interaction.active


def test_shift_keeps_the_line_horizontal_or_vertical():
    interaction = RulerInteraction(SHAPE)
    interaction.press(100, 100, TOL, new=True)
    assert interaction.drag(180, 120, True) == Ruler(100, 100, 180, 100)
    assert interaction.drag(110, 190, True) == Ruler(100, 100, 100, 190)
    # Shift is followed continuously.
    assert interaction.drag(110, 190, False) == Ruler(100, 100, 110, 190)
    line, _ = interaction.release(40, 95, True)
    assert line == Ruler(100, 100, 40, 100) and line.angle == 180


def test_a_new_line_replaces_the_old_one_but_a_click_does_not():
    interaction = RulerInteraction(SHAPE)
    interaction.press(50, 60, TOL, new=True)
    interaction.release(150, 60, False)
    old = interaction.line.copy()
    interaction.press(200, 200, TOL, new=True)
    assert interaction.current == old                         # still shown before the drag
    line, changed = interaction.release(201, 200, False)      # a click
    assert not changed and line == old
    interaction.press(200, 200, TOL, new=True)
    assert interaction.drag(260, 240, False) == Ruler(200, 200, 260, 240)
    assert interaction.current != old                         # the old one is gone meanwhile
    line, changed = interaction.release(260, 240, False)
    assert changed and line == Ruler(200, 200, 260, 240)


def test_dragging_an_end_moves_it():
    interaction = RulerInteraction(SHAPE)
    interaction.press(100, 100, TOL, new=True)
    interaction.release(200, 100, False)
    # Works without asking for a new line (left button) ...
    assert interaction.press(203, 98, TOL, new=False) == "move"
    assert interaction.drag(203, 98, False) == Ruler(100, 100, 200, 100)     # no jump
    assert interaction.drag(253, 148, False) == Ruler(100, 100, 250, 150)    # grab offset kept
    line, changed = interaction.release(253, 148, True)                      # Shift: axis-aligned
    assert changed and line == Ruler(100, 100, 250, 100)
    # ... and with it (right button): the start can be grabbed too.
    assert interaction.press(100, 100, TOL, new=True) == "move"
    line, _ = interaction.release(120, 180, False)
    assert sorted([line.point("start"), line.point("end")]) == [(120.0, 180.0), (250.0, 100.0)]
    # Away from the line nothing is grabbed with the left button.
    assert interaction.press(50, 250, TOL, new=False) is None and not interaction.active


@pytest.mark.parametrize("new", [False, True])
def test_dragging_the_line_moves_it_within_the_image(new):
    interaction = RulerInteraction(SHAPE)
    interaction.press(100, 100, TOL, new=True)
    interaction.release(200, 150, False)
    # The line itself away from the ends, with either button.
    assert interaction.press(150, 127, TOL, new=new) == "translate"
    assert interaction.drag(150.5, 127, False) == Ruler(100, 100, 200, 150)  # still a click
    assert interaction.drag(170, 157, False) == Ruler(120, 130, 220, 180)
    # It stops at the border of the image, keeping its length and direction.
    assert interaction.drag(400, -100, True) == Ruler(300, 0, 400, 50)
    line, changed = interaction.release(-500, 500, False)
    assert changed and line == Ruler(0, 250, 100, 300)
    # A click on it changes nothing.
    interaction.press(50, 275, TOL)
    assert interaction.release(50, 275, False) == (Ruler(0, 250, 100, 300), False)


def test_line_stays_inside_the_image_and_can_be_removed():
    interaction = RulerInteraction(SHAPE)
    interaction.press(380, 280, TOL, new=True)
    line, _ = interaction.release(900, 900, False)
    assert line == Ruler(380, 280, 400, 300)
    assert interaction.remove() and interaction.line is None
    assert not interaction.remove()
    interaction.press(10, 10, TOL, new=True)
    interaction.drag(60, 60, False)
    interaction.cancel()
    assert interaction.line is None and not interaction.active


# ---------------------------------------------------------------------------
# in the window
# ---------------------------------------------------------------------------
pytest.importorskip("pytestqt")

import gui_base  # noqa: E402
import gui_image_panel  # noqa: E402
import synthetic  # noqa: E402
from compat import pixel_ratio  # noqa: E402
from roi import RotatedRect  # noqa: E402

NM_PER_PIXEL = 2.0


@pytest.fixture
def program(qtbot, tmp_path):
    from gui_controller import Controller
    micro = synthetic.noise((300, 420), seed=31)
    path = str(tmp_path / "noise.tif")
    synthetic.save_tiff(path, micro)
    backend = gui_base.load_backend("qt")
    controller = Controller(backend, user_nm_per_pixel=NM_PER_PIXEL)
    view = controller.view
    qtbot.addWidget(view.window)
    view.window.resize(900, 760)
    view.show()
    qtbot.waitExposed(view.window)
    assert controller.open_image(path)
    controller.panel.canvas.draw()
    yield controller, view, controller.panel
    backend.process_events()
    view.close()


def mouse(panel, name, x, y, button=1, shift=False, dblclick=False, alt=False):
    dx, dy = panel.ax.transData.transform((x, y))
    options = dict(button=button, dblclick=dblclick) if name == "button_press_event" \
        else dict(button=button)
    keys = (["alt"] if alt else []) + (["shift"] if shift else [])
    try:
        event = MouseEvent(name, panel.canvas, dx, dy, modifiers=keys, **options)
    except TypeError:                        # Matplotlib without the modifiers argument
        event = MouseEvent(name, panel.canvas, dx, dy, key="+".join(keys) or None, **options)
    panel.canvas.callbacks.process(name, event)


def drag(panel, start, end, button=1, shift=False, alt=False):
    mouse(panel, "button_press_event", start[0], start[1], button, shift, alt=alt)
    mouse(panel, "motion_notify_event", end[0], end[1], button, shift, alt=alt)
    mouse(panel, "button_release_event", end[0], end[1], button, shift, alt=alt)


def test_right_drag_measures_and_reports(program):
    controller, view, panel = program
    before = panel.roi.copy()
    drag(panel, (100, 100), (200, 100), button=3)
    line = panel.line
    assert line.length == pytest.approx(100, abs=1.5) and abs(line.angle) < 1.0
    assert panel.roi == before                                # the region is untouched
    assert view._line.text() == u"<b>Line</b>&nbsp; %.0f nm | %+.1f°" % (
        line.length * NM_PER_PIXEL, line.angle + 0.0)
    view._physical.click()                                    # pixels instead of nm
    import units                                              # (three significant digits)
    assert view._line.text() == u"<b>Line</b>&nbsp; %s px | %+.1f°" % (
        units.format_significant(line.length), line.angle + 0.0)
    assert view._roi.text() == u"<b>Region</b>&nbsp; (420,300) px | +0.0°"
    view._physical.click()
    assert " nm | " in view._line.text() and " nm | " in view._roi.text()

    # Shift: exactly horizontal or vertical; the new line replaces the old one.
    drag(panel, (150, 50), (160, 220), button=3, shift=True)
    assert panel.line.angle == -90 and panel.line.x0 == panel.line.x1     # drawn downwards
    assert panel.line.length == pytest.approx(170, abs=1.5)
    assert view._line.text().endswith(u"nm | -90.0°")

    # The line survives an analysis without a result; the reason shows in
    # the status line.
    controller.analyze()
    mouse(panel, "motion_notify_event", 30, 280)              # away from the line
    assert view._status.text().startswith("No result: ") and "nm |" in view._line.text()


def test_alt_left_drag_measures_like_a_right_drag(program, qtbot):
    """Alt + left drag draws a measuring line (a right drag is awkward on a
    touchpad); with Shift too, it is horizontal or vertical."""
    controller, view, panel = program
    panel.set_roi(RotatedRect.from_bounds(100, 80, 300, 220))
    before = panel.roi.copy()
    drag(panel, (120, 150), (220, 150), alt=True)              # starts inside the region
    assert panel.roi == before and panel.line is not None
    assert panel.line.length == pytest.approx(100, abs=1.5) and abs(panel.line.angle) < 1.0
    # Even on a side of the region, Alt + left starts a new line, as the
    # right button does.
    drag(panel, (300, 150), (380, 150), alt=True)
    assert panel.roi == before and panel.line.x0 == pytest.approx(300, abs=1.5)
    drag(panel, (150, 50), (160, 220), shift=True, alt=True)
    assert panel.line.angle == -90 and panel.line.x0 == panel.line.x1
    # Without Alt, the left button still draws a region.
    drag(panel, (20, 20), (90, 70))
    assert panel.roi != before and panel.line.angle == -90

    # The same with real Qt events, whose modifiers the view asks Qt for.
    from gui_qt import QtCore, qt
    canvas = panel.canvas
    ratio = panel._device_ratio()

    def point(x, y):
        dx, dy = panel.ax.transData.transform((x, y))
        return QtCore.QPoint(int(round(dx / ratio)),
                             int(round((panel.figure.bbox.height - dy) / ratio)))

    left = qt.qt_enum("MouseButton", "LeftButton")
    alt = qt.qt_enum("KeyboardModifier", "AltModifier")
    qtbot.mousePress(canvas, left, alt, point(60, 260))
    qtbot.mouseMove(canvas, point(160, 260))
    qtbot.mouseRelease(canvas, left, alt, point(160, 260))
    assert panel.line.length == pytest.approx(100, abs=1.5) and abs(panel.line.angle) < 1.0
    assert panel.line.y0 == pytest.approx(260, abs=1.5)


def test_hints_follow_the_pointer(program):
    controller, view, panel = program
    from gui_controller import HINTS
    panel.set_roi(RotatedRect.from_bounds(100, 80, 300, 220))
    drag(panel, (150, 150), (250, 150), button=3)
    for point, context in (((200, 190), "image"), ((300, 150), "side"), ((300, 190), "edge"),
                           ((300, 220), "corner"), ((200, 151), "line"), ((250, 150), "line_end"),
                           ((20, 20), "image")):
        mouse(panel, "motion_notify_event", *point)
        assert view._status.text() == HINTS[context], context
    assert len(set(HINTS.values())) == 6                      # each situation has its own hint


def test_uncalibrated_image_shows_pixels_only(qtbot, tmp_path):
    from gui_controller import Controller
    path = str(tmp_path / "noise.tif")
    synthetic.save_tiff(path, synthetic.noise((200, 260), seed=32))
    controller = Controller(gui_base.load_backend("qt"))
    view = controller.view
    qtbot.addWidget(view.window)
    assert not view._physical.isEnabled() and view._status.text() == "Open a micrograph to begin."
    assert controller.open_image(path)
    assert not view._physical.isChecked() and not view._physical.isEnabled()
    assert view._roi.text() == u"<b>Region</b>&nbsp; (260,200) px | +0.0°"
    controller.set_physical_unit(True)                        # cannot be forced
    assert not controller.physical_unit and " px " in view._roi.text()
    controller.backend.process_events()
    view.close()


def test_ends_can_be_dragged_with_either_button(program):
    controller, view, panel = program
    drag(panel, (100, 100), (200, 100), button=3)
    start = panel.line.point("start")
    drag(panel, panel.line.point("end"), (200, 200), button=1)           # left button on an end
    assert panel.line.point("start") == start
    assert panel.line.point("end") == pytest.approx((200, 200), abs=1.5)
    assert panel.roi == RotatedRect.full((300, 420))                      # no new region
    drag(panel, panel.line.point("end"), (300, 100), button=3)           # right button on an end
    assert panel.line.point("start") == start
    assert panel.line.point("end") == pytest.approx((300, 100), abs=1.5)
    # A drag on the line away from its ends moves all of it, with either button.
    drag(panel, (200, 100), (200, 150), button=1)
    assert panel.line.point("start") == pytest.approx((100, 150), abs=1.5)
    assert panel.line.point("end") == pytest.approx((300, 150), abs=1.5)
    drag(panel, (200, 150), (150, 150), button=3)
    assert panel.line.point("start") == pytest.approx((50, 150), abs=1.5)
    assert panel.roi == RotatedRect.full((300, 420))                      # no new region


@pytest.mark.parametrize("button", [1, 3])
def test_double_click_removes_the_line(program, button):
    controller, view, panel = program
    drag(panel, (100, 100), (200, 100), button=3)
    assert "nm |" in view._line.text()
    # A double click arrives as press, release, press (flagged), release.
    mouse(panel, "button_press_event", 150, 100, button)
    mouse(panel, "button_release_event", 150, 100, button)
    mouse(panel, "button_press_event", 150, 100, button, dblclick=True)
    mouse(panel, "button_release_event", 150, 100, button)
    assert panel.line is None and view._line.text() == u"<b>Line</b>&nbsp; –"
    assert panel.roi == RotatedRect.full((300, 420))
    # A double click elsewhere removes nothing.
    drag(panel, (100, 100), (200, 100), button=3)
    mouse(panel, "button_press_event", 300, 250, button, dblclick=True)
    mouse(panel, "button_release_event", 300, 250, button)
    assert panel.line is not None


def test_quiet_and_bold_appearance(program):
    """One-pixel black on white normally; bold orange with handles when the
    pointer is near or the object is being dragged."""
    controller, view, panel = program
    panel.set_roi(RotatedRect.from_bounds(100, 80, 300, 220))
    drag(panel, (150, 150), (250, 150), button=3)
    # One logical pixel, rounded to half screen pixels, in points.
    pixel = panel._line_unit() * 72.0 / panel.figure.dpi

    def look(outline, border, handles):
        get = getattr(outline, "get_edgecolor", None) or outline.get_color
        color = get()
        from matplotlib.colors import to_hex
        return (to_hex(color), outline.get_linewidth(), border.get_linewidth(),
                handles.get_visible())

    quiet = (gui_image_panel.QUIET_COLOR, pytest.approx(pixel), pytest.approx(pixel), False)
    bold = (gui_image_panel.HOT_COLOR, pytest.approx(gui_image_panel.HOT_WIDTH * pixel),
            pytest.approx(gui_image_panel.HOT_BORDER_WIDTH * pixel), True)
    region = (panel._roi_outline, panel._roi_border, panel._roi_handles)
    line = (panel._line_outline, panel._line_border, panel._line_handles)

    mouse(panel, "motion_notify_event", 200, 190)             # inside, away from everything
    assert look(*region) == quiet and look(*line) == quiet
    mouse(panel, "motion_notify_event", 300, 150)             # on the east side of the region
    assert look(*region) == bold and look(*line) == quiet
    mouse(panel, "motion_notify_event", 200, 152)             # on the line
    assert look(*region) == quiet and look(*line) == bold
    mouse(panel, "motion_notify_event", 250, 150)             # on an end of the line
    assert look(*line) == bold
    assert view.canvas.cursor().shape() == qt_cursor_shape("resize_ew")   # along the line
    # Nothing is bold while it is being dragged; the highlight comes back on
    # release, if the pointer is still on it.
    mouse(panel, "button_press_event", 300, 220)              # the se corner of the region
    assert look(*region) == quiet
    mouse(panel, "motion_notify_event", 320, 240)
    assert look(*region) == quiet and panel.interaction.active
    mouse(panel, "button_release_event", 320, 240)
    assert look(*region) == bold                              # the pointer is on the new corner
    mouse(panel, "button_press_event", 250, 150, button=3)    # an end of the line
    mouse(panel, "motion_notify_event", 270, 170, button=3)
    assert look(*line) == quiet
    mouse(panel, "button_release_event", 270, 170, button=3)
    assert look(*line) == bold
    # Esc during a line drag restores the old line.
    old = panel.line.copy()
    mouse(panel, "button_press_event", 30, 30, button=3)
    mouse(panel, "motion_notify_event", 90, 60, button=3)
    panel.canvas.callbacks.process("key_press_event",
                                   KeyEvent("key_press_event", panel.canvas, "escape"))
    assert panel.line == old and not panel.ruler.active


def test_line_unit_follows_the_screen_scaling(program, monkeypatch):
    """The outlines are one logical pixel wide, rounded to half screen
    pixels, and never thinner than one screen pixel."""
    controller, view, panel = program
    for ratio, unit in ((0.75, 1.0), (1.0, 1.0), (1.25, 1.5), (1.5, 1.5),
                        (1.75, 2.0), (2.0, 2.0), (2.5, 2.5), (3.0, 3.0)):
        monkeypatch.setattr(panel, "_device_ratio", lambda ratio=ratio: ratio)
        assert panel._line_unit() == unit


def qt_cursor_shape(shape):
    """The Qt cursor shape the view uses for a cursor name."""
    import gui_qt
    return gui_qt.qt.qt_enum("CursorShape", gui_qt._CURSOR_SHAPES[shape])


def test_real_right_button_events(program, qtbot):
    """Qt right-button events on the canvas reach the ruler logic."""
    import gui_qt
    controller, view, panel = program
    right = gui_qt.qt.qt_enum("MouseButton", "RightButton")
    none = gui_qt.qt.qt_enum("KeyboardModifier", "NoModifier")

    def point(x, y):
        dx, dy = panel.ax.transData.transform((x, y))
        ratio = pixel_ratio(panel.canvas)
        return gui_qt.QtCore.QPoint(int(round(dx / ratio)),
                                    int(round((panel.figure.bbox.height - dy) / ratio)))

    qtbot.mousePress(panel.canvas, right, none, point(80, 60))
    assert panel.ruler.active and not panel.interaction.active
    qtbot.mouseMove(panel.canvas, point(150, 100))
    qtbot.mouseRelease(panel.canvas, right, none, point(260, 200))
    assert panel.line.point("start") == pytest.approx((80, 60), abs=1.5)
    assert panel.line.point("end") == pytest.approx((260, 200), abs=1.5)
    assert panel.line.length == pytest.approx(np.hypot(180, 140), abs=2)
    assert u" %.0f nm" % (panel.line.length * NM_PER_PIXEL) in view._line.text()


def test_moving_the_start_keeps_the_direction():
    interaction = RulerInteraction(SHAPE)
    interaction.press(100, 100, TOL, new=True)
    interaction.release(200, 100, False)
    assert interaction.line.angle == 0
    assert interaction.press(100, 100, TOL) == "move"         # grab the start
    line, changed = interaction.release(100, 40, False)
    # The start is still the start: the line now points down and to the right.
    assert changed and line == Ruler(100, 40, 200, 100) and line.angle < 0
    interaction.press(200, 100, TOL)                          # and the end stays the end
    line, _ = interaction.release(40, 40, False)
    assert line == Ruler(100, 40, 40, 40) and line.angle == 180
