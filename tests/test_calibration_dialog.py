# -*- coding: utf-8 -*-
"""The calibration dialog: border line, scale bar region and bar line (the
logic, and the dialog itself driven without a screen)."""

import numpy as np
import pytest
from matplotlib.backend_bases import KeyEvent, MouseEvent

import databar
import synthetic
from geometry import Rect
from gui_calibration import Border, format_number, is_empty, parse_number
from roi import RoiInteraction, RotatedRect
from ruler import Ruler, RulerInteraction

NM_PER_PIXEL = 2.0
MICRO_SHAPE = (300, 420)
BAR_PIXELS = 50
FRAME_SHAPE = (370, 420)                        # with the 70-pixel panel below


# ---------------------------------------------------------------------------
# logic
# ---------------------------------------------------------------------------
def test_numbers_in_the_text_boxes():
    assert [format_number(v, 7) for v in (2.0, 1.8608333, 100.0 / 54, 0.0123, 1000.0, None)] \
        == ["2", "1.860833", "1.851852", "0.0123", "1000", ""]
    assert [parse_number(t) for t in ("2", " 1.5 ", ".5", "", ".", "0", "-1", "abc")] \
        == [2.0, 1.5, 0.5, None, None, None, None, None]


def test_border_line_sides_and_crop():
    layout = databar.Layout((370, 420), [], Rect(0, 0, 420, 300))
    border = Border.from_layout(layout)
    assert border == Border(True, 300)
    assert border.side(10, 299.5) == -1 and border.side(10, 300) == 1
    assert border.limits(-1, (370, 420)) == (0, 0, 420, 300)
    assert border.limits(1, (370, 420)) == (0, 300, 420, 370)
    below = RotatedRect.from_bounds(10, 320, 90, 360)
    assert border.content(below, (370, 420)) == Rect(0, 0, 420, 300)
    assert border.content(RotatedRect.from_bounds(10, 10, 90, 60), (370, 420)) \
        == Rect(0, 300, 420, 370)                              # the panel is at the top then
    # Panels on the other sides, and none.
    for content, expected in ((Rect(0, 66, 420, 370), Border(True, 66)),
                              (Rect(0, 0, 350, 370), Border(False, 350)),
                              (Rect(40, 0, 420, 370), Border(False, 40)),
                              (Rect(0, 0, 420, 370), Border(True, 370))):
        assert Border.from_layout(databar.Layout((370, 420), [], content)) == expected
    assert Border(True, 370).content(below, (370, 420)) == Rect(0, 0, 420, 370)  # cuts nothing
    assert Border(True, 900).clamped((370, 420)) == Border(True, 370)


def test_region_stays_on_its_side_of_the_border_line():
    interaction = RoiInteraction((370, 420), rotation=False, square=False)
    interaction.set_limits((0, 300, 420, 370))                 # below a line at y = 300
    interaction.press(100, 340, False, 6.0)
    rect, _ = interaction.release(200, 100, False)             # dragged far above the line
    assert rect.pixel_bounds() == (100, 300, 200, 340)
    # Shift makes no square, and a side handle does not rotate with Shift.
    interaction.press(300, 360, True, 6.0)
    assert interaction.drag(340, 320, True).bounds() == pytest.approx((300, 320, 340, 360))
    interaction.cancel()
    assert interaction.action_at(150, 300, True, 6.0) == ("resize", "n")
    # Moving and resizing stop at the line as well.
    interaction.press(120, 300.5, False, 6.0)                  # the top side, off its handle
    rect, _ = interaction.release(120, 200, False)
    assert rect.pixel_bounds() == (100, 300, 200, 340)
    interaction.press(150, 340, False, 6.0)                    # the bottom handle
    rect, _ = interaction.release(150, 500, False)
    assert rect.pixel_bounds() == (100, 300, 200, 370)
    interaction.set_limits()
    assert interaction.limits == (0, 0, 420, 370)


def test_bar_line_is_horizontal_or_vertical_on_half_pixels():
    interaction = RulerInteraction((80, 160), axis_aligned=True, step=0.5)
    interaction.press(10.2, 40.4, 6.0, new=True)
    line, _ = interaction.release(70.4, 44.0, False)           # no Shift needed
    assert line == Ruler(10.0, 40.5, 70.5, 40.5)
    interaction.press(40.0, 40.5, 6.0)                         # the line itself: moved ...
    line, _ = interaction.release(42.3, 50.1, False)
    assert line == Ruler(12.5, 50.0, 73.0, 50.0)               # ... by half pixels
    interaction.press(73.0, 50.0, 6.0)                         # an end: still level
    line, _ = interaction.release(90.2, 52.0, False)
    assert line == Ruler(12.5, 50.0, 90.0, 50.0)
    interaction.press(100, 10, 6.0, new=True)
    line, _ = interaction.release(103, 70.3, False)            # closer to vertical
    assert line == Ruler(100, 10, 100, 70.5)


def test_border_line_cuts_the_region_down_to_nothing():
    region = RotatedRect.from_bounds(10, 320, 90, 360)
    for line, side, bounds in (
            (Border(True, 340), 1, (10, 340, 90, 360)),
            (Border(True, 365), 1, (10, 360, 90, 360)),        # beyond: nothing left
            (Border(True, 340), -1, (10, 320, 90, 340)),
            (Border(True, 300), -1, (10, 320, 90, 320)),
            (Border(False, 50), 1, (50, 320, 90, 360)),
            (Border(True, 300), 1, (10, 320, 90, 360))):       # not in the way
        assert line.clip(region, side).bounds() == pytest.approx(bounds)
    assert is_empty(Border(True, 365).clip(region, 1)) and not is_empty(region)
    # An empty region keeps the side it was on; it has no center to tell.
    empty = Border(True, 370).empty_region((370, 420))
    assert empty.bounds() == pytest.approx((0, 370, 420, 370)) and is_empty(empty)
    assert Border(True, 200).region_side(empty, 1) == 1
    assert Border(True, 200).region_side(region, -1) == 1
    assert Border(True, 370).outward((370, 420)) == 1 and Border(True, 0).outward((370, 420)) == -1
    assert Border(True, 200).content(None, (370, 420), 1) == Rect(0, 0, 420, 200)


def test_metadata_states_both_of_its_values():
    import metadata
    tag = synthetic.zeiss_tag(1.8608333e-9 * 420 / 1024.0, "1.861 nm", store=(420, 370))
    found = metadata.zeiss_pixel_size({metadata.TAG_CZ_SEM: tag}, (370, 420))
    assert [option.kind for option in found.options] == ["precise", "text"]
    assert [option.name for option in found.options] == ["tag preamble", "Image Pixel Size"]
    assert found.options[0].nm_per_pixel == found.nm_per_pixel
    assert found.options[1].nm_per_pixel == pytest.approx(1.861)
    assert found.options[1].detail == u'Zeiss metadata, "Image Pixel Size": 1.861 nm'


# ---------------------------------------------------------------------------
# the dialog
# ---------------------------------------------------------------------------
pytest.importorskip("pytestqt")
import gui_base  # noqa: E402


@pytest.fixture(scope="module")
def frame_path(tmp_path_factory):
    """A Zeiss-like TIFF: texture, a panel with a 50-pixel bar labelled
    100 nm, and metadata saying 2 nm/px."""
    micro = synthetic.to_uint8(synthetic.ring_texture(MICRO_SHAPE, 0.08, 0.008, seed=11))
    panel = synthetic.render_panel(MICRO_SHAPE[1], 70, label=u"100 nm", bar_pixels=BAR_PIXELS)
    frame = synthetic.compose(micro, panel)
    tag = synthetic.zeiss_tag(NM_PER_PIXEL * 1e-9 * MICRO_SHAPE[1] / 1024.0, "2.000 nm",
                              store=(MICRO_SHAPE[1], frame.shape[0]))
    path = str(tmp_path_factory.mktemp("frames") / "texture.tif")
    synthetic.save_tiff(path, frame, tag)
    return path


@pytest.fixture(scope="module")
def bare_path(tmp_path_factory):
    """An image without panel and metadata: nothing can be detected."""
    path = str(tmp_path_factory.mktemp("frames") / "bare.tif")
    synthetic.save_tiff(path, synthetic.to_uint8(synthetic.noise((400, 420), seed=3)))
    return path


@pytest.fixture
def program(qtbot, frame_path):
    from gui_controller import Controller
    backend = gui_base.load_backend("qt")
    controller = Controller(backend)
    view = controller.view
    view._exec_dialog = lambda dialog: False
    qtbot.addWidget(view.window)
    view.show()
    qtbot.waitExposed(view.window)
    assert controller.open_image(frame_path)
    yield controller, view
    backend.process_events()
    view.close()


def in_dialog(view, actions):
    """Answer the next dialog by ``actions(dialog)``, which returns whether
    to accept it (by OK, as the user would)."""
    from gui_qt import qt

    def run(dialog):
        dialog.show()
        for panel in (dialog.editor.frame, dialog.editor.bar):
            panel.canvas.draw()                 # make the transforms current
        if actions(dialog):
            dialog.ok.click()                   # refused if check() objects
        return qt.dialog_accepted(dialog)

    view._exec_dialog = run


def mouse(panel, name, x, y, button=1, dblclick=False):
    dx, dy = panel.ax.transData.transform((x, y))
    panel.canvas.callbacks.process(name, MouseEvent(name, panel.canvas, dx, dy, button=button,
                                                    dblclick=dblclick))


def drag(panel, start, end, button=1):
    mouse(panel, "button_press_event", start[0], start[1], button)
    mouse(panel, "motion_notify_event", 0.5 * (start[0] + end[0]), 0.5 * (start[1] + end[1]),
          button)
    mouse(panel, "motion_notify_event", end[0], end[1], button)
    mouse(panel, "button_release_event", end[0], end[1], button)


def type_into(dialog, name, text):
    """Type into a text box as the user would (``textEdited``)."""
    box = dialog.fields[name]
    box.selectAll()
    box.insert(text)


def info(editor, title):
    """The text of the info line with this title (see ``CalibrationEditor.info``)."""
    texts = [text for heading, text in editor.info() if heading == title]
    assert texts, (title, editor.info())
    return texts[0]


def margin_x(frame):
    """An x in the left margin of the frame panel (where its triangle is)."""
    return frame._triangles[0].get_xydata()[0][0] if frame.border.horizontal else None


def test_calibrate_button_and_the_detected_start(program):
    controller, view = program
    assert view._calibrate.isEnabled()
    seen = {}

    def look(dialog):
        editor = dialog.editor
        seen["texts"] = dict((name, str(box.text())) for name, box in dialog.fields.items())
        seen["border"], seen["region"], seen["line"] = editor.border, editor.region, editor.line
        seen["bar_line"] = editor.bar.line
        return True                             # OK, nothing changed

    in_dialog(view, look)
    before = (controller.layout.content, controller.calibration.nm_per_pixel,
              controller.panel.roi)
    assert controller.calibrate_dialog() is True
    assert seen["texts"] == {"px": str(BAR_PIXELS), "nm": "100", "pixel": "2", "metadata": "2"}
    assert seen["border"] == Border(True, 300)
    x0, y0, x1, y1 = seen["region"].pixel_bounds()
    assert y0 >= 300 and x0 <= 18 and x1 >= 18 + BAR_PIXELS     # around bar and label
    assert seen["line"].length == pytest.approx(BAR_PIXELS) and seen["line"].y0 == seen["line"].y1
    assert seen["bar_line"] is not None                        # shown in the enlarged view
    # Nothing changed: same crop, metadata still the source, view kept.
    assert (controller.layout.content, controller.calibration.nm_per_pixel,
            controller.panel.roi) == before
    assert controller.calibration.source == "metadata"
    assert controller.calibration_memory["texts"]["pixel"] == "2"


def test_numbers_follow_each_other(program, qtbot):
    controller, view = program

    def edit(dialog):
        type_into(dialog, "px", "40")
        assert dialog.fields["pixel"].text() == "2.5"          # 100 nm / 40 px
        type_into(dialog, "pixel", "3")
        assert dialog.fields["nm"].text() == ""                # no longer fits
        type_into(dialog, "px", "50")
        assert dialog.fields["pixel"].text() == "3"            # (no nm: nothing to compute)
        # Only numbers can be typed: a validator with a decimal point.
        box = dialog.fields["nm"]
        box.selectAll()
        qtbot.keyClicks(box, "1a2,5.5-e")
        assert box.text() == "125.5"
        assert dialog.fields["pixel"].text() == "2.51"          # recomputed as typed
        type_into(dialog, "pixel", "3")
        return True

    in_dialog(view, edit)
    assert controller.calibrate_dialog() is True
    scale = controller.calibration
    assert scale.nm_per_pixel == 3.0 and scale.source == "user"
    assert "user input" in view._scale.text()
    assert controller.layout.content == Rect(0, 0, 420, 300)


def test_marking_the_bar_sets_its_length(program):
    controller, view = program
    seen = {}

    def mark(dialog):
        bar = dialog.editor.bar
        height = bar._shape[0]
        drag(bar, (4.2, 0.5 * height), (34.4, 0.5 * height + 2.0))     # level, on half pixels
        line = bar.line
        # (Mouse events come in whole screen pixels: up to half a pixel off.)
        assert line.y0 == line.y1 and abs(line.length - 30.0) <= 0.5
        assert (2 * line.x0) % 1 == 0 and (2 * line.x1) % 1 == 0 and (2 * line.y0) % 1 == 0
        seen["length"] = line.length
        assert dialog.fields["px"].text() == format_number(line.length, 6)
        assert dialog.fields["pixel"].text() == format_number(100.0 / line.length, 7)
        # The enlarged view's line is that of the frame, shifted by the region.
        frame_line = dialog.editor.line
        x0, y0, _, _ = dialog.editor.region.pixel_bounds()
        assert (frame_line.x0 - x0, frame_line.y0 - y0) == (line.x0, line.y0)
        # The metadata stays in use until the bar is chosen in the list.
        combo = dialog.sources
        assert combo.currentIndex() == 0
        assert str(combo.itemText(2)).startswith(u"Scalebar: " + dialog.fields["pixel"].text())
        combo.activated.emit(2)
        assert combo.currentIndex() == 2
        # In use, the bar is compared with the metadata (2 nm/px) as well.
        assert info(dialog.editor, u"WARNING:").startswith(u"the scalebar")
        assert u"differs from the metadata" in info(dialog.editor, u"WARNING:")
        return True

    in_dialog(view, mark)
    assert controller.calibrate_dialog() is True
    scale = controller.calibration
    length = seen["length"]
    assert scale.nm_per_pixel == pytest.approx(100.0 / length) and scale.source == "scalebar"
    assert scale.scalebar.length_px == pytest.approx(length) and scale.scalebar.label_nm == 100.0


def test_border_line_in_the_margin_and_the_region_beside_it(program):
    controller, view = program
    seen = {}

    def move(dialog):
        frame = dialog.editor.frame
        x = margin_x(frame)
        # Hot only near a triangle, not while dragging.
        mouse(frame, "motion_notify_event", x, 300)
        assert frame._hot_border
        # (Mouse events come in whole screen pixels: a pixel off at most.)
        mouse(frame, "button_press_event", x, 280)
        assert not frame._hot_border and frame.current_border.horizontal
        assert abs(frame.current_border.position - 280) <= 1
        mouse(frame, "motion_notify_event", x, 250)
        mouse(frame, "button_release_event", x, 250)
        line = frame.border
        assert line.horizontal and abs(line.position - 250) <= 1
        # Esc puts back a line being dragged.
        mouse(frame, "button_press_event", x, 200)
        frame.canvas.callbacks.process("key_press_event",
                                       KeyEvent("key_press_event", frame.canvas, "escape"))
        assert frame.border == line and frame._gesture is None
        # A new region begun below the line stays below it.
        drag(frame, (300, 335), (380, 150))
        x0, y0, x1, y1 = frame.interaction.roi.pixel_bounds()
        assert y0 == line.position and abs(x0 - 300) <= 1 and abs(y1 - 335) <= 1
        # The top margin gives a vertical line (and takes it back).
        top = -frame._triangles[0].get_xydata()[0][0]              # as far out as the left one
        drag(frame, (210, -top), (230, -top))
        assert not frame.border.horizontal and abs(frame.border.position - 230) <= 1
        drag(frame, (x, 250), (x, 250))
        seen["border"] = frame.border
        return True

    in_dialog(view, move)
    assert controller.calibrate_dialog() is True
    cut = seen["border"].position
    assert seen["border"].horizontal and abs(cut - 250) <= 1
    # The region is below the line: the micrograph is above it, and shown anew.
    assert controller.layout.content == Rect(0, 0, 420, cut)
    assert controller.micrograph.shape == (cut, 420)
    assert controller.panel.roi == RotatedRect.full((cut, 420))
    assert controller.layout.panel_summary() == "with bottom panel"


def test_auto_and_a_refused_pixel_size(program):
    controller, view = program
    warnings = []

    def act(dialog):
        editor = dialog.editor
        dialog.warn = warnings.append
        x = margin_x(editor.frame)
        drag(editor.frame, (x, 200), (x, 200))
        assert editor.border.horizontal and abs(editor.border.position - 200) <= 1
        type_into(dialog, "px", "70")
        dialog.auto.click()                     # the border back, and the bar found again
        assert editor.border == Border(True, 300) and editor.frame.border == Border(True, 300)
        assert dialog.fields["px"].text() == str(BAR_PIXELS)
        assert dialog.fields["pixel"].text() == "2"
        assert dialog.bar_tip.text_shown().startswith(u"Scalebar found: 100 nm")
        # A region without the bar.
        drag(editor.frame, (300, 360), (400, 320))
        dialog.auto.click()
        assert dialog.bar_tip.text_shown() == u"No scalebar found in the selected region."
        type_into(dialog, "pixel", ".")
        dialog.ok.click()                       # refused, with a message
        assert warnings and not dialog.isHidden()
        return False                            # then Cancel

    in_dialog(view, act)
    before = (controller.layout.content, controller.calibration)
    assert controller.calibrate_dialog() is False
    assert (controller.layout.content, controller.calibration) == before


def test_undetected_image_opens_the_dialog_with_what_was_left(program, bare_path):
    controller, view = program

    def set_three(dialog):
        type_into(dialog, "pixel", "3")
        return True

    in_dialog(view, set_three)
    assert controller.calibrate_dialog() is True
    assert controller.calibration_memory["border"] == (True, 300)
    controller.ask_when_undetected = True
    seen = {}

    def look(dialog):
        seen["border"] = dialog.editor.border
        seen["pixel"] = str(dialog.fields["pixel"].text())
        return True

    in_dialog(view, look)
    assert controller.open_image(bare_path)    # neither panel nor pixel size: asked at once
    assert seen == {"border": Border(True, 300), "pixel": "3"}
    assert controller.calibration.nm_per_pixel == 3.0
    assert controller.layout.content.as_tuple() in ((0, 0, 420, 300), (0, 300, 420, 400))
    # Cancelled, the detection stays: the whole frame, uncalibrated.
    in_dialog(view, lambda dialog: False)
    assert controller.open_image(bare_path)
    assert controller.layout.content == Rect(0, 0, 420, 400)
    assert not controller.calibration.is_calibrated


def test_moving_the_border_line_into_the_region_cuts_it(program):
    controller, view = program

    def push(dialog):
        editor = dialog.editor
        frame = editor.frame
        x = margin_x(frame)
        x0, y0, x1, y1 = editor.region.pixel_bounds()
        middle = 0.5 * (y0 + y1)
        drag(frame, (x, 300), (x, middle))
        assert abs(editor.border.position - middle) <= 1
        assert editor.region.pixel_bounds()[1] == editor.border.position     # cut at the line
        assert editor.region.pixel_bounds()[3] == y1
        # To the region's far side (here the frame's edge): no region left,
        # nothing to mark, and nothing cut off.
        drag(frame, (x, middle), (x, y1 + 30))
        assert editor.border.position >= y1 and is_empty(editor.region)
        assert editor.line is None and editor.bar.interaction is None        # the placeholder
        assert info(editor, u"Cropped:") == u"no annotation panel found; whole frame used"
        # Back up: the side stays, everything below the line is cut off again.
        drag(frame, (x, 360), (x, 330))
        assert editor.region_side == 1 and is_empty(editor.region)
        assert info(editor, u"Cropped:").startswith(u"bottom panel")
        # Esc during a drag gives back line and region.
        before = editor.border
        mouse(frame, "button_press_event", x, 320)
        frame.canvas.callbacks.process("key_press_event",
                                       KeyEvent("key_press_event", frame.canvas, "escape"))
        assert editor.border == before and frame.interaction.preview is None
        # A new region, drawn below the line, is the scale bar region again,
        # and its frame is drawn again (not only its handles when hot).
        drag(frame, (100, before.position + 5), (180, 368))
        assert not is_empty(editor.region) and editor.bar.interaction is not None
        mouse(frame, "motion_notify_event", 300, 100)          # away from it: quiet
        assert not frame._hot_roi
        assert frame._roi_outline.get_visible() and frame._roi_border.get_visible()
        return True

    in_dialog(view, push)
    assert controller.calibrate_dialog() is True
    assert controller.layout.content.y1 == controller.calibration_memory["border"][1]


def test_image_without_panel_starts_without_region(program, bare_path):
    controller, view = program
    assert controller.open_image(bare_path)             # (no dialog while loading in tests)
    seen = {}

    def look(dialog):
        editor = dialog.editor
        seen["border"], seen["region"] = editor.border, editor.region
        seen["placeholder"] = editor.bar.interaction is None
        dialog.auto.click()
        seen["message"] = str(dialog.bar_tip.text_shown())
        seen["info"] = info(editor, u"Cropped:")
        return True

    in_dialog(view, look)
    assert controller.calibrate_dialog() is True
    assert seen["border"] == Border(True, 400) and is_empty(seen["region"])
    assert seen["placeholder"] and seen["message"] == u"Select the scalebar region first."
    assert seen["info"] == u"no annotation panel found; whole frame used"
    assert controller.layout.content == Rect(0, 0, 420, 400) and not controller.layout.panels


def test_zooming_cuts_region_and_line_to_the_image_in_view(program):
    controller, view = program

    def zoom(dialog):
        editor = dialog.editor
        frame, bar = editor.frame, editor.bar

        def wheel(panel, x, y, notches):
            dx, dy = panel.ax.transData.transform((x, y))
            panel.canvas.callbacks.process("scroll_event", MouseEvent(
                "scroll_event", panel.canvas, dx, dy, step=notches))

        def shown(panel):
            """The image as shown: where it is painted, without the margin."""
            x0, y0, x1, y1 = panel.view_rect
            return x0, y0, x1, y1

        # In around the bar's middle: the region is cut to the image in view,
        # at the nearest whole pixels (not inwards, which would make what is
        # on an edge creep by a pixel at every zoom), and the bar line with
        # it (on half pixels).
        line = editor.line
        wheel(frame, 0.5 * (line.x0 + line.x1), line.y0, 10)
        vx0, vy0, vx1, vy1 = shown(frame)
        rx0, ry0, rx1, ry1 = editor.region.bounds()
        assert rx0 >= vx0 - 0.5 and ry0 >= vy0 - 0.5 and rx1 <= vx1 + 0.5 and ry1 <= vy1 + 0.5
        assert rx0 == round(vx0) or rx0 > vx0                 # on the edge, or inside anyway
        # Out and in again around the same point: what is on an edge stays.
        before = editor.region.bounds()
        for notches in (-1, 1, -2, 2):
            wheel(frame, 0.5 * (line.x0 + line.x1), line.y0, notches)
            assert editor.region.bounds() == before, notches
        cut = editor.line
        assert cut is not None and cut.x0 >= rx0 and cut.x1 <= rx1
        assert (2 * cut.x0) % 1 == 0 and (2 * cut.x1) % 1 == 0
        assert dialog.fields["px"].text() == format_number(cut.length, 6)
        # The margin follows the view: the triangles sit just outside it.
        assert margin_x(frame) < vx0
        # A new region drawn while zoomed stays in view (and below the line).
        frame.canvas.draw()
        drag(frame, (vx1 - 60, vy1 - 40), (vx1 + 200, vy1 + 200))
        nx0, ny0, nx1, ny1 = editor.region.bounds()
        assert nx1 <= vx1 + 1 and ny1 <= vy1 + 1 and ny0 >= 300
        # Out again, all the way: the whole frame, recognized as such.
        wheel(frame, vx0, vy0, -30)
        assert frame.view_rect is None
        # The enlarged view: zooming in cuts the bar line to what is in view.
        height, width = bar._shape
        drag(bar, (2, 0.5 * height), (width - 2, 0.5 * height))
        line = bar.line
        wheel(bar, line.x0 + 2, line.y0, 6)
        bx0, by0, bx1, by1 = shown(bar)
        assert bar.line.x0 >= bx0 and bar.line.x1 <= bx1 and bar.line.length < line.length
        return False

    in_dialog(view, zoom)
    assert controller.calibrate_dialog() is False


def test_zooming_away_constrains_border_line_and_region(program):
    controller, view = program
    seen = {}

    def zoom(dialog):
        editor = dialog.editor
        frame = editor.frame
        dx, dy = frame.ax.transData.transform((60, 40))         # the micrograph's corner
        frame.canvas.callbacks.process("scroll_event", MouseEvent(
            "scroll_event", frame.canvas, dx, dy, step=12))
        vx0, vy0, vx1, vy1 = frame.view_rect
        assert vy1 < 300                                          # the panel is out of view
        # The border line comes into view, at its edge; the region, out of
        # view, is cut to nothing (its side stays: the panel is below).
        assert editor.border == Border(True, int(round(vy1))) == frame.border
        assert is_empty(editor.region) and editor.line is None
        assert editor.bar.interaction is None                     # the placeholder
        assert editor.region_side == 1
        seen["position"] = editor.border.position
        seen["info"] = info(editor, u"Cropped:")
        return True

    in_dialog(view, zoom)
    assert controller.calibrate_dialog() is True
    assert seen["info"].startswith(u"bottom panel")
    assert controller.layout.content == Rect(0, 0, 420, seen["position"])


def test_border_line_on_the_frame_edge_stays_when_zooming(program, bare_path):
    controller, view = program
    assert controller.open_image(bare_path)            # no panel: the line on the bottom edge

    def zoom(dialog):
        editor = dialog.editor
        frame = editor.frame
        for x, y, notches in ((200, 100, 6), (200, 100, -2), (20, 390, 4), (20, 390, -30)):
            dx, dy = frame.ax.transData.transform((x, y))
            frame.canvas.callbacks.process("scroll_event", MouseEvent(
                "scroll_event", frame.canvas, dx, dy, step=notches))
            assert editor.border == Border(True, 400), (x, y, notches)
        return True

    in_dialog(view, zoom)
    assert controller.calibrate_dialog() is True
    assert controller.layout.content == Rect(0, 0, 420, 400) and not controller.layout.panels


def test_border_line_on_the_edge_of_the_view_is_drawn(program):
    controller, view = program

    def look(dialog):
        frame = dialog.editor.frame
        frame.set_view((0, 100, 420, 299.6))            # the line (300) just beyond its edge
        frame.canvas.draw()
        assert frame.border == Border(True, 300)
        data = frame._border_line.get_xydata()
        assert len(data) == 2 and 100 < data[0][1] <= 299.6      # on the image in view
        assert all(len(t.get_xydata()) == 1 for t in frame._triangles)
        frame.set_view((0, 0, 420, 250))                # well out of view: moved into it
        frame.canvas.draw()
        assert frame.border == Border(True, 250) and len(frame._border_line.get_xydata()) == 2
        return False

    in_dialog(view, look)
    assert controller.calibrate_dialog() is False


def test_auto_shows_everything_again(program):
    controller, view = program

    def act(dialog):
        editor = dialog.editor
        frame, bar = editor.frame, editor.bar
        x0, y0, x1, y1 = editor.region.pixel_bounds()
        bar.set_view((0, 0, 0.5 * (x1 - x0), 0.5 * (y1 - y0)))
        dx, dy = frame.ax.transData.transform((60, 40))         # away from panel and bar
        frame.canvas.callbacks.process("scroll_event", MouseEvent(
            "scroll_event", frame.canvas, dx, dy, step=12))
        vx0, vy0, vx1, vy1 = frame.view_rect
        assert editor.border.position < 300
        drag(frame, (vx0 + 10, vy0 + 10), (vx0 + 90, vy0 + 50))  # a region in view, no bar
        assert bar.interaction is not None
        bar.set_view((0, 0, 40, 20))
        dialog.auto.click()
        assert frame.view_rect is None and bar.view_rect is None
        assert editor.border == Border(True, 300) == frame.border
        assert dialog.bar_tip.text_shown() == u"No scalebar found in the selected region."
        return False

    in_dialog(view, act)
    assert controller.calibrate_dialog() is False


def test_pictures_leave_focus_and_default_button_alone(program, qtbot):
    controller, view = program
    from gui_qt import qt

    def act(dialog):
        frame = dialog.editor.frame
        no_focus = qt.qt_enum("FocusPolicy", "NoFocus")
        assert frame.canvas.focusPolicy() == no_focus
        assert dialog.editor.bar.canvas.focusPolicy() == no_focus
        box = dialog.fields["px"]
        box.setFocus()
        qtbot.waitUntil(box.hasFocus)
        mouse(frame, "motion_notify_event", 200, 150)          # the mouse over a picture
        assert box.hasFocus() and dialog.ok.isDefault()
        # Esc during a drag ends the drag, not the dialog; a second one does.
        before = dialog.editor.region
        mouse(frame, "button_press_event", 300, 335)
        mouse(frame, "motion_notify_event", 380, 360)
        qtbot.keyClick(box, qt.qt_enum("Key", "Key_Escape"))
        assert frame._gesture is None and dialog.editor.region == before
        assert dialog.isVisible()
        qtbot.keyClick(box, qt.qt_enum("Key", "Key_Escape"))
        assert not dialog.isVisible()
        return False

    in_dialog(view, act)
    assert controller.calibrate_dialog() is False


def test_ok_stays_the_default_button(program, qtbot):
    controller, view = program
    from gui_qt import qt

    def act(dialog):
        dialog.ok.setFocus()
        qtbot.waitUntil(dialog.ok.hasFocus)
        box = dialog.fields["nm"]
        box.setFocus()                                          # OK had the focus, and lost it
        qtbot.waitUntil(box.hasFocus)
        assert dialog.ok.isDefault() and not dialog.cancel.isDefault()
        qtbot.keyClick(box, qt.qt_enum("Key", "Key_Return"))    # Enter in a text box: OK
        assert not dialog.isVisible()
        return None                                             # (answered by Enter)

    def run(dialog):
        dialog.show()
        for panel in (dialog.editor.frame, dialog.editor.bar):
            panel.canvas.draw()
        act(dialog)
        return qt.dialog_accepted(dialog)

    view._exec_dialog = run
    assert controller.calibrate_dialog() is True


def test_marks_of_the_cut_side_follow_a_new_region_at_once(program):
    controller, view = program

    def act(dialog):
        frame = dialog.editor.frame
        assert frame.region_side == 1
        # A new region above the line: the micrograph is below it now.
        mouse(frame, "button_press_event", 100, 40)
        mouse(frame, "motion_notify_event", 150, 80)
        mouse(frame, "button_release_event", 200, 120)         # (no move after it)
        assert frame.region_side == -1
        ys = sorted(frame._cut_marks[0].get_ydata())
        assert ys and ys[1] <= 300 + 1e-6                       # along the upper side
        return False

    in_dialog(view, act)
    assert controller.calibrate_dialog() is False


def test_tips_keep_their_heights_and_messages_stand_in_for_the_bar_tip(program):
    controller, view = program

    def act(dialog):
        from gui_qt import BAR_TIP, FRAME_TIP
        editor = dialog.editor
        tip = dialog.bar_tip
        line = tip.fontMetrics().lineSpacing()
        heights = (tip.height(), dialog.findChildren(type(tip))[0].height())
        assert tip.text_shown() == BAR_TIP and line <= tip.height() < 2 * line
        # A message (Auto) stands in for the tip, on one line, cut short if long.
        drag(editor.frame, (300, 360), (400, 320))
        dialog.auto.click()
        assert tip.text_shown() == u"No scalebar found in the selected region."
        editor._say(u"A very long message " * 10)
        # (Cut short with "…", or "..." in a font without that character.)
        assert u"\n" not in str(tip.text()) and str(tip.text()).endswith((u"…", u"..."))
        assert (tip.height(), dialog.findChildren(type(tip))[0].height()) == heights
        # ... until the mouse moves over the enlarged region again.
        mouse(editor.bar, "motion_notify_event", 2, 2)
        assert tip.text_shown() == BAR_TIP
        frame_tip = [t for t in dialog.findChildren(type(tip)) if t is not tip][0]
        assert frame_tip.text_shown() == FRAME_TIP and str(frame_tip.text()).count(u"\n") == 1
        assert 2 * line <= frame_tip.height() < 3 * line
        return False

    in_dialog(view, act)
    assert controller.calibrate_dialog() is False


def test_auto_reads_a_label_outside_the_region(program):
    controller, view = program

    def act(dialog):
        editor = dialog.editor
        bar = controller.calibration.scalebar
        # A region around the bar alone; its label (above it) is left out.
        r = bar.rect
        drag(editor.frame, (r.x0 - 2, r.y0 - 1), (r.x1 + 2, r.y1 + 2))
        assert editor.region.pixel_bounds()[1] > bar.label_rect.y0
        dialog.auto.click()
        assert dialog.bar_tip.text_shown().startswith(u"Scalebar found: 100 nm")
        assert dialog.fields["nm"].text() == "100"
        # The region is now the one around the bar and its label.
        x0, y0, x1, y1 = editor.region.pixel_bounds()
        for box in (bar.rect, bar.label_rect):
            assert x0 <= box.x0 and y0 <= box.y0 and box.x1 <= x1 and box.y1 <= y1
        assert y1 - y0 < 70 and x1 - x0 < 200                  # not the whole panel
        # Without a region, Auto looks on the whole side that is cut off.
        x = margin_x(editor.frame)
        drag(editor.frame, (x, 300), (x, 400))                  # through the region: none left
        assert is_empty(editor.region)
        drag(editor.frame, (x, 370), (x, 300))                  # back: still none, panel below
        dialog.auto.click()
        assert not is_empty(editor.region) and dialog.fields["px"].text() == "50"
        return False

    in_dialog(view, act)
    assert controller.calibrate_dialog() is False


def test_grey_pictures_info_layout_and_whole_left_tip(program):
    controller, view = program

    def act(dialog):
        from gui_qt import FRAME_TIP
        editor = dialog.editor
        assert editor.frame._image.get_array().ndim == 2        # grey, not colour
        assert editor.bar._image.get_array().ndim == 2
        from gui_qt import QtWidgets

        def settle():
            for _ in range(3):
                QtWidgets.QApplication.processEvents()
                dialog.layout().activate()

        settle()
        heights = (dialog.info.height(), editor.bar.canvas.height())
        lines = len(editor.info())
        type_into(dialog, "nm", "")                             # no label: no "Scalebar:" check
        settle()
        assert len(editor.info()) < lines
        after = (dialog.info.height(), editor.bar.canvas.height())
        # The info takes what it needs, the enlarged region the rest; no gap
        # is left between the info and the buttons.
        assert after[0] < heights[0] and after[1] > heights[1]
        gap = dialog.auto.mapTo(dialog, dialog.auto.rect().topLeft()).y() - (
            dialog.info.mapTo(dialog, dialog.info.rect().bottomLeft()).y())
        assert gap < 3 * dialog.info.fontMetrics().lineSpacing()
        # The tip on the left is always shown whole: the dialog is never
        # narrower than that.
        frame_tip = [t for t in dialog.findChildren(type(dialog.bar_tip))
                     if t is not dialog.bar_tip][0]
        assert frame_tip.text() == FRAME_TIP
        assert dialog.minimumSizeHint().width() >= frame_tip.sizeHint().width()
        # The layout's height does not depend on its width (else Qt 5 makes
        # the window jump taller on the first resize, and keeps it so).
        assert not dialog.layout().hasHeightForWidth()
        assert not dialog.info.hasHeightForWidth()
        return False

    in_dialog(view, act)
    assert controller.calibrate_dialog() is False


def _word_panel_path(tmp_path):
    """A frame whose only bar is drawn under "4.2" in a line "WD = 4.2 mm"."""
    from PIL import Image, ImageDraw, ImageFont
    panel = Image.new("RGB", (420, 70), (255, 255, 255))
    draw = ImageDraw.Draw(panel)
    draw.fontmode = "1"
    font = ImageFont.truetype(synthetic.FONT, 16)
    left = 120
    draw.text((left, 10), u"WD = 4.2 mm", fill=(0, 0, 0), font=font)
    start = left + int(round(font.getlength(u"WD = ")))
    stop = start + int(round(font.getlength(u"4.2")))
    for x in (start, stop - 2):                                 # ticks, 2 px wide
        draw.rectangle([x, 36, x + 1, 50], fill=(0, 0, 0))
    draw.rectangle([start, 42, stop - 1, 43], fill=(0, 0, 0))
    micro = synthetic.to_uint8(synthetic.ring_texture((300, 420), 0.08, 0.008, seed=5))
    frame = synthetic.compose(micro, np.asarray(panel))
    path = str(tmp_path / "words.tif")
    synthetic.save_tiff(path, frame)
    # (Measured from tick center to tick center.)
    return path, (start - 4, 300 + 30, stop + 4, 300 + 56), stop - 2 - start


def test_auto_finds_a_label_written_into_a_line_of_text(program, tmp_path):
    controller, view = program
    path, around, length = _word_panel_path(tmp_path)
    assert controller.open_image(path)
    seen = {}

    def act(dialog):
        editor = dialog.editor
        x0, y0, x1, y1 = around
        drag(editor.frame, (x0, y0), (x1, y1))                  # around the bar only
        dialog.auto.click()
        seen["tip"] = dialog.bar_tip.text_shown()
        seen["fields"] = (str(dialog.fields["px"].text()), str(dialog.fields["nm"].text()))
        seen["region"] = editor.region.pixel_bounds()
        return False

    in_dialog(view, act)
    controller.calibrate_dialog()
    assert seen["tip"].startswith(u"Scalebar found: 4.2 mm")
    assert seen["fields"] == (format_number(length, 6), u"4200000")
    # The region: the bar and "4.2 mm" (wider and higher than the bar's box).
    rx0, ry0, rx1, ry1 = seen["region"]
    assert ry0 < 300 + 26 and rx1 > around[2]


def test_second_bar_of_the_sample(program):
    """``rot_test90-4.png``: a second, small bar in "WD = 4.2 mm" (skipped
    if absent)."""
    import os
    import scalebar
    from conftest import SAMPLE_DIR
    from sem_image import SEMImage
    path = os.path.join(SAMPLE_DIR, "rot_test90-4.png")
    if not os.path.exists(path):
        pytest.skip("sample image rot_test90-4.png is not available")
    image = SEMImage.load(path)
    layout = databar.analyze_layout(image.codes, image.gray, image.max_level)
    assert scalebar.find_scalebar(image, layout).label.text == u"100 nm"     # the real one
    bar = scalebar.find_scalebar_in(image, Rect(950, 250, 980, 300), 0,
                                    area=layout.panels[0].rect)
    assert bar.label.text == u"4.2 mm" and bar.label.confident and bar.length_px == 33.0
    assert bar.label_rect.y1 > 300                                          # "mm" as well


def test_metadata_box_list_of_pixel_sizes_and_info(program):
    controller, view = program
    seen = {}

    def look(dialog):
        assert dialog.ok.isDefault() and not dialog.cancel.autoDefault()
        assert not dialog.auto.autoDefault()
        assert dialog.fields["metadata"].isReadOnly()
        combo = dialog.sources
        entries = [str(combo.itemText(i)) for i in range(combo.count())]
        assert [entry.split(":")[0] for entry in entries] == [
            u"Metadata, full precision", u"Metadata, \u201cImage Pixel Size\u201d", u"Scalebar"]
        assert entries[0].endswith(u"(preferred)") and combo.currentIndex() == 0
        editor = dialog.editor
        assert editor.info()[:2] == [
            (u"Dimensions:", u"420\u00d7370 px (420\u00d7300 px retained)"),
            (u"Cropped:", u"bottom panel (rows 300\u2013369)")]
        assert info(editor, u"Pixel size:").startswith(u"2 nm/px (Zeiss metadata")
        # Shown with the titles in bold.
        assert str(dialog.info.text()).startswith(
            u"<b>Dimensions:</b> 420\u00d7370 px (420\u00d7300 px retained)<br><b>Cropped:</b>")
        # The file is named in the title instead.
        assert dialog.windowTitle() == u"texture.tif \u2013 NanoPeriod Image Calibration Editor"
        # The pixel size box is the scale bar's: 100 nm over 50 px.
        assert str(combo.itemText(2)) == u"Scalebar: 2 nm/px (+0 %)"
        # Typing a pixel size: an entered value, and it is chosen.
        type_into(dialog, "pixel", "2.2")
        assert str(combo.itemText(2)) == u"Entered: 2.2 nm/px (+10 %)"
        assert combo.currentIndex() == 2
        assert info(editor, u"Pixel size:").startswith(u"2.2 nm/px (entered by the user")
        type_into(dialog, "nm", "110")                       # 110 nm / 50 px: the bar's again
        assert str(combo.itemText(2)) == u"Scalebar: 2.2 nm/px (+10 %)"
        assert combo.currentIndex() == 2
        # Choosing the metadata leaves the boxes alone.
        dialog.editor.source_chosen(0)
        assert combo.currentIndex() == 0
        assert dialog.fields["pixel"].text() == "2.2" and dialog.fields["nm"].text() == "110"
        seen["warning"] = info(editor, u"WARNING:")
        return True

    in_dialog(view, look)
    assert controller.calibrate_dialog() is True
    assert controller.calibration.source == "metadata"
    assert seen["warning"].startswith(u"the scalebar")       # 110 nm over 50 px is 10 % off
