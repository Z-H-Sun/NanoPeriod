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


def _unreadable_frame(directory, name, micro_shape, panel_height, scale=1):
    """A frame whose panel is found but whose scale bar cannot be read (its
    label is no length), without metadata: only the crop is detected."""
    micro = synthetic.to_uint8(synthetic.noise(micro_shape, seed=5))
    panel = synthetic.render_panel(micro_shape[1], panel_height, label=u"zz",
                                   bar_pixels=50 * scale)
    path = str(directory / name)
    synthetic.save_tiff(path, synthetic.compose(micro, panel))
    return path


def _editor(path, memory=None, remembered=()):
    import calibration
    from gui_calibration import CalibrationEditor
    from sem_image import SEMImage
    image = SEMImage.load(path)
    layout = databar.analyze_layout(image.codes, image.gray, image.max_level)
    scale = calibration.calibrate(image, layout)
    assert layout.has_panel and not scale.is_calibrated
    return CalibrationEditor(image, layout, scale, memory=memory, remembered=remembered)


@pytest.fixture(scope="module")
def two_scales(tmp_path_factory):
    """The same kind of frame at two scales: 420 × 370 and 840 × 740 pixels,
    the panel (70 and 140 rows) below the line at 300 and 600."""
    directory = tmp_path_factory.mktemp("scales")
    return (_unreadable_frame(directory, "small.tif", (300, 420), 70),
            _unreadable_frame(directory, "large.tif", (600, 840), 140, scale=2))


def test_remembered_region_and_line_follow_the_panel_of_another_size(two_scales):
    small_path, large_path = two_scales
    small = _editor(small_path)
    assert small.border == Border(True, 300) and small.region_side == 1
    # Nearer the bottom of the panel than its top, nearer its left than its
    # right; the line nearer the bottom and the left of the region.
    small.region = RotatedRect.from_bounds(10, 340, 110, 365)
    small.line = Ruler(20.5, 355, 70.5, 355)
    small.texts = {"px": u"50", "nm": u"100", "pixel": u"2"}
    small.choice = "bar"
    memory = small.memory()

    # Twice the panel's height: everything twice as large and as far from
    # those sides; the length doubles, the label stays, the pixel size follows.
    large = _editor(large_path, memory, remembered=("scale",))
    assert large.border == Border(True, 600) and large.region_side == 1
    assert large.region.bounds() == (20, 680, 220, 730)
    assert large.line == Ruler(41, 710, 141, 710)
    assert large.texts == {"px": u"100", "nm": u"100", "pixel": u"1"} and large.choice == "bar"
    # And back again: where it began.
    back = _editor(small_path, large.memory(), remembered=("scale",))
    assert back.region.bounds() == (10, 340, 110, 365) and back.line == small.line
    assert back.texts == small.texts
    # An image of the same size: as it was left.
    same = _editor(small_path, memory, remembered=("scale",))
    assert same.region.bounds() == (10, 340, 110, 365) and same.line == small.line
    assert same.texts == small.texts


def test_remembered_region_is_cut_to_a_narrower_panel(two_scales, tmp_path):
    small_path, _ = two_scales
    small = _editor(small_path)
    small.region = RotatedRect.from_bounds(10, 305, 410, 365)  # as far from left and right
    small.line = Ruler(20.5, 340, 400.5, 340)
    small.texts = {"px": u"380", "nm": u"100", "pixel": u"0.2631579"}
    # The same panel height (no scaling), but only 300 pixels wide: the
    # region is cut to it, and the line, which no longer fits, is dropped.
    narrow = _editor(_unreadable_frame(tmp_path, "narrow.tif", (300, 300), 70), small.memory(),
                     remembered=("scale",))
    assert narrow.region.bounds() == (10, 305, 300, 365)
    assert narrow.line is None
    assert narrow.texts == {"px": u"", "nm": u"100", "pixel": u"0.2631579"}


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
        assert info(dialog.editor, u"WARNING:").startswith(u"The scalebar")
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
    # The line as far from the nearer (bottom) edge as it was, scaled by the
    # frames' heights: 400 - 70 × 400/370; the typed pixel size is kept.
    assert seen == {"border": Border(True, 324), "pixel": "3"}
    assert controller.calibration.nm_per_pixel == 3.0
    assert controller.layout.content.as_tuple() == (0, 0, 420, 324)
    # Cancelled, the detection stays: the whole frame, uncalibrated.
    in_dialog(view, lambda dialog: False)
    assert controller.open_image(bare_path)
    assert controller.layout.content == Rect(0, 0, 420, 400)
    assert not controller.calibration.is_calibrated


def test_no_dialog_for_the_pixel_size_with_physical_unit_off(program, bare_path):
    """With "Physical unit" of the main window off (by a click, or --pixel),
    no image opens the dialog by itself: the crop only serves to find the
    pixel size."""
    controller, view = program
    controller.ask_when_undetected = True
    asked = []
    controller.calibrate_dialog = lambda remembered=(): asked.append(list(remembered))
    assert controller.open_image(bare_path)                 # neither panel nor pixel size
    controller.set_physical_unit(False)
    assert controller.open_image(bare_path)
    assert asked == [["crop", "scale"]]


def test_no_dialog_when_the_metadata_gives_the_pixel_size(program, tmp_path):
    """An image without a panel whose metadata gives the pixel size does
    not open the dialog by itself: the crop would only serve to find it."""
    controller, view = program
    controller.ask_when_undetected = True
    asked = []
    controller.calibrate_dialog = lambda remembered=(): asked.append(list(remembered))
    path = str(tmp_path / "tagged.tif")
    image = synthetic.to_uint8(synthetic.noise((300, 400), seed=5))
    synthetic.save_tiff(path, image, synthetic.zeiss_tag(2e-9 * 400 / 1024.0, "2.000 nm",
                                                          store=(400, 300)))
    assert controller.open_image(path)
    assert controller.calibration.is_calibrated and not controller.layout.has_panel
    assert asked == []


def test_leaving_a_dialog_opened_by_itself_asks_first(program, bare_path):
    """Cancel (Esc, the window's close button) of a dialog the program
    opened by itself asks first: a warning when it began with what was left
    for an earlier image (Calibrate... would not begin with it again), else,
    without a pixel size, whether to use pixel units (as information).  No
    stays in the dialog, Yes leaves it.  After Calibrate...: nothing."""
    from gui_calibration import LEAVE_PIXEL_UNITS, LEAVE_UNCALIBRATED
    from gui_qt import qt
    controller, view = program
    asked = []

    def answer(expected, yes):
        def act(dialog):
            assert dialog.editor.leave_question() == expected
            dialog.confirm = lambda question, warning: asked.append((question, warning)) or yes
            dialog.reject()                                     # as Cancel and Esc do
            seen.append(dialog.isVisible())
            if dialog.isVisible():
                dialog.confirm = lambda question, warning: True
                dialog.reject()
            return None
        return act

    controller.ask_when_undetected = True
    # Nothing remembered yet: whether to use pixel units.
    seen = []
    in_dialog(view, answer((LEAVE_PIXEL_UNITS, False), True))
    assert controller.open_image(bare_path)
    assert seen == [False] and asked == [(LEAVE_PIXEL_UNITS, False)]
    # Calibrate... on it: nothing to ask, although it is uncalibrated.

    def plain(dialog):
        assert dialog.editor.leave_question() is None
        dialog.confirm = lambda question, warning: asked.append((question, warning)) or False
        dialog.reject()
        assert not dialog.isVisible() and qt.dialog_accepted(dialog) is False
        return None

    in_dialog(view, plain)
    assert controller.calibrate_dialog() is False and len(asked) == 1
    # Something remembered: the warning.
    in_dialog(view, lambda dialog: (type_into(dialog, "pixel", "3"), True)[1])
    assert controller.calibrate_dialog() is True
    for yes in (False, True):
        seen = []
        in_dialog(view, answer((LEAVE_UNCALIBRATED, True), yes))
        assert controller.open_image(bare_path)
        assert seen == [not yes] and asked[-1] == (LEAVE_UNCALIBRATED, True)
    assert len(asked) == 3 and not controller.calibration.is_calibrated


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


def wheel(panel, x, y, notches):
    dx, dy = panel.ax.transData.transform((x, y))
    panel.canvas.callbacks.process("scroll_event", MouseEvent(
        "scroll_event", panel.canvas, dx, dy, step=notches))


def screen_y(panel, y):
    return panel.ax.transData.transform((0.0, y))[1]


def contains(view, bounds):
    vx0, vy0, vx1, vy1 = view
    bx0, by0, bx1, by1 = bounds
    return vx0 - 1e-6 <= bx0 and vy0 - 1e-6 <= by0 and bx1 <= vx1 + 1e-6 and by1 <= vy1 + 1e-6


def test_zooming_keeps_border_line_region_and_bar_line(program):
    controller, view = program

    def zoom(dialog):
        editor = dialog.editor
        frame, bar = editor.frame, editor.bar
        region, line, px = editor.region, editor.line, dialog.fields["px"].text()
        assert region.bounds()[1] >= 300 and line is not None
        # The region reaches the bottom of the frame: the view moves as far
        # as needed to keep it whole, and nothing is cut or moved.
        wheel(frame, 60, 40, 3)                                 # the micrograph's corner
        assert frame.view_rect is not None and frame.view_rect[3] == pytest.approx(370)
        assert editor.border == Border(True, 300) == frame.border
        assert editor.region == region and editor.line == line
        assert dialog.fields["px"].text() == px
        assert contains(frame.view_rect, region.bounds())
        # In as far as it goes: it stops where the region fills the view.
        wheel(frame, 60, 40, 40)
        stopped = frame.view_rect
        assert contains(stopped, region.bounds()) and 0 < stopped[1] <= 300
        rx0, ry0, rx1, ry1 = region.bounds()
        vx0, vy0, vx1, vy1 = stopped
        assert vx1 - vx0 == pytest.approx(rx1 - rx0) or vy1 - vy0 == pytest.approx(ry1 - ry0)
        wheel(frame, 60, 40, 2)
        assert frame.view_rect == stopped and editor.region == region
        # The margin follows the view: the triangles sit just outside it.
        assert margin_x(frame) < vx0
        # Out again, all the way: the whole frame, recognized as such.
        wheel(frame, 60, 40, -60)
        assert frame.view_rect is None
        # With a region that leaves room: around the border line, wherever
        # the pointer is across it; the line keeps its place on the screen
        # (within the pixel the image is fitted to).
        drag(frame, (100, 200), (200, 290))
        assert editor.region.bounds() == pytest.approx((100, 200, 200, 290), abs=1)
        before = screen_y(frame, 300)
        wheel(frame, 60, 40, 3)
        assert frame.view_rect is not None and frame.view_rect[3] < 360
        assert abs(screen_y(frame, 300) - before) <= 1.0
        assert contains(frame.view_rect, editor.region.bounds())
        assert frame.view_rect[1] <= 300 <= frame.view_rect[3]
        wheel(frame, 60, 40, -60)
        # A new region drawn while zoomed stays in view (and below the line).
        wheel(frame, 200, 340, 2)
        vx0, vy0, vx1, vy1 = frame.view_rect
        frame.canvas.draw()
        drag(frame, (vx1 - 60, vy1 - 30), (vx1 + 200, vy1 + 200))
        assert contains(frame.view_rect, editor.region.bounds())
        assert editor.region.bounds()[1] >= 300
        # A double click anywhere on the image (also on the region's
        # outline) shows everything again.
        frame.canvas.draw()
        bx0, by0, _, _ = editor.region.bounds()
        mouse(frame, "button_press_event", bx0, 0.5 * (by0 + vy1), dblclick=True)
        assert frame.view_rect is None

        # The enlarged region: around the middle of the bar line, wherever
        # the pointer is, and never closer than the whole line.
        height, width = bar._shape
        y = 0.5 * height
        drag(bar, (0.3 * width, y), (0.6 * width, y))
        marked = bar.line
        middle = bar.ax.transData.transform((0.5 * (marked.x0 + marked.x1), marked.y0))
        wheel(bar, 1, 1, 3)
        assert bar.line == marked and bar.view_rect is not None
        moved = bar.ax.transData.transform((0.5 * (marked.x0 + marked.x1), marked.y0))
        assert abs(moved - middle).max() <= 1.0
        wheel(bar, 1, 1, 40)
        bx0, by0, bx1, by1 = bar.view_rect
        assert bar.line == marked and bx1 - bx0 == pytest.approx(marked.length)
        assert bx0 - 1e-6 <= min(marked.x0, marked.x1) and max(marked.x0, marked.x1) <= bx1 + 1e-6
        # Without a line: around the pointer.
        mouse(bar, "button_press_event", 0.5 * (bx0 + bx1), y, dblclick=True)
        assert bar.line is None
        point = (bx0 + 0.25 * (bx1 - bx0), by0 + 0.25 * (by1 - by0))
        place = bar.ax.transData.transform(point)
        wheel(bar, point[0], point[1], 2)
        assert bar.view_rect[2] - bar.view_rect[0] < bx1 - bx0
        assert abs(bar.ax.transData.transform(point) - place).max() <= 1.0
        mouse(bar, "button_press_event", point[0], point[1], dblclick=True)
        assert bar.view_rect is None
        return False

    in_dialog(view, zoom)
    assert controller.calibrate_dialog() is False


def test_border_line_on_the_frame_edge_stays_when_zooming(program, bare_path):
    controller, view = program
    assert controller.open_image(bare_path)            # no panel: the line on the bottom edge

    def zoom(dialog):
        editor = dialog.editor
        frame = editor.frame
        for x, y, notches in ((200, 100, 6), (200, 100, -2), (20, 390, 4), (20, 390, -30)):
            wheel(frame, x, y, notches)
            assert editor.border == Border(True, 400), (x, y, notches)
            assert frame.view_rect is None or frame.view_rect[3] == pytest.approx(400)
        return True

    in_dialog(view, zoom)
    assert controller.calibrate_dialog() is True
    assert controller.layout.content == Rect(0, 0, 420, 400) and not controller.layout.panels


def test_auto_shows_everything_again(program):
    controller, view = program

    def act(dialog):
        editor = dialog.editor
        frame, bar = editor.frame, editor.bar
        x0, y0, x1, y1 = editor.region.pixel_bounds()
        bar.set_view((0, 0, 0.5 * (x1 - x0), 0.5 * (y1 - y0)))
        wheel(frame, 60, 40, 12)
        vx0, vy0, vx1, vy1 = frame.view_rect
        assert editor.border.position == 300 and vy0 + 40 < 300
        drag(frame, (vx0 + 10, vy0 + 5), (vx0 + 90, vy0 + 40))  # a region in view, no bar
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
        assert frame_tip.text_shown() == FRAME_TIP and u"\n" not in str(frame_tip.text())
        assert line <= frame_tip.height() < 2 * line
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
        # F5 clicks Auto, Ctrl+X toggles Crop: shortcuts of the dialog.
        from gui_qt import qt
        assert sorted(key.key().toString() for key in dialog.findChildren(qt.QShortcut)) \
            == ["Ctrl+X", "F5"]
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
        assert dialog.windowTitle() == u"texture.tif - NanoPeriod Image Calibration Editor"
        # The pixel size box is the scale bar's: 100 nm over 50 px.
        assert str(combo.itemText(2)) == u"Scalebar: 2 nm/px (+0%)"
        # Typing a pixel size: an entered value, and it is chosen.
        type_into(dialog, "pixel", "2.2")
        assert str(combo.itemText(2)) == u"Entered: 2.2 nm/px (+10%)"
        assert combo.currentIndex() == 2
        assert info(editor, u"Pixel size:").startswith(u"2.2 nm/px (entered by the user")
        type_into(dialog, "nm", "110")                       # 110 nm / 50 px: the bar's again
        assert str(combo.itemText(2)) == u"Scalebar: 2.2 nm/px (+10%)"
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
    assert seen["warning"].startswith(u"The scalebar")       # 110 nm over 50 px is 10 % off


def test_a_marked_bar_is_never_an_entered_pixel_size(program, two_scales):
    """Without metadata and a readable label: the pixel size the marked bar
    gives (label over length) is the scale bar's, also while the line is
    drawn or changed; only one typed into the box is the user's, until the
    label length gives it again."""
    import calibration
    controller, view = program
    assert controller.open_image(two_scales[0])
    seen = {}

    def titles(editor):
        return [title for title, _ in editor.info()]

    def act(dialog):
        editor = dialog.editor
        bar = editor.bar
        type_into(dialog, "nm", "500")
        height, width = bar._shape
        y = 1.5
        mouse(bar, "button_press_event", 0.1 * width, y)
        mouse(bar, "motion_notify_event", 0.3 * width, y)        # drawing: button down
        assert u"scalebar, 500 nm over" in info(editor, u"Pixel size:")
        assert calibration.WARNING not in titles(editor)
        mouse(bar, "motion_notify_event", 0.5 * width, y)
        mouse(bar, "button_release_event", 0.5 * width, y)
        line = bar.line
        mouse(bar, "button_press_event", line.x1, line.y1)       # resizing: button down
        mouse(bar, "motion_notify_event", 0.9 * width, y)
        pixel = info(editor, u"Pixel size:")
        assert pixel.endswith(u"over %s px)" % dialog.fields["px"].text()), pixel
        assert calibration.WARNING not in titles(editor)
        assert calibration.CHECK not in titles(editor)          # (nothing to compare with)
        mouse(bar, "button_release_event", 0.9 * width, y)
        entries, index = editor.source_entries()
        assert entries[index].startswith(u"Scalebar: ")
        # Typed: the user's; the label length again: the bar's.
        type_into(dialog, "pixel", "3")
        assert editor.pixel_typed and u"entered by the user" in info(editor, u"Pixel size:")
        assert editor.source_entries()[0][0].startswith(u"Entered: ")
        type_into(dialog, "nm", "400")
        assert not editor.pixel_typed and u"scalebar, 400 nm" in info(editor, u"Pixel size:")
        seen["memory_typed"] = editor.memory()["typed"]
        return True

    in_dialog(view, act)
    assert controller.calibrate_dialog() is True
    assert controller.calibration.source == calibration.SOURCE_SCALEBAR
    assert seen["memory_typed"] is False


@pytest.fixture(scope="module")
def overlay_path(tmp_path_factory):
    """A micrograph with a white bar and label drawn over it: no panel."""
    path = str(tmp_path_factory.mktemp("frames") / "overlay.png")
    from PIL import Image
    Image.fromarray(synthetic.render_overlay((255, 255, 255))).save(path)
    return path


def test_bar_drawn_over_the_micrograph(program, overlay_path):
    """The workflow for a bar drawn over the micrograph: the border line put
    above it, Crop unticked (no marks of a cut), a region around bar and
    label, Auto: the bar is read, and the border line stays (no panel was
    detected).  OK keeps the whole frame; Calibrate... begins there again."""
    from gui_calibration import CROP_OFF
    controller, view = program
    assert controller.open_image(overlay_path)
    assert not controller.layout.panels and not controller.calibration.is_calibrated
    seen = {}

    def act(dialog):
        editor = dialog.editor
        frame = editor.frame
        assert dialog.crop.isChecked() and editor.crop
        x = margin_x(frame)
        drag(frame, (x, 300), (x, 200))                         # the border line above the bar
        # (Within a row of 200: one screen pixel spans more than half a row,
        # and Matplotlib before 3.5 hands over whole screen pixels.)
        border = seen["border"] = editor.border.copy()
        assert border.horizontal and abs(border.position - 200) <= 1 and editor.region_side == 1
        assert len(frame._cut_marks[0].get_xydata())            # (what Crop would cut off)
        dialog.crop.click()
        assert not editor.crop and not len(frame._cut_marks[0].get_xydata())
        assert info(editor, u"Cropped:") == CROP_OFF
        drag(frame, (20, 210), (170, 275))                       # around label and bar
        dialog.auto.click()
        assert editor.border == border                          # kept: no panel detected
        assert dialog.bar_tip.text_shown().startswith(u"Scalebar found: 500 nm")
        assert abs(parse_number(dialog.fields["px"].text()) - 120) <= 1.5
        assert dialog.fields["nm"].text() == u"500"
        seen["region"] = editor.region.bounds()
        # What Auto read is outlined in the enlarged view: the label in red,
        # the bar in blue (region coordinates, inside the region), drawn as a
        # highlighted frame is (two units of colour on four dark ones) ...
        from gui_calibration import BAR_BOX_COLOR, LABEL_BOX_COLOR
        from gui_qt import BAR_TIP
        bar = editor.bar
        assert [colour for _, colour in bar.boxes] == [LABEL_BOX_COLOR, BAR_BOX_COLOR]
        height, width = bar._shape
        for rect, _ in bar.boxes:
            assert 0 <= rect.x0 < rect.x1 <= width and 0 <= rect.y0 < rect.y1 <= height
        label_box, bar_box = (rect for rect, _ in bar.boxes)
        assert label_box.y1 <= bar_box.y0                     # the label above the bar
        bar.canvas.draw()
        back, line = bar._box_artists[0]
        assert line.get_visible() and line.get_path().codes[-1] == line.get_path().CLOSEPOLY
        assert back.get_linewidth() == pytest.approx(2 * line.get_linewidth())
        # ... while the mouse moves over it (the message under it goes) ...
        mouse(bar, "motion_notify_event", 2, 2)
        assert dialog.bar_tip.text_shown() == BAR_TIP
        assert len(bar.boxes) == 2 and bar._box_artists[0][1].get_visible()
        # ... until the scalebar line is changed.
        line = bar.line
        bar.set_line(type(line)(line.x0 + 1, line.y0, line.x1, line.y1))
        assert bar.boxes == [] and not bar._box_artists[0][1].get_visible()
        return True

    in_dialog(view, act)
    assert controller.calibrate_dialog() is True
    assert controller.layout.content == Rect(0, 0, 400, 300) and not controller.layout.panels
    assert controller.calibration.source == "scalebar"

    def again(dialog):
        editor = dialog.editor
        assert not dialog.crop.isChecked() and not editor.crop
        assert editor.border == seen["border"] and editor.region.bounds() == seen["region"]
        assert not len(editor.frame._cut_marks[0].get_xydata())
        assert editor.leave_question() is None                  # (Calibrate...: not automatic)
        return False

    in_dialog(view, again)
    assert controller.calibrate_dialog() is False


def test_typing_a_length_unlinks_the_bar_line(program, two_scales):
    """The px box shows the marked line's length; a length typed into it
    removes the line (they are no longer linked), and the pixel size that
    follows is the user's.  A new line links them again; removing the line
    unlinks them too."""
    controller, view = program
    assert controller.open_image(two_scales[0])

    def act(dialog):
        editor = dialog.editor
        bar = editor.bar
        type_into(dialog, "nm", "500")
        height, width = bar._shape
        drag(bar, (0.1 * width, 1.5), (0.5 * width, 1.5))
        assert editor.px_from_line and bar.line is not None and editor.line is not None
        assert u"scalebar, 500 nm over" in info(editor, u"Pixel size:")
        type_into(dialog, "px", "40")
        assert not editor.px_from_line and bar.line is None and editor.line is None
        assert dialog.fields["pixel"].text() == u"12.5"
        assert editor.pixel_typed and u"entered by the user" in info(editor, u"Pixel size:")
        assert editor.source_entries()[0][0].startswith(u"Entered: ")
        drag(bar, (0.1 * width, 1.5), (0.5 * width, 1.5))       # linked again
        assert editor.px_from_line and not editor.pixel_typed
        assert u"scalebar, 500 nm over" in info(editor, u"Pixel size:")
        line = bar.line
        mouse(bar, "button_press_event", 0.5 * (line.x0 + line.x1), line.y0, dblclick=True)
        assert bar.line is None and not editor.px_from_line and editor.pixel_typed
        return False

    in_dialog(view, act)
    assert controller.calibrate_dialog() is False
