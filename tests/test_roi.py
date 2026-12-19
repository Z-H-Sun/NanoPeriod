# -*- coding: utf-8 -*-
"""Geometry, mouse logic and extraction of the region of interest."""

import math

import numpy as np
import pytest

import roi
from roi import RoiInteraction, RotatedRect

SHAPE = (300, 400)          # height, width
TOL = 6.0


def assert_inside(rect, shape=SHAPE):
    assert rect.inside(shape, tolerance=1e-6), rect


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
def test_corners_and_axes():
    rect = RotatedRect.from_bounds(10, 20, 110, 70)
    assert rect.corners().tolist() == [[10, 20], [110, 20], [110, 70], [10, 70]]
    assert (rect.cx, rect.cy, rect.width, rect.height, rect.angle) == (60, 45, 100, 50, 0)
    turned = RotatedRect(60, 45, 100, 50, 90)                # clockwise on screen
    assert np.allclose(turned.corners(), [[85, -5], [85, 95], [35, 95], [35, -5]])
    assert np.allclose(turned.to_local(*turned.from_local(7.0, -3.0)), (7.0, -3.0))
    assert turned.contains(60, 90) and not turned.contains(100, 45)


@pytest.mark.parametrize("angle, expected", [
    (0, 0), (30, 30), (90, 90), (135, 135), (180, 180), (-30, -30), (-90, -90), (-180, 180),
    (200, -160), (370, 10), (-200, 160), (540, 180),
])
def test_normalized_wraps_the_angle_and_keeps_the_orientation(angle, expected):
    rect = RotatedRect(200, 150, 100, 50, angle)
    normal = rect.normalized()
    assert (normal.width, normal.height) == (100, 50)        # never exchanged
    assert normal.angle == pytest.approx(expected)
    assert -180 < normal.angle <= 180
    # The same corners in the same order: the top side stays the top side.
    assert np.allclose(normal.corners(), rect.corners())


def test_quarter_turns():
    assert [RotatedRect(0, 0, 4, 2, a).quarter_turns for a in (0, 90, 180, -90, 30)] \
        == [0, 1, 2, -1, None]


def test_within_converts_a_region_of_a_zoomed_view():
    """A region drawn in the array extracted for *outer* is the same pixels
    when expressed in the coordinates of the image and extracted from there."""
    rng = np.random.RandomState(1)
    image = rng.normal(size=(300, 400))
    inner = RotatedRect.from_bounds(10, 20, 70, 50)
    for angle in (0, 90, 180, -90):
        outer = RotatedRect(200, 150, 120, 80, angle)
        view = roi.extract(image, outer)
        combined = inner.within(outer, view.shape)
        assert combined.angle == pytest.approx(angle)
        assert np.array_equal(roi.extract(view, inner), roi.extract(image, combined))
    # Rotations add up, and the centre follows the outer rectangle's axes.
    outer = RotatedRect(200, 150, 120, 80, 30)
    combined = RotatedRect(60, 40, 20, 10, 15).within(outer)
    assert combined.angle == pytest.approx(45)
    assert (combined.cx, combined.cy) == pytest.approx((200, 150))
    assert (combined.width, combined.height) == (20, 10)


def test_hit_test_and_resize_direction():
    rect = RotatedRect.from_bounds(100, 100, 300, 200)
    assert roi.hit_test(rect, 101, 99, TOL) == "nw"
    assert roi.hit_test(rect, 300, 200, TOL) == "se"
    assert roi.hit_test(rect, 200, 103, TOL) == "n"
    assert roi.hit_test(rect, 296, 150, TOL) == "e"
    assert roi.hit_test(rect, 200, 150, TOL) is None         # inside
    assert roi.hit_test(rect, 50, 50, TOL) is None           # outside
    assert roi.hit_test(rect, 104, 104, TOL) == "nw"         # corners win over sides
    # Away from the handles, the outline is just the outline.
    assert roi.hit_test(rect, 150, 103, TOL) == roi.EDGE
    assert roi.hit_test(rect, 296, 180, TOL) == roi.EDGE
    assert roi.hit_test(rect, 207, 100, TOL) == roi.EDGE     # just beyond the handle's reach
    assert roi.resize_direction(rect, "e") == "ew"
    assert roi.resize_direction(rect, "n") == "ns"
    assert roi.resize_direction(rect, "se") == "nwse"
    assert roi.resize_direction(rect, "ne") == "nesw"
    tilted = RotatedRect(200, 150, 200, 100, 45)
    assert roi.resize_direction(tilted, "e") == "nwse"       # the handle follows the rotation
    assert roi.hit_test(tilted, *tilted.handle_point("sw"), tolerance=TOL) == "sw"


# ---------------------------------------------------------------------------
# gestures
# ---------------------------------------------------------------------------
def test_default_is_the_whole_image():
    interaction = RoiInteraction(SHAPE)
    assert interaction.roi == RotatedRect.from_bounds(0, 0, 400, 300)
    assert not interaction.active and interaction.current is interaction.roi


def test_drag_creates_a_rectangle_on_release():
    interaction = RoiInteraction(SHAPE)
    assert interaction.press(50.2, 60.4, False, TOL) == "create"
    preview = interaction.drag(180.7, 140.1, False)
    assert interaction.active and interaction.roi == RotatedRect.full(SHAPE)   # not yet committed
    assert np.allclose(preview.bounds(), (50.2, 60.4, 180.7, 140.1))
    rect, changed = interaction.release(180.7, 140.1, False)
    assert changed and not interaction.active
    assert rect.pixel_bounds() == (50, 60, 181, 140)         # snapped to whole pixels
    assert rect == interaction.roi and rect.is_upright


def test_shift_makes_a_square_limited_by_the_image():
    interaction = RoiInteraction(SHAPE)
    interaction.press(100, 100, True, TOL)
    assert np.allclose(interaction.drag(180, 130, True).bounds(), (100, 100, 180, 180))
    # Shift is followed continuously: released -> free rectangle again.
    assert np.allclose(interaction.drag(180, 130, False).bounds(), (100, 100, 180, 130))
    # Towards the top-left there are only 100 px of room.
    rect, _ = interaction.release(-500, 40, True)
    assert rect.pixel_bounds() == (0, 0, 100, 100)


def test_new_rectangle_is_clamped_to_the_image():
    interaction = RoiInteraction(SHAPE)
    interaction.press(350, 250, False, TOL)
    rect, _ = interaction.release(900, 900, False)
    assert rect.pixel_bounds() == (350, 250, 400, 300)


def test_dragging_the_outline_moves_the_region_within_the_image():
    interaction = RoiInteraction(SHAPE, RotatedRect.from_bounds(100, 100, 300, 200))
    # Only the handles resize or rotate; the rest of the outline moves.
    assert interaction.action_at(150, 101, False, TOL) == ("translate", roi.EDGE)
    assert interaction.action_at(150, 101, True, TOL) == ("translate", roi.EDGE)
    assert interaction.action_at(200, 101, True, TOL) == ("rotate", "n")
    assert interaction.press(150, 101, False, TOL) == "translate"
    # Whole pixels for a region that lies on them, so its size stays.
    assert interaction.drag(170.4, 131.6, False) == RotatedRect.from_bounds(120, 131, 320, 231)
    # It stops at the border of the image, however far the pointer goes.
    assert interaction.drag(900, -900, False) == RotatedRect.from_bounds(200, 0, 400, 100)
    rect, changed = interaction.release(-900, 900, False)
    assert changed and rect == RotatedRect.from_bounds(0, 200, 200, 300)
    # A turned region moves freely, and stays inside as well.
    tilted = RotatedRect(200, 150, 100, 60, 30)
    interaction.set_roi(tilted)
    x, y = tilted.from_local(-20, -30)                        # on the top side, off its middle
    assert interaction.press(x, y, False, TOL) == "translate"
    moved = interaction.drag(x + 10.3, y - 5.2, False)
    assert (moved.cx, moved.cy, moved.width, moved.height, moved.angle) == pytest.approx(
        (210.3, 144.8, 100, 60, 30))
    rect, _ = interaction.release(x + 900, y, False)
    assert_inside(rect)
    assert rect.bounds()[2] == pytest.approx(400) and rect.cy == pytest.approx(150)
    assert (rect.width, rect.height, rect.angle) == pytest.approx((100, 60, 30))


def test_click_and_tiny_drag_keep_the_previous_region():
    interaction = RoiInteraction(SHAPE)
    interaction.press(50, 60, False, TOL)
    interaction.release(150, 160, False)
    before = interaction.roi.copy()
    interaction.press(200, 200, False, TOL)
    rect, changed = interaction.release(202, 203, False)
    assert not changed and rect == before
    interaction.press(250, 250, False, TOL)
    interaction.drag(300, 290, False)
    interaction.cancel()
    assert interaction.roi == before and not interaction.active


@pytest.mark.parametrize("handle, to, expected", [
    ("se", (350, 280), (100, 100, 350, 280)),
    ("nw", (60, 40), (60, 40, 300, 200)),
    ("e", (360, 999), (100, 100, 360, 200)),                 # a side moves along its normal only
    ("n", (-50, 30), (100, 30, 300, 200)),
    ("w", (40, 150), (40, 100, 300, 200)),
    ("se", (50, 60), (50, 60, 100, 100)),                    # dragged past the fixed corner
    ("se", (999, 999), (100, 100, 400, 300)),                # stops at the image border
])
def test_resize_upright(handle, to, expected):
    interaction = RoiInteraction(SHAPE, RotatedRect.from_bounds(100, 100, 300, 200))
    x, y = interaction.roi.handle_point(handle)
    assert interaction.action_at(x, y, False, TOL) == ("resize", handle)
    assert interaction.press(x, y, False, TOL) == "resize"
    rect, changed = interaction.release(to[0], to[1], False)
    assert changed and rect.pixel_bounds() == expected


def test_resize_keeps_the_grab_offset():
    interaction = RoiInteraction(SHAPE, RotatedRect.from_bounds(100, 100, 300, 200))
    interaction.press(303, 198, False, TOL)                  # 3 px right of, 2 px above the corner
    assert np.allclose(interaction.drag(303, 198, False).bounds(), (100, 100, 300, 200))
    assert np.allclose(interaction.drag(323, 218, False).bounds(), (100, 100, 320, 220))


def test_shift_on_a_corner_resizes_to_a_square():
    """The square takes the larger extent of the pointer from the fixed corner."""
    interaction = RoiInteraction(SHAPE, RotatedRect.from_bounds(100, 100, 300, 200))
    x, y = interaction.roi.handle_point("se")
    assert interaction.action_at(x, y, True, TOL) == ("resize", "se")    # not a rotation
    interaction.press(x, y, True, TOL)
    assert interaction.preview == interaction.roi            # nothing jumps on press
    assert np.allclose(interaction.drag(250, 180, True).bounds(), (100, 100, 250, 250))
    # Shift is followed continuously: released -> free rectangle, pressed -> square.
    assert np.allclose(interaction.drag(250, 180, False).bounds(), (100, 100, 250, 180))
    assert np.allclose(interaction.drag(250, 180, True).bounds(), (100, 100, 250, 250))
    # Dragged past the fixed corner, the square flips over.
    assert np.allclose(interaction.drag(40, 70, True).bounds(), (40, 40, 100, 100))
    # The image limits the square (only 200 px of room below the fixed corner).
    rect, changed = interaction.release(390, 150, True)
    assert changed and rect.pixel_bounds() == (100, 100, 300, 300)


def test_shift_on_a_corner_of_a_rotated_region_gives_a_rotated_square():
    start = RotatedRect(200, 150, 120, 60, 30)
    interaction = RoiInteraction(SHAPE, start)
    fixed = np.array(start.handle_point("nw"))
    x, y = start.handle_point("se")
    interaction.press(x, y, True, TOL)
    (ux, uy), (vx, vy) = start.axes()
    preview = interaction.drag(x + 15 * ux + 2 * vx, y + 15 * uy + 2 * vy, True)
    assert preview.angle == pytest.approx(30)
    assert preview.width == pytest.approx(135) and preview.height == pytest.approx(135)
    assert np.allclose(preview.handle_point("nw"), fixed)
    assert_inside(preview)
    huge = interaction.drag(5000, 5000, True)                # as large as the image allows
    assert huge.width == pytest.approx(huge.height) and huge.width > 135
    assert np.allclose(huge.handle_point("nw"), fixed)
    assert_inside(huge)


@pytest.mark.parametrize("handle, shift", [("se", False), ("se", True), ("e", False), ("e", True)])
def test_a_click_on_a_handle_changes_nothing(handle, shift):
    interaction = RoiInteraction(SHAPE, RotatedRect.from_bounds(100, 100, 300, 200))
    before = interaction.roi.copy()
    x, y = interaction.roi.handle_point(handle)
    interaction.press(x + 1, y - 1, shift, TOL)
    assert interaction.drag(x + 1.5, y - 0.5, shift) == before     # within the click radius
    rect, changed = interaction.release(x + 1.5, y - 0.5, shift)
    assert not changed and rect == before and not interaction.active


def test_resize_rotated_keeps_the_opposite_corner_and_stays_inside():
    start = RotatedRect(200, 150, 160, 80, 30)
    interaction = RoiInteraction(SHAPE, start)
    fixed = np.array(start.handle_point("nw"))
    x, y = start.handle_point("se")
    interaction.press(x, y, False, TOL)
    preview = interaction.drag(x + 25, y + 30, False)
    assert preview.angle == pytest.approx(30)
    assert np.allclose(preview.handle_point("nw"), fixed)
    assert np.allclose(preview.handle_point("se"), (x + 25, y + 30))
    far = interaction.drag(5000, 5000, False)                # far outside the image
    assert_inside(far)
    assert np.allclose(far.handle_point("nw"), fixed)
    assert far.width > start.width and far.height > start.height
    rect, changed = interaction.release(5000, 5000, False)
    assert changed and rect.angle == pytest.approx(30)
    assert_inside(rect)


def test_shift_drag_on_a_side_rotates_about_the_centre():
    start = RotatedRect.from_bounds(150, 110, 250, 190)
    interaction = RoiInteraction(SHAPE, start)
    for side in roi.SIDES:
        assert interaction.action_at(*start.handle_point(side), shift=True, tolerance=TOL) \
            == ("rotate", side)
        assert interaction.action_at(*start.handle_point(side), shift=False, tolerance=TOL) \
            == ("resize", side)
    x, y = start.handle_point("e")                           # due east of the centre
    assert interaction.press(x, y, True, TOL) == "rotate"
    preview = interaction.drag(start.cx + 50, start.cy + 50, True)      # 45 degrees clockwise
    assert preview.angle == pytest.approx(45)
    assert (preview.cx, preview.cy, preview.width, preview.height) == (200, 150, 100, 80)
    rect, changed = interaction.release(start.cx + 50 * math.cos(math.radians(20)),
                                        start.cy + 50 * math.sin(math.radians(20)), True)
    assert changed and rect.angle == pytest.approx(20)
    assert (rect.width, rect.height) == pytest.approx((100, 80))


def test_rotation_snaps_to_the_axes_and_shrinks_to_fit():
    interaction = RoiInteraction(SHAPE)                      # the whole image
    x, y = interaction.roi.handle_point("e")
    interaction.press(x, y, True, TOL)
    tilted = interaction.drag(200 + 200 * math.cos(math.radians(10)),
                              150 + 200 * math.sin(math.radians(10)), True)
    assert tilted.angle == pytest.approx(10)
    assert_inside(tilted)
    assert tilted.width < 400 and tilted.width / tilted.height == pytest.approx(400 / 300.0)
    # Turning back restores the original size; tiny angles snap to zero.
    back = interaction.drag(200 + 200 * math.cos(math.radians(0.3)),
                            150 + 200 * math.sin(math.radians(0.3)), True)
    assert back.angle == 0 and (back.width, back.height) == (400, 300)
    rect, changed = interaction.release(x, y, True)
    assert not changed and rect == RotatedRect.full(SHAPE)


def test_rotation_by_a_quarter_turn_keeps_width_and_height():
    interaction = RoiInteraction(SHAPE, RotatedRect.from_bounds(150, 100, 250, 160))
    x, y = interaction.roi.handle_point("e")
    interaction.press(x, y, True, TOL)
    rect, changed = interaction.release(interaction.roi.cx, interaction.roi.cy + 50, True)
    assert changed and rect.angle == 90 and (rect.width, rect.height) == (100, 60)
    assert rect.pixel_bounds() == (170, 80, 230, 180)        # lying on its side
    assert rect.handle_point("n") == pytest.approx((230, 130))   # the top side is on the right


def test_set_and_reset():
    interaction = RoiInteraction(SHAPE)
    rect = interaction.set_roi(RotatedRect(200, 150, 500, 100, 20))      # too large
    assert_inside(rect)
    assert rect.angle == pytest.approx(20) and rect.width / rect.height == pytest.approx(5.0)
    assert interaction.reset() == RotatedRect.full(SHAPE)


# ---------------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------------
def test_extract_upright_is_an_exact_slice():
    image = np.arange(300 * 400, dtype=np.float32).reshape(300, 400)
    region = roi.extract(image, RotatedRect.from_bounds(40, 30, 140, 90))
    assert region.shape == (60, 100)
    assert np.array_equal(region, image[30:90, 40:140])
    assert np.array_equal(roi.extract(image, RotatedRect.full(image.shape)), image)


def test_extract_rotated_samples_the_right_points():
    y, x = np.mgrid[0:300, 0:400]
    plane = 2.0 * (x + 0.5) - 3.0 * (y + 0.5) + 7.0          # linear in the image coordinates
    rect = RotatedRect(200, 150, 120, 60, 25)
    region = roi.extract(plane, rect)
    assert region.shape == (60, 120)
    (ux, uy), (vx, vy) = rect.axes()
    a = np.arange(120) + 0.5 - 60.0
    b = np.arange(60) + 0.5 - 30.0
    px = rect.cx + a[None, :] * ux + b[:, None] * vx
    py = rect.cy + a[None, :] * uy + b[:, None] * vy
    # Splines reproduce planes (to single precision: the result is float32).
    assert region.dtype == np.float32
    assert np.allclose(region, 2.0 * px - 3.0 * py + 7.0, rtol=1e-6, atol=1e-3)


def test_extract_quarter_turn_matches_numpy():
    rng = np.random.RandomState(0)
    image = rng.normal(size=(120, 160))
    turned = roi.extract(image, RotatedRect(80, 60, 100, 60, 90))
    assert turned.shape == (60, 100)                         # its own width and height
    # The top side of the region (on the right of the image) is the first row.
    assert np.array_equal(turned, np.rot90(image[10:110, 50:110]))
    assert np.array_equal(turned[0], image[10:110, 109])
    for angle, turns in ((180, 2), (-90, 3)):
        again = roi.extract(image, RotatedRect(80, 60, 100, 60, angle))
        slices = image[30:90, 30:130] if turns == 2 else image[10:110, 50:110]
        assert np.array_equal(again, np.rot90(slices, turns))


def test_extract_rejects_regions_outside():
    image = np.zeros((100, 100))
    with pytest.raises(ValueError):
        roi.extract(image, RotatedRect(50, 50, 120, 20, 0))
    with pytest.raises(ValueError):
        roi.extract(image, RotatedRect(50, 50, 90, 90, 30))


def test_relative_to_is_the_inverse_of_within():
    outer = RotatedRect(200, 150, 120, 80, 30)
    for inner in (RotatedRect(60, 40, 20, 10, 15), RotatedRect.from_bounds(10, 20, 70, 50),
                  RotatedRect(150, -20, 30, 40, -100)):         # also outside the outer one
        there = inner.within(outer)
        back = there.relative_to(outer)
        assert (back.cx, back.cy, back.width, back.height) == pytest.approx(
            (inner.cx, inner.cy, inner.width, inner.height))
        assert back.angle == pytest.approx(inner.normalized().angle)
    upright = RotatedRect.from_bounds(100, 80, 300, 200)
    assert RotatedRect.from_bounds(120, 90, 180, 150).relative_to(upright, (120, 200)) \
        == RotatedRect.from_bounds(20, 10, 80, 70)


# ---------------------------------------------------------------------------
# a good size on releasing with Ctrl held
# ---------------------------------------------------------------------------
def test_good_lengths():
    # The nearest with no prime factor but 2, 3 and 5; the shorter of two as near.
    assert roi.good_length(1011) == 1000 and roi.good_length(1013) == 1024
    assert roi.good_length(632) == 625 and roi.good_length(2762) == 2700
    assert roi.good_length(3720) == 3750 and roi.good_length(4000) == 4000
    assert roi.good_length(1012) == 1000                     # 12 to 1000 and to 1024
    assert roi.good_length(0.2) == 1
    # Not longer than a limit.
    assert roi.good_length(1013, 1020) == 1000
    assert roi.good_length(650, 698) == 648
    assert roi.good_length(698, 698) == 675                  # 720 is too long
    assert roi.good_length(1250, 1200) == 1200               # not even 1250 fits
    # Never more than 6.2% off, and always one that fits, under any room.
    for n in range(64, 5000):
        assert abs(roi.good_length(n) - n) <= 0.062 * n
    for room in (300, 698, 1000, 1400):
        for n in range(8, room + 1, 7):
            snapped = roi.good_length(n, room)
            assert snapped <= room and roi._neighbors(snapped, snapped) == (snapped, snapped)


def _snapping(start=None, shape=(1200, 1600)):
    return RoiInteraction(shape, start, snap=True)


def test_new_region_takes_a_good_size_with_ctrl_on_release():
    interaction = _snapping()
    interaction.press(100.3, 50.6, False, TOL)
    preview = interaction.drag(1113.7, 812.8, False)          # follows the pointer
    assert np.allclose(preview.bounds(), (100.3, 50.6, 1113.7, 812.8))
    rect, _ = interaction.release(1113.7, 812.8, False, snap=True)
    assert rect.pixel_bounds() == (100, 51, 100 + 1024, 51 + 768)
    # Without Ctrl, as the pointer has it.
    interaction = _snapping()
    interaction.press(100.3, 50.6, False, TOL)
    rect, _ = interaction.release(1113.7, 812.8, False)
    assert rect.pixel_bounds() == (100, 51, 1114, 813)


def test_good_size_stays_inside_the_image():
    interaction = _snapping(shape=(1000, 1400))
    interaction.press(300, 100, False, TOL)
    # 1100 px to the border: 1080 (1125 does not fit).
    rect, _ = interaction.release(1600, 900, False, snap=True)
    assert (rect.width, rect.height) == (1080, 800)
    interaction = _snapping(shape=(1000, 1400))
    interaction.press(100, 100, False, TOL)
    # 1300 px to the border: 1296.
    rect, _ = interaction.release(1600, 900, False, snap=True)
    assert rect.width == 1296


def test_square_takes_a_good_side():
    interaction = _snapping()
    interaction.press(10, 10, True, TOL)
    rect, _ = interaction.release(10 + 700, 10 + 300, True, snap=True)
    assert (rect.width, rect.height) == (720, 720)


def test_resize_with_ctrl_moves_only_the_dragged_side():
    start = RotatedRect.from_bounds(100, 100, 500, 400)     # 400 x 300
    interaction = _snapping(start)
    interaction.press(500, 250, False, TOL)                  # the east side
    rect, _ = interaction.release(100 + 706, 250, False, snap=True)
    assert rect.pixel_bounds() == (100, 100, 100 + 720, 400)  # the height stays 300
    interaction.press(100 + 720, 400, False, TOL)            # the south-east corner
    rect, _ = interaction.release(100 + 1006, 100 + 470, False, snap=True)
    assert rect.pixel_bounds() == (100, 100, 100 + 1000, 100 + 480)


def test_turned_region_takes_a_good_width():
    start = RotatedRect(600, 500, 300, 200, 30.0)
    interaction = _snapping(start)
    hx, hy = start.handle_point("e")
    interaction.press(hx, hy, False, TOL)
    (ux, uy), _ = start.axes()
    rect, _ = interaction.release(hx + 113 * ux, hy + 113 * uy, False, snap=True)   # 413
    assert rect.width == pytest.approx(405) and rect.height == pytest.approx(200)
    assert np.allclose(rect.handle_point("w"), start.handle_point("w"))


def test_ctrl_is_ignored_where_snapping_is_not_allowed():
    interaction = RoiInteraction((1200, 1600), RotatedRect.from_bounds(100, 100, 500, 400))
    interaction.press(500, 250, False, TOL)
    rect, _ = interaction.release(800, 250, False, snap=True)
    assert rect.pixel_bounds() == (100, 100, 800, 400)
    # Nor does it change a move.
    interaction = _snapping(RotatedRect.from_bounds(100, 100, 500, 400))
    interaction.press(200, 100.5, False, TOL)               # the outline, away from handles
    rect, _ = interaction.release(250, 150.5, False, snap=True)
    assert rect.pixel_bounds() == (150, 150, 550, 450)


def test_neighbors_match_a_plain_search():
    def plain(n):
        for factor in (2, 3, 5):
            while n % factor == 0:
                n //= factor
        return n == 1
    for low in range(1, 6000):
        below, above = roi._neighbors(low, low)
        assert plain(below) and below <= low and not any(plain(n) for n in range(below + 1, low + 1))
        assert plain(above) and above >= low and not any(plain(n) for n in range(low, above))
        assert roi._neighbors(low, low + 1)[1] == roi._neighbors(low + 1, low + 1)[1]
