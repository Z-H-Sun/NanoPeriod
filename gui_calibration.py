# -*- coding: utf-8 -*-
"""The calibration dialog: where the annotation panel is cut off, and how
large a pixel is.

Like :mod:`gui_image_panel` this is pure Matplotlib and plain Python, shared
by all GUI toolkits; the toolkit only provides the dialog window, its two
canvases, three text boxes and three buttons (see
:meth:`gui_base.View.ask_calibration`).

The dialog shows two pictures:

(i) the whole frame (:class:`FramePanel`)
    with the **border line** that separates the micrograph from the
    annotation panel, and the **scale bar region**.  The line is drawn like
    the measuring line of the main window; two triangles in the margin
    around the picture, opposite each other, show where it is and work as
    its handles.  A click or drag anywhere in the margin puts it there: in
    the left or right margin a horizontal line at the pointer's height, in
    the top or bottom margin a vertical one.  The region is drawn as in the
    main window, but it cannot be turned, Shift does not make it a square,
    and it stays on one side of the border line: the side where a new one
    was begun, or where the region lies when it is moved or resized.
(ii) the region, enlarged (:class:`BarPanel`)
    in which the scale bar is marked with a line, drawn with either button,
    always horizontal or vertical, its ends on half pixels (as the
    detection measures from tick center to tick center).  It is edited like
    the measuring line of the main window.

The side of the border line that holds the scale bar region is the panel;
the other side is the micrograph.  A line on the edge of the frame cuts off
nothing.

Three numbers belong to it, edited as text (:data:`FIELDS`): the length of
the bar in pixels (also set by marking the bar), what its label says in nm,
and the pixel size that follows (nm/px).  Changing either of the first two
recomputes the pixel size; typing a pixel size keeps it as typed and
empties the nm box, which no longer fits.

Which pixel size is used is chosen from a list ("Use pixel size from"):
what the metadata states (at full precision, and as printed), and the
pixel size box (the scale bar's, or the value typed into it).  Each entry
shows its difference from the preferred one, the first.  The list starts
at the source in use; typing a pixel size chooses that entry, while marking
the bar or changing its lengths only updates it, so that it can be compared
before it is chosen.  **Auto** puts the border line where it was detected
and looks for the bar inside the region.

All of this is kept by :class:`CalibrationEditor`, which the program
creates and the view shows.
"""

import math

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

import calibration
import databar
import glyphs
import metadata
import scalebar
import units
from geometry import Rect
from gui_image_panel import ImagePanel, clip_line
from roi import RotatedRect
from ruler import Ruler

__all__ = ["FIELDS", "Border", "FramePanel", "BarPanel", "CalibrationEditor"]

#: The text boxes of the dialog, by name: length of the bar in pixels, what
#: its label says in nm, and the pixel size in nm/px.
FIELDS = ("px", "nm", "pixel")
#: Room around the frame for the border gestures, in logical pixels.
FRAME_MARGIN = 18
#: The triangles that show the border line: size and edge width (points),
#: about as large as the handles; and where they are, as a fraction of the
#: margin out from the picture.
TRIANGLE_SIZE = 8
TRIANGLE_EDGE = 1.0
TRIANGLE_COLOR = "#ffffff"
TRIANGLE_PLACE = 0.6
#: The marks in the margin along the side that is cut off: color, width
#: (logical pixels) and place (fraction of the margin out from the picture).
CUT_MARK_COLOR = "#e0483c"
CUT_MARK_WIDTH = 3
CUT_MARK_PLACE = 0.2
#: The ends of the bar line lie on multiples of this many pixels.
BAR_STEP = 0.5
#: A scale bar region smaller than this (pixels, either way) is not taken.
MIN_REGION = 4
#: Room around a detected bar and its label in the initial region, as a
#: fraction of the larger of the two, and at least this many pixels.
REGION_PAD = 0.25
MIN_PAD = 6
#: Significant digits shown for the numbers.
LENGTH_DIGITS = 6
PIXEL_DIGITS = 7

#: Names of the pixel sizes on offer ("Use pixel size from").
SOURCE_PRECISE = u"Metadata, full precision"
SOURCE_TEXT = u"Metadata, \u201c%s\u201d"
SOURCE_BAR = u"Scalebar"
SOURCE_ENTERED = u"Entered"
#: How an entry of that list reads: name, value, and the difference from
#: the preferred one (the first).
SOURCE_ENTRY = u"%s: %s nm/px (%s)"
PREFERRED = u"preferred"

#: What the enlarged view says without a region.
NO_REGION_TEXT = u"No scalebar region\nDrag on the left image to select"

#: The boxes Auto outlines in the enlarged view (see BarPanel.show_boxes):
#: around the label it read and around the bar (with the dark stroke of a
#: highlighted outline).
LABEL_BOX_COLOR = "#ff3b30"
BAR_BOX_COLOR = "#2f80ff"
#: How far they stand outside what they enclose, in logical pixels (scaled
#: with the screen, as the outlines are), so as not to cover it.
BOX_GAP = 1

#: Messages of the dialog.
NO_BAR = u"No scalebar found in the selected region."
NO_REGION = u"Select the scalebar region first."
NO_LABEL = u"Scalebar found; its label could not be read."
DOUBTFUL = u"Scalebar found; its label reads “%s”, but not with confidence."
FOUND = u"Scalebar found: %s over %s px."
#: Asked before the dialog is left without OK when it began with what was
#: left for an earlier image (opened by itself; that is not offered again).
LEAVE_UNCALIBRATED = (u"This image is not calibrated yet. Leaving the dialog now will lose your "
                      u"selection of the crop border line and the scalebar region, etc.\n\n"
                      u"Exit the calibration editor anyway?")
#: The info's "Cropped:" line with Crop unchecked.
CROP_OFF = u"nothing (Crop is off); whole frame used"
#: Asked otherwise before such a dialog is left without OK, if the image has
#: no pixel size.
LEAVE_PIXEL_UNITS = u"This image is not calibrated yet. Leave the dialog and use pixel units?"


def format_number(value, digits):
    """A number for a text box: up to *digits* significant digits, no
    exponent, no trailing zeros; ``""`` for ``None``."""
    if value is None:
        return u""
    text = u"%.*f" % (max(0, digits - 1 - int(math.floor(math.log10(abs(value))))), value) \
        if value else u"0"
    if u"." in text:
        text = text.rstrip(u"0").rstrip(u".")
    return text


def is_empty(region):
    """True for a region without height or width (no region)."""
    return region is None or min(region.width, region.height) < 0.5


def parse_number(text):
    """The positive number in a text box, or ``None`` (empty, or not one)."""
    try:
        value = float(str(text).strip())
    except ValueError:
        return None
    return value if value > 0 and value != float("inf") else None


# ---------------------------------------------------------------------------
# The border line
# ---------------------------------------------------------------------------
class Border(object):
    """The line between micrograph and annotation panel: horizontal at
    ``y = position`` or vertical at ``x = position`` (a whole number: the
    edge between two rows or columns)."""

    __slots__ = ("horizontal", "position")

    def __init__(self, horizontal, position):
        self.horizontal = bool(horizontal)
        self.position = int(round(position))

    @classmethod
    def from_layout(cls, layout):
        """Where a detected layout cuts the frame (the first side of its
        micrograph that does not touch the frame's edge; the bottom edge
        if it touches all four)."""
        height, width = layout.shape
        content = layout.content
        if content.y1 < height:
            return cls(True, content.y1)
        if content.y0 > 0:
            return cls(True, content.y0)
        if content.x1 < width:
            return cls(False, content.x1)
        if content.x0 > 0:
            return cls(False, content.x0)
        return cls(True, height)

    def copy(self):
        return Border(self.horizontal, self.position)

    def clamped(self, shape):
        """The same line, inside a frame of ``(height, width)``."""
        extent = shape[0] if self.horizontal else shape[1]
        return Border(self.horizontal, min(max(self.position, 0), extent))

    def side(self, x, y):
        """-1 for a point above (left of) the line, +1 below (right of) it."""
        return -1 if (y if self.horizontal else x) < self.position else 1

    def limits(self, side, shape):
        """``(x0, y0, x1, y1)`` of one side of the line (see :meth:`side`)."""
        height, width = shape
        if self.horizontal:
            return (0, 0, width, self.position) if side < 0 else (0, self.position, width, height)
        return (0, 0, self.position, height) if side < 0 else (self.position, 0, width, height)

    def clip(self, region, side):
        """An upright *region* cut down to one *side* of the line (see
        :meth:`side`): to nothing (no height or no width, at its far side)
        if the line lies beyond it."""
        x0, y0, x1, y1 = region.bounds()
        if self.horizontal:
            if side > 0:
                y0 = min(max(y0, self.position), y1)
            else:
                y1 = max(min(y1, self.position), y0)
        else:
            if side > 0:
                x0 = min(max(x0, self.position), x1)
            else:
                x1 = max(min(x1, self.position), x0)
        return RotatedRect.from_bounds(x0, y0, x1, y1)

    def region_side(self, region, default):
        """The side of the line a region is on (see :meth:`side`): that of
        its center, or *default* for an empty region, which has none."""
        return default if is_empty(region) else self.side(region.cx, region.cy)

    def outward(self, shape):
        """For a line on the edge of the frame: the side beyond it (where
        nothing is), else +1."""
        return -1 if self.position <= 0 else 1

    def empty_region(self, shape):
        """No region: a region without height (or width) along the line."""
        height, width = shape
        p = self.position
        return RotatedRect.from_bounds(0, p, width, p) if self.horizontal \
            else RotatedRect.from_bounds(p, 0, p, height)

    def content(self, region, shape, side=None):
        """The micrograph: the side of the line opposite the scale bar
        *region* (a :class:`roi.RotatedRect`; or opposite *side*, if given),
        or the whole frame if the line lies on its edge."""
        height, width = shape
        extent = height if self.horizontal else width
        if self.position <= 0 or self.position >= extent:
            return Rect(0, 0, width, height)
        if side is None:
            side = self.side(region.cx, region.cy) if region is not None else 1
        return Rect(*self.limits(-side, shape))

    def __eq__(self, other):
        return isinstance(other, Border) and (self.horizontal, self.position) == (
            other.horizontal, other.position)

    def __ne__(self, other):
        return not self == other

    __hash__ = None

    def __repr__(self):
        return "Border(%s at %d)" % ("y" if self.horizontal else "x", self.position)


def _relative(values, low, high):
    """Coordinates along one axis inside ``[low, high]``, measured from its
    nearer end (that of the smaller margin), for another image whose sizes
    may differ: ``(end, offsets)``, *end* 0 from *low*, 1 from *high*."""
    if high - max(values) < min(values) - low:
        return 1, [high - v for v in values]
    return 0, [v - low for v in values]


def _absolute(relative, low, high, factor):
    """The coordinates of :func:`_relative` inside another ``[low, high]``,
    the offsets scaled by *factor*."""
    end, offsets = relative
    return [high - factor * o if end else low + factor * o for o in offsets]


# ---------------------------------------------------------------------------
# (i) The whole frame
# ---------------------------------------------------------------------------
class FramePanel(ImagePanel):
    """The whole frame with the border line and the scale bar region.

    The mouse wheel zooms around the border line (at the pointer's place
    along it), and keeps the line and the whole region in view: zooming in
    stops where they would no longer fit.  A double click shows the whole
    frame again.  The margin is around the part in view, and what is drawn,
    moved or resized while zoomed stays in view.  Moving the
    border line into the region cuts the region down, to nothing if the line
    goes past it.

    Parameters
    ----------
    view : object
        As for :class:`gui_image_panel.ImagePanel`.
    on_border_changed : callable, optional
        ``on_border_changed(border, final)`` while the line is dragged and
        when it has been put down.
    on_roi_changed, on_context_changed : callable, optional
        As for :class:`gui_image_panel.ImagePanel`; the context is also
        ``"border"`` in the margin.
    """

    def __init__(self, view, on_border_changed=None, on_roi_changed=None,
                 on_context_changed=None):
        super(FramePanel, self).__init__(
            view, on_roi_changed=on_roi_changed, on_context_changed=on_context_changed,
            on_wheel=self.zoom_view, on_zoom=lambda rect: self.set_view(None),
            regions=True, lines=False, margin=FRAME_MARGIN,
            roi_options=dict(rotation=False, square=False, min_size=MIN_REGION))
        self.on_border_changed = on_border_changed
        self.border = None
        self._border_preview = None         # the line being dragged
        self._border_before = None          # ... and where it was (for Esc)
        self._region_before = None          # the region when the drag began
        self._region_sides = {}             # its side of the line, by orientation
        #: The side of the border line the region is on (see Border.side):
        #: the cut-off side.  Kept for an empty region, which has no center.
        self.region_side = 1
        #: Whether to mark the side that is cut off (Crop checked).
        self.show_cuts = True
        self._hot_border = False
        self._margin_side = None            # "horizontal" or "vertical" during a drag

    # -- public --------------------------------------------------------------
    @property
    def current_border(self):
        """The line to draw: the one being dragged, else the committed one."""
        return self._border_preview if self._border_preview is not None else self.border

    def show_frame(self, gray, limits, border, region, side):
        """Show the frame *gray* (grey levels *limits* black and white) with
        the border line and the region on *side* of it (see
        :attr:`region_side`)."""
        self.border = border.clamped(gray.shape)
        self.region_side = side
        self._border_preview = None
        self.show_image(gray, limits)
        self.set_roi(region)

    def _notify_roi(self, final):
        if final:
            side = self.border.region_side(self.interaction.roi, self.region_side)
            if side != self.region_side:
                # The marks of what is cut off follow at once (the region
                # has been drawn already, with the side it had before).
                self.region_side = side
                self._refresh()
        super(FramePanel, self)._notify_roi(final)

    def set_border(self, border):
        """Put the border line where the program says (e.g. Auto)."""
        if self._shape is None:
            return
        self.border = border.clamped(self._shape)
        self._border_preview = None
        self._refresh()

    # -- drawing -------------------------------------------------------------
    def show_image(self, gray, limits, quick=False):
        super(FramePanel, self).show_image(gray, limits, quick)

        def line(zorder):
            return Line2D([], [], animated=True, zorder=zorder, solid_capstyle="butt", snap=False,
                          clip_on=False)

        self._border_back, self._border_line = line(11), line(12)
        self._cut_marks = [line(10.5) for _ in range(2)]
        self._triangles = [Line2D([], [], linestyle="none", markersize=TRIANGLE_SIZE,
                                  markeredgewidth=TRIANGLE_EDGE, animated=True, zorder=13,
                                  clip_on=False)
                           for _ in range(2)]
        for artist in [self._border_back, self._border_line] + self._cut_marks + self._triangles:
            self.ax.add_line(artist)
            self._overlay.append(artist)
        self._place_overlay()

    def _place_overlay(self):
        super(FramePanel, self)._place_overlay()
        if not hasattr(self, "_border_line") or self._border_line.figure is None:
            return
        border = self.current_border
        x0, y0, x1, y1 = self.visible_rect()
        hot = self._hot_border
        back, color = self._style_outline(self._border_back, self._border_line, None, None, hot)
        self._border_back.set_color(back)
        self._border_line.set_color(color)
        # (Always in view, see zoom_view.)  On whole screen pixels: the quiet
        # line (one unit) on the pixel before the border, the hot one
        # centered on the border; on the image's first or last row (column)
        # if the line lies on its edge.
        low, high = (y0, y1) if border.horizontal else (x0, x1)
        transform = self.ax.transData
        axis = 1 if border.horizontal else 0
        point = [0.0, 0.0]
        point[axis] = float(border.position)
        display = transform.transform(point)
        edge = math.floor(display[axis] + 0.5)
        unit = self._line_unit()
        if not hot:
            edge += 0.5 * unit * (1 if border.horizontal else -1)
        ends = [low, high]
        span = sorted(transform.transform([(v, v) for v in ends])[:, axis])
        edge = min(max(edge, span[0] + 0.5 * unit), span[1] - 0.5 * unit)
        display[axis] = edge
        position = transform.inverted().transform(display)[axis]
        # Out in the margin (image pixels): the triangles, and nearer the
        # picture the marks along the side that is cut off.
        margin = self.margin * self._device_ratio() * self._image_per_screen()
        far, near = TRIANGLE_PLACE * margin, CUT_MARK_PLACE * margin
        if border.horizontal:
            line = ([x0, x1], [position, position])
            places = [(x0 - far, position, ">"), (x1 + far, position, "<")]
        else:
            line = ([position, position], [y0, y1])
            places = [(position, y0 - far, "v"), (position, y1 + far, "^")]
        for artist in (self._border_back, self._border_line):
            artist.set_data(*line)
        face = color if hot else TRIANGLE_COLOR
        for artist, (x, y, marker) in zip(self._triangles, places):
            artist.set_data([x], [y])
            artist.set_marker(marker)
            artist.set_markerfacecolor(face)
            artist.set_markeredgecolor(back if hot else "#000000")
        # The side that is cut off: where the region is.
        cut = self._cut_extent(border, (low, high))
        width = CUT_MARK_WIDTH * self._device_ratio() * 72.0 / self.figure.dpi
        for artist, offset in zip(self._cut_marks, (-near, near)):
            artist.set_color(CUT_MARK_COLOR)
            artist.set_linewidth(width)
            if cut is None:
                artist.set_data([], [])
            elif border.horizontal:
                at = x0 + offset if offset < 0 else x1 + offset
                artist.set_data([at, at], list(cut))
            else:
                at = y0 + offset if offset < 0 else y1 + offset
                artist.set_data(list(cut), [at, at])

    def _cut_extent(self, border, view):
        """From where to where (along the line's normal, within the view)
        the frame is cut off, or ``None`` if nothing is (or Crop is off)."""
        height, width = self._shape
        extent = height if border.horizontal else width
        if not self.show_cuts or border.position <= 0 or border.position >= extent:
            return None
        if self._gesture == "border":
            side = self._region_sides.get(border.horizontal, self.region_side)
        else:
            side = self.region_side
        start, stop = (border.position, extent) if side > 0 else (0, border.position)
        start, stop = max(start, view[0]), min(stop, view[1])
        return (start, stop) if stop > start else None

    def _extra_outline_points(self):
        if not hasattr(self, "_border_line"):
            return []
        artists = [self._border_back] + self._cut_marks + self._triangles
        points = [np.asarray(artist.get_xydata(), dtype=float) for artist in artists]
        return [p for p in points if len(p)]

    def _outline_box(self):
        box = super(FramePanel, self)._outline_box()
        if box is None:
            return None
        # The triangles may be larger than the handles the margin allows for.
        return box.padded(0.5 * (TRIANGLE_SIZE + TRIANGLE_EDGE) * self.figure.dpi / 72.0)

    # -- where the pointer is -------------------------------------------------
    def _margin_at(self, x, y):
        """``"horizontal"`` in the left or right margin (a horizontal line
        goes there), ``"vertical"`` in the top or bottom one, ``None`` over
        the picture itself."""
        x0, y0, x1, y1 = self.visible_rect()
        across = max(x0 - x, x - x1, 0.0)
        down = max(y0 - y, y - y1, 0.0)
        if across <= 0 and down <= 0:
            return None
        return "horizontal" if across >= down else "vertical"

    def _near_triangles(self, x, y):
        tolerance = self._tolerance()
        for artist in self._triangles:
            data = artist.get_xydata()
            if len(data) and math.hypot(x - data[0][0], y - data[0][1]) <= tolerance:
                return True
        return False

    def _pointer_margin(self):
        """The margin under the pointer, if it is there and not over a
        handle of the region (which may reach into the margin)."""
        if self._pointer is None or self.interaction is None:
            return None
        x, y = self._pointer_point()
        where = self._margin_at(x, y)
        if where is None:
            return None
        if not is_empty(self.interaction.roi) and \
                self.interaction.action_at(x, y, False, self._tolerance())[1] is not None:
            return None
        return where

    def _update_hover(self):
        if self.interaction is None or self._gesture is not None:
            return super(FramePanel, self)._update_hover()
        where = self._pointer_margin()
        if where is None:
            if self._hot_border:
                self._hot_border = False
                self._refresh()
            return super(FramePanel, self)._update_hover()
        x, y = self._pointer_point()
        hot = self._near_triangles(x, y)
        self._set_cursor("resize_ns" if where == "horizontal" else "resize_ew")
        if hot != self._hot_border or self._hot_roi:
            self._hot_border, self._hot_roi = hot, False
            self._refresh()
        if self._context != "border":
            self._context = "border"
            if self.on_context_changed is not None:
                self.on_context_changed("border")

    # -- the border gesture ---------------------------------------------------
    def _border_at(self, x, y, where):
        """The line the pointer puts down, and with it the region: cut down
        to its side of the line, to nothing if the line lies beyond it.
        Sets the preview of both."""
        x0, y0, x1, y1 = self.gesture_limits()          # (whole rows and columns in view)
        if where == "horizontal":
            border = Border(True, min(max(y, y0), y1))
        else:
            border = Border(False, min(max(x, x0), x1))
        region = self._region_before
        side = self._region_sides.setdefault(border.horizontal, border.region_side(region, 1))
        clipped = border.clip(region, side)
        self.interaction.preview = clipped if clipped != region else None
        return border

    def _notify_border(self, final):
        if self.on_border_changed is not None:
            self.on_border_changed(self.current_border, final)

    def _on_press(self, event):
        if self.interaction is None or self._gesture is not None or event.button not in (1, 3) \
                or getattr(event, "dblclick", False):
            return super(FramePanel, self)._on_press(event)
        self._pointer = (event.x, event.y)
        self._shift = self.view.shift_pressed(event)
        where = self._pointer_margin()
        if where is None:
            return super(FramePanel, self)._on_press(event)
        x, y = self._image_point(event)
        self._gesture, self._button, self._margin_side = "border", event.button, where
        self._border_before = self.border.copy()
        self._region_before = self.interaction.roi.copy()
        self._region_sides = {self.border.horizontal: self.region_side}
        self._border_preview = self._border_at(x, y, where)
        self._hot_border = self._hot_roi = False     # nothing bold while dragging
        self._refresh()
        self._notify_border(final=False)

    def _on_motion(self, event):
        if self._gesture != "border":
            return super(FramePanel, self)._on_motion(event)
        self._pointer = (event.x, event.y)
        x, y = self._image_point(event)
        self._border_preview = self._border_at(x, y, self._margin_side)
        self._refresh()
        self._notify_border(final=False)

    def _on_release(self, event):
        if self._gesture != "border" or event.button != self._button:
            return super(FramePanel, self)._on_release(event)
        self._pointer = (event.x, event.y)
        x, y = self._image_point(event)
        self.border = self._border_at(x, y, self._margin_side)
        self.region_side = self._region_sides[self.border.horizontal]
        clipped = self.interaction.preview
        self._end_border_gesture()
        if clipped is not None:
            self.interaction.set_roi(clipped)
            self._refresh()
            self._notify_roi(final=True)

    def cancel_gesture(self):
        if self._gesture == "border":
            self.border = self._border_before
            self._end_border_gesture()
            return True
        return super(FramePanel, self).cancel_gesture()

    def _end_border_gesture(self):
        self._gesture = self._button = self._margin_side = None
        self._border_preview = self._border_before = self._region_before = None
        self.interaction.preview = None
        self._refresh()
        self._update_hover()
        self._notify_border(final=True)

    # -- the region stays on one side of the line, and in view -----------------
    def _limit_region(self, x, y, action):
        border = self.border
        side = border.side(x, y) if action == "create" else self.region_side
        lx0, ly0, lx1, ly1 = border.limits(side, self._shape)
        bounds = None if action == "create" else self.interaction.roi.bounds()
        vx0, vy0, vx1, vy1 = self.gesture_limits(bounds)
        self.interaction.set_limits((max(lx0, vx0), max(ly0, vy0), min(lx1, vx1),
                                     min(ly1, vy1)))

    # -- zooming: around the border line, the region kept whole ---------------
    def _zoom_anchor(self, x, y):
        """Around the border line (what zooming in is for): the pointer's
        place along it, the line's across it."""
        if self.border.horizontal:
            return x, float(self.border.position)
        return float(self.border.position), y

    def _kept_in_view(self):
        """The border line (across it) and the region, if it is not empty."""
        position = float(self.border.position)
        nothing = (float("inf"), float("-inf"))
        across, down = ((nothing, (position, position)) if self.border.horizontal
                        else ((position, position), nothing))
        region = self.interaction.roi
        if not is_empty(region):
            bx0, by0, bx1, by1 = region.bounds()
            across = (min(across[0], bx0), max(across[1], bx1))
            down = (min(down[0], by0), max(down[1], by1))
        return across, down


# ---------------------------------------------------------------------------
# (ii) The region, enlarged
# ---------------------------------------------------------------------------
class BarPanel(ImagePanel):
    """The scale bar region, enlarged, with the line that marks the bar.

    Either button draws the line; it is always horizontal or vertical and
    its ends lie on half pixels.  Coordinates are those of the region.  The
    mouse wheel zooms around the middle of the line (around the pointer
    while there is none), and keeps the whole line in view: zooming in stops
    where it would no longer fit.  A double click away from the line shows
    all of the region again; what is drawn or moved stays in view.
    """

    def __init__(self, view, on_line_changed=None, on_context_changed=None):
        super(BarPanel, self).__init__(
            view, on_line_changed=on_line_changed, on_context_changed=on_context_changed,
            on_wheel=self.zoom_view, on_zoom=lambda rect: self.set_view(None),
            regions=False, lines=True, line_buttons=(1, 3), interpolation="nearest",
            ruler_options=dict(axis_aligned=True, step=BAR_STEP))
        self.boxes = []                     # (Rect, colour) shown, see show_boxes
        self._box_artists = []

    # -- what Auto read --------------------------------------------------------
    def show_boxes(self, boxes):
        """Outline what Auto read: *boxes* are ``(Rect, colour)`` in region
        coordinates (the label's in :data:`LABEL_BOX_COLOR`, the bar's in
        :data:`BAR_BOX_COLOR`), each drawn as a region's highlighted frame is
        (``_style_outline``, ``_frame``: two units of colour between two dark
        ones, on whole screen pixels), in its own colour.  They go when the
        mouse next moves over the picture (when the dialog's message goes),
        or with :meth:`clear_boxes`, or with a new picture."""
        self.boxes = list(boxes)
        self._refresh()

    def clear_boxes(self):
        if self.boxes:
            self.boxes = []
            self._refresh()

    def show_image(self, gray, limits, quick=False):
        super(BarPanel, self).show_image(gray, limits, quick)
        self.boxes = []
        self._box_artists = []
        for _ in range(2):                  # label and bar
            # Closed polygons, like the region's frame: a line that only
            # returns to its start has two butt ends there and no corner.
            pair = [Polygon(np.zeros((4, 2)), closed=True, fill=False, animated=True,
                            zorder=zorder, snap=False, joinstyle="miter", visible=False)
                    for zorder in (8.5, 8.6)]
            for artist in pair:
                self.ax.add_patch(artist)
                self._overlay.append(artist)
            self._box_artists.append(pair)
        self._place_overlay()

    def _place_overlay(self):
        super(BarPanel, self)._place_overlay()
        if not self._box_artists or self._box_artists[0][0].figure is None:
            return
        for index, (back, line) in enumerate(self._box_artists):
            # Drawn as a region's highlighted frame is (widths and stroke,
            # on whole screen pixels), in the box's own colour.
            stroke, _ = self._style_outline(back, line, None, None, True)
            shown = index < len(self.boxes)
            if shown:
                rect, colour = self.boxes[index]
                # BOX_GAP logical pixels further out, in image coordinates.
                gap = BOX_GAP * self._line_unit() * self._image_per_screen()
                corners = self._frame(RotatedRect.from_bounds(rect.x0 - gap, rect.y0 - gap,
                                                              rect.x1 + gap, rect.y1 + gap), True)
                back.set_xy(corners)
                line.set_xy(corners)
                back.set_edgecolor(stroke)
                line.set_edgecolor(colour)
            back.set_visible(shown)
            line.set_visible(shown)

    def _extra_outline_points(self):
        return [np.asarray(pair[0].get_xy(), dtype=float)
                for pair in self._box_artists if pair[0].get_visible()]

    def _on_motion(self, event):
        # The boxes go with the message that stands in for the tip.
        self.clear_boxes()
        super(BarPanel, self)._on_motion(event)


# ---------------------------------------------------------------------------
# The editor
# ---------------------------------------------------------------------------
class CalibrationEditor(object):
    """What the calibration dialog shows and how it reacts, independent of
    the toolkit.

    Parameters
    ----------
    image : sem_image.SEMImage
    layout : databar.Layout
        The crop in use (where the dialog begins).
    scale : calibration.Calibration
        The calibration in use.
    detected : databar.Layout, optional
        The layout as detected, for **Auto** (by default *layout*).
    memory : dict, optional
        What :meth:`memory` returned after an earlier dialog (for another
        image), and *remembered*: which of its parts to begin with instead of
        *layout* and *scale*: ``"crop"`` (the border line and whether to
        crop) and ``"scale"`` (region, bar line and the three numbers).
        (The program also passes what the dialog was left with for this same
        image, so that Calibrate... begins there again.)
    automatic : bool, optional
        Whether the program opened the dialog by itself as the image was
        loaded (by default: if anything is *remembered*); see
        :meth:`leave_question`.

    The view calls :meth:`attach` with its canvases and fields, then
    :meth:`field_edited` when the user types, :meth:`source_chosen` when a
    pixel size is chosen from the list, :meth:`auto` for the **Auto**
    button and :meth:`check` before it accepts.  The program then asks
    :meth:`result` and :meth:`memory`.
    """

    def __init__(self, image, layout, scale, detected=None, memory=None, remembered=(),
                 automatic=None):
        self.image = image
        self.shape = tuple(image.shape[:2])
        self.scale = scale
        self.detected = detected if detected is not None else layout
        self.tolerance = max([getattr(p, "tolerance", 0) for p in self.detected.panels] or [0])
        self.message = u""
        self.frame = self.bar = self.fields = None
        self._content = layout.content
        self._quiet = False                 # the program itself sets the bar line
        self._line_preview = None           # the bar line while it is dragged
        #: Whether the pixel size box holds what the user typed into it
        #: (counted as entered by the user), not the bar's label over its
        #: length (counted as the scale bar's) or nothing.
        self.pixel_typed = False
        #: Whether the px box holds the length of the marked bar line (they
        #: are linked: a length typed into the box removes the line).
        self.px_from_line = False
        self._layout_cache = (None, None)
        self.metadata = metadata.pixel_size_from_metadata(image.texts, self.shape)
        #: Whether the program opened the dialog by itself, as an image was
        #: loaded (it then names what is missing in *remembered*, memory or
        #: not), rather than for Calibrate... (see :meth:`leave_question`).
        self.automatic = bool(remembered) if automatic is None else bool(automatic)
        remembered = set(remembered) if memory else set()
        #: The parts of *memory* the dialog began with.
        self.remembered = remembered if self.automatic else set()

        self.border = (self._remembered_border(memory) if "crop" in remembered
                       else Border.from_layout(layout).clamped(self.shape))
        #: Whether OK crops the image at the border line (the Crop check
        #: box); without, the whole frame is used, and the border line only
        #: tells on which side the scale bar region is.
        self.crop = bool(memory.get("crop", True)) if "crop" in remembered else True
        bar = scale.scalebar if scale is not None else None
        if "scale" in remembered:
            self.pixel_typed = bool(memory.get("typed"))
            self.region, self.region_side, self.line, self.texts = self._restore(
                memory, "crop" in remembered)
            self.choice = memory.get("choice")
        else:
            (self.region, self.region_side), self.line = self._initial_region(bar), None
            if bar is not None and bar.length_px > 0:
                self.line = Ruler(bar.ends[0][0], bar.ends[0][1], bar.ends[1][0], bar.ends[1][1])
            labelled = bar is not None and bar.label is not None and bar.length_px > 0
            if labelled:
                own = bar.nm_per_pixel              # the box is the bar's pixel size
            elif scale is not None and scale.source == calibration.SOURCE_USER:
                own = scale.nm_per_pixel            # ... or what was entered
                self.pixel_typed = True
            else:
                own = None
            self.texts = {
                "px": format_number(bar.length_px, LENGTH_DIGITS) if bar is not None else u"",
                "nm": format_number(bar.label_nm, LENGTH_DIGITS) if labelled else u"",
                "pixel": format_number(own, PIXEL_DIGITS),
            }
            self.choice = self._choice_of(scale)
        # (Wherever a dialog begins with a bar line, its px box is that
        # line's length.)
        self.px_from_line = self.line is not None

    def _choice_of(self, scale):
        """Which entry of the list (see :meth:`sources`) a calibration in use
        corresponds to: ``"precise"``, ``"text"``, ``"bar"`` or ``None``."""
        if scale is None or not scale.is_calibrated:
            return None
        if scale.source == calibration.SOURCE_METADATA and self.metadata is not None:
            nearest = min(self.metadata.options,
                          key=lambda option: abs(option.nm_per_pixel - scale.nm_per_pixel))
            return nearest.kind
        return "bar"

    # -- the initial region ------------------------------------------------
    def _initial_region(self, bar):
        """Around the detected bar and its label; else the panel; else none
        (nothing is cut off).  Returns ``(region, side)``."""
        height, width = self.shape
        if bar is not None and bar.rect is not None:
            region = self._around(bar)
        else:
            extent = height if self.border.horizontal else width
            if self.border.position <= 0 or self.border.position >= extent:
                return self.border.empty_region(self.shape), self.border.outward(self.shape)
            # The side of the line without the micrograph: the panel.
            content = self._content
            side = -self.border.side(0.5 * (content.x0 + content.x1),
                                     0.5 * (content.y0 + content.y1))
            region = RotatedRect.from_bounds(*self.border.limits(side, self.shape))
            return self._fit_region(region, side)
        return self._fit_region(region)

    @staticmethod
    def _around(bar):
        """The smallest region holding the bar and its label (their boxes,
        ``bar.rect`` and ``bar.label_rect``), with a small margin."""
        rects = [bar.rect] + ([bar.label_rect] if bar.label_rect is not None else [])
        x0, y0 = min(r.x0 for r in rects), min(r.y0 for r in rects)
        x1, y1 = max(r.x1 for r in rects), max(r.y1 for r in rects)
        pad = max(MIN_PAD, int(round(REGION_PAD * max(x1 - x0, y1 - y0))))
        return RotatedRect.from_bounds(x0 - pad, y0 - pad, x1 + pad, y1 + pad)

    def _fit_region(self, region, side=None):
        """*region* made upright, on whole pixels, inside the frame and on one
        *side* of the border line (by default the side of its center), cut
        down to nothing if it is not there at all.  Returns ``(region, side)``."""
        if side is None:
            side = self.border.region_side(region, self.border.outward(self.shape))
        x0, y0, x1, y1 = region.bounds()
        lx0, ly0, lx1, ly1 = self.border.limits(side, self.shape)
        x0 = min(max(int(round(x0)), lx0), lx1)
        y0 = min(max(int(round(y0)), ly0), ly1)
        x1 = max(min(int(round(x1)), lx1), x0)
        y1 = max(min(int(round(y1)), ly1), y0)
        return RotatedRect.from_bounds(x0, y0, x1, y1), side

    # -- showing it ----------------------------------------------------------
    def attach(self, frame_view, bar_view, fields):
        """Create the two pictures and fill the text boxes.

        Parameters
        ----------
        frame_view, bar_view : object
            Views for the two canvases, as :class:`gui_image_panel.ImagePanel`
            needs them (``make_image_canvas``, ``set_cursor``, ...).
        fields : object
            Has ``set_text(name, text)`` for the :data:`FIELDS` and for
            ``"metadata"`` (read-only: what the metadata says),
            ``set_sources(entries, index)`` for the list of pixel sizes on
            offer (texts, and the one in use or -1), ``set_info(items)`` for
            what the crop and the pixel size will be (see :meth:`info`), and
            ``set_message(text)`` for a line of feedback.
        """
        self.fields = fields
        self.frame = FramePanel(frame_view, on_border_changed=self._border_changed,
                                on_roi_changed=self._region_changed)
        self.bar = BarPanel(bar_view, on_line_changed=self._line_changed)
        self.frame.show_cuts = self.crop
        self.frame.show_frame(self.image.gray, self._limits(), self.border, self.region,
                              self.region_side)
        fields.set_crop(self.crop)
        self._show_region()
        for name in FIELDS:
            fields.set_text(name, self.texts[name])
        fields.set_text("metadata", format_number(self.metadata.nm_per_pixel, PIXEL_DIGITS)
                        if self.metadata is not None else u"N/A")
        self._say(self.message)
        self._changed()

    def _limits(self):
        """Grey levels shown as black and white: the whole range of the file.
        (The pictures are grey: the colours of the panel tell nothing here.)"""
        return 0.0, max(self.image.max_level, 1.0)

    def _origin(self):
        x0, y0, _, _ = self.region.pixel_bounds()
        return x0, y0

    def _show_region(self):
        """Show the region enlarged, with the bar line if it lies inside."""
        if self.bar is None:
            return
        if is_empty(self.region):
            self.bar.clear(NO_REGION_TEXT)
            return
        x0, y0, x1, y1 = self.region.pixel_bounds()
        self.bar.show_image(np.ascontiguousarray(self.image.gray[y0:y1, x0:x1]), self._limits())
        line = self.line
        inside = line is not None and all(
            x0 <= x <= x1 and y0 <= y <= y1 for x, y in ((line.x0, line.y0), (line.x1, line.y1)))
        self._quiet = True
        try:
            self.bar.set_line(Ruler(line.x0 - x0, line.y0 - y0, line.x1 - x0, line.y1 - y0)
                              if inside else None)
        finally:
            self._quiet = False

    def _say(self, text):
        self.message = text
        if self.fields is not None:
            self.fields.set_message(text)

    def _set_text(self, name, text):
        self.texts[name] = text
        if self.fields is not None:
            self.fields.set_text(name, text)

    # -- what follows from the state ------------------------------------------
    def sources(self):
        """The pixel sizes on offer, as ``(kind, name, nm_per_pixel)``, the
        preferred one first (as :func:`calibration.calibrate` prefers them):
        what the metadata states (*kind* ``"precise"``: at full precision,
        then ``"text"``: as printed), then the pixel size box (``"bar"``:
        the scale bar's, label over length, or a value typed into it)."""
        entries = []
        if self.metadata is not None:
            for option in self.metadata.options:
                name = SOURCE_PRECISE if option.kind == "precise" else SOURCE_TEXT % option.name
                entries.append((option.kind, name, option.nm_per_pixel))
        own = parse_number(self.texts["pixel"])
        if own is not None:
            entries.append(("bar", SOURCE_ENTERED if self.pixel_typed else SOURCE_BAR, own))
        return entries

    def _chosen(self):
        """The entry of :meth:`sources` in use: the one chosen if it is on
        offer, else the preferred one (``None`` if there is none)."""
        sources = self.sources()
        for entry in sources:
            if entry[0] == self.choice:
                return entry
        return sources[0] if sources else None

    def source_entries(self):
        """The list as the dialog shows it, and the index of the entry in use
        (-1 if there is none)."""
        sources = self.sources()
        chosen = self._chosen()
        entries = []
        for index, (kind, name, value) in enumerate(sources):
            difference = PREFERRED if index == 0 else u"%+.2g %%" % (
                100.0 * (value / sources[0][2] - 1.0))
            entries.append(SOURCE_ENTRY % (name, format_number(value, PIXEL_DIGITS), difference))
        return entries, (sources.index(chosen) if chosen is not None else -1)

    def info(self):
        """What the crop and the pixel size will be, in the words of the
        program's other read-outs, as ``(title, text)`` pairs, one per line
        (like ``plotting.note_picture``: the view sets the title apart, in
        bold): the size of the frame and of what is kept, what is cut off,
        the pixel size with its source, and the notes of the calibration
        (which are such pairs already)."""
        layout, scale = self._preview()
        height, width = self.shape
        kept = layout.content
        items = [(u"Dimensions:", u"%d\u00d7%d px (%d\u00d7%d px retained)" % (
                     width, height, kept.width, kept.height)),
                 (u"Cropped:", layout.describe() if self.crop else CROP_OFF),
                 (u"Pixel size:", scale.describe())]
        return items + list(scale.notes)

    def _changed(self):
        """Show what follows from the state: the list and the info."""
        if self.fields is None:
            return
        self.fields.set_sources(*self.source_entries())
        self.fields.set_info(self.info())

    # -- reactions -----------------------------------------------------------
    def _border_changed(self, border, final):
        if final:
            self.border = border.copy()
            self.region_side = self.frame.region_side
            self._changed()

    def _region_changed(self, region, final):
        if final and region != self.region:
            self.region = region.copy()
            self.region_side = self.frame.region_side
            self._keep_line_in_region()
            self._show_region()
            self._changed()

    def _keep_line_in_region(self):
        """A bar line reaching out of the region is cut to it (its length
        and the pixel size follow); one entirely outside is dropped."""
        line = self.line
        if line is None:
            return
        if is_empty(self.region):
            self.line = None
            self.px_from_line = False
            return
        x0, y0, x1, y1 = self.region.bounds()
        # (On half pixels, inside.)
        x0, y0 = (BAR_STEP * math.ceil(v / BAR_STEP - 1e-9) for v in (x0, y0))
        x1, y1 = (BAR_STEP * math.floor(v / BAR_STEP + 1e-9) for v in (x1, y1))
        clipped = clip_line(line, (x0, y0, x1, y1))
        if clipped == line:
            return
        self.line = clipped
        self.px_from_line = clipped is not None
        if clipped is not None:
            self._set_text("px", format_number(clipped.length, LENGTH_DIGITS))
            self._update_pixel()

    def crop_changed(self, checked):
        """The Crop check box was clicked: whether OK crops the image (see
        :attr:`crop`).  Only the marks of what is cut off follow on the
        canvas."""
        self.crop = bool(checked)
        if self.frame is not None:
            self.frame.show_cuts = self.crop
            self.frame._refresh()
        self._changed()

    def source_chosen(self, index):
        """A pixel size was chosen from the list (see :meth:`sources`): the
        one OK uses.  The boxes stay as they are."""
        sources = self.sources()
        if 0 <= index < len(sources):
            self.choice = sources[index][0]
            self._changed()

    def _line_changed(self, line, final):
        """The bar line was drawn or changed (region coordinates).  While it
        is being dragged, the boxes and the info follow the line as it is
        (:attr:`_line_preview`); it becomes :attr:`line` when put down."""
        if self._quiet:
            return
        if line is None:
            if final:
                # Removed: the boxes keep their numbers, no longer the bar's.
                self.line = self._line_preview = None
                if self.px_from_line:
                    self.px_from_line = False
                    self.pixel_typed = parse_number(self.texts["pixel"]) is not None
                    self._changed()
            return
        x0, y0 = self._origin()
        frame_line = Ruler(line.x0 + x0, line.y0 + y0, line.x1 + x0, line.y1 + y0)
        if final:
            self.line, self._line_preview = frame_line, None
        else:
            self._line_preview = frame_line
        self.px_from_line = True
        self._set_text("px", format_number(frame_line.length, LENGTH_DIGITS))
        self._update_pixel()
        self._changed()

    def cancel_gesture(self):
        """Cancel a gesture in progress in either picture (Esc).  True if
        there was one: then Esc does nothing else."""
        return any(panel is not None and panel.cancel_gesture()
                   for panel in (self.frame, self.bar))

    def field_edited(self, name, text):
        """The user changed a text box."""
        self.texts[name] = text
        if name == "pixel":
            # Typed directly: the label length no longer fits it, and the
            # value is meant to be used.
            self._set_text("nm", u"")
            self.choice = "bar"
            self.pixel_typed = True
        else:
            if name == "px" and self.px_from_line:
                # A length of one's own: the marked line no longer measures
                # it, and goes (they are no longer linked).
                self._drop_line()
            self._update_pixel()
        self._changed()

    def _drop_line(self):
        """Remove the bar line (the px box keeps its text)."""
        self.line = self._line_preview = None
        self.px_from_line = False
        if self.bar is not None and self.bar.interaction is not None:
            self._quiet = True
            try:
                self.bar.set_line(None)
            finally:
                self._quiet = False

    def _update_pixel(self):
        """The pixel size, label over length, if both are known: the scale
        bar's if the length is the marked line's (:attr:`px_from_line`), else
        the user's (see :attr:`pixel_typed`)."""
        px, nm = parse_number(self.texts["px"]), parse_number(self.texts["nm"])
        if px is not None and nm is not None:
            self._set_text("pixel", format_number(nm / px, PIXEL_DIGITS))
            self.pixel_typed = not self.px_from_line

    def auto(self):
        """Put the border line where it was detected, if a panel was
        detected (else it stays where the user put it, e.g. above a bar
        drawn over the micrograph), and look for the scale bar in the region
        (its line and the numbers follow if found).  Both pictures show
        everything again first: what is detected may lie outside what was in
        view."""
        if self.frame is not None and self.frame.view_rect is not None:
            self.frame.set_view(None)
        if self.bar is not None and self.bar.interaction is not None:
            self.bar.clear_boxes()                   # (what the last Auto read)
            if self.bar.view_rect is not None:
                self.bar.set_view(None)
        if self.detected.has_panel:
            self.border = Border.from_layout(self.detected).clamped(self.shape)
            # A region the line now runs through is cut down to its side.
            clipped = self.border.clip(self.region, self.region_side)
            if clipped != self.region:
                self.region = clipped
                if self.frame is not None:
                    self.frame.set_roi(clipped)
                self._keep_line_in_region()
                self._show_region()
            if self.frame is not None:
                self.frame.set_border(self.border)
        try:
            self._auto_bar()
        finally:
            self._changed()

    def _auto_bar(self):
        """Look for the bar in the region, or without a region on the whole
        side that is cut off (part of :meth:`auto`); its label is looked for
        on that whole side.  What is found becomes the region: the bar and
        its label, with a small margin (:meth:`_around`)."""
        # The side of the border line the region is on: the panel.
        area = Rect(*self.border.limits(self.region_side, self.shape))
        if is_empty(self.region):
            if area.width < 2 or area.height < 2:
                self._say(NO_REGION)            # nothing is cut off: nowhere to look
                return
            where = area
        else:
            where = Rect(*self.region.pixel_bounds())
        # A bar drawn over the micrograph is looked for too, but only in a
        # region the user selected (see scalebar.find_scalebar_in).
        bar = scalebar.find_scalebar_in(self.image, where, self.tolerance, area=area,
                                        overlay=not is_empty(self.region))
        if bar is None or bar.length_px <= 0:
            self._say(NO_BAR)
            return
        self.region, _ = self._fit_region(self._around(bar), self.region_side)
        if self.frame is not None:
            self.frame.set_roi(self.region)
        (ax, ay), (bx, by) = bar.ends
        self.line = Ruler(ax, ay, bx, by)
        self.px_from_line = True
        self._show_region()
        self._show_what_was_read(bar)
        self._set_text("px", format_number(bar.length_px, LENGTH_DIGITS))
        if bar.label is None:
            self._say(NO_LABEL)
            return
        self._set_text("nm", format_number(bar.label_nm, LENGTH_DIGITS))
        self._update_pixel()
        self._say(FOUND % (bar.label.text, format_number(bar.length_px, LENGTH_DIGITS))
                  if bar.label.confident else DOUBTFUL % bar.label.text)

    def _show_what_was_read(self, bar):
        """Outline in the enlarged view what Auto read: the label's box (if
        it read one) and the bar's (see :meth:`BarPanel.show_boxes`).  The
        region, the box around both with a margin, holds them."""
        if self.bar is None or self.bar.interaction is None:
            return
        x0, y0 = self._origin()
        boxes = []
        if bar.label is not None and bar.label_rect is not None:
            boxes.append((bar.label_rect.shifted(-x0, -y0), LABEL_BOX_COLOR))
        if bar.rect is not None:
            boxes.append((bar.rect.shifted(-x0, -y0), BAR_BOX_COLOR))
        self.bar.show_boxes(boxes)

    # -- the outcome ---------------------------------------------------------
    def leave_question(self):
        """What to ask before the dialog is left without OK (Cancel, Esc):
        ``(text, warning)``, or ``None`` to leave at once.

        Only for a dialog the program opened by itself (:attr:`automatic`;
        after **Calibrate...** the user knows what Cancel does).  A warning
        (:data:`LEAVE_UNCALIBRATED`, No as the default) when it began with
        what was left for an earlier image: **Calibrate...** begins with
        what is in use, so that would be lost.  Else a plain question
        (:data:`LEAVE_PIXEL_UNITS`, Yes as the default) if the image has no
        pixel size; nothing to ask if it has one."""
        if not self.automatic:
            return None
        if self.remembered:
            return LEAVE_UNCALIBRATED, True
        if self.scale is None or not self.scale.is_calibrated:
            return LEAVE_PIXEL_UNITS, False
        return None

    def check(self):
        """``None`` if the dialog can be accepted, else why not."""
        text = self.texts["pixel"].strip()
        if text and parse_number(text) is None:
            return u"The pixel size must be a positive number (or empty: uncalibrated)."
        return None

    def scale_bar(self):
        """The scale bar as marked: a :class:`scalebar.ScaleBar` with the
        line's ends and length and the nm box as its label (``None`` without
        a line).  While the line is dragged: as it is now."""
        line = self._line_preview if self._line_preview is not None else self.line
        if line is None or line.length <= 0:
            return None
        nm = parse_number(self.texts["nm"])
        label = None
        if nm is not None:
            unit, factor = units.pick_unit(nm)
            label = glyphs.LabelReading(u"%s %s" % (units.format_number(nm / factor, 4), unit),
                                        nm, 1.0, 1.0)
        x0, x1 = sorted((line.x0, line.x1))
        y0, y1 = sorted((line.y0, line.y1))
        rect = Rect(int(math.floor(x0)) - 1, int(math.floor(y0)) - 1,
                    int(math.ceil(x1)) + 1, int(math.ceil(y1)) + 1)
        horizontal = abs(line.y1 - line.y0) <= abs(line.x1 - line.x0)
        along = (x0, x1, y0) if horizontal else (y0, y1, x0)
        return scalebar.ScaleBar(along[0], along[1], along[2], rect, True, label, None,
                                 0 if horizontal else 1, ((line.x0, line.y0), (line.x1, line.y1)))

    def _layout(self):
        """The crop as set: a :class:`databar.Layout` with the cut-off side
        as its panel, or the whole frame with Crop off (made anew only when
        the crop changes)."""
        side = self.region_side
        key = (self.border.horizontal, self.border.position, side, self.crop)
        if self._layout_cache[0] == key:
            return self._layout_cache[1]
        height, width = self.shape
        content = self.border.content(None, self.shape, side) if self.crop \
            else Rect(0, 0, width, height)
        panels = []
        if content.as_tuple() != (0, 0, width, height):
            panel = Rect(*self.border.limits(side, self.shape))
            values, counts = np.unique(self.image.codes[panel.slices], return_counts=True)
            panels.append(databar.DataBar(panel, values[np.argmax(counts)], 1.0, self.tolerance))
        layout = databar.Layout(self.shape, panels, content)
        self._layout_cache = (key, layout)
        return layout

    def _preview(self):
        """``(layout, calibration)`` as they are now (an invalid pixel size
        counts as none)."""
        chosen = self._chosen()
        pixel = chosen[2] if chosen is not None else None
        typed = self.pixel_typed if chosen is not None and chosen[0] == "bar" else None
        return self._layout(), calibration.from_dialog(self.image, pixel, self.scale_bar(),
                                                       self.scale, typed=typed)

    def result(self):
        """``(layout, calibration)`` as set in the dialog (after :meth:`check`)."""
        return self._preview()

    def memory(self):
        """What to begin with next time (see the *memory* parameter), for an
        image that may be of another size: the border line in the frame, the
        region in the panel (the side of the line it is on) and the bar line
        in the region, each by :func:`_relative` (from the nearer side of
        what it is in), with the sizes these are measured in."""
        line, region = self.line, self.region
        panel = self.border.limits(self.region_side, self.shape)
        remembered_region = remembered_line = None
        if not is_empty(region):
            x0, y0, x1, y1 = region.bounds()
            remembered_region = (_relative([x0, x1], panel[0], panel[2]),
                                 _relative([y0, y1], panel[1], panel[3]))
            if line is not None:
                remembered_line = (_relative([line.x0, line.x1], x0, x1),
                                   _relative([line.y0, line.y1], y0, y1))
        return {
            "shape": self.shape,
            "border": (self.border.horizontal, self.border.position),
            "side": self.region_side,
            "panel": panel,
            "region": remembered_region,
            "line": remembered_line,
            "texts": dict(self.texts),
            "typed": self.pixel_typed,
            "choice": self.choice,
            "crop": self.crop,
        }

    # -- beginning with what was left for another image ------------------------
    def _remembered_border(self, memory):
        """The border line of *memory*, as far from the nearer edge of the
        frame (across the line) as it was, scaled by the ratio of the
        frame's sizes across the line."""
        horizontal, position = memory["border"]
        axis = 0 if horizontal else 1
        old, new = float(memory["shape"][axis]), float(self.shape[axis])
        factor = new / old if old > 0 else 1.0
        value = _absolute(_relative([position], 0.0, old), 0.0, new, factor)[0]
        return Border(horizontal, value).clamped(self.shape)

    def _panel_side(self, memory, crop_remembered):
        """The side of the border line that is cut off here, or ``None`` if
        the line lies on the edge of the frame (no panel)."""
        extent = self.shape[0] if self.border.horizontal else self.shape[1]
        if self.border.position <= 0 or self.border.position >= extent:
            return None
        if crop_remembered:
            return memory.get("side", 1)
        content = self._content
        return -self.border.side(0.5 * (content.x0 + content.x1), 0.5 * (content.y0 + content.y1))

    def _restore(self, memory, crop_remembered):
        """Region, its side, bar line and box texts from *memory* (left for
        another image), placed in this image's panel.

        Scaled by the ratio of the panels' sizes across the border line (1:1
        for equal ones): the region from the nearer sides of the panel as
        before, the bar line from the nearer sides of the region so placed.
        The region is then cut to the panel (no region if less than
        :data:`MIN_REGION` remains), and a bar line that does not lie
        inside it is dropped (a part of it would measure a shorter bar).
        The pixel length follows the scaled line (empty if it was dropped),
        the nm box is kept, and the pixel size follows from the two (else it
        stays as it was, e.g. typed).  Returns ``(region, side, line, texts)``."""
        texts = dict(memory["texts"])
        side = self._panel_side(memory, crop_remembered)
        old_panel = memory.get("panel")
        if side is None or old_panel is None or memory.get("region") is None:
            outward = self.border.outward(self.shape) if side is None else side
            return self.border.empty_region(self.shape), outward, None, texts
        panel = self.border.limits(side, self.shape)
        old_horizontal = memory["border"][0]
        old_extent = (old_panel[3] - old_panel[1]) if old_horizontal \
            else (old_panel[2] - old_panel[0])
        new_extent = (panel[3] - panel[1]) if self.border.horizontal else (panel[2] - panel[0])
        factor = float(new_extent) / old_extent if old_extent > 0 else 1.0

        across, down = memory["region"]
        x0, x1 = _absolute(across, panel[0], panel[2], factor)
        y0, y1 = _absolute(down, panel[1], panel[3], factor)
        line = None
        if memory.get("line") is not None:
            line_across, line_down = memory["line"]
            lx = [BAR_STEP * round(v / BAR_STEP) for v in _absolute(line_across, x0, x1, factor)]
            ly = [BAR_STEP * round(v / BAR_STEP) for v in _absolute(line_down, y0, y1, factor)]
            line = Ruler(lx[0], ly[0], lx[1], ly[1])
        # Cut to the panel, on whole pixels.
        x0, y0 = max(int(round(x0)), panel[0]), max(int(round(y0)), panel[1])
        x1, y1 = min(int(round(x1)), panel[2]), min(int(round(y1)), panel[3])
        if x1 - x0 < MIN_REGION or y1 - y0 < MIN_REGION:
            region, line = self.border.empty_region(self.shape), None
        else:
            region = RotatedRect.from_bounds(x0, y0, x1, y1)
        dropped = memory.get("line") is not None and (line is None or line.length <= 0 or not all(
            x0 - 1e-9 <= x <= x1 + 1e-9 and y0 - 1e-9 <= y <= y1 + 1e-9
            for x, y in ((line.x0, line.y0), (line.x1, line.y1))))
        if dropped:
            line = None
        if factor == 1.0 and not dropped:
            return region, side, line, texts             # (as it was left)
        px, nm = parse_number(texts["px"]), parse_number(texts["nm"])
        if line is not None:
            px = line.length
        elif dropped:
            px = None
        elif px is not None:
            px *= factor
        texts["px"] = format_number(px, LENGTH_DIGITS) if px is not None else u""
        if px is not None and nm is not None:
            texts["pixel"] = format_number(nm / px, PIXEL_DIGITS)
            self.pixel_typed = line is None         # (from the line: the bar's)
        return region, side, line, texts
