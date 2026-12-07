# -*- coding: utf-8 -*-
"""The image area: the micrograph with the region of interest and the
measuring line on top.

This class is pure Matplotlib and therefore shared by all GUI toolkits.  It
owns a figure whose single axes fills the canvas, shows the cropped
micrograph in it, and translates Matplotlib mouse and key events into calls
of :class:`roi.RoiInteraction` and :class:`ruler.RulerInteraction`, which
hold the actual behaviour.

Only a few things are asked of the toolkit, through the view: the cursor
shape (:meth:`gui_base.View.set_cursor`) and the state of the Shift and Alt
keys (:meth:`gui_base.View.shift_pressed`, :meth:`gui_base.View.alt_pressed`).

Which mouse button does what
----------------------------
==============================  =============================================
left drag                       region of interest (see :mod:`roi`)
right drag, or Alt + left drag  draw a measuring line (see :mod:`ruler`),
                                replacing the existing one
left or right drag on an end    move that end of the line
of the line
left or right drag on the line  move the whole line
double click on the line        remove it (either button)
double click on the outline     ask the program to zoom into the region
of the region                   (``on_zoom(rect)``; either button)
double click elsewhere          ask it to show the whole micrograph again
                                (``on_zoom(None)``; either button)
middle click                    ask the program to select everything that is
                                displayed (``on_middle_click()``)
mouse wheel                     ask the program to zoom in or out around the
                                pointer (``on_wheel(notches, x, y)``)
Shift                          square region / rotation (see :mod:`roi`);
                                horizontal or vertical line
Esc                             cancel the gesture in progress
==============================  =============================================

Where the line and the region overlap, the press goes to the more specific
target: an end of the line first, then a handle of the region, then the line
itself, and the outline of the region last.

Appearance
----------
Both the region and the line are normally drawn quietly, as a one-pixel
line of alternating black and white dashes, which is visible on any image
without hiding much of it.  When the pointer comes near, it switches to a
bold orange line with a dark border and shows its handles, which tells the
user that it can be grabbed here.  Both have a direction, which their angles
refer to: the handle in the middle of the region's top side and the one at
the start of the line are white instead of orange.  While something is being dragged it is
drawn quietly again, so that the bold line does not hide the image where the
user is aiming; the highlight returns when the button is released.

The frame of the region is drawn *on* the outermost screen pixels of the
region, not around them: its left and top sides lie on the first column and
row of the region as displayed, its right and bottom sides on the last.  For
a region parallel to the image axes it is aligned to whole screen pixels, so
that all four sides are exactly one pixel of black-and-white dashes.  The
highlighted frame is two orange pixels between two dark ones; the inner
orange pixel is where the quiet frame is, so the rest lies outside the
region (and, for a region that reaches the border of the canvas, out of
sight; one orange and one dark pixel remain).  See :meth:`ImagePanel._frame`.

The panel also reports what is under the pointer (``on_context_changed``),
so that the program can show a hint that fits.

Drawing
-------
The micrograph is expensive to render, the outlines are not.  The outline
artists are therefore *animated*: Matplotlib leaves them out of normal
redraws, a copy of the finished image is kept, and while the mouse moves only
that copy is restored and the outlines drawn on top (blitting).

Coordinates
-----------
The image is shown with ``extent=(0, width, height, 0)``, so that data
coordinates are exactly the continuous image coordinates of
:mod:`geometry`.  The image is as large as the canvas allows: it touches the
canvas on two opposite sides at least, and the surround shows only where the
shapes of image and canvas differ.  (Handles on the border of the image are
therefore cut in half; they can be grabbed all the same.)  The view limits
are computed from the size of the canvas whenever it changes
(:meth:`ImagePanel._fit_view`) rather than left to Matplotlib's aspect
handling, which only ever widens limits and so would let margins accumulate.

Resizing the window
-------------------
Rendering a micrograph of many megapixels takes a few tenths of a second,
mostly for the smoothing that makes a reduced image look right.  While the
window is being resized, and while the mouse wheel changes the view step by
step, a large image is therefore shown as a thinned-out copy without
smoothing (:data:`LARGE_PIXELS`, :data:`PREVIEW_PIXELS`); the
real picture returns :data:`SETTLE_MS` after the last change of size.
"""

import math

import matplotlib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.transforms import Bbox

import gui_base
import plotting
import ruler
from compat import pixel_ratio
from roi import CORNERS, EDGE, SIDES, RoiInteraction, resize_direction

__all__ = ["ImagePanel"]

#: Pick radius around the handles, the outline and the line, in screen pixels.
HANDLE_PIXELS = 9
#: The square handles on corners, sides and line ends: size and width of
#: their edge, in points.
HANDLE_SIZE = 7
HANDLE_EDGE = 1.0
#: How far (points) the handles reach beyond the points the outlines are
#: drawn through (corners and middles of the frame, ends of the line).  Only
#: the part of the canvas around those points is repainted during a drag
#: (ImagePanel._outline_box), so anything reaching farther would leave bits
#: of itself behind on the screen.  The handles are squares centred on the
#: points, so they reach half their size plus half their edge (the edge is
#: stroked on the square's outline), with OUTLINE_SPARE_POINTS to spare.
#: (The width of the bold border is added separately, from
#: HOT_BORDER_WIDTH, and two pixels for rounding and smoothing.)
OUTLINE_SPARE_POINTS = 1.0
OUTLINE_MARGIN_POINTS = 0.5 * (HANDLE_SIZE + HANDLE_EDGE) + OUTLINE_SPARE_POINTS
#: Colours of the canvas surround and of the outlines.
BACKGROUND = "#2e2e2e"
HOT_COLOR = "#ffb000"               # under the pointer or being dragged
HOT_BORDER = "#101010"
QUIET_COLOR = "#000000"             # otherwise: black dashes ...
QUIET_BORDER = "#ffffff"            # ... on a white line
#: Length in logical pixels (line widths) of each black and each white stretch.
QUIET_DASH = 4
HINT_COLOR = "#b8b8b8"
#: Size (points) of the hint on the canvas without an image.
HINT_SIZE = 13
#: Line widths when hot, in units of the quiet line's width (one logical
#: pixel, rounded to half screen pixels, see ``ImagePanel._line_unit``): the
#: line itself, and the line with one dark unit on either side.  (Even
#: numbers: such a line is centered on the border of the region, see
#: ``ImagePanel._frame``.)
HOT_WIDTH = 2
HOT_BORDER_WIDTH = 4
#: Images with more pixels than this are shown in a simplified way while
#: the window is being resized ...
LARGE_PIXELS = 1000000
#: ... namely thinned out to about this many pixels, without interpolation ...
PREVIEW_PIXELS = 500000
#: ... until the size has not changed for this many milliseconds.
SETTLE_MS = 250
#: The handle that tells the direction: middle of the region's top side,
#: start of the line.
MARK_COLOR = "#ffffff"

EMPTY_HINT = u"Open a micrograph to begin"


class ImagePanel(object):
    """Shows the micrograph and lets the user edit the region of interest
    and the measuring line.

    Parameters
    ----------
    view : gui_base.View
        Provides the canvas widget, the cursor and the Shift state.
    on_roi_changed : callable, optional
        ``on_roi_changed(rect, final)`` is called with the current
        :class:`roi.RotatedRect` while a gesture is in progress
        (``final=False``) and when the region has been committed
        (``final=True``).
    on_line_changed : callable, optional
        ``on_line_changed(line, final)`` likewise, with the current
        :class:`ruler.Ruler` or ``None`` when there is no line.
    on_context_changed : callable, optional
        ``on_context_changed(context)`` is called when the pointer moves onto
        something else.  *context* is ``"side"`` or ``"corner"`` (a handle
        of the region), ``"edge"`` (its outline elsewhere), ``"line_end"``,
        ``"line"``, ``"image"`` (anywhere else over the canvas) or ``None``
        (pointer outside, or no image).
    on_zoom : callable, optional
        ``on_zoom(rect)`` is called when the outline of the region is
        double-clicked, with the region; ``on_zoom(None)`` when another place
        is double-clicked.  The panel itself does not change what it shows.
    on_middle_click : callable, optional
        ``on_middle_click()`` is called when the middle mouse button is
        pressed on the image (and no gesture is in progress).
    on_wheel : callable, optional
        ``on_wheel(notches, x, y)`` is called when the mouse wheel has been
        turned by whole notches (positive: away from the user) with the
        pointer at the image point ``(x, y)``.

    The mouse wheel
    ---------------
    One notch of a classic wheel arrives as one step.  Touch pads and
    high-resolution wheels send many small fractions of a step instead.  The
    fractions are added up; whenever the sum reaches a whole number of steps,
    that many notches are reported and the remainder is kept.  Turning the
    other way, or the pointer leaving the canvas, starts the sum afresh, so
    that a little leftover never turns a later movement into a surprise.
    Nothing happens while a mouse button is held down in a gesture.

    Attributes
    ----------
    figure : matplotlib.figure.Figure
    canvas : the toolkit's Matplotlib canvas
    interaction : roi.RoiInteraction or None
        ``None`` until an image is shown.
    ruler : ruler.RulerInteraction or None
        ``None`` until an image is shown.
    """

    def __init__(self, view, on_roi_changed=None, on_line_changed=None,
                 on_context_changed=None, on_zoom=None, on_wheel=None, on_middle_click=None):
        self.view = view
        self.on_roi_changed = on_roi_changed
        self.on_line_changed = on_line_changed
        self.on_context_changed = on_context_changed
        self.on_zoom = on_zoom
        self.on_wheel = on_wheel
        self.on_middle_click = on_middle_click
        self._wheel = 0.0                   # fraction of a wheel notch not yet reported
        self._context = None
        self.figure = Figure(facecolor=BACKGROUND)
        self.ax = self.figure.add_axes([0.0, 0.0, 1.0, 1.0])
        self.canvas = view.make_image_canvas(self.figure)
        self.interaction = None
        self.ruler = None
        self._image = None
        self._overlay = []
        self._background = None
        self._overlay_box = None            # where the outlines were last drawn (display)
        self._pointer = None                # last mouse position in display pixels
        self._shift = False
        self._cursor = None
        self._gesture = None                # "roi" or "ruler" while a button is down
        self._button = None                 # the button that started the gesture
        self._hot_roi = False               # drawn bold: pointer near, or being dragged
        self._hot_line = False
        self._shape = None                  # (height, width) of the displayed image
        self._data = None                   # its grey levels ...
        self._interpolation = None          # ... and how Matplotlib smooths them
        self._preview = None                # thinned-out copy shown while resizing
        self._previewing = False
        # Matplotlib's own timer works with every toolkit.
        self._settle_timer = self.canvas.new_timer(interval=SETTLE_MS)
        self._settle_timer.single_shot = True
        self._settle_timer.add_callback(self._end_preview)
        self._show_hint()
        for name, handler in (("draw_event", self._on_draw),
                              ("resize_event", self._on_resize),
                              ("button_press_event", self._on_press),
                              ("motion_notify_event", self._on_motion),
                              ("button_release_event", self._on_release),
                              ("key_press_event", self._on_key),
                              ("key_release_event", self._on_key),
                              ("figure_leave_event", self._on_leave),
                              ("scroll_event", self._on_scroll)):
            self.canvas.mpl_connect(name, handler)

    # ------------------------------------------------------------------
    # Public interface (used by the controller)
    # ------------------------------------------------------------------
    @property
    def roi(self):
        """The committed region, or ``None`` if no image is shown."""
        return self.interaction.roi if self.interaction is not None else None

    @property
    def line(self):
        """The committed measuring line, or ``None``."""
        return self.ruler.line if self.ruler is not None else None

    def show_image(self, gray, limits, quick=False):
        """Display a micrograph, select the whole of it and drop any line.

        With *quick*, a large image is first shown as while the window is
        resized: thinned out and without smoothing, with the real picture
        following :data:`SETTLE_MS` later unless another image has come by
        then.  This keeps a series of views (the mouse wheel) fluent.

        Parameters
        ----------
        gray : ndarray, shape (H, W)
            Grey levels of the cropped micrograph.
        limits : (float, float)
            Grey levels shown as black and as white.
        """
        height, width = gray.shape
        self.ax.clear()
        self.ax.set_axis_off()
        self._image = self.ax.imshow(gray, cmap="gray", vmin=limits[0], vmax=limits[1],
                                     extent=(0, width, height, 0), zorder=0)
        self._interpolation = self._image.get_interpolation()
        self._shape, self._data, self._previewing = (height, width), gray, False
        self._settle_timer.stop()
        step = int(math.ceil(math.sqrt(gray.size / float(PREVIEW_PIXELS))))
        self._preview = gray[::step, ::step] if gray.size > LARGE_PIXELS else None
        if quick and self._preview is not None:
            self._previewing = True
            self._image.set_data(self._preview)
            self._image.set_interpolation("nearest")
            self._settle_timer.start()          # the same countdown as for resizing
        # The axes fill the canvas; the limits are fitted to its shape so
        # that the scale is the same in x and y (see _fit_view).
        self.ax.set_aspect("auto")
        self._whole_pixels()
        self._fit_view()

        def handles(color=HOT_COLOR, zorder=7):
            return Line2D([], [], linestyle="none", marker="s", markersize=HANDLE_SIZE,
                          markerfacecolor=color, markeredgecolor=HOT_BORDER,
                          markeredgewidth=HANDLE_EDGE, animated=True, zorder=zorder)

        # The frame is put on the centres of screen pixels by _frame().
        # Matplotlib's own snapping is switched off for it: it rounds
        # coordinates, and a value exactly half-way goes up or down by chance.
        self._roi_border = Polygon(np.zeros((4, 2)), closed=True, fill=False, animated=True,
                                   zorder=5, snap=False, joinstyle="miter")
        self._roi_outline = Polygon(np.zeros((4, 2)), closed=True, fill=False, animated=True,
                                    zorder=6, snap=False, joinstyle="miter")
        self._roi_handles = handles()
        self._roi_mark = handles(MARK_COLOR, 7.5)           # middle of the top side
        self._line_border = Line2D([], [], animated=True, zorder=8, solid_capstyle="butt")
        self._line_outline = Line2D([], [], animated=True, zorder=9, solid_capstyle="butt")
        self._line_handles = handles(zorder=10)
        self._line_mark = handles(MARK_COLOR, 10.5)         # start of the line
        self.ax.add_patch(self._roi_border)
        self.ax.add_patch(self._roi_outline)
        for artist in (self._roi_handles, self._roi_mark, self._line_border,
                       self._line_outline, self._line_handles, self._line_mark):
            self.ax.add_line(artist)
        self._overlay = [self._roi_border, self._roi_outline, self._roi_handles,
                         self._roi_mark, self._line_border, self._line_outline,
                         self._line_handles, self._line_mark]
        self.interaction = RoiInteraction(gray.shape)
        self.ruler = ruler.RulerInteraction(gray.shape)
        self._gesture = self._button = None
        self._hot_roi = self._hot_line = False
        self._context = None
        self._background = None                 # the remembered picture is of the old image
        self._overlay_box = None
        self._place_overlay()
        self.canvas.draw_idle()

    def set_limits(self, low, high):
        """Change the grey levels shown as black and white."""
        if self._image is not None:
            self._image.set_clim(low, high)
            self.canvas.draw_idle()

    def reset_roi(self):
        """Select the whole image again."""
        if self.interaction is None:
            return None
        rect = self.interaction.reset()
        self._refresh()
        return rect

    def set_roi(self, rect):
        """Select a given region (made to fit the image)."""
        if self.interaction is None:
            return None
        rect = self.interaction.set_roi(rect)
        self._refresh()
        return rect

    def set_line(self, line):
        """Put a measuring line (a :class:`ruler.Ruler`) where the program
        says, e.g. after the view has changed."""
        if self.ruler is None:
            return
        self.ruler.cancel()
        self.ruler.line = line.copy() if line is not None else None
        self._refresh()
        self._notify_line(final=True)

    def remove_line(self):
        """Delete the measuring line."""
        if self.ruler is not None and self.ruler.remove():
            self._hot_line = False
            self._refresh()
            self._notify_line(final=True)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def _show_hint(self, text=EMPTY_HINT):
        """The canvas without an image: *text* on the dark background, in
        the font of the user interface (see :meth:`gui_base.View.interface_font`)."""
        self.ax.clear()
        self.ax.set_axis_off()
        options = {}
        family = self.view.interface_font()
        # Only a font Matplotlib knows (otherwise it would warn), with its
        # default behind it for any letter the font lacks (Matplotlib 3.6+
        # falls back letter by letter).
        if family and family in plotting.font_families():
            options["family"] = [family] + list(matplotlib.rcParams["font.family"])
        self.ax.text(0.5, 0.5, text, transform=self.ax.transAxes, ha="center",
                     va="center", color=HINT_COLOR, fontsize=HINT_SIZE, **options)

    def clear(self, text=EMPTY_HINT):
        """Drop the image, and everything shown on it, as before the first
        image: the canvas shows *text* (by default the start screen's hint),
        and it is drawn at once.

        Used while a slow image loads (the old image must go anyway, and
        its memory is freed), and when that fails.
        """
        self._settle_timer.stop()
        self.interaction = None
        self.ruler = None
        self._image = None
        self._overlay = []
        self._background = None
        self._overlay_box = None
        self._gesture = self._button = None
        self._hot_roi = self._hot_line = False
        self._shape = self._data = self._interpolation = self._preview = None
        self._previewing = False
        self._context = None
        self._show_hint(text)
        self.canvas.draw()

    def _fit_view(self):
        """Set the view limits so that the image is as large as possible:
        centred, equal scale in x and y, touching the canvas on two opposite
        sides (on all four if the shapes agree)."""
        if self._shape is None:
            return
        height, width = self._shape
        box = self.figure.bbox
        if box.width <= 0 or box.height <= 0:
            return
        scale = max(width / box.width, height / box.height)     # image pixels per screen pixel
        half_x, half_y = 0.5 * scale * box.width, 0.5 * scale * box.height
        self.ax.set_xlim(0.5 * width - half_x, 0.5 * width + half_x)
        self.ax.set_ylim(0.5 * height + half_y, 0.5 * height - half_y)

    def _whole_pixels(self):
        """Make the picture as large as the canvas widget.

        The Qt canvas sets the figure size in inches from its size in pixels;
        converted back, 1020 pixels may come out as 1019.9999, which
        Matplotlib cuts down to 1019 when it allocates the picture.  The last
        column or row of the widget would then show nothing, and a frame
        drawn there would be missing.  Add the lost fraction back.
        """
        box, dpi = self.figure.bbox, self.figure.dpi
        width, height = round(box.width), round(box.height)
        if int(box.width) != width or int(box.height) != height:
            self.figure.set_size_inches((width + 1e-7) / dpi, (height + 1e-7) / dpi,
                                        forward=False)

    def _on_resize(self, event):
        """The canvas changed its size: fit the image again, and show a large
        image in a cheap way until the size has settled."""
        # (Also before there is an image: the canvas usually has its final
        # size by the time the first one is opened.)
        self._whole_pixels()
        if self._image is None:
            return
        self._fit_view()
        if self._preview is not None:
            if not self._previewing:
                self._previewing = True
                self._image.set_data(self._preview)
                self._image.set_interpolation("nearest")
            self._settle_timer.start()          # (re)start the countdown

    def _end_preview(self):
        """The size has settled: show the real picture again."""
        if self._previewing and self._image is not None:
            self._previewing = False
            self._image.set_data(self._data)
            self._image.set_interpolation(self._interpolation)
            self.canvas.draw_idle()

    def _place_overlay(self):
        """Put the outline artists where the region and the line are, in the
        style that fits their state."""
        # The width of the quiet line in points (Matplotlib's unit for line
        # widths): figure.dpi already includes the screen's scaling, so
        # 72 / dpi points are one screen pixel.
        unit = self._line_unit() * 72.0 / self.figure.dpi

        def style(border, outline, handles, mark, hot):
            mark.set_visible(hot)
            if hot:
                border.set_linewidth(HOT_BORDER_WIDTH * unit)
                outline.set_linewidth(HOT_WIDTH * unit)
                outline.set_linestyle("solid")
            else:
                # One unit wide, alternately black and white: black dashes
                # drawn over a white line.  (Dash lengths are in units of the
                # line width, i.e. in logical pixels here.)
                border.set_linewidth(unit)
                outline.set_linewidth(unit)
                # The frame starts half a unit inside the region's border;
                # half a unit of offset puts the ends of the dashes back on
                # that border's grid.
                outline.set_linestyle((0.5, (QUIET_DASH, QUIET_DASH)))
            handles.set_visible(hot)
            return (HOT_BORDER, HOT_COLOR) if hot else (QUIET_BORDER, QUIET_COLOR)

        border, color = style(self._roi_border, self._roi_outline, self._roi_handles,
                              self._roi_mark, self._hot_roi)
        self._roi_border.set_edgecolor(border)
        self._roi_outline.set_edgecolor(color)
        corners = self._frame(self.interaction.current, self._hot_roi)    # nw, ne, se, sw
        self._roi_border.set_xy(corners)
        self._roi_outline.set_xy(corners)
        # Handles sit on the frame as drawn: its corners and the middles of
        # its sides; the middle of the top side is the white one.
        middles = 0.5 * (corners + np.roll(corners, -1, axis=0))    # n, e, s, w
        points = np.vstack([corners, middles])
        self._roi_handles.set_data(points[:, 0], points[:, 1])
        self._roi_mark.set_data([middles[0, 0]], [middles[0, 1]])

        border, color = style(self._line_border, self._line_outline, self._line_handles,
                              self._line_mark, self._hot_line)
        self._line_border.set_color(border)
        self._line_outline.set_color(color)
        line = self.ruler.current
        xs, ys = ([line.x0, line.x1], [line.y0, line.y1]) if line is not None else ([], [])
        for artist in (self._line_border, self._line_outline, self._line_handles):
            artist.set_data(xs, ys)
        self._line_mark.set_data(xs[:1], ys[:1])

    def _frame(self, rect, hot=False):
        """Where the frame of a region is drawn: its corners (nw, ne, se, sw)
        in image coordinates.

        For a region parallel to the image axes, the *quiet* frame (one unit
        wide, see :meth:`_line_unit`; one screen pixel at 100 % scaling)
        lies just inside the region, its outer edge on the region's border:
        with the borders of the region at the display coordinates ``low``
        and ``high``, rounded to whole pixels, the line runs half a unit
        inside them, so that at one pixel it covers the pixels
        ``round(low)`` and ``round(high) - 1``.  Where the region ends at the
        border of the image, the border is taken where the image is actually
        painted (see :meth:`_painted_image`), so that the frame of a region
        that reaches the border lies on the first or last pixel that shows
        the image.  The *hot* frame (two units of color, one dark unit on
        either side) is centered on the border itself, so that its inner
        colored unit is where the quiet frame is.  Nothing is done to keep
        either inside the canvas.

        A rotated region cannot be aligned to pixels; its quiet frame is
        moved inwards by half a unit, the hot one not at all, which is the
        same placement.
        """
        transform = self.ax.transData
        corners = transform.transform(rect.corners())           # display pixels
        inset = 0.0 if hot else 0.5 * self._line_unit()
        if rect.quarter_turns is not None:
            exact_low, exact_high = corners.min(axis=0), corners.max(axis=0)
            low = np.floor(exact_low + 0.5)                     # rounded to whole pixels
            high = np.floor(exact_high + 0.5)
            image_low, image_high, painted_low, painted_high = self._painted_image()
            low = np.where(np.abs(exact_low - image_low) < 1e-6, painted_low, low)
            high = np.where(np.abs(exact_high - image_high) < 1e-6, painted_high, high)
            centre = 0.5 * (low + high)
            first, last = low + inset, high - inset
            crossed = first > last                              # thinner than a screen pixel
            first = np.where(crossed, centre, first)
            last = np.where(crossed, centre, last)
            frame = np.where(corners < 0.5 * (corners.min(axis=0) + corners.max(axis=0)),
                             first, last)
        else:
            # Move every corner inwards along both sides that meet in it.
            frame = corners.copy()
            for index in range(4):
                for neighbour in (index - 1, (index + 1) % 4):
                    side = corners[neighbour] - corners[index]
                    length = float(np.hypot(side[0], side[1]))
                    if inset and length > 2.0 * inset:
                        frame[index] += side * (inset / length)
        return transform.inverted().transform(frame)

    def _painted_image(self):
        """Where the image is on screen, exactly and as painted.

        Returns
        -------
        (ndarray, ndarray, ndarray, ndarray)
            Lower and upper corner of the image in display coordinates
            (x, y), and the same in whole pixels as Matplotlib paints it: it
            puts the picture at the rounded lower corner and rounds its
            width and height *up* to whole pixels.
        """
        height, width = self._shape
        corners = self.ax.transData.transform([(0.0, 0.0), (float(width), float(height))])
        low, high = corners.min(axis=0), corners.max(axis=0)
        painted_low = np.floor(low + 0.5)
        painted_high = painted_low + np.ceil(high - low - 1e-6)
        return low, high, painted_low, painted_high

    def _on_draw(self, event):
        """After every full redraw: remember the picture, then add the outlines."""
        if not self._overlay:
            return
        self._background = self.canvas.copy_from_bbox(self.figure.bbox)
        # The frame is aligned to screen pixels, so it depends on the size of
        # the canvas, which may just have changed.
        self._place_overlay()
        for artist in self._overlay:
            self.ax.draw_artist(artist)
        self._overlay_box = self._outline_box()

    def _refresh(self):
        """Redraw only the outlines, on top of the remembered picture.

        Only the part of the canvas the outlines cover now or covered before
        is handed to the screen: copying the whole picture to the window was
        most of the time a drag took per step (on a large or high-DPI
        canvas, several milliseconds).
        """
        if self.interaction is None:
            return
        self._place_overlay()
        if self._background is None:
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self._background)
        for artist in self._overlay:
            self.ax.draw_artist(artist)
        box, before = self._outline_box(), self._overlay_box
        self._overlay_box = box
        # (gui_base.blit widens the part to whole pixels at any scaling.)
        gui_base.blit(self.canvas, Bbox.union([box, before])
                      if box is not None and before is not None else None)

    def _outline_box(self):
        """The part of the canvas (display pixels) that the region's frame
        and the measuring line cover, with their borders and handles, or
        ``None`` if that cannot be told."""
        points = [self._roi_border.get_xy()]
        line = self._line_border.get_xydata()
        if len(line):
            points.append(line)
        try:
            points = self.ax.transData.transform(np.vstack(points))
        except ValueError:
            return None
        points = points[np.isfinite(points).all(axis=1)]
        if len(points) == 0:
            return None
        # Room for the widest border and the largest handle on either side
        # (sizes in points), and a pixel for rounding.
        margin = (OUTLINE_MARGIN_POINTS * self.figure.dpi / 72.0
                  + HOT_BORDER_WIDTH * self._line_unit() + 2.0)
        return Bbox([points.min(axis=0) - margin, points.max(axis=0) + margin])

    # ------------------------------------------------------------------
    # Helpers for the events
    # ------------------------------------------------------------------
    def _image_point(self, event):
        """Image coordinates of a mouse event (also outside the axes)."""
        x, y = self.ax.transData.inverted().transform((event.x, event.y))
        return float(x), float(y)

    def _pointer_point(self):
        x, y = self.ax.transData.inverted().transform(self._pointer)
        return float(x), float(y)

    def _tolerance(self):
        """The pick radius converted from screen pixels to image pixels."""
        origin, unit = self.ax.transData.transform([(0.0, 0.0), (1.0, 0.0)])
        scale = abs(unit[0] - origin[0])
        radius = HANDLE_PIXELS * self._device_ratio()
        return radius / scale if scale > 0 else radius

    def _device_ratio(self):
        """Screen pixels per logical pixel (1.5 at 150 % scaling).

        Matplotlib works in screen (physical) pixels; on a high-DPI screen
        one logical pixel is several of them.
        """
        return pixel_ratio(self.canvas)

    def _line_unit(self):
        """Width of the quiet outline in screen pixels: one logical pixel,
        rounded to half screen pixels (1 at 100 %, 1.5 at 125 % and 150 %,
        2 at 175 % and 200 %), never less than one pixel."""
        return max(1.0, math.floor(2.0 * self._device_ratio() + 0.5) / 2.0)

    def _set_cursor(self, shape):
        if shape != self._cursor:
            self._cursor = shape
            self.view.set_cursor(shape)

    def restore_cursor(self):
        """Show the cursor that fits the pointer position again, after
        somebody else (e.g. a "busy" cursor) changed it."""
        self._cursor = None
        self._update_hover()

    def _update_hover(self):
        """Adapt cursor and highlighting to what is under the pointer.

        Does nothing during a gesture: its cursor and highlighting stay.
        """
        if self.interaction is None or self._gesture is not None:
            if self.interaction is None:
                self._set_cursor("arrow")
            return
        context = None
        if self._pointer is None:
            hot_roi = hot_line = False
            self._set_cursor("arrow")
        else:
            x, y = self._pointer_point()
            on_line, part, action, handle = self._target(x, y, self._tolerance())
            # Only what takes the click is highlighted.
            hot_line = on_line
            hot_roi = handle is not None and not on_line
            if part in ruler.ENDS:
                line = self.ruler.line
                octant = int(round(math.degrees(math.atan2(line.y1 - line.y0,
                                                           line.x1 - line.x0)) / 45.0)) % 4
                self._set_cursor("resize_" + ("ew", "nwse", "ns", "nesw")[octant])
            elif on_line or action == "translate":
                self._set_cursor("move")
            elif action == "create":
                self._set_cursor("cross")
            elif action == "rotate":
                self._set_cursor("rotate")
            else:
                self._set_cursor("resize_" + resize_direction(self.interaction.roi, handle))
            if part in ruler.ENDS:
                context = "line_end"
            elif on_line:
                context = "line"
            elif handle == EDGE:
                context = "edge"
            elif handle is not None:
                context = "corner" if handle in CORNERS else "side"
            else:
                context = "image"
        if (hot_roi, hot_line) != (self._hot_roi, self._hot_line):
            self._hot_roi, self._hot_line = hot_roi, hot_line
            self._refresh()
        if context != self._context:
            self._context = context
            if self.on_context_changed is not None:
                self.on_context_changed(context)

    def _target(self, x, y, tolerance):
        """What a left press at the image point ``(x, y)`` would grab.

        Returns
        -------
        (bool, str or None, str, str or None)
            Whether the line takes the press, the part of the line there
            (:meth:`ruler.RulerInteraction.part_at`), and the action and
            handle of the region there (:meth:`roi.RoiInteraction.action_at`).
            The line takes it at an end, and on the line itself unless a
            handle of the region is there too (see the module docstring).
        """
        part = self.ruler.part_at(x, y, tolerance)
        action, handle = self.interaction.action_at(x, y, self._shift, tolerance)
        on_handle = handle is not None and handle != EDGE
        return part in ruler.ENDS or (part == "body" and not on_handle), part, action, handle

    def _notify_roi(self, final):
        if self.on_roi_changed is not None:
            self.on_roi_changed(self.interaction.current, final)

    def _notify_line(self, final):
        if self.on_line_changed is not None:
            self.on_line_changed(self.ruler.current, final)

    def _drag(self, x, y):
        """Pass a pointer position to the gesture in progress."""
        if self._gesture == "roi":
            self.interaction.drag(x, y, self._shift)
            self._refresh()
            self._notify_roi(final=False)
        else:
            self.ruler.drag(x, y, self._shift)
            self._refresh()
            self._notify_line(final=False)

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------
    def _on_press(self, event):
        if self.interaction is None or self._gesture is not None:
            return
        if event.button == 2:
            if self.on_middle_click is not None:
                self.on_middle_click()
            self._update_hover()
            return
        if event.button not in (1, 3):
            return
        self._pointer = (event.x, event.y)
        self._shift = self.view.shift_pressed(event)
        x, y = self._image_point(event)
        tolerance = self._tolerance()
        on_line, _, _, handle = self._target(x, y, tolerance)
        if getattr(event, "dblclick", False):
            if on_line:
                self.remove_line()
                self._update_hover()
                return
            # On the outline of the region: zoom into it; elsewhere: back to
            # the whole micrograph.  The program decides what to show.
            self.interaction.cancel()
            self.ruler.cancel()
            on_outline = handle is not None
            if self.on_zoom is not None:
                self.on_zoom(self.interaction.roi if on_outline else None)
            self._update_hover()
            return
        self._update_hover()                # cursor and highlight show what this press starts
        # Alt + left button stands for the right button: a right drag is
        # awkward on many touchpads.
        line_button = event.button == 3 or (event.button == 1 and self.view.alt_pressed(event))
        if line_button or on_line:
            # Right button: a new line (or the old one, or an end of it).
            # Left button on the line: move it, or the end that is there.
            if self.ruler.press(x, y, tolerance, new=line_button) is None:
                return
            self._gesture = "ruler"
        else:
            self.interaction.press(x, y, self._shift, tolerance)
            self._gesture = "roi"
        self._button = event.button
        # No highlight while dragging: the bold line would hide the image
        # just where the user is aiming.
        self._hot_roi = self._hot_line = False
        self._refresh()

    def _on_motion(self, event):
        if self.interaction is None:
            return
        self._pointer = (event.x, event.y)
        self._shift = self.view.shift_pressed(event)
        if self._gesture is None:
            self._update_hover()
            return
        self._drag(*self._image_point(event))

    def _on_release(self, event):
        if self.interaction is None or self._gesture is None or event.button != self._button:
            return
        self._pointer = (event.x, event.y)
        self._shift = self.view.shift_pressed(event)
        x, y = self._image_point(event)
        gesture, self._gesture, self._button = self._gesture, None, None
        if gesture == "roi":
            self.interaction.release(x, y, self._shift)
        else:
            self.ruler.release(x, y, self._shift)
        self._hot_roi = self._hot_line = False
        self._refresh()
        self._update_hover()
        if gesture == "roi":
            self._notify_roi(final=True)
        else:
            self._notify_line(final=True)

    def _on_key(self, event):
        """Shift changes what a click on a side would do and constrains what
        is being dragged (square region, horizontal or vertical line); Esc
        cancels the gesture in progress."""
        if self.interaction is None:
            return
        key = event.key or ""
        if key == "escape" and self._gesture is not None:
            gesture, self._gesture, self._button = self._gesture, None, None
            self.interaction.cancel()
            self.ruler.cancel()
            self._hot_roi = self._hot_line = False
            self._refresh()
            self._update_hover()
            if gesture == "roi":
                self._notify_roi(final=True)
            else:
                self._notify_line(final=True)
            return
        if "shift" not in key.split("+"):
            return
        self._shift = event.name == "key_press_event"
        constrained = self._gesture == "ruler" or (
            self._gesture == "roi" and self.interaction.mode in ("create", "resize"))
        if constrained and self._pointer is not None:
            # Show the effect of Shift at once, without waiting for the mouse
            # to move.
            self._drag(*self._pointer_point())
        else:
            self._update_hover()

    def _on_scroll(self, event):
        """The mouse wheel: report whole notches (see the class docstring)."""
        step = float(getattr(event, "step", 0.0) or 0.0)
        if self.interaction is None or self._gesture is not None or step == 0.0:
            return
        if self._wheel * step < 0:
            self._wheel = 0.0               # the other way: forget the leftover
        self._wheel += step
        # Whole notches, towards zero (three thirds must count as one although
        # their sum may come out as 0.9999999).
        notches = int(self._wheel + math.copysign(1e-6, self._wheel))
        if notches == 0:
            return
        self._wheel -= notches
        self._pointer = (event.x, event.y)
        x, y = self._image_point(event)
        if self.on_wheel is not None:
            self.on_wheel(notches, x, y)
        self._update_hover()                # the picture under the pointer has changed

    def _on_leave(self, event):
        self._wheel = 0.0
        if self.interaction is not None and self._gesture is None:
            self._pointer = None
            self._update_hover()
