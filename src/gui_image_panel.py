# -*- coding: utf-8 -*-
"""The image area: the micrograph with the region of interest and the
measuring line on top.

This class is pure Matplotlib and therefore shared by all GUI toolkits.  It
owns a figure whose single axes fills the canvas, shows the cropped
micrograph in it, and translates Matplotlib mouse and key events into calls
of :class:`roi.RoiInteraction` and :class:`ruler.RulerInteraction`, which
hold the actual behaviour.

Only a few things are asked of the toolkit, through the view: the cursor
shape (:meth:`gui_base.View.set_cursor`) and the state of the Shift, Alt and
Ctrl keys (:meth:`gui_base.View.shift_pressed`, :meth:`gui_base.View.alt_pressed`,
:meth:`gui_base.View.ctrl_pressed`).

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
Ctrl on releasing the button    a new or resized region takes a good size, if
                                it may (``roi_options`` ``snap``, see :mod:`roi`)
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
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
from matplotlib.colors import to_rgba
from matplotlib.transforms import Affine2D, Bbox, IdentityTransform

import gui_base
import plotting
import ruler
from compat import picture_size, pixel_ratio
from roi import CORNERS, EDGE, SIDES, RoiInteraction, resize_direction

__all__ = ["ImagePanel", "clip_line"]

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
#: A region's frame at rest while it is marked as the analyzed region
#: (ImagePanel.mark_region): bold in this blue, without handles, like the
#: scalebar's box in the calibration dialog; hot, it is as always.
REGION_IMAGE_COLOR = "#2f80ff"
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
#: How far (in units in the last place) a size in pixels may lie from a whole
#: number and still be that number (see whole_pixels): the error of converting
#: it to inches and back (one division and one multiplication, half a unit
#: each), and a margin.
WHOLE_PIXEL_ULPS = 4
#: Zooming the view of the panel itself (:meth:`ImagePanel.zoom_view`, used
#: by the calibration dialog; the main window's zoom is the program's): the
#: factor per wheel notch, and the smallest view in pixels.
VIEW_ZOOM_FACTOR = 1.1
MIN_VIEW_PIXELS = 8
#: The handle that tells the direction: middle of the region's top side,
#: start of the line.
MARK_COLOR = "#ffffff"
#: The overview of a view zoomed into (ImagePanel.show_overview), as ImageJ
#: has it, at the top left of the image: the whole micrograph in this color,
#: the view within it in HOT_COLOR.  The length of its longer side and its
#: distance from the corner of the image, in logical pixels ...
OVERVIEW_SIZE = 80
OVERVIEW_MARGIN = 8
OVERVIEW_COLOR = "#ffffff"
#: ... and the opacity of the fill and of the border of both (one logical
#: pixel wide; 0 for none).
OVERVIEW_FILL_ALPHA = 0.3
OVERVIEW_BORDER_ALPHA = 0.8

EMPTY_HINT = u"Open a micrograph to begin"


def clip_line(line, rect):
    """The part of a :class:`ruler.Ruler` inside ``(x0, y0, x1, y1)``, with
    its direction, or ``None`` if nothing of it is inside."""
    x0, y0, x1, y1 = rect
    low, high = 0.0, 1.0
    dx, dy = line.x1 - line.x0, line.y1 - line.y0
    for start, step, lower, upper in ((line.x0, dx, x0, x1), (line.y0, dy, y0, y1)):
        if step == 0:
            if not lower <= start <= upper:
                return None
            continue
        a, b = (lower - start) / step, (upper - start) / step
        low, high = max(low, min(a, b)), min(high, max(a, b))
    if high - low <= 1e-9:
        return None
    if low == 0.0 and high == 1.0:
        return line
    return ruler.Ruler(line.x0 + low * dx, line.y0 + low * dy, line.x0 + high * dx,
                       line.y0 + high * dy)


def whole_pixels(size):
    """The whole number of pixels a size in pixels stands for: the nearest
    whole number if *size* lies within :data:`WHOLE_PIXEL_ULPS` units in the
    last place of it (994.9999999999999 is 995, spoiled by the conversion to
    inches and back); otherwise the size truncated, as Matplotlib makes the
    picture (633.75, a widget at a scaling of 125%, is 633)."""
    nearest = round(size)
    if abs(size - nearest) <= WHOLE_PIXEL_ULPS * np.spacing(float(nearest)):
        return int(nearest)
    return int(math.floor(size))


def inches_for(pixels, dpi):
    """The smallest size in inches that Matplotlib turns into at least
    *pixels* at *dpi* (``inches * dpi``, as its figure box computes it): so
    that the picture has exactly that many whole pixels, none lost to
    truncation."""
    inches = float(pixels) / dpi
    while inches * dpi < pixels:
        inches = float(np.nextafter(inches, np.inf))
    return inches


def fit_to_whole_pixels(figure):
    """Size *figure* to the whole pixels it stands for (see
    :func:`whole_pixels`) if its picture (:func:`compat.picture_size`) would
    have others, or its size has a fraction left, so that the picture and the
    figure's own coordinates agree.  Returns ``(width, height)`` in pixels."""
    box = figure.bbox
    width, height = whole_pixels(box.width), whole_pixels(box.height)
    exact = (box.width - width < WHOLE_PIXEL_ULPS * np.spacing(float(width))
             and box.height - height < WHOLE_PIXEL_ULPS * np.spacing(float(height)))
    if picture_size(figure.canvas) != (width, height) or not exact:
        figure.set_size_inches(inches_for(width, figure.dpi), inches_for(height, figure.dpi),
                               forward=False)
    return width, height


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
        something else (and ``on_pointer_moved()``, if given, whenever it
        moves over the image, also while dragging).  *context* is ``"side"`` or ``"corner"`` (a handle
        of the region), ``"edge"`` (its outline elsewhere), ``"line_end"``,
        ``"line"``, ``"image"`` (anywhere else over the canvas) or ``None``
        (pointer outside, or no image).  With *drag_hints*, also what a drag
        is when it starts: ``"drawing"`` (a new region or a corner: Shift
        makes a square), ``"resizing"`` (a side), ``"drawing_line"`` (a new
        line or an end of it: Shift keeps it horizontal or vertical) or
        ``"dragging"`` (anything else).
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

    The following options adapt the panel to other uses than the main
    window's (the calibration dialog, :mod:`gui_calibration`):

    regions, lines : bool
        Whether a region and a line can be drawn at all.  (Without regions
        the region is neither shown nor hit; without lines the line.)
    line_buttons : tuple of int
        The buttons that draw a new line (default: the right one; Alt + left
        always does as well).
    margin : float
        Room left around the image, in logical pixels.
    interpolation : str, optional
        Matplotlib's interpolation for the image (default: Matplotlib's).
    roi_options, ruler_options : dict, optional
        Passed on to :class:`roi.RoiInteraction` and
        :class:`ruler.RulerInteraction`.
    drag_hints : bool
        Whether ``on_context_changed`` also tells what a drag is when it
        starts (see there), for a hint about the keys during the drag.
    on_scale_changed : callable, optional
        ``on_scale_changed(scale)`` is called after a drawing that shows the
        image at another scale than the one before (:meth:`screen_scale`;
        None without an image): another zoom, size of the canvas or screen.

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
                 on_context_changed=None, on_zoom=None, on_wheel=None, on_middle_click=None,
                 regions=True, lines=True, line_buttons=(3,), margin=0.0, interpolation=None,
                 roi_options=None, ruler_options=None, on_pointer_moved=None,
                 drag_hints=False, on_scale_changed=None):
        self.view = view
        self.regions, self.lines = bool(regions), bool(lines)
        self.line_buttons = tuple(line_buttons)
        self.margin = float(margin)
        self._interpolation_option = interpolation
        self._roi_options = dict(roi_options or {})
        self.drag_hints = bool(drag_hints)
        self._ruler_options = dict(ruler_options or {})
        self.on_roi_changed = on_roi_changed
        self.on_line_changed = on_line_changed
        self.on_context_changed = on_context_changed
        self.on_zoom = on_zoom
        self.on_wheel = on_wheel
        self.on_middle_click = on_middle_click
        self.on_pointer_moved = on_pointer_moved
        self.on_scale_changed = on_scale_changed
        self._scale = None                  # the scale last reported (on_scale_changed)
        self._overview = None               # (shape of the whole, view) (show_overview)
        self._wheel = 0.0                   # fraction of a wheel notch not yet reported
        self._context = None
        self.figure = Figure(facecolor=BACKGROUND)
        self.ax = self.figure.add_axes([0.0, 0.0, 1.0, 1.0])
        self.canvas = view.make_image_canvas(self.figure)
        self.interaction = None
        self.ruler = None
        self._image = None
        # The picture over a region (show_region_image), what it shows and where.
        self._region_image = self._region_data = self._region_rect = None
        self._region_marked = False         # the frame as the analyzed region's (mark_region)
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
        #: The part of the image in view, ``(x0, y0, x1, y1)``, or ``None``
        #: for all of it (see :meth:`set_view`).
        self.view_rect = None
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
        resized (:meth:`_start_preview`), with the real picture following
        :data:`SETTLE_MS` later unless another image has come by then.  This
        keeps a series of views (the mouse wheel) fluent.

        Parameters
        ----------
        gray : ndarray, shape (H, W)
            Grey levels of the cropped micrograph.
        limits : (float, float)
            Grey levels shown as black and as white.
        """
        height, width = gray.shape[:2]
        self.ax.clear()
        self._region_image = self._region_data = self._region_rect = None
        self._region_marked = False
        self.ax.set_axis_off()
        self._image = self.ax.imshow(gray, cmap="gray", vmin=limits[0], vmax=limits[1],
                                     extent=(0, width, height, 0), zorder=0)
        if self._interpolation_option is not None:
            self._image.set_interpolation(self._interpolation_option)
        self._interpolation = self._image.get_interpolation()
        self._shape, self._data, self._previewing = (height, width), gray, False
        self._settle_timer.stop()
        # The axes fill the canvas; the limits are fitted to its shape so
        # that the scale is the same in x and y (see _fit_view).
        self.ax.set_aspect("auto")
        self.view_rect = None
        self._whole_pixels()
        self._fit_view()
        if quick:
            self._start_preview()               # the same countdown as for resizing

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
        self.interaction = RoiInteraction(gray.shape[:2], **self._roi_options)
        self.ruler = ruler.RulerInteraction(gray.shape[:2], **self._ruler_options)
        self._gesture = self._button = None
        self._hot_roi = self._hot_line = False
        self._context = None
        self._background = None                 # the remembered picture is of the old image
        self._overlay_box = None
        self._place_overlay()
        self.canvas.draw_idle()

    def show_region_image(self, data, rect, limits):
        """Show *data*, an upright picture of a region as :func:`roi.extract`
        cuts it out (row 0 along the region's top side), over the image on the
        region *rect* (in the coordinates of the image shown, turned with it),
        in gray between the levels *limits*.  The same picture on
        the same region again only takes the new *limits*.  It goes with
        :meth:`hide_region_image` or another image (:meth:`show_image`)."""
        if self._image is None:
            return
        low, high = float(limits[0]), float(limits[1])
        if self._region_image is not None and data is self._region_data and \
                rect == self._region_rect:
            if tuple(self._region_image.get_clim()) != (low, high):
                self._region_image.set_clim(low, high)
                self._background = None
                self.canvas.draw_idle()
            return
        self.hide_region_image(redraw=False)
        rows, columns = data.shape
        # Picture coordinates (0 ... columns, 0 ... rows, the region's axes)
        # onto the region: x' = a x + c y + e, y' = b x + d y + f.
        (ux, uy), (vx, vy) = rect.axes()
        across, down = rect.width / float(columns), rect.height / float(rows)
        origin_x = rect.cx - 0.5 * (rect.width * ux + rect.height * vx)
        origin_y = rect.cy - 0.5 * (rect.width * uy + rect.height * vy)
        placed = Affine2D.from_values(ux * across, uy * across, vx * down, vy * down,
                                      origin_x, origin_y)
        # (An AxesImage of its own: imshow would change the aspect of the axes.)
        image = AxesImage(self.ax, cmap="gray", interpolation=self._interpolation,
                          extent=(0, columns, rows, 0), zorder=1)
        image.set_data(data)
        image.set_clim(low, high)
        image.set_transform(placed + self.ax.transData)
        self.ax.add_image(image)
        self._region_image, self._region_data, self._region_rect = image, data, rect.copy()
        if self._previewing:
            self._thin_region_image()
        self._background = None
        self.canvas.draw_idle()

    def hide_region_image(self, redraw=True):
        """Take away the picture of :meth:`show_region_image`, if any."""
        if self._region_image is None:
            return
        self._region_image.remove()
        self._region_image = self._region_data = self._region_rect = None
        if redraw:
            self._background = None
            self.canvas.draw_idle()

    def mark_region(self, marked):
        """Draw the region's frame at rest as the analyzed region's (bold, in
        :data:`REGION_IMAGE_COLOR`, without handles) or as usual."""
        marked = bool(marked)
        if marked != self._region_marked:
            self._region_marked = marked
            self._refresh()

    @property
    def region_marked(self):
        """Whether the region's frame is marked (:meth:`mark_region`)."""
        return self._region_marked

    @property
    def region_image_shown(self):
        """Whether a picture of :meth:`show_region_image` is shown."""
        return self._region_image is not None

    def _thin_region_image(self):
        """The picture of :meth:`show_region_image`, if large, thinned out as
        the image is while it is previewed (see :meth:`_start_preview`)."""
        data = self._region_data
        if self._region_image is not None and data.size > LARGE_PIXELS:
            step = int(math.ceil(math.sqrt(data.size / float(PREVIEW_PIXELS))))
            self._region_image.set_data(data[::step, ::step])
            self._region_image.set_interpolation("nearest")

    def show_overview(self, shape, view):
        """Show where the image displayed lies in a larger one, at the top
        left of the image (see :data:`OVERVIEW_SIZE`): the whole as a
        rectangle with the proportions of *shape* (height, width), and in it
        the rectangle *view* (a :class:`roi.RotatedRect` in the whole's
        pixels, turned if the view is) that the image displayed shows.
        None: no overview (all of it is displayed).  The outlines of the
        region and of the line are drawn over it."""
        self._overview = None if view is None else (tuple(shape), view.copy())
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
        self._update_hover()                # the frame may have left the pointer
        return rect

    def set_roi(self, rect):
        """Select a given region (made to fit the image)."""
        if self.interaction is None:
            return None
        rect = self.interaction.set_roi(rect)
        self._refresh()
        self._update_hover()                # the frame may have left the pointer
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
        self._region_image = self._region_data = self._region_rect = None
        self._region_marked = False
        self._overlay = []
        self._background = None
        self._overlay_box = None
        self._gesture = self._button = None
        self._hot_roi = self._hot_line = False
        self._shape = self._data = self._interpolation = None
        self._previewing = False
        self.view_rect = None
        self._context = None
        self._show_hint(text)
        self.canvas.draw()

    def _fit_view(self):
        """Set the view limits so that the image is as large as possible:
        centred, (nearly) equal scale in x and y, touching the canvas on two
        opposite sides (on all four if the shapes agree; within the margin,
        if there is one).

        The image covers a whole number of screen pixels each way and starts
        on a pixel boundary, so that none of its edges falls between screen
        pixels (where Matplotlib would blend its first or last row with the
        surround, and a frame on that edge would miss it).  For that, x and
        y may differ in scale by less than a screen pixel over the image."""
        if self._shape is None:
            return
        x0, y0, x1, y1 = self.visible_rect()
        width, height = x1 - x0, y1 - y0
        box = self.figure.bbox
        # (Whole pixels, see _whole_pixels.)
        canvas_width, canvas_height = whole_pixels(box.width), whole_pixels(box.height)
        if canvas_width <= 0 or canvas_height <= 0:
            return
        room = 2.0 * self.margin * self._device_ratio()
        if canvas_width <= room or canvas_height <= room:
            return
        # Image pixels per screen pixel, and the image's size on the screen
        # in whole pixels (never more than there is room for).
        scale = max(width / (canvas_width - room), height / (canvas_height - room))
        across = max(1, min(int(round(width / scale)), int(canvas_width - room)))
        down = max(1, min(int(round(height / scale)), int(canvas_height - room)))
        # (A hair less than whole pixels: Matplotlib paints a size rounded
        # up, and 902.0000000001 would come out as 903.)
        scale_x, scale_y = width / (across - 1e-6), height / (down - 1e-6)
        left = (canvas_width - across) // 2               # screen pixels before the image
        below = (canvas_height - down) // 2               # ... and under it (y up)
        self.ax.set_xlim(x0 - left * scale_x, x0 + (box.width - left) * scale_x)
        self.ax.set_ylim(y1 + below * scale_y, y1 - (box.height - below) * scale_y)

    # ------------------------------------------------------------------
    # A view of a part of the image
    # ------------------------------------------------------------------
    def visible_rect(self):
        """``(x0, y0, x1, y1)`` of what is in view: :attr:`view_rect`, or the
        whole image."""
        if self.view_rect is not None:
            return self.view_rect
        height, width = self._shape
        return 0.0, 0.0, float(width), float(height)

    def set_view(self, rect):
        """Show only the part ``(x0, y0, x1, y1)`` of the image (``None``: all
        of it), as large as the canvas allows; nothing of the image is shown
        around it.  What is drawn, moved or resized from now on stays inside
        it.  (The region and the line are left as they are: :meth:`zoom_view`
        keeps them in view.)"""
        if self._shape is None:
            return
        height, width = self._shape
        if rect is not None:
            x0, y0, x1, y1 = (float(value) for value in rect)
            rect = (max(0.0, x0), max(0.0, y0), min(float(width), x1), min(float(height), y1))
            if all(abs(a - b) < 1e-6 for a, b in zip(rect, (0.0, 0.0, width, height))):
                rect = None
        self.view_rect = rect
        x0, y0, x1, y1 = self.visible_rect()
        self._image.set_clip_path(Rectangle((x0, y0), x1 - x0, y1 - y0,
                                            transform=self.ax.transData))
        self.interaction.set_limits(self.view_rect)
        self.ruler.set_limits(self.view_rect)
        self._fit_view()
        self._background = None
        self._overlay_box = None
        self.canvas.draw_idle()

    def zoom_view(self, notches, x, y):
        """Zoom the view by whole wheel *notches* (positive: in) around a
        point that keeps its place on the canvas: by :data:`VIEW_ZOOM_FACTOR`
        per notch, between the whole image and :data:`MIN_VIEW_PIXELS` in the
        shorter direction.  The view keeps its proportions as long as it fits
        into the image.

        The point is :meth:`_zoom_anchor` of the pointer's image point
        ``(x, y)``.  What :meth:`_kept_in_view` names stays in view whole:
        zooming in stops where it would no longer fit, and the view is moved
        as far as needed to keep it (as it is to stay inside the image)."""
        if self._shape is None:
            return
        height, width = self._shape
        x0, y0, x1, y1 = self.visible_rect()
        factor = VIEW_ZOOM_FACTOR ** notches
        shorter = min(x1 - x0, y1 - y0)
        factor = min(factor, shorter / float(MIN_VIEW_PIXELS))
        kept = self._kept_in_view()
        for (low, high), size in zip(kept, (x1 - x0, y1 - y0)):
            if high - low > 1e-9:
                factor = min(factor, size / (high - low))
        if notches > 0:
            factor = max(factor, 1.0)       # (no zooming out on the way in)
        if factor <= 0 or factor == 1.0:
            return
        new_width = min(float(width), (x1 - x0) / factor)
        new_height = min(float(height), (y1 - y0) / factor)
        x, y = self._zoom_anchor(min(max(x, x0), x1), min(max(y, y0), y1))
        left = x - (x - x0) / (x1 - x0) * new_width
        top = y - (y - y0) / (y1 - y0) * new_height
        (kx0, kx1), (ky0, ky1) = kept
        left = min(max(left, kx1 - new_width), kx0)
        top = min(max(top, ky1 - new_height), ky0)
        left = min(max(left, 0.0), width - new_width)
        top = min(max(top, 0.0), height - new_height)
        self.set_view((left, top, left + new_width, top + new_height))
        # A series of notches stays fluent with a large image, as resizing does.
        self._start_preview()

    def _zoom_anchor(self, x, y):
        """The image point :meth:`zoom_view` zooms around, for the pointer at
        ``(x, y)`` (in view): the center of the line if there is one (the
        point of zooming in is to place its ends), else the pointer."""
        line = self.ruler.line if self.lines and self.ruler is not None else None
        if line is not None:
            return 0.5 * (line.x0 + line.x1), 0.5 * (line.y0 + line.y1)
        return x, y

    def _kept_in_view(self):
        """What :meth:`zoom_view` keeps in view: ``((x0, x1), (y0, y1))``,
        an empty range (``(inf, -inf)``) for a direction without anything to
        keep: the line, if there is one."""
        nothing = (float("inf"), float("-inf"))
        line = self.ruler.line if self.lines and self.ruler is not None else None
        if line is None:
            return nothing, nothing
        return ((min(line.x0, line.x1), max(line.x0, line.x1)),
                (min(line.y0, line.y1), max(line.y0, line.y1)))

    def gesture_limits(self, bounds=None):
        """What a gesture is kept inside, ``(x0, y0, x1, y1)``: the whole
        pixels in view (regions and lines snap to them, and must not snap out
        of it), widened to *bounds* (those of the region or line being moved
        or resized) should they reach out of it."""
        x0, y0, x1, y1 = self.visible_rect()
        if self.view_rect is not None:
            x0, y0 = math.ceil(x0 - 1e-6), math.ceil(y0 - 1e-6)
            x1, y1 = max(x0, math.floor(x1 + 1e-6)), max(y0, math.floor(y1 + 1e-6))
        if bounds is not None:
            bx0, by0, bx1, by1 = bounds
            x0, y0, x1, y1 = min(x0, bx0), min(y0, by0), max(x1, bx1), max(y1, by1)
        return x0, y0, x1, y1

    def _whole_pixels(self):
        """Make the picture as large as the canvas widget.

        The Qt canvas sets the figure size in inches from its size in pixels;
        converted back, 995 pixels may come out as 994.9999999999999, which
        Matplotlib cuts down to 994 when it allocates the picture.  The last
        column or row of the widget would then show nothing, and a frame
        drawn there would be missing.  The figure gets the size in inches
        that makes exactly 995 (see :func:`fit_to_whole_pixels`).

        (An earlier version did this with fixed tolerances::

            width, height = int(box.width + 1e-3), int(box.height + 1e-3)
            if abs(box.width - width) > 1e-6 or abs(box.height - height) > 1e-6:
                self.figure.set_size_inches((width + 1e-7) / dpi,
                                            (height + 1e-7) / dpi, forward=False)

        A size like 994.9999999999999, short by about 1e-13, passed the test
        as whole, and the picture lost its last column at some widths only,
        995 at 100 dpi for one.)

        At a scaling such as 125 % the widget's size in screen pixels need
        not be whole (633.75, say).  Matplotlib's Qt canvas shows only as many
        whole pixels of the picture as fit in it (633), from its first pixel,
        so the picture is made that large, truncated (the image is fitted to
        what is shown, and a frame on its last column is seen); a column or
        row the widget may have beyond it shows the canvas's background (see
        ``gui_qt._image_canvas``).
        """
        fit_to_whole_pixels(self.figure)

    def _on_resize(self, event):
        """The canvas changed its size: fit the image again, and show a large
        image in a cheap way until the size has settled."""
        # (Also before there is an image: the canvas usually has its final
        # size by the time the first one is opened.)
        self._whole_pixels()
        if self._image is None:
            return
        self._fit_view()
        self._start_preview()

    def _start_preview(self):
        """Show a large image (more than :data:`LARGE_PIXELS`) in a cheap way
        until the view has come to rest, :data:`SETTLE_MS` after the last
        change (a size, a wheel notch): only the part in view, thinned out
        to :data:`PREVIEW_PIXELS` at most, without smoothing (about 16 ms a
        drawing instead of 75 to 230 ms for a 4096 x 3072 image).  The part
        in view is taken, not the whole image thinned out, so that a view
        zoomed far in stays sharp (it may need no thinning at all).  Called
        again, it shows the new part and restarts the countdown."""
        if self._image is None or self._data is None or self._data.size <= LARGE_PIXELS:
            return
        height, width = self._shape
        (left, right), (bottom, top) = self.ax.get_xlim(), self.ax.get_ylim()
        x0 = max(0, int(math.floor(min(left, right))))
        x1 = min(width, int(math.ceil(max(left, right))))
        y0 = max(0, int(math.floor(min(top, bottom))))
        y1 = min(height, int(math.ceil(max(top, bottom))))
        if x1 <= x0 or y1 <= y0:
            return
        part = self._data[y0:y1, x0:x1]
        step = max(1, int(math.ceil(math.sqrt(part.size / float(PREVIEW_PIXELS)))))
        self._image.set_data(part[::step, ::step])
        # (Exactly over the part: the last thinned pixels stretch a little.)
        self._image.set_extent((x0, x1, y1, y0))
        self._image.set_interpolation("nearest")
        self._previewing = True
        self._thin_region_image()
        self._settle_timer.start()              # (re)start the countdown

    def _end_preview(self):
        """The view has settled: show the real picture again."""
        if self._previewing and self._image is not None:
            self._previewing = False
            height, width = self._shape
            self._image.set_data(self._data)
            self._image.set_extent((0, width, height, 0))
            self._image.set_interpolation(self._interpolation)
            if self._region_image is not None:
                self._region_image.set_data(self._region_data)
                self._region_image.set_interpolation(self._interpolation)
            self.canvas.draw_idle()

    def _place_overlay(self):
        """Put the outline artists where the region and the line are, in the
        style that fits their state."""
        style = self._style_outline
        # The analyzed region's frame at rest is bold and blue, as if hot
        # but without the handles and the mark.
        marked = self._region_marked and not self._hot_roi
        bold = self._hot_roi or marked
        border, color = style(self._roi_border, self._roi_outline, self._roi_handles,
                              self._roi_mark, bold)
        if marked:
            color = REGION_IMAGE_COLOR
            self._roi_handles.set_visible(False)
            self._roi_mark.set_visible(False)
        self._roi_border.set_edgecolor(border)
        self._roi_outline.set_edgecolor(color)
        corners = self._frame(self.interaction.current, bold)    # nw, ne, se, sw
        self._roi_border.set_xy(corners)
        self._roi_outline.set_xy(corners)
        # Handles sit on the frame as drawn: its corners and the middles of
        # its sides; the middle of the top side is the white one.
        middles = 0.5 * (corners + np.roll(corners, -1, axis=0))    # n, e, s, w
        points = np.vstack([corners, middles])
        self._roi_handles.set_data(points[:, 0], points[:, 1])
        self._roi_mark.set_data([middles[0, 0]], [middles[0, 1]])
        # (The frame itself is shown again for a region that has an inside
        # again; the handles and the mark follow the hot state above.)
        shown = self._region_shown()
        for artist in (self._roi_border, self._roi_outline):
            artist.set_visible(shown)
        if not shown:
            for artist in (self._roi_handles, self._roi_mark):
                artist.set_visible(False)

        border, color = style(self._line_border, self._line_outline, self._line_handles,
                              self._line_mark, self._hot_line)
        self._line_border.set_color(border)
        self._line_outline.set_color(color)
        line = self.ruler.current
        xs, ys = ([line.x0, line.x1], [line.y0, line.y1]) if line is not None else ([], [])
        for artist in (self._line_border, self._line_outline, self._line_handles):
            artist.set_data(xs, ys)
        self._line_mark.set_data(xs[:1], ys[:1])

    def _style_outline(self, border, outline, handles, mark, hot):
        """Give a pair of outline artists (a border and the line on it) the
        quiet or the hot style, and show or hide their handles and mark
        (either may be ``None``).  Returns the colors ``(border, line)``."""
        # The width of the quiet line in points (Matplotlib's unit for line
        # widths): figure.dpi already includes the screen's scaling, so
        # 72 / dpi points are one screen pixel.
        unit = self._line_unit() * 72.0 / self.figure.dpi
        if mark is not None:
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
        if handles is not None:
            handles.set_visible(hot)
        return (HOT_BORDER, HOT_COLOR) if hot else (QUIET_BORDER, QUIET_COLOR)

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
        """After every full redraw: report a new scale, add the overview,
        remember the picture, then add the outlines."""
        scale = self.screen_scale()
        if scale != self._scale:
            self._scale = scale
            if self.on_scale_changed is not None:
                self.on_scale_changed(scale)
        self._draw_overview()
        if not self._overlay:
            return
        self._background = self.canvas.copy_from_bbox(self.figure.bbox)
        # The frame is aligned to screen pixels, so it depends on the size of
        # the canvas, which may just have changed.
        self._place_overlay()
        for artist in self._overlay:
            self.ax.draw_artist(artist)
        self._overlay_box = self._outline_box()

    def _draw_overview(self):
        """Draw the overview (:meth:`show_overview`) on the picture just
        drawn, in screen pixels: the whole on whole pixels from the painted
        corner of the image, its border inside it."""
        if self._overview is None or self._image is None:
            return
        (height, width), view = self._overview
        ratio = self._device_ratio()
        unit = self._line_unit()
        size = OVERVIEW_SIZE * ratio / float(max(height, width))
        across, down = max(1.0, round(width * size)), max(1.0, round(height * size))
        low, high, painted_low, painted_high = self._painted_image()
        margin = round(OVERVIEW_MARGIN * ratio)
        left, top = painted_low[0] + margin, painted_high[1] - margin     # (y up)
        inset = 0.5 * unit if OVERVIEW_BORDER_ALPHA else 0.0
        whole = [(left + inset, top - inset), (left + across - inset, top - inset),
                 (left + across - inset, top - down + inset), (left + inset, top - down + inset)]
        shown = [(left + x * across / width, top - y * down / height) for x, y in view.corners()]
        for outline, color in ((whole, OVERVIEW_COLOR), (shown, HOT_COLOR)):
            patch = Polygon(outline, closed=True, facecolor=to_rgba(color, OVERVIEW_FILL_ALPHA),
                            edgecolor=to_rgba(color, OVERVIEW_BORDER_ALPHA),
                            linewidth=unit * 72.0 / self.figure.dpi if OVERVIEW_BORDER_ALPHA else 0)
            patch.set_transform(IdentityTransform())
            patch.set_figure(self.figure)
            self.figure.draw_artist(patch)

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
        points = [self._roi_border.get_xy()] if self._region_shown() else []
        line = self._line_border.get_xydata()
        if len(line):
            points.append(line)
        points.extend(self._extra_outline_points())
        if not points:
            return None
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

    def screen_scale(self):
        """Logical screen pixels per pixel of the image as it is shown now;
        None without an image."""
        if self._image is None:
            return None
        return 1.0 / (self._image_per_screen() * self._device_ratio())

    def _image_per_screen(self):
        """Image pixels per screen pixel, as the image is shown now."""
        origin, unit = self.ax.transData.transform([(0.0, 0.0), (1.0, 0.0)])
        scale = abs(unit[0] - origin[0])
        return 1.0 / scale if scale > 0 else 1.0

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
            elif action in ("create", None):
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
        part = self.ruler.part_at(x, y, tolerance) if self.lines else None
        if self._region_shown():
            action, handle = self.interaction.action_at(x, y, self._shift, tolerance)
        else:                               # nothing to grab: a press draws a new one
            action, handle = ("create" if self.regions else None), None
        on_handle = handle is not None and handle != EDGE
        return part in ruler.ENDS or (part == "body" and not on_handle), part, action, handle

    def _region_shown(self):
        """Whether there is a region to draw and to grab: regions are on, and
        the region has an inside (the calibration dialog has empty ones)."""
        region = self.interaction.current if self.interaction is not None else None
        return self.regions and region is not None and min(region.width, region.height) >= 0.5

    def _extra_outline_points(self):
        """Image points of further outline artists a subclass draws (arrays
        of shape (n, 2)), so that :meth:`_outline_box` covers them too."""
        return []

    def _limit_region(self, x, y, action):
        """Called just before a gesture of the region starts at the image
        point ``(x, y)`` (*action* as from :meth:`roi.RoiInteraction.action_at`),
        to set ``interaction.limits``: :meth:`gesture_limits` (the whole
        image without a view of a part)."""
        bounds = None if action == "create" else self.interaction.roi.bounds()
        self.interaction.set_limits(self.gesture_limits(bounds))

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
        line_button = self.lines and (event.button in self.line_buttons or (
            event.button == 1 and self.view.alt_pressed(event)))
        if line_button or on_line:
            # Right button: a new line (or the old one, or an end of it).
            # Left button on the line: move it, or the end that is there.
            line = self.ruler.line
            moving = line is not None and self.ruler.part_at(x, y, tolerance) is not None
            self.ruler.set_limits(self.gesture_limits(
                (min(line.x0, line.x1), min(line.y0, line.y1), max(line.x0, line.x1),
                 max(line.y0, line.y1)) if moving else None))
            mode = self.ruler.press(x, y, tolerance, new=line_button)
            if mode is None:
                return
            self._gesture = "ruler"
            # Shift keeps a new line or a moved end horizontal or vertical.
            self._drag_context("drawing_line" if mode in ("create", "move") else "dragging")
        elif self.regions:
            self._limit_region(x, y, self.interaction.action_at(x, y, self._shift, tolerance)[0])
            mode = self.interaction.press(x, y, self._shift, tolerance)
            self._gesture = "roi"
            # Shift makes a square of a new region or a dragged corner (a
            # side's Shift was taken at the press); Ctrl on release snaps
            # a new or resized one.
            if mode == "create" or (mode == "resize" and handle in CORNERS):
                self._drag_context("drawing")
            else:
                self._drag_context("resizing" if mode == "resize" else "dragging")
        else:
            return
        self._button = event.button
        # No highlight while dragging: the bold line would hide the image
        # just where the user is aiming.
        self._hot_roi = self._hot_line = False
        self._refresh()

    def _drag_context(self, context):
        """Report what the keys do during the drag that starts (drag_hints);
        the hover context is reported again once it ends (_update_hover)."""
        if self.drag_hints and context != self._context:
            self._context = context
            if self.on_context_changed is not None:
                self.on_context_changed(context)

    def _on_motion(self, event):
        if self.interaction is None:
            return
        if self.on_pointer_moved is not None:
            self.on_pointer_moved()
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
            # Ctrl held as the button goes up: a good size, if the
            # interaction allows it (roi_options ``snap``).
            self.interaction.release(x, y, self._shift, snap=self.view.ctrl_pressed(event))
        else:
            self.ruler.release(x, y, self._shift)
        self._hot_roi = self._hot_line = False
        self._refresh()
        self._update_hover()
        if gesture == "roi":
            self._notify_roi(final=True)
        else:
            self._notify_line(final=True)

    def cancel_gesture(self):
        """Cancel the gesture in progress (as Esc does), keeping what was
        there before it.  True if there was one.  (Also for a view whose
        canvas does not take the keyboard focus, which passes Esc on.)"""
        if self.interaction is None or self._gesture is None:
            return False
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
        return True

    def _on_key(self, event):
        """Shift changes what a click on a side would do and constrains what
        is being dragged (square region, horizontal or vertical line); Esc
        cancels the gesture in progress."""
        if self.interaction is None:
            return
        key = event.key or ""
        if key == "escape" and self.cancel_gesture():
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
