# -*- coding: utf-8 -*-
"""The region of interest: a rectangle that can be resized and rotated.

This module is free of any GUI code.  It contains

:class:`RotatedRect`
    the geometry of the region;
:func:`hit_test`
    which part of the outline (a corner or side handle, the rest of the
    outline, or nothing) is near a point;
:class:`RoiInteraction`
    the complete mouse logic.  A view feeds it pointer positions *in image
    coordinates* together with the state of the Shift key, and draws whatever
    rectangle comes back.  All toolkits can therefore share one behaviour;
:func:`extract`
    the pixels of the region as an upright array, ready for the FFT.

Gestures
--------
=================================  ===========================================
drag on the image                  draw a new upright rectangle
... with Shift held                constrain it to a square
drag a corner handle               resize; the opposite corner stays put
... with Shift held                constrain it to a square
drag a side handle                 move that side; the opposite side stays put
Shift + drag a side handle         rotate about the centre
drag the outline elsewhere         move the region (within the image)
Ctrl held on releasing the button  a new or resized region takes a good size
=================================  ===========================================

Where the interaction allows it (``snap=True``), a new or resized region
that is let go with Ctrl held (:meth:`RoiInteraction.release` with
``snap``) takes for its width and its height the lengths :func:`good_length`
gives, which the analysis transforms fast, as far as the dragged sides go:
the opposite sides stay put.  The drag itself follows the pointer exactly;
only the end snaps.

The handles are the corners and the middles of the sides; only they resize
or rotate the region.  The rest of the outline moves it as a whole.

Shift therefore means one thing wherever a corner is dragged, whether a new
region is drawn or an existing one resized: *make it a square*.  The square
takes the larger of the two extents of the pointer from the fixed corner, so
the dragged corner stays under the pointer in that direction.

Turning a rectangle into a square necessarily changes its shape at once.  To
keep that from being a surprise, nothing happens when the button merely goes
down, and the constraint follows the Shift key *continuously*: pressing Shift
during a drag snaps the region to a square under the pointer, releasing it
gives the free rectangle back.  The effect of the key is thus always visible
and reversible before the button is released.  For a side, Shift selects a
different gesture (rotation instead of resizing), which is decided when the
button goes down.

The region is kept inside the image at all times, because the analysis needs
real data for every pixel of it: a new rectangle is clamped to the image,
resizing and moving stop where the rectangle would leave it, and a rotating rectangle
shrinks about its centre just enough to stay inside (it regains its size when
turned back).

See :mod:`geometry` for the coordinate convention.  Angles are in
degrees and measured from the image x axis towards the y axis; since y points
down, a positive angle looks **clockwise** on screen.  They are kept in
``(-180, 180]``: a region remembers which side is its top (the ``"n"`` side),
which a view should mark, so that a quarter turn is not confused with
exchanging width and height.
"""

import math

import numpy as np
from scipy import ndimage

__all__ = ["RotatedRect", "HANDLES", "CORNERS", "SIDES", "EDGE", "hit_test",
           "resize_direction", "RoiInteraction", "extract", "good_length"]

#: Handles: corners and sides, named like compass points for an upright
#: rectangle (north is up).  Value: the sign of the handle along the width
#: axis and along the height axis (0 = not on that axis).
HANDLES = {
    "nw": (-1, -1), "ne": (1, -1), "se": (1, 1), "sw": (-1, 1),
    "n": (0, -1), "e": (1, 0), "s": (0, 1), "w": (-1, 0),
}
CORNERS = ("nw", "ne", "se", "sw")
SIDES = ("n", "e", "s", "w")
#: What :func:`hit_test` returns for the outline away from the handles.
EDGE = "edge"

#: Rotation snaps to the image axes within this many degrees.
SNAP_DEGREES = 0.5
#: The pointer must move farther than this fraction of the pick radius before
#: a press becomes a drag.
CLICK_FRACTION = 0.3
_EPS = 1e-6
#: The prime factors of the lengths a region snaps to (good_length).
SMALL_FACTORS = (2, 3, 5)


def _neighbors(low, high):
    """The longest length with no prime factor but SMALL_FACTORS that is at
    most the whole number *low*, and the shortest that is at least *high*
    (``1 <= low <= high <= low + 1``).  Each such length is an odd part
    ``3**i * 5**j`` times a power of two: for every odd part, the largest
    multiple of it by a power of two up to *low* follows from bit lengths,
    and twice that is the next above."""
    below, above = 1, 2 * high              # a power of two lies within a factor of two
    fives = 1
    while fives < 2 * high:
        odd = fives
        while odd < 2 * high:
            if odd <= low:
                lower = odd << ((low // odd).bit_length() - 1)
                below = max(below, lower)
                above = min(above, lower if lower >= high else 2 * lower)
            else:
                above = min(above, odd)
            odd *= 3
        fives *= 5
    return below, above


def good_length(length, longest=None):
    """The length a region snaps to from *length* (at least 1; see
    :meth:`RoiInteraction.release`): the nearest with no prime factor but
    SMALL_FACTORS (the shorter of two as near), for which the Fourier
    transforms of the analysis are fast.  Normalized by N log N, such
    lengths take about as long as a power of two, which would be no
    better; one with a large prime factor (2762 = 2 x 1381) takes several
    times as long.  They lie at most a few percent apart.

    Not longer than *longest*, if given: then the shorter one if the
    longer one would be nearer but is too long, or if *length* itself is
    too long, the longest one up to *longest*."""
    length = max(float(length), 1.0)
    if longest is not None and longest < length - _EPS:
        whole = max(int(math.floor(longest + _EPS)), 1)
        return _neighbors(whole, whole)[0]
    shorter, longer = _neighbors(int(math.floor(length + _EPS)), int(math.ceil(length - _EPS)))
    too_long = longest is not None and longer > longest + _EPS
    if longer - length < length - shorter and not too_long:
        return longer
    return shorter


class RotatedRect(object):
    """A rectangle given by centre, size and rotation.

    Parameters
    ----------
    cx, cy : float
        Centre in image coordinates.
    width, height : float
        Extent along the rectangle's own axes, in pixels.
    angle : float
        Rotation in degrees (positive = clockwise on screen).
    """

    __slots__ = ("cx", "cy", "width", "height", "angle")

    def __init__(self, cx, cy, width, height, angle=0.0):
        self.cx = float(cx)
        self.cy = float(cy)
        self.width = float(width)
        self.height = float(height)
        self.angle = float(angle)

    # -- construction ------------------------------------------------------
    @classmethod
    def from_bounds(cls, x0, y0, x1, y1):
        """Upright rectangle covering ``[x0, x1] x [y0, y1]``."""
        return cls(0.5 * (x0 + x1), 0.5 * (y0 + y1), abs(x1 - x0), abs(y1 - y0), 0.0)

    @classmethod
    def full(cls, shape):
        """Upright rectangle covering an image of ``(height, width)``."""
        return cls.from_bounds(0, 0, shape[1], shape[0])

    def copy(self):
        return RotatedRect(self.cx, self.cy, self.width, self.height, self.angle)

    # -- geometry ----------------------------------------------------------
    @property
    def is_upright(self):
        """True if the rectangle is not rotated at all (angle zero)."""
        return abs(self.angle) < 1e-9

    def axes(self):
        """Unit vectors of the width axis and of the height axis."""
        theta = math.radians(self.angle)
        cos, sin = math.cos(theta), math.sin(theta)
        return (cos, sin), (-sin, cos)

    def to_local(self, x, y):
        """Coordinates of an image point along the rectangle's axes, from its centre."""
        (ux, uy), (vx, vy) = self.axes()
        dx, dy = x - self.cx, y - self.cy
        return dx * ux + dy * uy, dx * vx + dy * vy

    def from_local(self, a, b):
        """Inverse of :meth:`to_local`."""
        (ux, uy), (vx, vy) = self.axes()
        return self.cx + a * ux + b * vx, self.cy + a * uy + b * vy

    def handle_point(self, name):
        """Image coordinates of a corner or of the middle of a side."""
        sign_a, sign_b = HANDLES[name]
        return self.from_local(0.5 * sign_a * self.width, 0.5 * sign_b * self.height)

    def corners(self):
        """The four corners as an array of shape (4, 2), in the order
        nw, ne, se, sw (clockwise on screen for an upright rectangle)."""
        return np.array([self.handle_point(name) for name in CORNERS])

    def bounds(self):
        """Axis-aligned bounding box ``(x0, y0, x1, y1)``."""
        points = self.corners()
        return (points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max())

    def inside(self, shape, tolerance=_EPS):
        """True if the whole rectangle lies within an image of ``(height, width)``."""
        x0, y0, x1, y1 = self.bounds()
        return (x0 >= -tolerance and y0 >= -tolerance and
                x1 <= shape[1] + tolerance and y1 <= shape[0] + tolerance)

    def contains(self, x, y):
        a, b = self.to_local(x, y)
        return abs(a) <= 0.5 * self.width and abs(b) <= 0.5 * self.height

    # -- canonical forms ---------------------------------------------------
    def normalized(self):
        """The same rectangle with the angle wrapped into ``(-180, 180]``.

        Width, height and orientation are kept: the rectangle remembers which
        of its sides is the top (the ``"n"`` side), so a region turned by 90
        degrees is *not* the same as one with width and height exchanged.
        """
        angle = (self.angle + 180.0) % 360.0 - 180.0
        if angle == -180.0:
            angle = 180.0
        return RotatedRect(self.cx, self.cy, self.width, self.height, angle)

    @property
    def quarter_turns(self):
        """Number of quarter turns (clockwise on screen) if the sides are
        parallel to the image axes, else ``None``."""
        turns = self.angle / 90.0
        return int(round(turns)) if abs(turns - round(turns)) < 1e-9 else None

    def pixel_bounds(self):
        """Integer bounds ``(x0, y0, x1, y1)`` of the bounding box."""
        x0, y0, x1, y1 = self.bounds()
        return int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))

    def snapped(self, shape):
        """Rectangles with sides parallel to the image axes are aligned to
        whole pixels (inside *shape*), so that they correspond exactly to an
        array slice; others are returned unchanged."""
        turns = self.quarter_turns
        if turns is None:
            return self.copy()
        x0, y0, x1, y1 = self.pixel_bounds()
        x0, x1 = max(0, x0), min(int(shape[1]), x1)
        y0, y1 = max(0, y0), min(int(shape[0]), y1)
        across, down = float(max(x1, x0) - x0), float(max(y1, y0) - y0)
        if turns % 2:                           # lying on its side: width runs down the image
            across, down = down, across
        return RotatedRect(0.5 * (x0 + max(x1, x0)), 0.5 * (y0 + max(y1, y0)), across, down,
                           self.angle)

    def within(self, outer, shape=None):
        """This rectangle expressed in the coordinates of *outer*'s image.

        ``self`` is given in the coordinates of the upright array that
        :func:`extract` cuts out for *outer* (a zoomed view); the result is
        the same region in the coordinates *outer* itself is given in.  Zoomed
        views can thus be nested without resampling the image more than once.

        Parameters
        ----------
        outer : RotatedRect
        shape : (int, int), optional
            ``(height, width)`` of the array extracted for *outer*; by default
            its size rounded to whole pixels.
        """
        rows, columns = shape if shape is not None else (round(outer.height), round(outer.width))
        cx, cy = outer.from_local(self.cx - 0.5 * columns, self.cy - 0.5 * rows)
        return RotatedRect(cx, cy, self.width, self.height, outer.angle + self.angle).normalized()

    def relative_to(self, outer, shape=None):
        """The inverse of :meth:`within`: this rectangle, given in the
        coordinates *outer* is given in, expressed in the coordinates of the
        upright array that :func:`extract` cuts out for *outer*.  The result
        may reach outside that array.
        """
        rows, columns = shape if shape is not None else (round(outer.height), round(outer.width))
        a, b = outer.to_local(self.cx, self.cy)
        return RotatedRect(a + 0.5 * columns, b + 0.5 * rows, self.width, self.height,
                           self.angle - outer.angle).normalized()

    def fitted(self, shape):
        """The rectangle made to fit an image of ``(height, width)``: shrunk
        about its centre if it reaches outside, and aligned to whole pixels
        if its sides are parallel to the image axes."""
        return _shrink_to_fit(self, shape).normalized().snapped(shape)

    def __eq__(self, other):
        return (isinstance(other, RotatedRect) and
                all(abs(getattr(self, k) - getattr(other, k)) < 1e-9 for k in self.__slots__))

    def __ne__(self, other):
        return not self == other

    __hash__ = None

    def __repr__(self):
        return "RotatedRect(center=(%.2f, %.2f), %.2f x %.2f, angle=%.2f)" % (
            self.cx, self.cy, self.width, self.height, self.angle)


# ---------------------------------------------------------------------------
# Hit testing
# ---------------------------------------------------------------------------
def _segment_distance(px, py, ax, ay, bx, by):
    """Distance from point p to the segment a-b."""
    dx, dy = bx - ax, by - ay
    length2 = dx * dx + dy * dy
    if length2 <= 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def hit_test(rect, x, y, tolerance):
    """Which part of the outline of *rect* is within *tolerance* of the
    point ``(x, y)``?

    Parameters
    ----------
    rect : RotatedRect
    x, y : float
        Image coordinates.
    tolerance : float
        Pick radius in image pixels (the view converts from screen pixels).

    Returns
    -------
    str or None
        A corner name if the point is near a corner, else a side name if it
        is near the middle of that side (the handles), else :data:`EDGE` if
        it is near the outline elsewhere, else ``None``.  Corners take
        precedence over sides.
    """
    points = dict((name, rect.handle_point(name)) for name in HANDLES)
    for group in (CORNERS, SIDES):
        best, best_distance = None, tolerance
        for name in group:
            distance = math.hypot(x - points[name][0], y - points[name][1])
            if distance <= best_distance:
                best, best_distance = name, distance
        if best is not None:
            return best
    ends = {"n": ("nw", "ne"), "e": ("ne", "se"), "s": ("se", "sw"), "w": ("sw", "nw")}
    for name in SIDES:
        (ax, ay), (bx, by) = points[ends[name][0]], points[ends[name][1]]
        if _segment_distance(x, y, ax, ay, bx, by) <= tolerance:
            return EDGE
    return None


def resize_direction(rect, handle):
    """Screen direction in which dragging *handle* resizes the rectangle.

    Returns one of ``"ew"``, ``"ns"``, ``"nwse"``, ``"nesw"``: the orientation
    of the double-headed arrow cursor that fits the handle best, taking the
    rotation of the rectangle into account.
    """
    sign_a, sign_b = HANDLES[handle]            # (not for EDGE)
    (ux, uy), (vx, vy) = rect.axes()
    dx, dy = sign_a * ux + sign_b * vx, sign_a * uy + sign_b * vy
    octant = int(round(math.degrees(math.atan2(dy, dx)) / 45.0)) % 4
    return ("ew", "nwse", "ns", "nesw")[octant]


# ---------------------------------------------------------------------------
# Keeping a rectangle inside the image
# ---------------------------------------------------------------------------
def _allowed_fraction(start, end, shape, limits=None):
    """Largest ``t`` in [0, 1] such that points moving linearly from *start*
    to *end* (arrays of shape (n, 2)) all stay inside the image, or inside
    *limits* ``(x0, y0, x1, y1)`` if given."""
    x0, y0, x1, y1 = limits if limits is not None else (0.0, 0.0, shape[1], shape[0])
    limit = 1.0
    for axis, lower, upper in ((0, float(x0), float(x1)), (1, float(y0), float(y1))):
        p0, p1 = start[:, axis], end[:, axis]
        for bound, outside in ((upper, p1 > upper + _EPS), (lower, p1 < lower - _EPS)):
            if outside.any():
                step = (p1 - p0)[outside]
                room = (bound - p0)[outside]
                limit = min(limit, float(np.min(np.where(np.abs(step) > 1e-12,
                                                         room / step, 1.0))))
    return max(0.0, min(1.0, limit))


def _shrink_to_fit(rect, shape):
    """Scale *rect* about its centre by the largest factor <= 1 that fits."""
    centre = np.array([[rect.cx, rect.cy]] * 4)
    factor = _allowed_fraction(centre, rect.corners(), shape)
    if factor >= 1.0:
        return rect
    factor *= 1.0 - 1e-9                        # stay clear of the border by rounding errors
    return RotatedRect(rect.cx, rect.cy, rect.width * factor, rect.height * factor, rect.angle)


# ---------------------------------------------------------------------------
# Interaction
# ---------------------------------------------------------------------------
class RoiInteraction(object):
    """Mouse logic of the region of interest, independent of any toolkit.

    Parameters
    ----------
    shape : (int, int)
        ``(height, width)`` of the displayed (cropped) image.
    roi : RotatedRect, optional
        Initial region; the whole image by default.
    min_size : float
        A gesture that ends with a region smaller than this (in either
        direction) is discarded and the previous region is kept.
    rotation : bool
        Whether Shift + drag of a side handle rotates the region (otherwise
        it resizes, as without Shift).
    square : bool
        Whether Shift constrains a new or resized region to a square.
    snap : bool
        Whether a new or resized region may be let go at a good size
        (``snap`` of :meth:`release`; see the module's notes).

    Attributes
    ----------
    roi : RotatedRect
        The committed region.
    limits : (float, float, float, float)
        ``(x0, y0, x1, y1)``: what a gesture keeps the region inside.  The
        whole image unless changed (:meth:`set_limits`); a view may narrow
        it before a gesture begins.
    preview : RotatedRect or None
        The region being dragged, or ``None`` when no gesture is active.
    mode : str or None
        ``"create"``, ``"resize"``, ``"rotate"`` or ``"translate"`` during a gesture.

    Notes
    -----
    A gesture only takes effect once the pointer has left a small circle
    around the point where the button went down (:data:`CLICK_FRACTION` of
    the pick radius).  A click, with or without Shift, therefore never changes
    the selection.
    """

    def __init__(self, shape, roi=None, min_size=8.0, rotation=True, square=True, snap=False):
        self.shape = (int(shape[0]), int(shape[1]))
        self.min_size = float(min_size)
        self.rotation = bool(rotation)
        self.square = bool(square)
        self.snap = bool(snap)
        self.limits = (0.0, 0.0, float(self.shape[1]), float(self.shape[0]))
        self.roi = roi.copy() if roi is not None else RotatedRect.full(self.shape)
        self.preview = None
        self.mode = None
        self._handle = None
        self._start = None                      # region when the gesture began
        self._anchor = None                     # gesture-specific reference data
        self._pressed = None                    # where the button went down
        self._click_radius = 0.0
        self._moved = False                     # has the pointer left the click circle?

    # -- queries -----------------------------------------------------------
    @property
    def active(self):
        """True while a mouse button is held down in a gesture."""
        return self.mode is not None

    @property
    def current(self):
        """The region to draw: the preview during a gesture, else the committed one."""
        return self.preview if self.preview is not None else self.roi

    def action_at(self, x, y, shift, tolerance):
        """What pressing the mouse button at ``(x, y)`` would start.

        Returns
        -------
        (str, str or None)
            ``("create", None)`` away from the outline, ``("translate", EDGE)`` on
            the outline away from the handles, ``("rotate", side)`` on a side
            handle with Shift held, and ``("resize", handle)`` on the other
            handles.  (On a corner Shift does not change the gesture; it
            constrains the resize to a square while it is held.)
        """
        if min(self.roi.width, self.roi.height) < 0.5:
            return "create", None               # an empty region has nothing to grab
        handle = hit_test(self.roi, x, y, tolerance)
        if handle is None:
            return "create", None
        if handle == EDGE:
            return "translate", handle
        rotate = shift and self.rotation and handle in SIDES
        return ("rotate" if rotate else "resize"), handle

    def set_limits(self, limits=None):
        """Keep the gestures inside ``(x0, y0, x1, y1)`` from now on, or
        inside the whole image (``None``).  A region that is already there
        stays as it is."""
        if limits is None:
            limits = (0.0, 0.0, self.shape[1], self.shape[0])
        self.limits = tuple(float(value) for value in limits)

    # -- programmatic changes ---------------------------------------------
    def reset(self):
        """Select the whole image."""
        self.cancel()
        self.roi = RotatedRect.full(self.shape)
        return self.roi

    def set_roi(self, rect):
        """Replace the region (shrunk to fit the image if necessary)."""
        self.cancel()
        self.roi = rect.fitted(self.shape)
        return self.roi

    # -- gesture -----------------------------------------------------------
    def press(self, x, y, shift, tolerance):
        """Mouse button down.  Returns the mode of the gesture that starts."""
        mode, handle = self.action_at(x, y, shift, tolerance)
        self.mode, self._handle, self._start = mode, handle, self.roi.copy()
        self._pressed, self._click_radius, self._moved = (x, y), CLICK_FRACTION * tolerance, False
        if mode == "create":
            self._anchor = self._clamp(x, y)
        elif mode == "resize":
            # Remember where inside the handle it was grabbed, so that the
            # outline does not jump to the pointer.
            hx, hy = self.roi.handle_point(handle)
            self._anchor = (hx - x, hy - y)
        elif mode == "translate":
            self._anchor = (x, y)
        else:                                   # rotate
            self._anchor = math.atan2(y - self.roi.cy, x - self.roi.cx)
        self.preview = self.roi.copy()
        return mode

    def drag(self, x, y, shift, snap=False):
        """Mouse moved with the button down.  Returns the preview region,
        a new or resized one at a good size with *snap* (see :meth:`release`)."""
        if self.mode is None:
            return self.roi
        if not self._moved:
            if math.hypot(x - self._pressed[0], y - self._pressed[1]) <= self._click_radius:
                return self.preview             # still a click, not yet a drag
            self._moved = True
        snap = snap and self.snap
        if self.mode == "create":
            self.preview = self._create(x, y, shift, snap)
        elif self.mode == "resize":
            self.preview = self._resize(x + self._anchor[0], y + self._anchor[1],
                                        square=shift and self.square and self._handle in CORNERS,
                                        snap=snap)
        elif self.mode == "rotate":
            self.preview = self._rotate(x, y)
        elif self.mode == "translate":
            self.preview = self._move(x, y)
        return self.preview

    def release(self, x, y, shift, snap=False):
        """Mouse button up: commit the gesture; with *snap* (Ctrl held, where
        the interaction allows it), a new or resized region at a good size.

        Returns
        -------
        (RotatedRect, bool)
            The committed region and whether it differs from the one before
            the gesture.
        """
        if self.mode is None:
            return self.roi, False
        candidate = self.drag(x, y, shift, snap).normalized().snapped(self.shape)
        previous, moved = self._start, self._moved
        self.cancel()
        if not moved or min(candidate.width, candidate.height) < self.min_size:
            return self.roi, False              # a click, or too small: keep the old region
        self.roi = candidate
        return self.roi, candidate != previous

    def cancel(self):
        """Abort the current gesture, keeping the committed region."""
        self.mode = self._handle = self._start = self._anchor = self._pressed = None
        self._moved = False
        self.preview = None

    # -- the four gestures -------------------------------------------------
    def _clamp(self, x, y):
        x0, y0, x1, y1 = self.limits
        return (min(max(x, x0), x1), min(max(y, y0), y1))

    def _create(self, x, y, shift, snap=False):
        ax, ay = self._anchor
        if snap:
            # From a pixel corner, so that the whole-pixel lengths stay whole
            # when the region is aligned to the pixels.
            ax, ay = self._clamp(float(round(ax)), float(round(ay)))
        x, y = self._clamp(x, y)
        dx, dy = x - ax, y - ay
        x0, y0, x1, y1 = self.limits
        room_x = (x1 - ax) if dx >= 0 else ax - x0
        room_y = (y1 - ay) if dy >= 0 else ay - y0
        if shift and self.square:
            # Square: the larger of the two extents, limited by the room that
            # is left between the anchor and the image border.
            side = min(max(abs(dx), abs(dy)), room_x, room_y)
            if snap:
                side = good_length(side, min(room_x, room_y))
            dx = side if dx >= 0 else -side
            dy = side if dy >= 0 else -side
        elif snap:
            dx = math.copysign(good_length(abs(dx), room_x), dx)
            dy = math.copysign(good_length(abs(dy), room_y), dy)
        return RotatedRect.from_bounds(ax, ay, ax + dx, ay + dy)

    def _resize(self, x, y, square=False, snap=False):
        start = self._start
        sign_a, sign_b = HANDLES[self._handle]
        half_w, half_h = 0.5 * start.width, 0.5 * start.height
        target_a, target_b = start.to_local(x, y)

        def build(a, b):
            """Rectangle whose dragged corner/side is at local (a, b)."""
            a0, a1 = (-half_w, half_w) if sign_a == 0 else sorted((-sign_a * half_w, a))
            b0, b1 = (-half_h, half_h) if sign_b == 0 else sorted((-sign_b * half_h, b))
            cx, cy = start.from_local(0.5 * (a0 + a1), 0.5 * (b0 + b1))
            return RotatedRect(cx, cy, a1 - a0, b1 - b0, start.angle)

        if square:
            # A square spanned from the fixed corner: its side is the larger
            # extent of the pointer (as when a new square is drawn), on the
            # side of the fixed corner where the pointer is.
            fixed_a, fixed_b = -sign_a * half_w, -sign_b * half_h
            extent_a, extent_b = target_a - fixed_a, target_b - fixed_b
            side = max(abs(extent_a), abs(extent_b))
            extent_a = side if extent_a >= 0 else -side
            extent_b = side if extent_b >= 0 else -side
            # Grow it out of the fixed corner only as far as the image allows.
            t = _allowed_fraction(build(fixed_a, fixed_b).corners(),
                                  build(fixed_a + extent_a, fixed_b + extent_b).corners(),
                                  self.shape, self.limits)
            if snap:
                def square_at(side):
                    return build(fixed_a + math.copysign(side, extent_a),
                                 fixed_b + math.copysign(side, extent_b))
                side = t * abs(extent_a)
                return square_at(good_length(side, self._longest(square_at, side)))
            return build(fixed_a + t * extent_a, fixed_b + t * extent_b)

        # Move one coordinate at a time, each as far as the image allows.
        # The corners depend linearly on each coordinate, so the limit is exact.
        # A good length (snap) is taken for each at once, so that the second
        # is limited by where the first one ends.
        a, b = sign_a * half_w, sign_b * half_h
        if sign_a != 0:
            t = _allowed_fraction(build(a, b).corners(), build(target_a, b).corners(), self.shape,
                                  self.limits)
            a += t * (target_a - a)
            if snap:
                fixed = -sign_a * half_w
                side = math.copysign(1.0, a - fixed) if a != fixed else float(sign_a)
                length = abs(a - fixed)
                longest = self._longest(lambda n: build(fixed + side * n, b), length)
                a = fixed + side * good_length(length, longest)
        if sign_b != 0:
            t = _allowed_fraction(build(a, b).corners(), build(a, target_b).corners(), self.shape,
                                  self.limits)
            b += t * (target_b - b)
            if snap:
                fixed = -sign_b * half_h
                side = math.copysign(1.0, b - fixed) if b != fixed else float(sign_b)
                length = abs(b - fixed)
                longest = self._longest(lambda n: build(a, fixed + side * n), length)
                b = fixed + side * good_length(length, longest)
        return build(a, b)

    def _longest(self, rect_at, length):
        """The longest length at which the rectangle ``rect_at(length)``
        stays inside the limits of the gestures, given that it does at
        *length*: its corners move linearly with the length, so one step
        towards a length beyond reach tells (see _allowed_fraction)."""
        far = length + math.hypot(*self.shape) + 1.0
        t = _allowed_fraction(rect_at(length).corners(), rect_at(far).corners(), self.shape,
                              self.limits)
        return length + t * (far - length)

    def _rotate(self, x, y):
        start = self._start
        turned = math.degrees(math.atan2(y - start.cy, x - start.cx) - self._anchor)
        angle = start.angle + turned
        nearest = 90.0 * round(angle / 90.0)
        if abs(angle - nearest) <= SNAP_DEGREES:
            angle = nearest                     # snap to the image axes
        rect = RotatedRect(start.cx, start.cy, start.width, start.height, angle)
        return _shrink_to_fit(rect, self.shape)

    def _move(self, x, y):
        """The region moved with the pointer, as far as the image allows."""
        start = self._start
        dx, dy = x - self._anchor[0], y - self._anchor[1]
        if start.quarter_turns is not None:
            # Lies on whole pixels: move by whole pixels, so that snapping
            # on release cannot change its size.
            dx, dy = float(round(dx)), float(round(dy))
        x0, y0, x1, y1 = start.bounds()
        low_x, low_y, high_x, high_y = self.limits
        dx = min(max(dx, low_x - x0), high_x - x1)
        dy = min(max(dy, low_y - y0), high_y - y1)
        return RotatedRect(start.cx + dx, start.cy + dy, start.width, start.height, start.angle)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
def extract(image, rect, order=3):
    """Cut the region out of an image as an upright array.

    Parameters
    ----------
    image : ndarray, shape (H, W)
    rect : RotatedRect
        Must lie inside the image.
    order : int
        Spline order used when the region is rotated (3 = cubic).

    Returns
    -------
    ndarray, shape (round(height), round(width))
        For an upright region this is exactly ``image[y0:y1, x0:x1]`` (no
        interpolation); for one turned by a multiple of 90 degrees it is that
        slice turned accordingly, so that the region's top side is the first
        row.  Any other rotated region is resampled (in single precision,
        float32, which halves the memory of a large region) on a grid with
        one sample per pixel, aligned with the rectangle: row ``i`` and column
        ``j`` of the result sample the point at ``(j + 0.5, i + 0.5)`` pixels
        from the rectangle's nw corner along its own axes.  The cubic spline
        keeps the frequency content up to the Nyquist limit nearly unchanged,
        whereas bilinear interpolation would attenuate fine detail.

    Raises
    ------
    ValueError
        If the region is empty or reaches outside the image.
    """
    image = np.asarray(image)
    if not rect.inside(image.shape, tolerance=1e-3):
        raise ValueError("The region of interest reaches outside the image.")
    rect = rect.normalized()
    turns = rect.quarter_turns
    if turns is not None:
        x0, y0, x1, y1 = rect.snapped(image.shape).pixel_bounds()
        if x1 <= x0 or y1 <= y0:
            raise ValueError("The region of interest is empty.")
        # A slice, turned so that the top side of the region is the top row.
        return np.rot90(image[y0:y1, x0:x1], turns % 4)

    columns, rows = int(round(rect.width)), int(round(rect.height))
    if columns < 1 or rows < 1:
        raise ValueError("The region of interest is empty.")
    (ux, uy), (vx, vy) = rect.axes()
    a = np.arange(columns) + 0.5 - 0.5 * columns
    b = np.arange(rows) + 0.5 - 0.5 * rows
    x = rect.cx + a[None, :] * ux + b[:, None] * vx
    y = rect.cy + a[None, :] * uy + b[:, None] * vy

    # Work on the bounding box only (plus a margin for the spline), which
    # keeps the spline pre-filter cheap for a small region in a large image.
    margin = 8
    x_low = max(0, int(math.floor(x.min())) - margin)
    y_low = max(0, int(math.floor(y.min())) - margin)
    x_high = min(image.shape[1], int(math.ceil(x.max())) + margin)
    y_high = min(image.shape[0], int(math.ceil(y.max())) + margin)
    patch = image[y_low:y_high, x_low:x_high].astype(np.float32)
    # Array index i corresponds to the pixel centre at coordinate i + 0.5.
    coordinates = np.array([y - 0.5 - y_low, x - 0.5 - x_low])
    return ndimage.map_coordinates(patch, coordinates, output=np.float32, order=order,
                                   mode="nearest")
