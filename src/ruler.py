# -*- coding: utf-8 -*-
"""A measuring line on the micrograph: distances and angles in real space.

Like :mod:`roi`, this module is free of GUI code.  It contains

:class:`Ruler`
    a line segment between two image points, with its length and angle;
:func:`hit_test`
    which part of the line (an end, the body, or nothing) is near a point;
:class:`RulerInteraction`
    the mouse logic.  A view feeds it pointer positions in image coordinates
    together with the state of the Shift key and draws what comes back.

Gestures (which mouse button starts them is the view's business)
----------------------------------------------------------------
=========================  ================================================
drag                       draw a new line; it replaces the existing one
... with Shift held        keep it horizontal or vertical, whichever is closer
drag an end of the line    move that end; the other end stays put
... with Shift held        keep the line horizontal or vertical
drag the line elsewhere    move the whole line (within the image)
=========================  ================================================

There is at most one line.  As for the region of interest, a press only
becomes a drag once the pointer has left a small circle around the point
where the button went down, so a click changes nothing, and the Shift key is
followed continuously.  The end points are kept inside the image.

See :mod:`geometry` for the coordinate convention.
"""

import math

__all__ = ["Ruler", "ENDS", "hit_test", "RulerInteraction"]

#: Names of the two end points.
ENDS = ("start", "end")
#: The pointer must move farther than this fraction of the pick radius before
#: a press becomes a drag (the same as for the region of interest).
CLICK_FRACTION = 0.3


class Ruler(object):
    """A line segment from ``(x0, y0)`` to ``(x1, y1)`` in image coordinates."""

    __slots__ = ("x0", "y0", "x1", "y1")

    def __init__(self, x0, y0, x1, y1):
        self.x0 = float(x0)
        self.y0 = float(y0)
        self.x1 = float(x1)
        self.y1 = float(y1)

    def copy(self):
        return Ruler(self.x0, self.y0, self.x1, self.y1)

    @property
    def length(self):
        """Length in pixels."""
        return math.hypot(self.x1 - self.x0, self.y1 - self.y0)

    @property
    def angle(self):
        """Direction from the start to the end point in degrees, in
        ``(-180, 180]``, counter-clockwise from "to the right" *as seen on
        screen* (the usual right-handed convention; note that the region of
        interest counts clockwise).

        The line is directed, so a view should mark its start: pointing right
        is 0, up is 90, left is 180, down is -90.
        """
        dx, dy = self.x1 - self.x0, self.y1 - self.y0
        if dx == 0 and dy == 0:
            return 0.0
        angle = math.degrees(math.atan2(-dy, dx))           # y points down on screen
        return 180.0 if angle == -180.0 else angle

    def point(self, end):
        """Coordinates of the ``"start"`` or the ``"end"`` point."""
        return (self.x0, self.y0) if end == "start" else (self.x1, self.y1)

    def __eq__(self, other):
        return (isinstance(other, Ruler) and
                all(abs(getattr(self, k) - getattr(other, k)) < 1e-9 for k in self.__slots__))

    def __ne__(self, other):
        return not self == other

    __hash__ = None

    def __repr__(self):
        return "Ruler((%.2f, %.2f) - (%.2f, %.2f))" % (self.x0, self.y0, self.x1, self.y1)


def hit_test(line, x, y, tolerance):
    """Which part of *line* is within *tolerance* of the point ``(x, y)``?

    Returns
    -------
    str or None
        ``"start"`` or ``"end"`` near an end point (the nearer one), else
        ``"body"`` near the line itself, else ``None``.
    """
    if line is None:
        return None
    best, best_distance = None, tolerance
    for end in ENDS:
        px, py = line.point(end)
        distance = math.hypot(x - px, y - py)
        if distance <= best_distance:
            best, best_distance = end, distance
    if best is not None:
        return best
    dx, dy = line.x1 - line.x0, line.y1 - line.y0
    length2 = dx * dx + dy * dy
    t = 0.0 if length2 <= 0 else max(0.0, min(1.0, ((x - line.x0) * dx + (y - line.y0) * dy)
                                             / length2))
    if math.hypot(x - (line.x0 + t * dx), y - (line.y0 + t * dy)) <= tolerance:
        return "body"
    return None


class RulerInteraction(object):
    """Mouse logic of the measuring line, independent of any toolkit.

    Parameters
    ----------
    shape : (int, int)
        ``(height, width)`` of the displayed image.
    axis_aligned : bool
        Keep the line horizontal or vertical always, as if Shift were held.
    step : float or None
        Put the ends on multiples of this many pixels (0.5: on pixel edges
        and centers), and move a whole line by such steps.  ``None``: free.

    Attributes
    ----------
    line : Ruler or None
        The committed line.
    limits : (float, float, float, float)
        ``(x0, y0, x1, y1)``: what a gesture keeps the line inside; the whole
        image unless changed (:meth:`set_limits`).
    preview : Ruler or None
        The line being dragged, or ``None`` when no gesture is active or the
        pointer has not moved yet.
    mode : str or None
        ``"create"``, ``"move"`` (one end) or ``"translate"`` (the whole line)
        during a gesture.
    """

    def __init__(self, shape, axis_aligned=False, step=None):
        self.shape = (int(shape[0]), int(shape[1]))
        self.axis_aligned = bool(axis_aligned)
        self.step = float(step) if step else None
        self.limits = (0.0, 0.0, float(self.shape[1]), float(self.shape[0]))
        self.line = None
        self.preview = None
        self.mode = None
        self._fixed = None                      # the end that stays put
        self._moving_start = False              # is the dragged end the start of the line?
        self._offset = (0.0, 0.0)               # from the pointer to the dragged end
        self._pressed = None
        self._click_radius = 0.0
        self._moved = False

    # -- queries -----------------------------------------------------------
    @property
    def active(self):
        """True while a mouse button is held down in a gesture."""
        return self.mode is not None

    @property
    def current(self):
        """The line to draw: the preview during a drag, else the committed one."""
        return self.preview if self.preview is not None else self.line

    def part_at(self, x, y, tolerance):
        """Part of the committed line near a point (see :func:`hit_test`)."""
        return hit_test(self.line, x, y, tolerance)

    def set_limits(self, limits=None):
        """Keep the gestures inside ``(x0, y0, x1, y1)`` from now on, or
        inside the whole image (``None``)."""
        if limits is None:
            limits = (0.0, 0.0, self.shape[1], self.shape[0])
        self.limits = tuple(float(value) for value in limits)

    # -- programmatic changes ---------------------------------------------
    def remove(self):
        """Delete the line.  Returns True if there was one."""
        had_line = self.line is not None
        self.cancel()
        self.line = None
        return had_line

    # -- gesture -----------------------------------------------------------
    def press(self, x, y, tolerance, new=False):
        """Mouse button down.

        An end of the existing line under the pointer is grabbed, or else the
        line itself; otherwise a new line is started if *new* is true.

        Returns
        -------
        str or None
            ``"move"``, ``"translate"``, ``"create"``, or ``None`` if nothing starts.
        """
        part = self.part_at(x, y, tolerance)
        self._moving_start = part == "start"
        if part == "body":
            self.mode = "translate"
            self._fixed = None
            self._offset = (0.0, 0.0)
        elif part in ENDS:
            self.mode = "move"
            self._fixed = self.line.point("end" if part == "start" else "start")
            grabbed = self.line.point(part)
            self._offset = (grabbed[0] - x, grabbed[1] - y)
        elif new:
            self.mode = "create"
            self._fixed = self._snap(*self._clamp(x, y))
            self._offset = (0.0, 0.0)
        else:
            return None
        self._pressed, self._click_radius, self._moved = (x, y), CLICK_FRACTION * tolerance, False
        self.preview = None
        return self.mode

    def drag(self, x, y, shift):
        """Mouse moved with the button down.  Returns the line to draw."""
        if self.mode is None:
            return self.line
        if not self._moved:
            if math.hypot(x - self._pressed[0], y - self._pressed[1]) <= self._click_radius:
                return self.current             # still a click, not yet a drag
            self._moved = True
        if self.mode == "translate":
            self.preview = self._shifted(*self._snap(x - self._pressed[0], y - self._pressed[1]))
            return self.preview
        fx, fy = self._fixed
        x, y = x + self._offset[0], y + self._offset[1]
        if shift or self.axis_aligned:
            # Horizontal or vertical, whichever is closer to the pointer.
            if abs(x - fx) >= abs(y - fy):
                y = fy
            else:
                x = fx
        x, y = self._snap(*self._clamp(x, y))
        # The line keeps its direction: its start stays its start.
        self.preview = Ruler(x, y, fx, fy) if self._moving_start else Ruler(fx, fy, x, y)
        return self.preview

    def release(self, x, y, shift):
        """Mouse button up: commit the gesture.

        Returns
        -------
        (Ruler or None, bool)
            The committed line and whether it changed.
        """
        if self.mode is None:
            return self.line, False
        candidate = self.drag(x, y, shift)
        moved, previous = self._moved, self.line
        self.cancel()
        if not moved or candidate is None or candidate.length <= 0:
            return self.line, False             # a click: nothing changes
        self.line = candidate
        return self.line, candidate != previous

    def cancel(self):
        """Abort the current gesture, keeping the committed line."""
        self.mode = self._fixed = self._pressed = None
        self._moved = False
        self.preview = None

    def _shifted(self, dx, dy):
        """The committed line moved by ``(dx, dy)``, as far as the image allows."""
        line = self.line
        low_x, high_x = sorted((line.x0, line.x1))
        low_y, high_y = sorted((line.y0, line.y1))
        x0, y0, x1, y1 = self.limits
        dx = min(max(dx, x0 - low_x), x1 - high_x)
        dy = min(max(dy, y0 - low_y), y1 - high_y)
        return Ruler(line.x0 + dx, line.y0 + dy, line.x1 + dx, line.y1 + dy)

    def _clamp(self, x, y):
        x0, y0, x1, y1 = self.limits
        return (min(max(x, x0), x1), min(max(y, y0), y1))

    def _snap(self, x, y):
        """A point (or a displacement) put on the grid of :attr:`step`."""
        if self.step is None:
            return x, y
        return (self.step * round(x / self.step), self.step * round(y / self.step))
