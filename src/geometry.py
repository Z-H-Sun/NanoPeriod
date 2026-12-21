# -*- coding: utf-8 -*-
"""Small geometric value types shared by several modules.

Coordinate convention (used everywhere in NanoPeriod)
----------------------------------------------------
* ``x`` runs to the right, ``y`` runs **down**, as in array indexing.
* Coordinates are continuous: pixel ``(row i, column j)`` covers the square
  ``[j, j + 1) x [i, i + 1)``; its centre is at ``(j + 0.5, i + 0.5)``.
* An integer rectangle ``[x0, x1) x [y0, y1)`` therefore corresponds exactly
  to the array slice ``a[y0:y1, x0:x1]``.
"""

__all__ = ["Rect", "largest_free_rect"]


class Rect(object):
    """Axis-aligned integer rectangle, half-open: ``[x0, x1) x [y0, y1)``."""

    __slots__ = ("x0", "y0", "x1", "y1")

    def __init__(self, x0, y0, x1, y1):
        self.x0 = int(x0)
        self.y0 = int(y0)
        self.x1 = int(x1)
        self.y1 = int(y1)

    @classmethod
    def from_slices(cls, slices):
        """Build from ``(row_slice, column_slice)`` as returned by
        :func:`scipy.ndimage.find_objects`."""
        rows, cols = slices
        return cls(cols.start, rows.start, cols.stop, rows.stop)

    @classmethod
    def full(cls, shape):
        """The rectangle covering an array of the given ``(height, width)``."""
        return cls(0, 0, shape[1], shape[0])

    # -- measures ----------------------------------------------------------
    @property
    def width(self):
        return self.x1 - self.x0

    @property
    def height(self):
        return self.y1 - self.y0

    @property
    def area(self):
        return max(0, self.width) * max(0, self.height)

    @property
    def slices(self):
        """``(row_slice, column_slice)`` for indexing a 2-D array."""
        return (slice(self.y0, self.y1), slice(self.x0, self.x1))

    def as_tuple(self):
        return (self.x0, self.y0, self.x1, self.y1)

    # -- relations ---------------------------------------------------------
    def intersects(self, other):
        """True if the two rectangles share at least one pixel."""
        return (self.x0 < other.x1 and other.x0 < self.x1 and
                self.y0 < other.y1 and other.y0 < self.y1)

    def shifted(self, dx, dy):
        return Rect(self.x0 + dx, self.y0 + dy, self.x1 + dx, self.y1 + dy)

    def __eq__(self, other):
        return isinstance(other, Rect) and self.as_tuple() == other.as_tuple()

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(self.as_tuple())

    def __repr__(self):
        return "Rect(x=[%d, %d), y=[%d, %d))" % (self.x0, self.x1, self.y0, self.y1)


def largest_free_rect(shape, obstacles):
    """Largest axis-aligned rectangle inside an image that avoids *obstacles*.

    Parameters
    ----------
    shape : (int, int)
        ``(height, width)`` of the image.
    obstacles : sequence of Rect
        Rectangles that must not be touched.

    Returns
    -------
    Rect
        The free rectangle of maximal area (the whole image if there are no
        obstacles).  Ties are resolved in favour of the top-left-most one.

    Notes
    -----
    An optimal rectangle can always be grown until each side touches either
    the image border or an obstacle, so it suffices to try every pair of
    candidate edges.  With a handful of obstacles this is a few hundred
    candidates at most.
    """
    height, width = shape
    whole = Rect(0, 0, width, height)
    obstacles = [o for o in obstacles if o.intersects(whole)]
    if not obstacles:
        return whole
    xs = sorted(set([0, width] + [min(max(v, 0), width) for o in obstacles for v in (o.x0, o.x1)]))
    ys = sorted(set([0, height] + [min(max(v, 0), height) for o in obstacles for v in (o.y0, o.y1)]))
    best = Rect(0, 0, 0, 0)
    for i, x0 in enumerate(xs):
        for x1 in xs[i + 1:]:
            for j, y0 in enumerate(ys):
                for y1 in ys[j + 1:]:
                    candidate = Rect(x0, y0, x1, y1)
                    if candidate.area <= best.area:
                        continue
                    if any(candidate.intersects(o) for o in obstacles):
                        continue
                    best = candidate
    return best
