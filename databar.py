# -*- coding: utf-8 -*-
"""Finding and removing the annotation panel ("data zone", footer, header).

SEM software burns a panel with the scale bar, instrument settings and a logo
into the saved picture.  It must be removed before analysis, but nothing can
be assumed about it: it is usually at the bottom, yet it may be at the top (or
elsewhere), and its background may be white, black or any other colour.

Principle
---------
What separates rendered graphics from detector signal is **exact** uniformity.
Detector noise makes it very unlikely that many neighbouring pixels carry
exactly the same value (in the sample images the longest run of identical
values in the micrograph area is 5 pixels), whereas a panel consists of large
areas painted in precisely one colour.  The detector therefore works on the
*colour codes* of :class:`~sem_image.SEMImage` and never looks at
brightness, which makes it independent of the panel colour.

Algorithm
---------
1. **Flat mask.**  A pixel is *flat* if it belongs to a horizontal or a
   vertical run of at least ``min_run`` pixels of exactly the same colour.
   Background, frame lines, the scale bar and logo areas are flat; text ink
   and the micrograph are not.
2. **Connected components** of the flat mask are candidate panels.
3. **Robust rectangle.**  The bounding box of a component is not used
   directly, because a few micrograph pixels that happen to match the panel
   colour may stick to it.  Instead the rectangle is spanned by the rows and
   columns in which the component covers at least half of the extent.
4. **Validation.**  A panel must be large enough, must span at least half of
   the frame in one direction (a band, not a small box such as a measurement
   label drawn onto the micrograph), must not swallow most of
   the image, and every side that is not on the image border must be a
   *sharp, straight* edge: the flat coverage has to drop abruptly from one
   row/column to the next.  Saturated (clipped black or white) regions of a
   micrograph are flat too, but their outline is irregular, so they fail this
   test.
5. **Content rectangle.**  The usable micrograph is the largest rectangle
   that avoids all panels (see :func:`~geometry.largest_free_rect`).
   This copes with a panel at the bottom, top, left or right, with several
   panels, and with panels that do not reach the image border.  For example
   the Zeiss data zone of a 1024 x 768 image is only 1023 pixels wide and
   leaves one row of micrograph below it; that sliver is simply dropped.

Limitations
-----------
* Lossy formats (JPEG) destroy exact uniformity; no panel is found then and
  the whole frame is kept.
* Annotations drawn directly over the micrograph without a background box
  are not detected.
"""

import numpy as np
from scipy import ndimage

from geometry import Rect, largest_free_rect

__all__ = ["DataBar", "Layout", "run_lengths", "flat_mask", "find_databars", "analyze_layout"]


class DataBar(object):
    """A detected annotation panel.

    Attributes
    ----------
    rect : Rect
        Extent in image pixels, frame lines included.
    background : int
        Colour code of the panel background (its most frequent colour).
    flatness : float
        Fraction of the rectangle covered by flat pixels (0..1).
    """

    def __init__(self, rect, background, flatness):
        self.rect = rect
        self.background = int(background)
        self.flatness = float(flatness)

    def __repr__(self):
        return "DataBar(%r, background=0x%06X, flatness=%.2f)" % (
            self.rect, self.background & 0xFFFFFF, self.flatness)


class Layout(object):
    """Partition of a frame into annotation panels and usable micrograph.

    Attributes
    ----------
    shape : (int, int)
        ``(height, width)`` of the full frame.
    panels : list of DataBar
        Detected panels, largest first (may be empty).
    content : Rect
        The micrograph area to analyse.
    """

    def __init__(self, shape, panels, content):
        self.shape = (int(shape[0]), int(shape[1]))
        self.panels = list(panels)
        self.content = content

    @property
    def has_panel(self):
        return bool(self.panels)

    def panel_summary(self):
        """Where the panels are, in two or three words: ``"with bottom panel"``,
        ``"with top and bottom panels"``, ``"without panel"``."""
        if not self.panels:
            return "without panel"
        height, width = self.shape
        places = []
        for panel in self.panels:
            r = panel.rect
            if r.width >= r.height:
                centre = 0.5 * (r.y0 + r.y1) / height
                place = "bottom" if centre > 0.6 else ("top" if centre < 0.4 else "middle")
            else:
                centre = 0.5 * (r.x0 + r.x1) / width
                place = "right" if centre > 0.6 else ("left" if centre < 0.4 else "middle")
            if place not in places:
                places.append(place)
        if len(places) == 1:
            return "with %s panel" % places[0]
        return "with %s and %s panels" % (", ".join(places[:-1]), places[-1])

    def describe(self):
        """One-line description of what was cropped, for the user interface."""
        if not self.panels:
            return "no annotation panel found; whole frame used"
        height, width = self.shape
        parts = []
        for panel in self.panels:
            r = panel.rect
            if r.width >= r.height:
                centre = 0.5 * (r.y0 + r.y1) / height
                where = "bottom" if centre > 0.6 else ("top" if centre < 0.4 else "middle")
                parts.append("%s panel, rows %d-%d" % (where, r.y0, r.y1 - 1))
            else:
                centre = 0.5 * (r.x0 + r.x1) / width
                where = "right" if centre > 0.6 else ("left" if centre < 0.4 else "middle")
                parts.append("%s panel, columns %d-%d" % (where, r.x0, r.x1 - 1))
        c = self.content
        return "removed %s; kept %d x %d px" % ("; ".join(parts), c.width, c.height)

    def __repr__(self):
        return "Layout(content=%r, panels=%r)" % (self.content, self.panels)


# ---------------------------------------------------------------------------
# Flat mask
# ---------------------------------------------------------------------------
def run_lengths(codes):
    """Length of the horizontal run of identical values each pixel belongs to.

    Parameters
    ----------
    codes : ndarray, shape (H, W)

    Returns
    -------
    ndarray of int, shape (H, W)

    Examples
    --------
    >>> run_lengths(np.array([[7, 7, 7, 2, 2, 9]]))
    array([[3, 3, 3, 2, 2, 1]])
    """
    codes = np.ascontiguousarray(codes)
    height, width = codes.shape
    starts = np.ones((height, width), dtype=bool)        # first pixel of each run
    starts[:, 1:] = codes[:, 1:] != codes[:, :-1]
    # Column 0 always starts a run, so runs never continue across rows and a
    # single cumulative sum numbers all runs of the image.
    run_id = np.cumsum(starts.ravel()) - 1
    lengths = np.bincount(run_id)
    return lengths[run_id].reshape(height, width)


def flat_mask(codes, min_run):
    """Pixels lying in a horizontal or vertical run of ``>= min_run`` equal values."""
    horizontal = run_lengths(codes) >= min_run
    vertical = run_lengths(codes.T).T >= min_run
    return horizontal | vertical


def default_min_run(shape):
    """Run length that separates graphics from signal for an image of *shape*.

    It scales with the image so that the detector behaves the same on a
    512-pixel and on a 4096-pixel frame, and never drops below 8: even for
    weak noise (one grey level r.m.s.) runs of 8 equal values are rare.
    """
    return max(8, int(min(shape)) // 64)


# ---------------------------------------------------------------------------
# Panel detection
# ---------------------------------------------------------------------------
def _span(flags):
    """First and one-past-last index of the True entries of a 1-D bool array."""
    index = np.flatnonzero(flags)
    if index.size == 0:
        return None
    return int(index[0]), int(index[-1]) + 1


def _robust_rect(component, coverage=0.5, iterations=3):
    """Rectangle spanned by the rows/columns that *component* mostly fills.

    Parameters
    ----------
    component : ndarray of bool
        Mask of one connected component, cropped to its bounding box.

    Returns
    -------
    (y0, y1, x0, x1) relative to *component*, or None.
    """
    y0, y1, x0, x1 = 0, component.shape[0], 0, component.shape[1]
    for _ in range(iterations):
        rows = _span(component[y0:y1, x0:x1].mean(axis=1) >= coverage)
        if rows is None:
            return None
        y0, y1 = y0 + rows[0], y0 + rows[1]
        cols = _span(component[y0:y1, x0:x1].mean(axis=0) >= coverage)
        if cols is None:
            return None
        x0, x1 = x0 + cols[0], x0 + cols[1]
    return y0, y1, x0, x1


def _edges_are_sharp(flat, rect, min_jump):
    """Check that the flat coverage drops abruptly across every interior side.

    For each side of *rect* that is not on the image border, compare the
    coverage of the outermost line inside the rectangle with that of the
    adjacent line outside.  A rendered panel ends abruptly (difference close
    to 1); a saturated blob fades out (difference close to 0).
    """
    height, width = flat.shape
    rows = slice(rect.y0, rect.y1)
    cols = slice(rect.x0, rect.x1)
    sides = []
    if rect.y0 > 0:
        sides.append((flat[rect.y0, cols], flat[rect.y0 - 1, cols]))
    if rect.y1 < height:
        sides.append((flat[rect.y1 - 1, cols], flat[rect.y1, cols]))
    if rect.x0 > 0:
        sides.append((flat[rows, rect.x0], flat[rows, rect.x0 - 1]))
    if rect.x1 < width:
        sides.append((flat[rows, rect.x1 - 1], flat[rows, rect.x1]))
    for inside, outside in sides:
        if inside.mean() - outside.mean() < min_jump:
            return False
    return True


def find_databars(codes, min_run=None, min_side=None, min_area_fraction=0.0015,
                  max_area_fraction=0.5, min_jump=0.3, max_panels=4, min_span_fraction=0.5):
    """Detect annotation panels in a frame.

    Parameters
    ----------
    codes : ndarray of int, shape (H, W)
        Exact colour codes (``SEMImage.codes``).
    min_run : int, optional
        Run length that marks a pixel as flat.  Default: :func:`default_min_run`.
    min_side : int, optional
        Smallest allowed panel width/height.  Default: ``max(6, min(H, W) // 128)``.
    min_area_fraction, max_area_fraction : float
        Allowed panel area relative to the frame.  The upper limit rejects
        "panels" that are really flat images (binary masks, synthetic data).
    min_jump : float
        Required drop in flat coverage across each interior panel edge (0..1).
    max_panels : int
        At most this many panels are returned.
    min_span_fraction : float
        A panel must extend over at least this fraction of the frame width or
        of the frame height, i.e. be a *band*.  Small boxes drawn onto the
        micrograph, such as the label of a distance measurement, are flat
        rectangles with sharp edges too, but cropping around them would throw
        away most of the image; they are left in place.

    Returns
    -------
    list of DataBar
        Sorted by area, largest first.
    """
    codes = np.asarray(codes)
    height, width = codes.shape
    if min_run is None:
        min_run = default_min_run(codes.shape)
    if min_side is None:
        min_side = max(6, min(height, width) // 128)
    frame_area = float(height * width)

    flat = flat_mask(codes, min_run)
    labels, count = ndimage.label(flat)
    if count == 0:
        return []
    sizes = np.bincount(labels.ravel())
    boxes = ndimage.find_objects(labels)

    panels = []
    order = np.argsort(sizes[1:])[::-1] + 1                 # label 0 is "not flat"
    for label in order:
        if sizes[label] < min_area_fraction * frame_area:
            break                                           # all remaining are smaller
        box = boxes[label - 1]
        component = labels[box] == label
        local = _robust_rect(component)
        if local is None:
            continue
        y0, y1, x0, x1 = local
        rect = Rect(box[1].start + x0, box[0].start + y0, box[1].start + x1, box[0].start + y1)
        if rect.width < min_side or rect.height < min_side:
            continue
        if rect.width < min_span_fraction * width and rect.height < min_span_fraction * height:
            continue                                        # a box on the image, not a band
        if not min_area_fraction * frame_area <= rect.area <= max_area_fraction * frame_area:
            continue
        if any(rect.intersects(p.rect) for p in panels):
            continue
        if not _edges_are_sharp(flat, rect, min_jump):
            continue
        inside = codes[rect.slices]
        values, counts = np.unique(inside, return_counts=True)
        panels.append(DataBar(rect, values[np.argmax(counts)], flat[rect.slices].mean()))
        if len(panels) >= max_panels:
            break
    panels.sort(key=lambda p: -p.rect.area)
    return panels


def analyze_layout(codes, **options):
    """Split a frame into panels and micrograph.

    Parameters
    ----------
    codes : ndarray of int, shape (H, W)
    **options
        Passed to :func:`find_databars`.

    Returns
    -------
    Layout
    """
    codes = np.asarray(codes)
    panels = find_databars(codes, **options)
    content = largest_free_rect(codes.shape, [p.rect for p in panels])
    if content.area == 0:                                   # cannot happen with max_area_fraction < 1
        panels, content = [], Rect.full(codes.shape)
    return Layout(codes.shape, panels, content)
