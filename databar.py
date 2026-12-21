# -*- coding: utf-8 -*-
"""Finding and removing the annotation panel ("data zone", footer, header).

SEM software burns a panel with the scale bar, instrument settings and a logo
into the saved picture.  It must be removed before analysis, but nothing can
be assumed about it: it is usually at the bottom, yet it may be at the top (or
elsewhere), and its background may be white, black or any other colour.

Principle
---------
A panel is a large area painted in one colour, with the scale bar and other
informational text on it.  As saved by the instrument it is *exactly*
uniform, whereas detector noise makes long runs of identical values rare in
the micrograph.  Images that went through a lossy format (JPEG) on the way
lose that exactness: the panel background then varies by a few grey levels,
most near edges and text (ringing), while quiet parts of the micrograph come
out smooth over whole 8 x 8 compression blocks.  Uniformity alone can
therefore not tell the two apart; the detector combines it with what makes a
panel a panel: straight, sharp edges and text on it.  (It is assumed that
the scale bar and the informational texts always lie in the panel.)

Brightness is used, not colour identity, so that a tolerance can be applied;
the panel's own colour does not matter (white, black, coloured).

Algorithm
---------
1. **Near-flat mask.**  A pixel is *near-flat* if it lies in a horizontal or
   vertical window of ``window`` pixels whose grey levels differ by at most
   :data:`SEARCH_TOLERANCE`.  The window scales with the image and spans at
   least three compression blocks (:func:`default_window`), so that a quiet
   micrograph that is smooth within single blocks does not pass.
2. **Candidates by level.**  For every strong peak of the histogram, the
   near-flat pixels within the tolerance of that level are labelled
   separately.  Separating the levels keeps a white panel from merging with
   a quiet, near-uniform micrograph next to it.  Every large component is a
   candidate, quiet micrograph included; the tests below decide.
3. **Robust rectangle.**  The bounding box of a component is not used
   directly, because a few micrograph pixels that happen to match the panel
   colour may stick to it.  Instead the rectangle is spanned by the rows and
   columns in which the component covers at least half of the extent.
4. **Noise and refinement.**  The background level is the most frequent
   level in the rectangle, and its noise (the tolerance) is measured there,
   away from text: 0 for an image as saved, a few grey levels after JPEG.
   Each side is then moved outwards while the next line is background within
   that tolerance, and over a frame line or two drawn around the panel.
5. **Validation.**  A panel must be large enough, must span at least half of
   the frame in one direction (a band, not a small box such as a measurement
   label drawn onto the micrograph), must not swallow most of the image,
   every side that faces the micrograph must be a *sharp, straight* edge
   (the background coverage drops abruptly from one line to the next; a side
   where the background simply continues, e.g. into a logo box, is no edge),
   and it must carry text: at least :data:`MIN_INK_COMPONENTS` high-contrast
   marks that do not touch its border.  Saturated (clipped) regions of a
   micrograph and smooth areas such as the vacuum above a cross-section are
   uniform too, but carry no text, and usually lack straight edges.
6. **Content rectangle.**  The usable micrograph is the largest rectangle
   that avoids all panels (see :func:`~geometry.largest_free_rect`).
   This copes with a panel at the bottom, top, left or right, with several
   panels, and with panels that do not reach the image border.  For example
   the Zeiss data zone of a 1024 x 768 image is only 1023 pixels wide and
   leaves one row of micrograph below it; that sliver is simply dropped.

Limitations
-----------
* The panel background must be one grey level (within the measured noise):
  a gradient or textured background is not recognized.
* Annotations drawn directly over the micrograph without a background box
  are not detected.
* Very heavy compression can blur the panel's edges and text beyond
  recognition.
* A smooth area of the micrograph with a straight edge and a few sharp,
  high-contrast specks on it could pass as a panel.
"""

import numpy as np
from scipy import ndimage

from geometry import Rect, largest_free_rect

__all__ = ["DataBar", "Layout", "run_lengths", "flat_mask", "gray_levels", "near_flat_mask",
           "find_databars", "analyze_layout"]

#: JPEG compresses in blocks of this many pixels; within a block a quiet
#: micrograph may come out smooth.
COMPRESSION_BLOCK = 8
#: Tolerance in 8-bit grey levels used to find candidate panels, before the
#: noise of each candidate is measured.
SEARCH_TOLERANCE = 6
#: The largest accepted background noise (8-bit grey levels); a candidate
#: noisier than this is measured with this tolerance.
MAX_TOLERANCE = 12
#: Ink: at least this far from the background (8-bit grey levels) ...
INK_CONTRAST = 64
#: ... in marks of at least this many pixels, ...
MIN_INK_PIXELS = 4
#: ... of which a panel must carry at least this many.
MIN_INK_COMPONENTS = 3
_EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


class DataBar(object):
    """A detected annotation panel.

    Attributes
    ----------
    rect : Rect
        Extent in image pixels, frame lines included.
    background : int
        Colour code of the panel background (its most frequent colour).
    flatness : float
        Fraction of the rectangle covered by background within the
        tolerance (0..1).
    tolerance : int
        Noise of the background in 8-bit grey levels: 0 for a panel as
        saved by the instrument, a few levels after lossy compression.
    """

    def __init__(self, rect, background, flatness, tolerance=0):
        self.rect = rect
        self.background = int(background)
        self.flatness = float(flatness)
        self.tolerance = int(tolerance)

    def __repr__(self):
        return "DataBar(%r, background=0x%06X, flatness=%.2f, tolerance=%d)" % (
            self.rect, self.background & 0xFFFFFF, self.flatness, self.tolerance)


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

    def describe(self, ascii=False):
        """One-line description of what was cropped, for the user interface;
        with *ascii* in plain ASCII (for the console)."""
        if not self.panels:
            return "no annotation panel found; whole frame used"
        height, width = self.shape
        parts = []
        for panel in self.panels:
            r = panel.rect
            if r.width >= r.height:
                centre = 0.5 * (r.y0 + r.y1) / height
                where = "bottom" if centre > 0.6 else ("top" if centre < 0.4 else "middle")
                parts.append((u"%s panel (rows %d-%d)" if ascii else u"%s panel (rows %d\u2013%d)")
                             % (where, r.y0, r.y1 - 1))
            else:
                centre = 0.5 * (r.x0 + r.x1) / width
                where = "right" if centre > 0.6 else ("left" if centre < 0.4 else "middle")
                parts.append((u"%s panel (columns %d-%d)" if ascii
                              else u"%s panel (columns %d\u2013%d)") % (where, r.x0, r.x1 - 1))
        return "; ".join(parts)

    def __repr__(self):
        return "Layout(content=%r, panels=%r)" % (self.content, self.panels)


# ---------------------------------------------------------------------------
# Flat mask
# ---------------------------------------------------------------------------
#: The sides of the frame a panel can be cut off from (:func:`cropped_layout`).
CROP_SIDES = ("top", "bottom", "left", "right")


def cropped_layout(codes, side, size):
    """A layout with *size* rows or columns cut off at *side* (one of
    :data:`CROP_SIDES`) of the frame as its panel, as the calibration dialog
    makes one; for *size* 0 the whole frame, without a panel.

    Raises :class:`ValueError` if *size* leaves nothing of the frame.
    """
    height, width = codes.shape[:2]
    if side not in CROP_SIDES:
        raise ValueError("Unknown side %r; one of %s." % (side, ", ".join(CROP_SIDES)))
    across = side in ("top", "bottom")
    limit = height if across else width
    if not 0 <= size < limit:
        raise ValueError("Cannot crop %d %s from the %s of a %d x %d px image."
                         % (size, "rows" if across else "columns", side, width, height))
    if side == "top":
        panel, content = Rect(0, 0, width, size), Rect(0, size, width, height)
    elif side == "bottom":
        panel, content = Rect(0, height - size, width, height), Rect(0, 0, width, height - size)
    elif side == "left":
        panel, content = Rect(0, 0, size, height), Rect(size, 0, width, height)
    else:
        panel, content = Rect(width - size, 0, width, height), Rect(0, 0, width - size, height)
    panels = []
    if size:
        values, counts = np.unique(codes[panel.slices], return_counts=True)
        panels.append(DataBar(panel, values[np.argmax(counts)], 1.0))
    return Layout((height, width), panels, content)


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


def default_window(shape):
    """Window length of the near-flat test (:func:`near_flat_mask`) for an
    image of *shape*.

    Like :func:`default_min_run` it scales with the image, but it never
    drops below three compression blocks (24 pixels): after JPEG a quiet
    micrograph can be smooth over a whole 8 x 8 block, and over more than
    one if neighbouring blocks happen to agree, whereas a panel background
    stays uniform across many blocks.  (On the samples, at JPEG quality 25,
    a window of 12 px let up to half of a quiet micrograph pass as flat, one
    of 24 px a tenth.)
    """
    return max(3 * COMPRESSION_BLOCK, default_min_run(shape))


def gray_levels(codes, gray=None, white=255.0):
    """Grey levels on the 8-bit scale (0..255), as ``uint8``.

    Parameters
    ----------
    codes : ndarray of int, shape (H, W)
        Packed 8-bit colours ``0xRRGGBB`` (``SEMImage.codes`` of an 8-bit
        image); used only when *gray* is not given.  Neutral pixels keep
        their level, coloured ones get their luma.
    gray : ndarray, shape (H, W), optional
        Luminance (``SEMImage.gray``); needed for deeper images, whose codes
        are raw sample values.
    white : float
        The level of white in *gray* (``SEMImage.max_level``).
    """
    if gray is None:
        codes = np.asarray(codes).astype(np.int64)
        red, green, blue = (codes >> 16) & 0xFF, (codes >> 8) & 0xFF, codes & 0xFF
        luma = np.rint(0.299 * red + 0.587 * green + 0.114 * blue)
        level = np.where((red == green) & (green == blue), red, luma)
    else:
        # (float32 is exact enough for 0..255 and half the memory traffic.)
        scale = np.float32(255.0 / max(float(white), 1e-12))
        level = np.rint(np.asarray(gray, dtype=np.float32) * scale)
    return np.clip(level, 0, 255).astype(np.uint8)


def near_flat_mask(levels, window, tolerance):
    """Pixels lying in a horizontal or vertical window of (at least)
    *window* pixels whose levels differ by at most *tolerance*.

    With ``tolerance = 0`` this is :func:`flat_mask` on grey levels.

    Parameters
    ----------
    levels : ndarray, shape (H, W)
        Grey levels 0..255 (:func:`gray_levels`).
    window : int
        Window length (rounded up to an odd number, so that windows are
        centred on a pixel).
    tolerance : int
        Largest difference within a window.

    Notes
    -----
    This is the most expensive step of the panel search (on a 12-megapixel
    frame about half of it), so it is written for speed: 8-bit data, the
    buffers reused, and the vertical pass run along the rows of a transposed
    copy, which is much faster than filtering across rows.
    """
    size = 2 * (int(window) // 2) + 1
    levels = np.asarray(levels).astype(np.uint8, copy=False)
    out = np.zeros(levels.shape, dtype=bool)
    for transposed in (False, True):
        data = np.ascontiguousarray(levels.T if transposed else levels)
        high = np.empty(data.shape, dtype=np.uint8)
        low = np.empty(data.shape, dtype=np.uint8)
        ndimage.maximum_filter1d(data, size, axis=1, output=high)
        ndimage.minimum_filter1d(data, size, axis=1, output=low)
        np.subtract(high, low, out=high)                 # the spread of each window
        np.less_equal(high, tolerance, out=low.view(bool))
        # Every pixel of a quiet window is near-flat, not only its centre.
        ndimage.maximum_filter1d(low, size, axis=1, output=high)
        flat = high.view(bool)
        out |= flat.T if transposed else flat
    return out


def _within(levels, level, tolerance):
    """Mask of the pixels within *tolerance* of *level* (a table look-up:
    faster than arithmetic on the whole frame)."""
    table = np.abs(np.arange(256) - int(level)) <= tolerance
    return table[levels]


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


def _histogram_peaks(levels, min_count, tolerance):
    """Grey levels around which many pixels gather: candidate backgrounds.

    The histogram is summed over ``+-tolerance``; peaks of that sum are
    taken strongest first, each more than ``2 * tolerance`` away from the
    ones already taken (each peak stands for all levels within
    ``+-tolerance``), and then put on the most frequent level near them.
    """
    histogram = np.bincount(levels.ravel(), minlength=256)[:256].astype(np.float64)
    summed = np.convolve(histogram, np.ones(2 * tolerance + 1), "same")
    taken, peaks = [], []
    for level in np.argsort(summed, kind="mergesort")[::-1]:
        level = int(level)
        if summed[level] < min_count:
            break
        # (Compared with where the sums peaked, not with the levels they were
        # moved to, or the peaks would creep along a broad histogram.)
        if any(abs(level - other) <= 2 * tolerance for other in taken):
            continue
        taken.append(level)
        low, high = max(0, level - tolerance), min(256, level + tolerance + 1)
        peak = int(low + np.argmax(histogram[low:high]))
        if peak not in peaks:
            peaks.append(peak)
    return peaks


def _noise_tolerance(levels, rect, background):
    """Noise of the background of a candidate panel, in grey levels.

    Measured on background pixels well away from the marks on it, because
    ringing around text and anti-aliased glyph edges are not noise of the
    background: the 99.9th percentile of the distance from the background
    level, at most :data:`MAX_TOLERANCE`.
    """
    inner = levels[rect.y0 + 1:rect.y1 - 1, rect.x0 + 1:rect.x1 - 1].astype(np.int32)
    distance = np.abs(inner - background)
    marks = ndimage.binary_dilation(distance > 2 * MAX_TOLERANCE, iterations=3)
    rest = distance[~marks]
    if rest.size == 0:
        return 0
    return int(min(MAX_TOLERANCE, np.ceil(np.percentile(rest, 99.9))))


_SIDES = ("top", "bottom", "left", "right")


def _line(values, rect, side, offset):
    """The line of *values* parallel to *side* of *rect*, over the extent of
    the rectangle: *offset* lines outside it (0 = just outside, -1 = the
    outermost line inside), or None beyond the image."""
    height, width = values.shape[:2]
    if side == "top":
        y = rect.y0 - 1 - offset
        return values[y, rect.x0:rect.x1] if 0 <= y < height else None
    if side == "bottom":
        y = rect.y1 + offset
        return values[y, rect.x0:rect.x1] if 0 <= y < height else None
    if side == "left":
        x = rect.x0 - 1 - offset
        return values[rect.y0:rect.y1, x] if 0 <= x < width else None
    x = rect.x1 + offset
    return values[rect.y0:rect.y1, x] if 0 <= x < width else None


def _moved(rect, side, lines):
    """*rect* with *side* moved outwards by *lines*."""
    x0, y0, x1, y1 = rect.x0, rect.y0, rect.x1, rect.y1
    if side == "top":
        y0 -= lines
    elif side == "bottom":
        y1 += lines
    elif side == "left":
        x0 -= lines
    else:
        x1 += lines
    return Rect(x0, y0, x1, y1)


def _uniform_line(values, tolerance):
    """True if a line of grey levels is (nearly) one level, like a frame line."""
    if values is None or values.size == 0:
        return False
    median = np.median(values)
    return np.mean(np.abs(values - median) <= max(2 * tolerance, 1)) >= 0.9


def default_frame_lines(shape):
    """Thickest frame drawn around a panel, in lines, for an image of
    *shape*: 1 px at 1024 x 768 (Zeiss), 4 px at 4096 x 3072, so allow
    ``max(2, min(H, W) // 512)``."""
    return max(2, int(min(shape)) // 512)


def _refine(levels, near, rect, tolerance, frame_lines, coverage=0.9):
    """Move each side of *rect* outwards over lines that are background (at
    least *coverage* of the line within the tolerance, mask *near*), then
    over a frame drawn around the panel: up to *frame_lines* uniform lines
    of one level.  A longer run of uniform lines is a uniform stretch of
    micrograph, not a frame, and is left out.

    The first step is repeated until nothing changes, because widening the
    rectangle in one direction lengthens the lines tested in the other.
    """
    for _ in range(8):
        before = rect
        for side in _SIDES:
            while True:
                line = _line(near, rect, side, 0)
                if line is None or line.size == 0 or line.mean() < coverage:
                    break
                rect = _moved(rect, side, 1)
        if rect == before:
            break
    for side in _SIDES:
        first = _line(levels, rect, side, 0)
        if not _uniform_line(first, tolerance):
            continue
        level = float(np.median(first))
        thickness = 0
        while thickness <= frame_lines:
            line = _line(levels, rect, side, thickness)
            if not _uniform_line(line, tolerance) or \
                    abs(float(np.median(line)) - level) > max(2 * tolerance, 1):
                break
            thickness += 1
        if thickness <= frame_lines:
            rect = _moved(rect, side, thickness)
    return rect


def _edges_are_sharp(near, rect, min_jump, depth=3):
    """Check that the panel ends abruptly on every side facing the micrograph.

    For each side of *rect* that is not on the image border, compare how
    much of the outermost lines inside the rectangle is background (the best
    of the *depth* outermost lines, so that a frame line does not count
    against it; *depth* must exceed the thickest frame) with how much of
    the adjacent line outside is.  A rendered
    panel ends abruptly (difference close to 1); a saturated blob fades out.
    A side where the background continues outside (half of the line or
    more), e.g. into a logo box beside the panel, is not an edge and is not
    tested.  At least one side must face the micrograph.
    """
    facing = 0
    for side in _SIDES:
        outside = _line(near, rect, side, 0)
        if outside is None or outside.size == 0:
            continue                                    # on the image border
        if outside.mean() >= 0.5:
            continue                                    # the background continues
        inside = max(_line(near, rect, side, -1 - k).mean() for k in range(depth))
        if inside - outside.mean() < min_jump:
            return False
        facing += 1
    return facing > 0


def _ink_marks(levels, rect, background):
    """Number of marks (letters, the scale bar, a logo) on a candidate panel.

    Ink is what differs from the background by at least
    :data:`INK_CONTRAST` grey levels and by half the largest difference
    found.  Marks touching the border of the rectangle are not counted: they
    are frame lines, or micrograph reaching into a candidate that is not a
    panel.
    """
    distance = np.abs(levels[rect.slices].astype(np.int32) - background)
    peak = int(distance.max()) if distance.size else 0
    if peak < INK_CONTRAST:
        return 0
    ink = distance >= max(INK_CONTRAST, 0.5 * peak)
    labels, count = ndimage.label(ink, structure=_EIGHT_CONNECTED)
    if count == 0:
        return 0
    keep = np.bincount(labels.ravel()) >= MIN_INK_PIXELS
    keep[0] = False
    keep[np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])] = False
    return int(keep.sum())


def find_databars(codes, gray=None, white=255.0, window=None, min_side=None,
                  min_area_fraction=0.0015, max_area_fraction=0.5, min_jump=0.3,
                  max_panels=4, min_span_fraction=0.5, min_ink=MIN_INK_COMPONENTS):
    """Detect annotation panels in a frame.

    Parameters
    ----------
    codes : ndarray of int, shape (H, W)
        Exact colour codes (``SEMImage.codes``).  They give the panel's
        background colour, and its grey levels when *gray* is not given
        (see :func:`gray_levels`).
    gray : ndarray, shape (H, W), optional
        Luminance (``SEMImage.gray``), with *white* (``SEMImage.max_level``)
        its level of white.  Required for images deeper than 8 bits.
    window : int, optional
        Window length of the near-flat test.  Default: :func:`default_window`.
    min_side : int, optional
        Smallest allowed panel width/height.  Default: ``max(6, min(H, W) // 128)``.
    min_area_fraction, max_area_fraction : float
        Allowed panel area relative to the frame.  The upper limit rejects
        "panels" that are really flat images (binary masks, synthetic data).
    min_jump : float
        Required drop in background coverage across each edge (0..1).
    max_panels : int
        At most this many panels are returned.
    min_span_fraction : float
        A panel must extend over at least this fraction of the frame width or
        of the frame height, i.e. be a *band*.  Small boxes drawn onto the
        micrograph, such as the label of a distance measurement, are flat
        rectangles with sharp edges too, but cropping around them would throw
        away most of the image; they are left in place.
    min_ink : int
        A panel must carry at least this many marks (see :func:`_ink_marks`).

    Returns
    -------
    list of DataBar
        Sorted by area, largest first.
    """
    codes = np.asarray(codes)
    height, width = codes.shape
    levels = gray_levels(codes, gray, white)
    if window is None:
        window = default_window(codes.shape)
    if min_side is None:
        min_side = max(6, min(height, width) // 128)
    frame_lines = default_frame_lines(codes.shape)
    frame_area = float(height * width)
    min_area = min_area_fraction * frame_area

    def acceptable(rect):
        return (rect.width >= min_side and rect.height >= min_side
                and (rect.width >= min_span_fraction * width
                     or rect.height >= min_span_fraction * height)
                and min_area <= rect.area <= max_area_fraction * frame_area)

    # Candidates: large near-flat components, one grey level at a time.
    flat = near_flat_mask(levels, window, SEARCH_TOLERANCE)
    # How many near-flat pixels each level has: levels with too few (usually
    # those of the micrograph) are skipped without building their masks.
    flat_counts = np.bincount(levels[flat], minlength=256)
    candidates = []
    for level in _histogram_peaks(levels, min_area, SEARCH_TOLERANCE):
        low, high = max(0, level - SEARCH_TOLERANCE), min(256, level + SEARCH_TOLERANCE + 1)
        if flat_counts[low:high].sum() < min_area:
            continue
        mask = flat & _within(levels, level, SEARCH_TOLERANCE)
        # Label only the part of the frame that the mask occupies.
        rows, cols = _span(mask.any(axis=1)), _span(mask.any(axis=0))
        mask = mask[rows[0]:rows[1], cols[0]:cols[1]]
        labels, count = ndimage.label(mask)
        sizes = np.bincount(labels.ravel())
        boxes = ndimage.find_objects(labels)
        for label in np.flatnonzero(sizes >= min_area):
            if label > 0:
                local = boxes[label - 1]
                box = (slice(local[0].start + rows[0], local[0].stop + rows[0]),
                       slice(local[1].start + cols[0], local[1].stop + cols[0]))
                candidates.append((int(sizes[label]), box, labels[local] == label))

    panels = []
    candidates.sort(key=lambda candidate: -candidate[0])
    for size, box, component in candidates:
        local = _robust_rect(component)
        if local is None:
            continue
        y0, y1, x0, x1 = local
        rect = Rect(box[1].start + x0, box[0].start + y0, box[1].start + x1, box[0].start + y1)
        if not acceptable(rect) or any(rect.intersects(p.rect) for p in panels):
            continue
        background = int(np.argmax(np.bincount(levels[rect.slices].ravel(), minlength=256)))
        tolerance = _noise_tolerance(levels, rect, background)
        near = _within(levels, background, tolerance)
        rect = _refine(levels, near, rect, tolerance, frame_lines)
        if not acceptable(rect) or any(rect.intersects(p.rect) for p in panels):
            continue
        if not _edges_are_sharp(near, rect, min_jump, frame_lines + 1):
            continue
        if _ink_marks(levels, rect, background) < min_ink:
            continue                                    # nothing written on it: not a panel
        inside = near[rect.slices]
        values, counts = np.unique(codes[rect.slices][inside], return_counts=True)
        panels.append(DataBar(rect, values[np.argmax(counts)], inside.mean(), tolerance))
        if len(panels) >= max_panels:
            break
    panels.sort(key=lambda p: -p.rect.area)
    return panels


def analyze_layout(codes, gray=None, white=255.0, **options):
    """Split a frame into panels and micrograph.

    Parameters
    ----------
    codes : ndarray of int, shape (H, W)
    gray, white : optional
        Luminance and its level of white (see :func:`find_databars`).
    **options
        Passed to :func:`find_databars`.

    Returns
    -------
    Layout
    """
    codes = np.asarray(codes)
    panels = find_databars(codes, gray, white, **options)
    content = largest_free_rect(codes.shape, [p.rect for p in panels])
    if content.area == 0:                                   # cannot happen with max_area_fraction < 1
        panels, content = [], Rect.full(codes.shape)
    return Layout(codes.shape, panels, content)
