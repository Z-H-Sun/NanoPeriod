# -*- coding: utf-8 -*-
"""Measuring the scale bar inside the annotation panel and reading its label.

The scale bar is the fallback source of the pixel size when a file carries no
usable metadata (and a cross-check when it does).

Finding the bar
---------------
Inside a panel (see :mod:`databar`) everything that differs
strongly from the panel background is *ink*.  Each connected ink component is
tested for the shape of a scale bar:

* a **capped bar** ``|-----|``: a few adjacent rows are inked over the full
  width of the component (the line), and every other row is inked only in two
  short runs at the very left and right (the end ticks);
* a **plain bar**: a solid rectangle at least three times wider than high.

Lines that span (almost) the whole panel are frame lines and are ignored, and
the line of a bar must be drawn in a single colour (within the noise of the
panel, if the image went through lossy compression).

If no bar is read with confidence that way, a second pass looks for a *soft*
bar: pale, or blurred by resampling and damaged by JPEG
(:func:`find_soft_bar_candidates`).  Its ink is measured against the
background's own noise instead of the darkest ink of the panel, its shape
and colour are tested tolerantly, and its ends are the contrast-weighted
centres of its ticks.  The text is read from the same ink as in the first
pass.

How long is a capped bar?
-------------------------
From the **centre of one end tick to the centre of the other**.  On the Zeiss
sample images the ticks are 2 px wide; tick-centre distances of 54 px and
48 px correspond to 100 nm / 1.8608 nm = 53.74 px and 200 nm / 4.1646 nm =
48.02 px from the metadata, whereas the outer extent (56 px, 50 px) would be
4 % too long.  A plain bar is measured over its full extent.  The length is a
whole number of pixels, so a scale derived from the bar is only good to about
half a pixel in the bar length (roughly 1 %); metadata is far more precise.

Reading the label
-----------------
The label is the line of text closest to the bar: above it (Zeiss), below it,
or beside it.  Starting from the glyphs nearest to the bar, neighbouring
glyphs are added while the gap stays below one text height, which separates
the label from other annotations on the same line.  The ink is then passed to
the built-in reader (:mod:`glyphs`).

A bar candidate whose label can be read is preferred over one that merely
looks like a bar, which protects against logos and rules being mistaken for
the scale bar.

Turned images
-------------
An image turned by a multiple of 90 degrees has its panel on another side,
with the text upside down or running up or down.  A panel wider than high
is therefore read as it is and, failing that, upside down; one higher than
wide turned by a quarter either way; the remaining two ways are tried last,
for a bar drawn upright in a panel on the side of the image.  A label above
or below the bar may also be turned by a quarter against it (a column of
glyphs over the bar).  Every label is read in all the orientations it may
have, mirror images included, and the reading most similar to the
prototypes wins (see ``_read_label``).  The pixels are only rearranged
(``np.rot90``), so the bar's length is measured exactly as in an upright
image.  An image turned by another angle is not handled.
"""

import numpy as np
from scipy import ndimage

import glyphs
from geometry import Rect

__all__ = ["ScaleBar", "ink_mask", "find_bar_candidates", "find_scalebar", "find_scalebar_in"]

_EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)

#: Narrowest accepted bar in pixels, and relative to the panel width.
MIN_BAR_PIXELS = 12
MIN_BAR_FRACTION = 0.01
#: A "bar" wider than this fraction of the panel is a frame line or a rule.
MAX_BAR_FRACTION = 0.9
#: End ticks may take up at most this fraction of the bar length each.
MAX_CAP_FRACTION = 0.15
#: Number of bar candidates whose label is examined.
MAX_CANDIDATES = 6
#: Looking for a label among words (see _label_clusters): a gap wider than
#: this fraction of the line's height separates two words, and runs of up to
#: MAX_WORDS words are tried.
WORD_GAP = 0.3
MAX_WORDS = 4


class ScaleBar(object):
    """A scale bar found in the annotation panel.

    Coordinates refer to the full frame (see :mod:`geometry`).

    Attributes
    ----------
    x0, x1 : float
        The two ends of the measured length (tick centres for a capped bar).
        For a panel that had to be turned to be read (*quarter_turns* not 0)
        they are measured along the bar in the turned panel, not in the frame.
    y : float
        Vertical centre of the horizontal line (likewise).
    rect : Rect
        Bounding box of the whole bar graphic, ticks included.
    capped : bool
        True if the bar has end ticks.
    label : glyphs.LabelReading or None
        What the label says, if it could be read.
    label_rect : Rect or None
        Where the label was found.
    ends : ((float, float), (float, float))
        The two ends of the measured length in frame coordinates, whichever
        way the panel was turned: the left (or upper) end first.
    quarter_turns : int
        How the panel was turned to find the bar, in quarter turns
        counter-clockwise (``np.rot90``): 0 or 2 for a bar along the panel
        of an upright or upside-down image, 1 or 3 for one lying on its
        side.  The label is read in whatever orientation it has in that
        panel (see ``_read_label``), so an upside-down label is read without
        turning the panel again.
    """

    def __init__(self, x0, x1, y, rect, capped, label=None, label_rect=None, quarter_turns=0,
                 ends=None):
        self.x0 = float(x0)
        self.x1 = float(x1)
        self.y = float(y)
        self.rect = rect
        self.capped = bool(capped)
        self.label = label
        self.label_rect = label_rect
        self.quarter_turns = int(quarter_turns)
        if ends is None:
            ends = ((self.x0, self.y), (self.x1, self.y))
        self.ends = tuple(sorted((float(x), float(y)) for x, y in ends))

    @property
    def length_px(self):
        """Length of the bar in pixels."""
        return self.x1 - self.x0

    @property
    def label_nm(self):
        """Length stated by the label in nm, or ``None``."""
        return self.label.value_nm if self.label is not None else None

    @property
    def nm_per_pixel(self):
        """Pixel size implied by the bar, or ``None`` if the label is unknown."""
        if self.label is None or self.length_px <= 0:
            return None
        return self.label.value_nm / self.length_px

    def __repr__(self):
        text = self.label.text if self.label is not None else "unread label"
        return "ScaleBar(%s over %.1f px, x=[%.1f, %.1f], y=%.1f)" % (
            text, self.length_px, self.x0, self.x1, self.y)


# ---------------------------------------------------------------------------
# Ink
# ---------------------------------------------------------------------------
def ink_mask(rgb, background):
    """Pixels that differ strongly from the panel background.

    Parameters
    ----------
    rgb : ndarray of uint8, shape (h, w, 3)
        Colours of the panel (``SEMImage.rgb(region)``).
    background : sequence of 3 ints
        Background colour.

    Returns
    -------
    ndarray of bool
        True where the largest channel difference exceeds half of the largest
        difference found in the panel.  Thresholding at half contrast keeps
        coloured graphics (a green bar on white) and drops the pale fringe of
        anti-aliased text.
    """
    difference = np.abs(rgb.astype(np.int16) - np.asarray(background, dtype=np.int16)).max(axis=2)
    peak = int(difference.max()) if difference.size else 0
    if peak == 0:
        return np.zeros(difference.shape, dtype=bool)
    return difference >= 0.5 * peak


def _runs(flags):
    """``(start, stop)`` of each run of True values in a 1-D bool array."""
    edges = np.flatnonzero(np.diff(np.concatenate(([False], flags, [False])).astype(np.int8)))
    return edges.reshape(-1, 2)


# ---------------------------------------------------------------------------
# Bar shape
# ---------------------------------------------------------------------------
def _bar_shape(component):
    """Decide whether a component mask is a scale bar.

    Returns
    -------
    None or (capped, x0, x1, y)
        End points and line centre relative to the component's bounding box.
    """
    height, width = component.shape
    fill = component.sum(axis=1)
    line_rows = np.flatnonzero(fill >= 0.9 * width)
    if line_rows.size == 0 or line_rows[-1] - line_rows[0] + 1 != line_rows.size:
        return None                               # no line, or two separate lines
    centre = 0.5 * (line_rows[0] + line_rows[-1] + 1)
    if line_rows.size == height:                  # solid rectangle
        if width < 3 * height:
            return None
        return False, 0.0, float(width), centre

    limit = max(2.0, MAX_CAP_FRACTION * width)
    left, right = [], []
    for row in np.flatnonzero(fill < 0.9 * width):
        runs = _runs(component[row])
        # Exactly two runs of ink, one at each end.  (The rounded tip of a
        # thick tick may start a pixel or two inside the bounding box.)
        if len(runs) != 2 or runs[0][1] > limit or runs[1][0] < width - limit:
            return None
        left.append(runs[0][1] - runs[0][0])
        right.append(runs[1][1] - runs[1][0])
    caps = []
    for widths in (np.asarray(left, dtype=float), np.asarray(right, dtype=float)):
        cap = float(np.median(widths))
        # Ticks must be straight.  Thick ticks have rounded tips, so a few
        # narrower rows are tolerated, but never a wider one.
        if widths.max() > cap + 1 or np.mean(np.abs(widths - cap) <= 1) < 0.8:
            return None
        caps.append(cap)
    # Measured between the centres of the two ticks.
    return True, 0.5 * caps[0], width - 0.5 * caps[1], centre


#: After lossy compression the line of a bar may vary by this fraction of
#: its contrast to the background (ringing grows with the contrast) ...
LINE_RINGING = 0.25


def _one_colour(codes, rgb, tolerance, background=None):
    """True if the pixels of a bar's line are one colour.

    Exactly one colour code for a panel as saved (*tolerance* 0).  For a
    lossily compressed panel, every channel of *rgb* may vary by twice the
    panel's noise (*tolerance*, 8-bit levels) or by :data:`LINE_RINGING`
    times the line's contrast to the *background* colour, whichever is more.
    """
    if tolerance <= 0 or rgb is None:
        return np.unique(codes).size == 1
    colours = rgb.reshape(-1, rgb.shape[-1]).astype(np.int16)
    spread = (colours.max(axis=0) - colours.min(axis=0)).max()
    allowed = 2 * tolerance
    if background is not None:
        contrast = np.abs(np.median(colours, axis=0) - np.asarray(background, dtype=np.int16)).max()
        allowed = max(allowed, LINE_RINGING * contrast)
    return bool(spread <= allowed)


def find_bar_candidates(ink, codes, rgb=None, tolerance=0, background=None):
    """Find everything in a panel that is shaped like a scale bar.

    Parameters
    ----------
    ink : ndarray of bool, shape (h, w)
        Ink mask of the panel (:func:`ink_mask`).
    codes : ndarray of int, shape (h, w)
        Colour codes of the panel.
    rgb : ndarray of uint8, shape (h, w, 3), optional
        Colours of the panel; needed with *tolerance*.
    tolerance : int
        Noise of the panel in 8-bit levels (``DataBar.tolerance``).  0 (the
        default): the line of a bar must be exactly one colour; otherwise it
        may vary a little (see :func:`_one_colour`).
    background : sequence of 3 ints, optional
        Background colour of the panel, for the contrast of the line.

    Returns
    -------
    candidates : list of dict
        Keys ``capped``, ``x0``, ``x1``, ``y`` (panel coordinates),
        ``box`` (slices) and ``label`` (component number).  Capped bars come
        first, then longer before shorter.
    labels : ndarray of int
        Component labels of the ink mask.
    frames : list of int
        Labels of components that span (almost) the whole panel: frame lines
        and rules.  They are neither bars nor text.
    """
    labels, count = ndimage.label(ink, structure=_EIGHT_CONNECTED)
    panel_height, panel_width = ink.shape
    shortest = max(MIN_BAR_PIXELS, MIN_BAR_FRACTION * panel_width)
    candidates, frames = [], []
    for index, box in enumerate(ndimage.find_objects(labels)):
        width = box[1].stop - box[1].start
        height = box[0].stop - box[0].start
        if width > MAX_BAR_FRACTION * panel_width or height > MAX_BAR_FRACTION * panel_height:
            frames.append(index + 1)
            continue
        if width < shortest:
            continue
        component = labels[box] == index + 1
        shape = _bar_shape(component)
        if shape is None:
            continue
        capped, x0, x1, y = shape
        if capped:
            line = codes[box][int(y - 0.5)]
            colours = rgb[box][int(y - 0.5)] if rgb is not None else None
        else:
            line = codes[box][component]
            colours = rgb[box][component] if rgb is not None else None
        if not _one_colour(line, colours, tolerance, background):
            continue                              # the line is not one colour
        candidates.append({"capped": capped, "x0": box[1].start + x0, "x1": box[1].start + x1,
                           "y": box[0].start + y, "box": box, "label": index + 1})
    candidates.sort(key=lambda c: (not c["capped"], -(c["x1"] - c["x0"])))
    return candidates, labels, frames


# ---------------------------------------------------------------------------
# Second pass: a soft bar
# ---------------------------------------------------------------------------
#: A soft bar (blurred by resampling, damaged by JPEG, or merely pale) is
#: ink where its colour differs from the background's by more than
#: SOFT_NOISE_FACTOR times the background's own noise, and by at least
#: SOFT_MIN_CONTRAST levels (largest difference of R, G and B) ...
SOFT_NOISE_FACTOR = 3.0
SOFT_MIN_CONTRAST = 20
#: ... the rows above and below its line may be ragged up to this share,
#: its (blurred, wider) end ticks may each take up this share of its length
#: ...
SOFT_RAGGED = 0.2
SOFT_CAP_FRACTION = 0.2
#: ... and at least this share of its line must be one colour.
SOFT_LINE_SHARE = 0.85


def colour_difference(rgb, background):
    """The largest difference of R, G and B from the *background* colour,
    per pixel (int16)."""
    return np.abs(rgb.astype(np.int16) - np.asarray(background, dtype=np.int16)).max(axis=2)


#: JPEG rings around what is drawn up to a compression block (8 pixels)
#: away; the background's noise is measured beyond that.
RINGING_PIXELS = 8


def _background_noise(difference):
    """The noise of the background in *difference*: the 99.9th percentile
    at least :data:`RINGING_PIXELS` away from anything drawn (as
    ``databar._noise_tolerance`` measures it, but in all three colours and
    clear of the ringing around text, which is not noise of the
    background); with too little background left, nearer to the marks."""
    drawn = difference > SOFT_MIN_CONTRAST
    for reach in (RINGING_PIXELS, 3, 0):
        marks = ndimage.binary_dilation(drawn, iterations=reach) if reach else drawn
        rest = difference[~marks]
        if rest.size >= 0.05 * difference.size:
            return float(np.percentile(rest, 99.9))
    return 0.0


def _weighted_centre(weights):
    """Centre (in pixel coordinates: pixel *i* spans ``[i, i + 1]``) of a
    1-D array of weights, or ``None`` if they are all zero."""
    total = float(weights.sum())
    if total <= 0:
        return None
    return float(np.dot(np.arange(weights.size) + 0.5, weights)) / total


def _soft_bar_shape(component, weight):
    """Decide whether a component of the soft ink is a scale bar, as
    :func:`_bar_shape` does for sharp ones, but tolerantly: one-pixel holes
    are closed first, the line is the thickest band of rows inked over at
    least 90 % of the width, and of the other rows up to :data:`SOFT_RAGGED`
    may break the pattern of a tick at each end and nothing between.

    The ends are not taken from the mask's edges, which move with the
    threshold when the bar is blurred, but from *weight* (each pixel's
    contrast above the noise): a tick's centre is the weighted centre of its
    columns, a plain bar's length the area of its column profile relative
    to the profile's middle.  They are put on half pixels, like the bar line
    of the calibration dialog.

    Returns
    -------
    None or (capped, x0, x1, y)
        As :func:`_bar_shape`.
    """
    height, width = component.shape
    padded = np.pad(component, 1, mode="constant")
    closed = ndimage.binary_closing(padded, structure=_EIGHT_CONNECTED)[1:-1, 1:-1] | component
    runs = _runs(closed.sum(axis=1) >= 0.9 * width)
    if len(runs) == 0:
        return None
    start, stop = max(runs, key=lambda run: run[1] - run[0])
    line_weight = weight[start:stop]
    centre = _weighted_centre(line_weight.sum(axis=1))
    y = start + (centre if centre is not None else 0.5 * (stop - start))
    # (The row on either side of the line is its blurred edge, inked in
    # part: neither line nor ticks.)
    others = [row for row in range(height) if row < start - 1 or row > stop]

    def half(value):
        return 0.5 * round(2.0 * value)

    if len(others) <= 0.1 * height:               # a solid bar
        if width < 3 * height:
            return None
        profile = line_weight.sum(axis=0).astype(float)
        plateau = float(np.median(profile[width // 4:width - width // 4] if width >= 4
                                  else profile))
        middle = _weighted_centre(profile)
        if plateau <= 0 or middle is None:
            return None
        length = float(np.clip(profile / plateau, 0.0, 1.0).sum())
        return False, half(middle - 0.5 * length), half(middle + 0.5 * length), y

    limit = int(max(2, np.ceil(SOFT_CAP_FRACTION * width)))
    good = 0
    for row in others:
        line = closed[row]
        if line[:limit].any() and line[width - limit:].any() and not line[limit:width - limit].any():
            good += 1
    if good < (1.0 - SOFT_RAGGED) * len(others):
        return None
    ticks = weight[others]
    left = _weighted_centre(ticks[:, :limit].sum(axis=0))
    right = _weighted_centre(ticks[:, width - limit:].sum(axis=0))
    if left is None or right is None:
        return None
    return True, half(left), half(width - limit + right), y


def _mostly_one_colour(colours, noise, background):
    """True if at least :data:`SOFT_LINE_SHARE` of the colours of a line lie
    near their median: within twice the background's *noise* or
    :data:`LINE_RINGING` times the line's contrast, whichever is more."""
    colours = colours.reshape(-1, colours.shape[-1]).astype(np.int16)
    if colours.shape[0] == 0:
        return False
    median = np.median(colours, axis=0)
    contrast = np.abs(median - np.asarray(background, dtype=np.int16)).max()
    allowed = max(2.0 * noise, LINE_RINGING * contrast, 1.0)
    near = np.abs(colours - median).max(axis=1) <= allowed
    return bool(near.mean() >= SOFT_LINE_SHARE)


def _stands_clear(difference, box, threshold):
    """True if a solid bar (component box *box*) has nothing drawn just
    beyond its two ends: the columns next to them, as high as the bar and
    two pixels more, are background (half the ink threshold) but for a
    tenth.  A line whose end ticks did not pass the threshold is then not
    taken for a shorter solid bar."""
    rows = slice(max(0, box[0].start - 2), min(difference.shape[0], box[0].stop + 2))
    columns = [c for c in (box[1].start - 2, box[1].start - 1, box[1].stop, box[1].stop + 1)
               if 0 <= c < difference.shape[1]]
    if not columns:
        return True
    beside = difference[rows][:, columns]
    return bool(np.mean(beside > 0.5 * threshold) <= 0.1)


def find_soft_bar_candidates(rgb, background):
    """Find everything in a panel that is shaped like a scale bar, however
    pale or blurred (the second pass, see ``_read_panel``).

    The ink is measured against the background's own noise
    (:func:`_background_noise`), not against the darkest ink of the panel,
    so that a light colour counts as much as a dark one; the shape is tested
    by :func:`_soft_bar_shape` and the colour of the line, between the
    ticks, by :func:`_mostly_one_colour`.

    Returns
    -------
    candidates, labels, frames
        As :func:`find_bar_candidates`.
    """
    difference = colour_difference(rgb, background)
    noise = _background_noise(difference)
    threshold = max(SOFT_MIN_CONTRAST, SOFT_NOISE_FACTOR * noise)
    ink = difference > threshold
    weight = np.clip(difference - noise, 0, None).astype(float)
    labels, count = ndimage.label(ink, structure=_EIGHT_CONNECTED)
    panel_height, panel_width = ink.shape
    shortest = max(MIN_BAR_PIXELS, MIN_BAR_FRACTION * panel_width)
    candidates, frames = [], []
    for index, box in enumerate(ndimage.find_objects(labels)):
        width = box[1].stop - box[1].start
        height = box[0].stop - box[0].start
        if width > MAX_BAR_FRACTION * panel_width or height > MAX_BAR_FRACTION * panel_height:
            frames.append(index + 1)
            continue
        if width < shortest:
            continue
        component = labels[box] == index + 1
        # Its pixels and the fainter ones around it (not other marks).
        own = component | (labels[box] == 0)
        shape = _soft_bar_shape(component, weight[box] * own)
        if shape is None:
            continue
        capped, x0, x1, y = shape
        if not capped and not _stands_clear(difference, box, threshold):
            continue                              # e.g. the line of a capped bar alone
        row = min(int(y), height - 1)
        if capped:                                # the line between the ticks
            limit = int(max(2, np.ceil(SOFT_CAP_FRACTION * width)))
            colours = rgb[box][row, limit:width - limit]
        else:                                     # inside the outline
            inner = ndimage.binary_erosion(component)
            colours = rgb[box][inner if inner.any() else component]
        if not _mostly_one_colour(colours, noise, background):
            continue
        candidates.append({"capped": capped, "x0": box[1].start + x0, "x1": box[1].start + x1,
                           "y": box[0].start + y, "box": box, "label": index + 1})
    candidates.sort(key=lambda c: (not c["capped"], -(c["x1"] - c["x0"])))
    return candidates, labels, frames


# ---------------------------------------------------------------------------
# Label
# ---------------------------------------------------------------------------
def _label_clusters(text, zone, anchor, words=False):
    """Pick possible labels out of a search zone.

    The text line nearest to the bar is split into *clusters*: groups of
    glyphs separated by gaps wider than the line is high.  The space inside
    ``200 nm`` is much narrower than that, the distance to the next
    annotation on the same line (``Mag = ...``) much wider.

    Parameters
    ----------
    text : ndarray of bool
        Ink of the panel without the bar and without frame lines.
    zone : (y0, y1, x0, x1)
        Where to look (panel coordinates).
    anchor : (x0, x1, placement)
        Horizontal extent of the bar, and where the zone lies relative to the
        bar: ``"above"``, ``"below"`` or ``"beside"``.
    words : bool
        Also offer, after the clusters, runs of whole words out of each
        cluster above or below the bar, those over the bar first: a label
        written into a longer line of text ("WD = 4.2 mm" over a bar gives
        "4.2 mm").  (Words are separated by gaps wider than
        :data:`WORD_GAP` of the line's height.)

    Returns
    -------
    list of (mask, Rect)
        Ink mask and position (panel coordinates) of each candidate label,
        most plausible first.  Above or below the bar only clusters that
        overlap the bar horizontally qualify; beside it, only the nearest.
    """
    y0, y1, x0, x1 = zone
    if y1 - y0 < 4 or x1 - x0 < 4:
        return []
    window = text[y0:y1, x0:x1]
    bar_x0, bar_x1, placement = anchor

    # Text lines are the row bands that contain ink.
    bands = [b for b in _runs(window.any(axis=1)) if b[1] - b[0] >= 4]
    if not bands:
        return []
    if placement == "above":
        band = bands[-1]                          # the line nearest to the bar
    elif placement == "below":
        band = bands[0]
    else:                                         # beside: the tallest line level with the bar
        band = max(bands, key=lambda b: b[1] - b[0])
    line = window[band[0]:band[1]]
    line_height = band[1] - band[0]

    # Glyph extents along the line, grouped into clusters by the gaps.
    spans = _runs(line.any(axis=0))
    if len(spans) == 0:
        return []
    clusters = [[int(spans[0][0]), int(spans[0][1])]]
    for start, stop in spans[1:]:
        if start - clusters[-1][1] <= line_height:
            clusters[-1][1] = int(stop)
        else:
            clusters.append([int(start), int(stop)])

    lo, hi = bar_x0 - x0, bar_x1 - x0
    centre = 0.5 * (lo + hi)
    if placement in ("above", "below"):
        ranked = [c for c in clusters if c[0] < hi and c[1] > lo]
        # Most overlap with the bar first, then the one best centred on it.
        ranked.sort(key=lambda c: (-(min(c[1], hi) - max(c[0], lo)),
                                   abs(0.5 * (c[0] + c[1]) - centre)))
    else:
        ranked = sorted(clusters, key=lambda c: min(abs(c[0] - hi), abs(c[1] - lo)))[:1]

    if words and placement in ("above", "below"):
        runs = []
        for left, right in ranked:
            # The words of the cluster, and the runs of them over the bar.
            parts = [[int(s), int(e)] for s, e in spans if s >= left and e <= right]
            pieces = [parts[0]]
            for start, stop in parts[1:]:
                if start - pieces[-1][1] <= WORD_GAP * line_height:
                    pieces[-1][1] = stop
                else:
                    pieces.append([start, stop])
            for i in range(len(pieces)):
                for j in range(i, min(len(pieces), i + MAX_WORDS)):
                    run = [pieces[i][0], pieces[j][1]]
                    if run != [left, right] and run[0] < hi and run[1] > lo:
                        runs.append((run, j - i))
        # Most overlap with the bar first, then fewer words, then centred.
        runs.sort(key=lambda r: (-(min(r[0][1], hi) - max(r[0][0], lo)), r[1],
                                 abs(0.5 * (r[0][0] + r[0][1]) - centre)))
        ranked = list(ranked) + [run for run, _ in runs]

    found = []
    for left, right in ranked:
        mask = line[:, left:right]
        rows = np.flatnonzero(mask.any(axis=1))
        mask = mask[rows[0]:rows[-1] + 1]
        found.append((mask, Rect(x0 + left, y0 + band[0] + rows[0],
                                 x0 + right, y0 + band[0] + rows[-1] + 1)))
    if placement in ("above", "below"):
        found.extend(_turned_label_clusters(window, (y0, x0), (lo, hi), placement))
    return found


def _turned_label_clusters(window, origin, extent, placement):
    """Labels turned by a quarter above or below a bar: columns of glyphs
    over the bar, the group of glyphs nearest to the bar in each.  Glyphs
    belong together while the gap between them stays below the width of
    the column (the height of the turned text).  See :func:`_label_clusters`;
    *origin* is the window's corner ``(y0, x0)``, *extent* the bar's
    horizontal extent in the window."""
    y0, x0 = origin
    lo, hi = extent
    found = []
    for left, right in _runs(window.any(axis=0)):
        if right - left < 4 or left >= hi or right <= lo:
            continue
        spans = _runs(window[:, left:right].any(axis=1))
        clusters = [[int(spans[0][0]), int(spans[0][1])]]
        for start, stop in spans[1:]:
            if start - clusters[-1][1] <= right - left:
                clusters[-1][1] = int(stop)
            else:
                clusters.append([int(start), int(stop)])
        top, bottom = clusters[-1] if placement == "above" else clusters[0]
        mask = window[top:bottom, left:right]
        columns = np.flatnonzero(mask.any(axis=0))
        mask = mask[:, columns[0]:columns[-1] + 1]
        found.append((mask, Rect(x0 + left + columns[0], y0 + top,
                                 x0 + left + columns[-1] + 1, y0 + bottom)))
    return found


def _search_zones(box, shape, line=None):
    """Zones around a bar in which the label may be, most likely first.

    Above and below the bar they reach to its *line* (the row of its
    centre, if given) rather than to its box: a label may reach between the
    end ticks.  (The bar itself is not part of the ink searched.)
    """
    panel_height, panel_width = shape
    by0, by1 = box[0].start, box[0].stop
    bx0, bx1 = box[1].start, box[1].stop
    pad = max(bx1 - bx0, 3 * (by1 - by0), 40)
    wide = (max(0, bx0 - pad), min(panel_width, bx1 + pad))
    reach = max(2 * (by1 - by0), 24)
    above, below = (by0, by1) if line is None else (int(line), int(line) + 1)
    return [
        ((0, above, wide[0], wide[1]), (bx0, bx1, "above")),
        ((below, panel_height, wide[0], wide[1]), (bx0, bx1, "below")),
        ((max(0, by0 - reach), min(panel_height, by1 + reach), bx1, min(panel_width, bx1 + 4 * pad)),
         (bx0, bx1, "beside")),
        ((max(0, by0 - reach), min(panel_height, by1 + reach), max(0, bx0 - 4 * pad), bx0),
         (bx0, bx1, "beside")),
    ]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def find_scalebar(image, layout, classifier=None):
    """Locate the scale bar of a micrograph and read its label.

    Parameters
    ----------
    image : sem_image.SEMImage
    layout : databar.Layout
        Result of :func:`databar.analyze_layout`.
    classifier : glyphs.GlyphClassifier, optional

    Returns
    -------
    ScaleBar or None
        The best bar: one with a confidently read label if there is any, else
        one with a doubtful label, else the most bar-like shape without a
        label.  ``None`` if no panel contains anything bar-shaped.
    """
    return _best_bar(image, layout.panels, classifier)


class _Area(object):
    """A part of the frame to be searched as if it were a panel."""

    def __init__(self, rect, background, tolerance=0):
        self.rect, self.background, self.tolerance = rect, int(background), int(tolerance)


def find_scalebar_in(image, rect, tolerance=0, classifier=None, area=None):
    """Locate and read a scale bar inside the rectangle *rect* of the frame
    (a region the user selected).

    The bar must lie inside *rect*; its label is looked for as in a panel
    (the text nearest to the bar, above, below or beside it), inside *area*
    (by default *rect* itself): e.g. the whole annotation panel, so that a
    region around the bar alone is enough.  *area* is searched like a panel
    whose background is its most frequent colour.  As the user pointed at
    the bar, its label may also be a part of a longer line of text (see
    *words* in :func:`_label_clusters`).

    Parameters
    ----------
    image : sem_image.SEMImage
    rect : Rect
    tolerance : int
        Noise of the background in 8-bit levels (see ``databar.DataBar``).
    area : Rect, optional
        Where the label may be; it should contain *rect*.

    Returns
    -------
    ScaleBar or None
        As :func:`find_scalebar`.
    """
    height, width = image.shape[:2]

    def inside(r):
        return Rect(max(0, r.x0), max(0, r.y0), min(width, r.x1), min(height, r.y1))

    rect = inside(rect)
    if rect.width < 2 or rect.height < 2:
        return None
    area = inside(area) if area is not None else rect
    if area.width < 2 or area.height < 2:
        area = rect
    values, counts = np.unique(image.codes[area.slices], return_counts=True)
    return _best_bar(image, [_Area(area, values[np.argmax(counts)], tolerance)], classifier,
                     within=rect, words=True)


def _best_bar(image, panels, classifier, within=None, words=False):
    """The best bar of all *panels* (see :func:`find_scalebar`), of those
    inside the frame rectangle *within* if given (*words*: see
    :func:`_label_clusters`)."""
    best, best_rank = None, -1
    for panel in panels:
        # A wide panel is read as it is, else upside down; a tall one turned
        # by a quarter either way.  (The image may have been turned by a
        # multiple of 90 degrees; the bar's length does not change.)  The
        # other two ways come last, for a bar drawn across a tall panel or
        # along a wide one.
        turns = (0, 2, 1, 3) if panel.rect.width >= panel.rect.height else (1, 3, 0, 2)
        for quarter_turns in turns:
            bar, rank = _read_panel(image, panel, quarter_turns, classifier, within, words)
            if rank > best_rank:
                best, best_rank = bar, rank
            if best_rank == 2:
                return best
    return best


def _read_panel(image, panel, quarter_turns, classifier, within=None, words=False):
    """Find and read the scale bar of one panel, turned by *quarter_turns*
    times 90 degrees counter-clockwise (``np.rot90``: the pixels are only
    rearranged, nothing is resampled); only bars inside the frame rectangle
    *within* if given (their labels may be anywhere in the panel).

    Returns
    -------
    (ScaleBar or None, int)
        The best bar of this panel and how good it is: 2 with a confidently
        read label, 1 with a doubtful one, 0 without, -1 if there is none.
    """
    region = panel.rect.slices
    rgb = np.ascontiguousarray(np.rot90(image.rgb(region), quarter_turns))
    codes = np.ascontiguousarray(np.rot90(image.codes[region], quarter_turns))
    shape = (panel.rect.height, panel.rect.width)

    def to_frame(rect):
        return _turned_back(rect, quarter_turns, shape).shifted(panel.rect.x0, panel.rect.y0)

    background = rgb[codes == panel.background][0]
    tolerance = getattr(panel, "tolerance", 0)
    ink = ink_mask(rgb, background)
    candidates, labels, frames = find_bar_candidates(ink, codes, rgb, tolerance, background)
    # The text is always the ink at half contrast (fainter thresholds would
    # thicken the glyphs with their anti-aliased fringe).
    writing = ink & ~np.isin(labels, frames)
    best, best_rank = _read_candidates(candidates, labels, writing, panel, quarter_turns,
                                       classifier, within, words, to_frame, shape)
    if best_rank < 2:
        # Second pass: a soft bar (pale, or blurred by resampling and
        # damaged by JPEG), which the sharp tests above miss (see
        # find_soft_bar_candidates).  Sharp bars are always preferred: this
        # only runs when the first pass read no label with confidence, and
        # wins only if it does better.
        more, soft_labels, _ = find_soft_bar_candidates(rgb, background)
        bar, rank = _read_candidates(more, soft_labels, writing, panel, quarter_turns,
                                     classifier, within, words, to_frame, shape)
        if rank > best_rank:
            best, best_rank = bar, rank
    return best, best_rank


def _read_candidates(candidates, labels, writing, panel, quarter_turns, classifier, within,
                     words, to_frame, shape):
    """The best of these bar *candidates* of a panel (see :func:`_read_panel`):
    each with the label read from *writing* (the panel's text) around it,
    without the candidate's own component of *labels*."""
    if within is not None:
        def fits(candidate):
            box = to_frame(Rect.from_slices(candidate["box"]))
            return (box.x0 >= within.x0 and box.y0 >= within.y0 and box.x1 <= within.x1
                    and box.y1 <= within.y1)
        candidates = [c for c in candidates if fits(c)]
    best, best_rank = None, -1
    for candidate in candidates[:MAX_CANDIDATES]:
        text = writing & (labels != candidate["label"])
        reading, label_rect = None, None
        for zone, anchor in _search_zones(candidate["box"], writing.shape, candidate["y"]):
            for mask, rect in _label_clusters(text, zone, anchor, words):
                attempt = _read_label(mask, classifier)
                if attempt is None:
                    continue
                if reading is None or (attempt.confident and not reading.confident):
                    reading = attempt
                    label_rect = to_frame(rect)
                if reading.confident:
                    break
            if reading is not None and reading.confident:
                break
        rank = 0 if reading is None else (2 if reading.confident else 1)
        if rank > best_rank:
            best_rank = rank
            if quarter_turns == 0:
                x0, x1, y = (panel.rect.x0 + candidate["x0"], panel.rect.x0 + candidate["x1"],
                             panel.rect.y0 + candidate["y"])
            else:
                x0, x1, y = candidate["x0"], candidate["x1"], candidate["y"]
            ends = [_point_back(candidate[key], candidate["y"], quarter_turns, shape)
                    for key in ("x0", "x1")]
            ends = [(panel.rect.x0 + px, panel.rect.y0 + py) for px, py in ends]
            best = ScaleBar(x0, x1, y, to_frame(Rect.from_slices(candidate["box"])),
                            candidate["capped"], reading, label_rect, quarter_turns, ends)
        if best_rank == 2:
            break
    return best, best_rank


#: Orientations in which a label is read (see _read_label): as it is, upside
#: down and mirrored either way, and for a label taller than wide also
#: turned by a quarter either way and mirrored.
_LABEL_VIEWS = (
    lambda m: m, lambda m: m[::-1, ::-1], lambda m: m[::-1], lambda m: m[:, ::-1],
)
_TALL_LABEL_VIEWS = (
    lambda m: np.rot90(m, 1), lambda m: np.rot90(m, 3),
    lambda m: np.rot90(m, 1)[::-1], lambda m: np.rot90(m, 1)[:, ::-1],
)


def _read_label(mask, classifier):
    """Read a label in every orientation it may have and keep the best
    reading: confident before doubtful, then the most similar to the
    prototypes (:attr:`glyphs.LabelReading.similarity`).

    A label may run across its bar rather than along it (a quarter turn),
    and the image may be a mirror image.  Mirrored text can read as
    something else, even confidently: "nm" turned upside down looks like
    "µm".  Such a misreading is always much less similar to the prototypes
    than the true reading of the same ink (0.41 to 0.61 against 0.66 to
    0.91 on the sample images), so every orientation is read and compared.
    """
    views = _LABEL_VIEWS + (_TALL_LABEL_VIEWS if mask.shape[0] > mask.shape[1] else ())
    best = None
    for view in views:
        reading = glyphs.read_label(np.ascontiguousarray(view(mask)), classifier)
        if reading is not None and (best is None or (reading.confident, reading.similarity)
                                    > (best.confident, best.similarity)):
            best = reading
    return best


def _point_back(x, y, quarter_turns, shape):
    """Where a point of a panel turned by ``np.rot90(panel, quarter_turns)``
    lies in the panel as stored (continuous coordinates; see
    :func:`_turned_back`)."""
    height, width = shape
    quarter_turns %= 4
    if quarter_turns == 1:
        return width - y, x
    if quarter_turns == 2:
        return width - x, height - y
    if quarter_turns == 3:
        return y, height - x
    return x, y


def _turned_back(rect, quarter_turns, shape):
    """Where a rectangle of a panel turned by ``np.rot90(panel, quarter_turns)``
    lies in the panel as stored (shape ``(height, width)``)."""
    height, width = shape
    x0, y0, x1, y1 = rect.x0, rect.y0, rect.x1, rect.y1
    quarter_turns %= 4
    if quarter_turns == 1:          # turned[r, c] = panel[c, width - 1 - r]
        return Rect(width - y1, x0, width - y0, x1)
    if quarter_turns == 2:          # turned[r, c] = panel[height - 1 - r, width - 1 - c]
        return Rect(width - x1, height - y1, width - x0, height - y0)
    if quarter_turns == 3:          # turned[r, c] = panel[height - 1 - c, r]
        return Rect(y0, height - x1, y1, height - x0)
    return rect
