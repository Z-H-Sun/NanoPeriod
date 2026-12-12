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

Only for a region the user selected (**Auto** in the calibration dialog,
:func:`find_scalebar_in`), and only when neither pass reads a bar with
confidence in any orientation, a third pass looks for a bar drawn over the
micrograph itself, without a background of its own
(:func:`find_overlay_bar_candidates`): it finds the ink by its colour
instead, and reads the label from glyphs of that colour.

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
#: ... and the nearest MAX_LINES lines of text above or below the bar.
MAX_LINES = 3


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


#: The soft bar's ends are weighed over this many columns beyond the ink's
#: box on either side (an anti-aliased or blurred end lies partly there).
END_PIXELS = 2


def _padded_weight(weight, labels, index, box, pad=END_PIXELS):
    """*weight* over the component *index* of *labels* and the unlabelled
    pixels around it (not other marks), over its *box* widened by *pad*
    columns on either side (zeros beyond the area)."""
    rows = box[0]
    start, stop = box[1].start - pad, box[1].stop + pad
    window = slice(max(0, start), min(weight.shape[1], stop))
    part = labels[rows, window]
    values = weight[rows, window] * ((part == index) | (part == 0))
    return np.pad(values, ((0, 0), (window.start - start, stop - window.stop)), mode="constant")


def _soft_bar_shape(component, weight, pad=0):
    """Decide whether a component of the soft ink is a scale bar, as
    :func:`_bar_shape` does for sharp ones, but tolerantly: one-pixel holes
    are closed first, the line is the thickest band of rows inked over at
    least 90 % of the width, and of the other rows up to :data:`SOFT_RAGGED`
    may break the pattern of a tick at each end and nothing between.

    The ends are not taken from the mask's edges, which move with the
    threshold when the bar is blurred, but from *weight* (each pixel's
    contrast above the noise), which reaches *pad* columns beyond the
    component on either side (:func:`_padded_weight`): a tick's centre is
    the weighted centre of its columns, a plain bar's length the area of its
    column profile relative to the profile's middle.  They are put on half
    pixels, like the bar line of the calibration dialog.

    Returns
    -------
    None or (capped, x0, x1, y)
        As :func:`_bar_shape`, relative to the component's box.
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
        inner = profile[pad:pad + width]
        plateau = float(np.median(inner[width // 4:width - width // 4] if width >= 4 else inner))
        middle = _weighted_centre(np.clip(profile, 0.0, plateau) if plateau > 0 else profile)
        if plateau <= 0 or middle is None:
            return None
        middle -= pad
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
    left = _weighted_centre(ticks[:, :pad + limit].sum(axis=0))
    right = _weighted_centre(ticks[:, pad + width - limit:].sum(axis=0))
    if left is None or right is None:
        return None
    return True, half(left - pad), half(width - limit + right), y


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
        shape = _soft_bar_shape(component, _padded_weight(weight, labels, index + 1, box),
                                END_PIXELS)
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
# Third pass (Auto only): a bar drawn over the micrograph
# ---------------------------------------------------------------------------
#: An overlaid bar and its label have no background of their own: they are
#: found by their ink instead, against the micrograph around each pixel (its
#: median colour within OVERLAY_WINDOW pixels): a bar or label may stand
#: partly on a dark and partly on a bright part of the micrograph, and black
#: on dark grey is ink there, the dark grey is not.  The micrograph is only
#: looked at around the user's region: as far again as the region is large,
#: and OVERLAY_REACH pixels at least (the label may stand beside the bar).
OVERLAY_WINDOW = 51
OVERLAY_REACH = 80
#: Ink colours are those of pixels in the region that differ from the
#: micrograph around them by at least OVERLAY_MIN_CONTRAST (largest of R, G,
#: B) and OVERLAY_SPREADS times the micrograph's typical difference: the
#: 25th percentile of the region's (a region around a bar alone, as the user
#: should select it, may be more than half bar) ...
OVERLAY_MIN_CONTRAST = 40
OVERLAY_SPREADS = 4.0
#: ... and are *flat*: like their neighbour to the left or right, or above
#: or below, within this many levels (a drawn shape is one colour, a
#: micrograph rarely repeats itself) ...
OVERLAY_FLAT = 10
#: ... grouped into at most this many colours, each within this many levels
#: of the most frequent colour of its group ...
OVERLAY_COLOURS = 3
OVERLAY_GROUP = 32
#: ... and ink of a colour is what lies within this share of the contrast
#: between the colour and the micrograph around it (blurred and compressed
#: edges partly); for the label a smaller share first, so that the darkest
#: (brightest) spots of the micrograph stay off its glyphs, whose strokes
#: are of the full colour.
OVERLAY_INK_SHARE = 0.5
OVERLAY_TEXT_SHARE = 0.3


def _local_colour(rgb, size=OVERLAY_WINDOW):
    """The median colour within *size* pixels around each pixel, channel
    by channel (on a grid three pixels apart, which is plenty for the
    micrograph behind a drawing)."""
    step = 3
    height, width = rgb.shape[:2]
    coarse = rgb[::step, ::step].astype(np.float32)
    middle = np.empty_like(coarse)
    for channel in range(coarse.shape[2]):
        middle[..., channel] = ndimage.median_filter(coarse[..., channel],
                                                     size=max(3, size // step), mode="nearest")
    return np.repeat(np.repeat(middle, step, axis=0), step, axis=1)[:height, :width]


def _flat(rgb, tolerance):
    """Pixels like a horizontal or vertical neighbour, within *tolerance*."""
    colours = rgb.astype(np.int16)
    flat = np.zeros(rgb.shape[:2], dtype=bool)
    across = np.abs(np.diff(colours, axis=1)).max(axis=2) <= tolerance
    down = np.abs(np.diff(colours, axis=0)).max(axis=2) <= tolerance
    flat[:, 1:] |= across
    flat[:, :-1] |= across
    flat[1:, :] |= down
    flat[:-1, :] |= down
    return flat


def _ink_colours(rgb, selected, background):
    """The colours drawn over the micrograph in the *selected* pixels: up to
    :data:`OVERLAY_COLOURS`, the most frequent first, judged against the
    micrograph around each pixel (*background*, see :func:`_local_colour`)."""
    pixels = rgb[selected].astype(np.float32)
    if pixels.shape[0] == 0:
        return []
    behind = background[selected]
    deviation = np.abs(pixels - behind).max(axis=1)
    far = deviation >= max(OVERLAY_MIN_CONTRAST,
                           OVERLAY_SPREADS * np.percentile(deviation, 25))
    flat = far & _flat(rgb, OVERLAY_FLAT)[selected]
    candidates, behind = pixels[flat], behind[flat]
    colours = []
    while candidates.shape[0] >= MIN_BAR_PIXELS and len(colours) < OVERLAY_COLOURS:
        # The most frequent colour (to OVERLAY_GROUP / 4 levels), and what
        # lies near it.
        step = OVERLAY_GROUP // 4
        keys, counts = np.unique((candidates // step).astype(np.int16), axis=0,
                                 return_counts=True)
        seed = keys[np.argmax(counts)] * step + step // 2
        near = np.abs(candidates - seed).max(axis=1) <= OVERLAY_GROUP // 2
        colour = np.median(candidates[near], axis=0)
        contrast = float(np.median(np.abs(behind[near] - colour).max(axis=1)))
        if near.sum() >= MIN_BAR_PIXELS and contrast >= OVERLAY_MIN_CONTRAST:
            colours.append(colour)
        candidates, behind = candidates[~near], behind[~near]
    return colours


def _without_specks(mask):
    """*mask* without components of fewer than three pixels."""
    labels, count = ndimage.label(mask, structure=_EIGHT_CONNECTED)
    if not count:
        return mask
    sizes = ndimage.sum(mask, labels, index=np.arange(1, count + 1))
    specks = [i + 1 for i, size in enumerate(sizes) if size < 3]
    return mask & ~np.isin(labels, specks) if specks else mask


def find_overlay_bar_candidates(rgb, selected):
    """Find bars drawn over the micrograph in the *selected* pixels of an
    area (the user's region), however coloured, light or dark: the third
    pass (Auto only, see ``find_scalebar_in``).

    Neither a panel's background nor its noise can be relied on: the bar
    and its label are found by their own colour (:func:`_ink_colours`),
    against the micrograph around them (:func:`_local_colour`).  For each
    colour, the ink is what lies near it compared with the micrograph
    around, weighted by how near (an anti-aliased or blurred pixel counts in
    part); bars are shaped as in the soft pass (:func:`_soft_bar_shape`: a
    solid bar or a capped one), a solid one standing clear at its ends, and
    bars must lie in the selection.  Only the surroundings of the selection
    are looked at (:data:`OVERLAY_REACH`).

    Returns
    -------
    list of (candidates, labels, texts)
        One entry per ink colour: the candidates and component labels as
        :func:`find_bar_candidates` gives them, and the ink of that colour
        without specks for the label: strictly, and as loosely as the bar.
    """
    rows, columns = np.nonzero(selected)
    if rows.size == 0:
        return []
    height, width = selected.shape
    y0, y1, x0, x1 = rows.min(), rows.max() + 1, columns.min(), columns.max() + 1
    reach = max(OVERLAY_REACH, y1 - y0, x1 - x0)
    near = (slice(max(0, y0 - reach), min(height, y1 + reach)),
            slice(max(0, x0 - reach), min(width, x1 + reach)))
    background = np.zeros(rgb.shape, dtype=np.float32)
    background[near] = _local_colour(rgb[near])
    looked = np.zeros(selected.shape, dtype=bool)
    looked[near] = True
    colours = _ink_colours(rgb, selected, background)
    shortest = max(MIN_BAR_PIXELS, MIN_BAR_FRACTION * selected.sum(axis=1).max())
    found = []
    for colour in colours:
        distance = np.abs(rgb.astype(np.float32) - colour).max(axis=2)
        around = np.abs(background - colour).max(axis=2) * looked
        valid = around >= OVERLAY_MIN_CONTRAST
        weight = np.clip(1.0 - distance / np.maximum(around, 1.0), 0.0, 1.0) * valid
        ink = (distance <= OVERLAY_INK_SHARE * around) & valid
        # The label's ink: strictly near the colour (else as loosely as the
        # bar's, for glyphs whose colour compression has smeared), without
        # specks of the micrograph that happen to have it.
        texts = [_without_specks((distance <= share * around) & valid)
                 for share in (OVERLAY_TEXT_SHARE, OVERLAY_INK_SHARE)]
        # The bars of the ink as it is; then with parts one pixel apart
        # taken together (an anti-aliased column between a tick and the line
        # may fall short of the ink), each measured on its own ink.  (Not
        # first: over a bright micrograph, specks a pixel away would spoil
        # the bar's shape.)
        # (A colour without bars is kept for its text: JPEG may give the
        # thin strokes of coloured glyphs a paler colour than the bar's.)
        plain, _ = ndimage.label(ink, structure=_EIGHT_CONNECTED)
        found.append((_overlay_bars(plain, weight, selected, shortest), plain, texts))
        joined, _ = ndimage.label(ndimage.binary_dilation(ink, structure=_EIGHT_CONNECTED),
                                  structure=_EIGHT_CONNECTED)
        joined *= ink
        candidates = _overlay_bars(joined, weight, selected, shortest)
        if candidates:
            found.append((candidates, joined, texts))
    return found


def _overlay_bars(labels, weight, selected, shortest):
    """The bar candidates among the components *labels* of an overlay's ink
    (see :func:`find_overlay_bar_candidates`): at least *shortest* pixels
    wide, reaching into the *selected* pixels, shaped as a bar."""
    candidates = []
    for index, wide in enumerate(ndimage.find_objects(labels)):
        if wide is None:
            continue
        inked = np.nonzero(labels[wide] == index + 1)
        box = (slice(wide[0].start + inked[0].min(), wide[0].start + inked[0].max() + 1),
               slice(wide[1].start + inked[1].min(), wide[1].start + inked[1].max() + 1))
        if box[1].stop - box[1].start < shortest or not selected[box].any():
            continue
        component = labels[box] == index + 1
        shape = _soft_bar_shape(component, _padded_weight(weight, labels, index + 1, box),
                                END_PIXELS)
        if shape is None:
            continue
        capped, x0, x1, y = shape
        if not capped and not _stands_clear(weight, box, 1.0):
            continue
        candidates.append({"capped": capped, "x0": box[1].start + x0, "x1": box[1].start + x1,
                           "y": box[0].start + y, "box": box, "label": index + 1})
    candidates.sort(key=lambda c: (not c["capped"], -(c["x1"] - c["x0"])))
    return candidates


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
        nearest = bands[::-1]                     # the line nearest to the bar first
    elif placement == "below":
        nearest = bands
    else:                                         # beside: the tallest line level with the bar
        nearest = [max(bands, key=lambda b: b[1] - b[0])]
    # With words (Auto) also the next lines out, MAX_LINES in all: a speck
    # of the micrograph nearer to an overlaid bar may pass for a line.
    # The line is followed over the whole width, not only the zone's: a
    # label wider than the zone (much wider than a short bar, or not
    # centred on it) is read whole; its clusters must reach into the zone.
    rows = text[y0:y1]
    found = []
    for band in nearest[:MAX_LINES if words else 1]:
        found.extend(_line_clusters(rows, (y0, y1, 0, text.shape[1]), band, anchor, words,
                                    keep=(x0, x1)))
    if placement in ("above", "below"):
        found.extend(_turned_label_clusters(window, (y0, x0), (bar_x0 - x0, bar_x1 - x0),
                                            placement))
    return found


def _line_clusters(window, zone, band, anchor, words, keep=None):
    """The candidate labels of one line of text (the rows *band* of
    *window*), see :func:`_label_clusters`; only clusters that reach into
    the columns *keep* (``(x0, x1)``, panel coordinates) if given."""
    y0, y1, x0, x1 = zone
    bar_x0, bar_x1, placement = anchor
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
    if keep is not None:
        clusters = [c for c in clusters if c[0] < keep[1] - x0 and c[1] > keep[0] - x0]
        if not clusters:
            return []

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


def find_scalebar_in(image, rect, tolerance=0, classifier=None, area=None, overlay=True):
    """Locate and read a scale bar inside the rectangle *rect* of the frame
    (a region the user selected).

    The bar must lie inside *rect*; its label is looked for as in a panel
    (the text nearest to the bar, above, below or beside it), inside *area*
    (by default *rect* itself): e.g. the whole annotation panel, so that a
    region around the bar alone is enough.  *area* is searched like a panel
    whose background is its most frequent colour.  As the user pointed at
    the bar, its label may also be a part of a longer line of text (see
    *words* in :func:`_label_clusters`).

    With *overlay*, if neither pass for a panel reads a bar with confidence,
    a third one looks for a bar drawn over the micrograph itself, without a
    background of its own (see :func:`find_overlay_bar_candidates`).

    Parameters
    ----------
    image : sem_image.SEMImage
    rect : Rect
    tolerance : int
        Noise of the background in 8-bit levels (see ``databar.DataBar``).
    area : Rect, optional
        Where the label may be; it should contain *rect*.
    overlay : bool
        Whether to look for an overlaid bar too.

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
                     within=rect, words=True, overlay=overlay)


def _panel_turns(panel):
    """The quarter turns to try for a panel: a wide one as it is, else upside
    down; a tall one turned by a quarter either way.  (The image may have
    been turned by a multiple of 90 degrees; the bar's length does not
    change.)  The other two ways come last, for a bar drawn across a tall
    panel or along a wide one."""
    return (0, 2, 1, 3) if panel.rect.width >= panel.rect.height else (1, 3, 0, 2)


def _best_bar(image, panels, classifier, within=None, words=False, overlay=False):
    """The best bar of all *panels* (see :func:`find_scalebar`), of those
    inside the frame rectangle *within* if given (*words*: see
    :func:`_label_clusters`); with *overlay*, failing a confident reading,
    an overlaid bar inside *within* (see :func:`_read_overlay`)."""
    best, best_rank = None, -1
    for panel in panels:
        for quarter_turns in _panel_turns(panel):
            bar, rank = _read_panel(image, panel, quarter_turns, classifier, within, words)
            if rank > best_rank:
                best, best_rank = bar, rank
            if best_rank == 2:
                return best
    if overlay and within is not None:
        # Only now, after every way of reading a panel has failed.
        for panel in panels:
            for quarter_turns in _panel_turns(panel):
                bar, rank = _read_overlay(image, panel, quarter_turns, classifier, within, words)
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


def _read_overlay(image, panel, quarter_turns, classifier, within, words):
    """Find and read a bar drawn over the micrograph inside the frame
    rectangle *within*, in the area *panel* turned by *quarter_turns* (as
    :func:`_read_panel`): the third pass (see
    :func:`find_overlay_bar_candidates`).  Each candidate's label is read
    from the ink of its own colour (strictly, then loosely), else from the
    ink of every colour found.

    Returns
    -------
    (ScaleBar or None, int)
        As :func:`_read_panel`.
    """
    region = panel.rect.slices
    rgb = np.ascontiguousarray(np.rot90(image.rgb(region), quarter_turns))
    shape = (panel.rect.height, panel.rect.width)

    def to_frame(rect):
        return _turned_back(rect, quarter_turns, shape).shifted(panel.rect.x0, panel.rect.y0)

    selected = np.zeros(shape, dtype=bool)
    selected[max(0, within.y0 - panel.rect.y0):max(0, within.y1 - panel.rect.y0),
             max(0, within.x0 - panel.rect.x0):max(0, within.x1 - panel.rect.x0)] = True
    selected = np.ascontiguousarray(np.rot90(selected, quarter_turns))
    inks = find_overlay_bar_candidates(rgb, selected)
    every = np.zeros(rgb.shape[:2], dtype=bool)
    for _, _, texts in inks:
        every |= texts[0]
    best, best_rank = None, -1
    for candidates, labels, texts in inks:
        for writing in list(texts) + [every]:
            bar, rank = _read_candidates(candidates, labels, writing, panel, quarter_turns,
                                         classifier, within, words, to_frame, shape)
            if rank > best_rank:
                best, best_rank = bar, rank
            if best_rank == 2:
                return best, best_rank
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
