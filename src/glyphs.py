# -*- coding: utf-8 -*-
"""A tiny built-in reader for scale-bar labels such as ``200 nm`` or ``1 µm``.

Why a reader of its own?
------------------------
A scale-bar label uses a very small alphabet (ten digits, a decimal point and
the units ``nm``, ``µm``/``um`` and ``mm``), is rendered by the computer (no
handwriting, no perspective, no noise) and obeys a rigid grammar
(``<number> <unit>``).  A general OCR engine is overkill for this, and it is
an external program that many users do not have installed.  This module
solves the restricted problem with NumPy alone.

How it works
------------
1. **Segmentation.**  Each connected ink component (8-connectivity) of the
   label is one glyph.  Unlike column projections, this also separates the
   overlapping bounding boxes of italic text.
2. **Number / unit split.**  The glyphs are ordered left to right; the first
   ``k`` form the number and the remaining one to three form the unit.  Every
   possible ``k`` is tried.  The unit is recognised *as a whole* (the ink of
   its components is merged), because the letters of ``nm`` or ``mm``
   frequently touch each other, which would defeat letter-by-letter reading.
3. **Features.**  The tight bounding box of a digit (or of the unit) is
   resampled to a small fixed grid by area averaging, which removes size.
   What this normalisation destroys is added back as extra features: the
   aspect ratio, the height and the descent relative to the digits of the
   line (``nm`` is shorter than a digit, ``µm`` reaches below the baseline)
   and, for digits, the number of enclosed holes (``8``: two, ``0``: one,
   ``3``: none).
4. **Two independent judges.**

   * A *softmax regression* (a linear classifier, trained on thousands of
     renderings in many fonts, see ``tools/build_glyph_data.py``) turns the
     features into a probability for every symbol.  It decides.
   * A *prototype matcher* correlates the grid with a few typical shapes of
     the chosen symbol.  It verifies: a softmax always answers, even when
     shown something that is not a digit at all, whereas a low similarity
     reveals that the ink does not look like the symbol it was taken for.

5. **Grammar and prior.**  The candidates of all glyphs are combined; only
   combinations that form a valid label count.  Each candidate weighs in
   with its probability times a plausibility derived from its similarity, so
   that an interpretation which forces a letter into the role of a digit
   (a wrong number/unit split) counts for little.  A mild prior favours the
   round numbers that scale bars almost always show (``100``, not ``108``).
   The weights of all valid readings are normalised, which yields the
   posterior probability of the winner.

A reading is reported as *confident* only if its posterior probability is
high **and** every glyph resembles its prototype, so that callers can refuse
a doubtful result instead of silently producing a wrong scale.
``tools/build_glyph_data.py --evaluate`` measures the error rates on font
families that were held out from training.
"""

import itertools
import re

import numpy as np
from PIL import Image
from scipy import ndimage

import units
from compat import RESAMPLE_BOX

__all__ = ["DIGIT_GRID", "UNIT_GRID", "MICRO", "Glyph", "LabelReading",
           "PrototypeSet", "SymbolModel", "GlyphClassifier", "normalize", "count_holes",
           "glyph_features", "segment_glyphs", "merge_glyphs", "read_label"]

#: Normalised grid of a digit, and of a whole unit: (columns, rows).
DIGIT_GRID = (10, 14)
UNIT_GRID = (24, 12)

#: The micro sign.  A unit written ``um`` is reported as ``µm``.
MICRO = u"µ"

#: Weight of the aspect-ratio mismatch in the prototype similarity,
#: per unit of ``|ln(aspect ratio)|`` difference.
W_ASPECT = 0.35

#: Candidates kept per glyph, and what a candidate needs to be considered.
TOP_CANDIDATES = 3
MIN_CANDIDATE_PROBABILITY = 0.02
MIN_CANDIDATE_SIMILARITY = 0.35
#: Similarity from which a shape counts as a fully plausible symbol.
GOOD_SIMILARITY = 0.75
#: Relative prior weight of a digit that does not fit the usual pattern
#: (first digit 1-5, all following digits 0).
ATYPICAL_DIGIT_WEIGHT = 0.35
#: A unit consists of at most this many ink components.
MAX_UNIT_PARTS = 3
#: Thresholds of :attr:`LabelReading.confident`.
MIN_PROBABILITY = 0.90
MIN_SIMILARITY = 0.50

_EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)
_NUMBER_RE = re.compile(r"^(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$")


# ---------------------------------------------------------------------------
# Glyphs and their features
# ---------------------------------------------------------------------------
def normalize(mask, grid):
    """Resample the tight bounding box of an ink mask to a fixed grid.

    Parameters
    ----------
    mask : ndarray of bool
        Ink mask (extra empty margin is fine).
    grid : (int, int)
        Target ``(columns, rows)``.

    Returns
    -------
    cells : ndarray of float32, shape (rows, columns)
        Ink coverage of each cell, 0..1.
    aspect : float
        Width / height of the tight bounding box.
    """
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    tight = mask[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    picture = Image.fromarray(tight.astype(np.uint8) * 255).resize(grid, RESAMPLE_BOX)
    return np.asarray(picture, dtype=np.float32) / 255.0, tight.shape[1] / float(tight.shape[0])


def count_holes(mask):
    """Number of background regions completely enclosed by ink.

    Evaluated at the native resolution of the glyph, with 4-connected
    background (the counterpart of 8-connected ink).
    """
    ink = np.pad(np.asarray(mask, dtype=bool), 1, mode="constant")
    _, regions = ndimage.label(~ink)
    return regions - 1                      # the outside is one region


class Glyph(object):
    """One connected ink component of a text line (or several merged ones).

    Attributes
    ----------
    mask : ndarray of bool
        Ink, cropped to the bounding box.
    x0, y0, x1, y1 : int
        Bounding box inside the label mask (half-open).
    """

    def __init__(self, mask, x0, y0):
        self.mask = np.asarray(mask, dtype=bool)
        self.x0, self.y0 = int(x0), int(y0)
        self.y1, self.x1 = self.y0 + self.mask.shape[0], self.x0 + self.mask.shape[1]

    @property
    def width(self):
        return self.x1 - self.x0

    @property
    def height(self):
        return self.y1 - self.y0


def segment_glyphs(mask):
    """Split an ink mask into connected components, ordered left to right.

    Parameters
    ----------
    mask : ndarray of bool, shape (h, w)
        True where there is ink.

    Returns
    -------
    list of Glyph
    """
    labels, _ = ndimage.label(mask, structure=_EIGHT_CONNECTED)
    glyphs = []
    for index, box in enumerate(ndimage.find_objects(labels)):
        glyphs.append(Glyph(labels[box] == index + 1, box[1].start, box[0].start))
    glyphs.sort(key=lambda g: (g.x0, g.y0))
    return glyphs


def merge_glyphs(glyphs):
    """Combine several glyphs into one (used for the unit of a label)."""
    x0 = min(g.x0 for g in glyphs)
    y0 = min(g.y0 for g in glyphs)
    x1 = max(g.x1 for g in glyphs)
    y1 = max(g.y1 for g in glyphs)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    for g in glyphs:
        mask[g.y0 - y0:g.y1 - y0, g.x0 - x0:g.x1 - x0] |= g.mask
    return Glyph(mask, x0, y0)


def glyph_features(glyph, grid, digit_height, baseline, with_holes):
    """Feature vector of a glyph, as used for training and for reading.

    Parameters
    ----------
    glyph : Glyph
    grid : (int, int)
        ``(columns, rows)`` of the normalised shape.
    digit_height : float
        Height of the digits of the line in pixels.
    baseline : float
        Row of the lower edge of the digits.
    with_holes : bool
        Append the hole count (one-hot: none, one, two or more).

    Returns
    -------
    cells : ndarray, shape (rows, columns)
        The normalised shape.
    vector : ndarray, shape (rows * columns + 3 [+ 3],)
        ``cells`` flattened, then ``ln(aspect)``, relative height, relative
        descent and optionally the hole indicators.
    """
    cells, aspect = normalize(glyph.mask, grid)
    extra = [np.log(aspect), glyph.height / float(digit_height),
             (glyph.y1 - baseline) / float(digit_height)]
    if with_holes:
        holes = count_holes(glyph.mask)
        extra += [float(holes == 0), float(holes == 1), float(holes >= 2)]
    return cells, np.concatenate([cells.ravel().astype(np.float64), extra])


# ---------------------------------------------------------------------------
# The two judges
# ---------------------------------------------------------------------------
def _unit_rows(grids):
    """Mean-centre and L2-normalise each row (for normalised correlation)."""
    grids = np.asarray(grids, dtype=np.float64).reshape(len(grids), -1)
    grids = grids - grids.mean(axis=1, keepdims=True)
    norm = np.sqrt((grids ** 2).sum(axis=1, keepdims=True))
    return grids / np.maximum(norm, 1e-9)


class PrototypeSet(object):
    """Typical shapes of each symbol, for verifying a classification.

    Parameters
    ----------
    names : sequence of str
        Symbol of each prototype (``"7"``, ``"nm"``, ...).
    cells : array, shape (n, rows, columns)
        Ink coverage 0..1.
    aspects : array, shape (n,)
        Width / height of the symbols the prototypes were made from.
    """

    def __init__(self, names, cells, aspects):
        self.names = list(names)
        self._unit = _unit_rows(cells)
        self._log_aspect = np.log(np.asarray(aspects, dtype=np.float64))

    def similarity(self, cells, log_aspect):
        """Best match of a normalised shape with the prototypes of each symbol.

        Returns
        -------
        dict
            ``{symbol: similarity}``; 1 is a perfect match.  The value is the
            normalised correlation, reduced when the aspect ratios differ.
        """
        value = self._unit.dot(_unit_rows([cells])[0])
        value = value - W_ASPECT * np.abs(log_aspect - self._log_aspect)
        best = {}
        for name, score in zip(self.names, value):
            if score > best.get(name, -np.inf):
                best[name] = float(score)
        return best


class SymbolModel(object):
    """Recogniser for one kind of symbol (the digits, or the units).

    Parameters
    ----------
    grid : (int, int)
        ``(columns, rows)`` of the normalised shape.
    names : sequence of str
        The symbols, in the column order of *weights*.
    weights : array, shape (n_features, n_symbols)
    bias : array, shape (n_symbols,)
        Softmax regression: ``probabilities = softmax(features . weights + bias)``.
    prototypes : PrototypeSet
    with_holes : bool
        Whether the feature vector includes the hole count.
    """

    def __init__(self, grid, names, weights, bias, prototypes, with_holes):
        self.grid = (int(grid[0]), int(grid[1]))
        self.names = list(names)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.bias = np.asarray(bias, dtype=np.float64)
        self.prototypes = prototypes
        self.with_holes = bool(with_holes)

    def classify(self, glyph, digit_height, baseline):
        """Judge a glyph.

        Returns
        -------
        list of (str, float, float)
            ``(symbol, probability, similarity)``, most probable first.
        """
        cells, vector = glyph_features(glyph, self.grid, digit_height, baseline, self.with_holes)
        logits = vector.dot(self.weights) + self.bias
        logits = logits - logits.max()
        probability = np.exp(logits)
        probability = probability / probability.sum()
        similarity = self.prototypes.similarity(cells, vector[cells.size])
        ranked = [(name, float(p), similarity.get(name, -1.0))
                  for name, p in zip(self.names, probability)]
        ranked.sort(key=lambda item: -item[1])
        return ranked


class GlyphClassifier(object):
    """The digit and unit models used by :func:`read_label`."""

    _default = None

    def __init__(self, digits, units):
        self.digits = digits
        self.units = units

    @classmethod
    def default(cls):
        """The classifier built from the data shipped with NanoPeriod."""
        if cls._default is None:
            import _glyph_data as data
            if tuple(data.DIGIT_GRID) != DIGIT_GRID or tuple(data.UNIT_GRID) != UNIT_GRID:
                raise RuntimeError("The glyph data does not match this version of the "
                                   "reader; rebuild it with tools/build_glyph_data.py.")
            cls._default = cls(_model_from_data(DIGIT_GRID, data.DIGITS, True),
                               _model_from_data(UNIT_GRID, data.UNITS, False))
        return cls._default


def _model_from_data(grid, record, with_holes):
    """Build a :class:`SymbolModel` from a record of the data module."""
    columns, rows = grid
    names = list(record["names"])
    weights = np.array(record["weights"], dtype=np.float64).reshape(-1, len(names))
    shapes = record["prototypes"]
    cells = np.empty((len(shapes), rows, columns), dtype=np.float64)
    for index, (_, _, text) in enumerate(shapes):
        cells[index] = (np.array([int(c, 16) for c in text], dtype=np.float64) / 15.0
                        ).reshape(rows, columns)
    prototypes = PrototypeSet([s[0] for s in shapes], cells, [s[1] for s in shapes])
    return SymbolModel(grid, names, weights, record["bias"], prototypes, with_holes)


# ---------------------------------------------------------------------------
# Reading a label
# ---------------------------------------------------------------------------
class LabelReading(object):
    """Result of reading a scale-bar label.

    Attributes
    ----------
    text : str
        Normalised text, e.g. ``"200 nm"``.
    value_nm : float
        The length in nanometres.
    probability : float
        Posterior probability of this value among all valid readings (0..1).
    similarity : float
        Resemblance of the *worst* glyph to the prototypes of the symbol it
        was read as (1 = perfect).
    """

    def __init__(self, text, value_nm, probability, similarity):
        self.text = text
        self.value_nm = float(value_nm)
        self.probability = float(probability)
        self.similarity = float(similarity)

    @property
    def ascii_text(self):
        """:attr:`text` in plain ASCII, the unit as :data:`units.UNIT_TO_NM`
        spells it (``"1 um"``)."""
        number, unit = self.text.rsplit(u" ", 1)
        return u"%s %s" % (number, units.normalize_unit(unit))

    @property
    def confident(self):
        """True if the reading is good enough to be used without asking."""
        return self.probability >= MIN_PROBABILITY and self.similarity >= MIN_SIMILARITY

    def __repr__(self):
        return "LabelReading(%r, probability=%.3f, similarity=%.2f)" % (
            self.text, self.probability, self.similarity)


def _is_point(glyph, digit_height, baseline):
    """A decimal point: a small blob sitting on the baseline."""
    return (glyph.height <= 0.4 * digit_height and glyph.width <= 0.5 * digit_height
            and abs(glyph.y1 - baseline) <= 0.2 * digit_height)


def _plausibility(similarity):
    """How much a shape looks like a symbol at all, from 0 to 1.

    The softmax only chooses *between* symbols; shown a letter, it still
    names a digit with confidence.  The similarity to the prototypes tells
    whether the ink resembles that symbol in the first place, and this
    factor carries that information into the weight of a reading: 0 at
    :data:`MIN_CANDIDATE_SIMILARITY`, rising smoothly to 1 at
    :data:`GOOD_SIMILARITY`.
    """
    ramp = (similarity - MIN_CANDIDATE_SIMILARITY) / (GOOD_SIMILARITY - MIN_CANDIDATE_SIMILARITY)
    return min(max(ramp, 0.0), 1.0) ** 2


def _candidates(ranked):
    """Keep the usable interpretations of a glyph as ``(symbol, weight,
    similarity)``, the weight being probability times plausibility."""
    return [(name, probability * _plausibility(similarity), similarity)
            for name, probability, similarity in ranked[:TOP_CANDIDATES]
            if probability >= MIN_CANDIDATE_PROBABILITY and similarity > MIN_CANDIDATE_SIMILARITY]


def read_label(mask, classifier=None):
    """Read a scale-bar label from an ink mask.

    Parameters
    ----------
    mask : ndarray of bool, shape (h, w)
        True where the label is inked.  It must contain one line of text with
        the label and nothing else; every ink component has to be accounted
        for, otherwise nothing is returned.
    classifier : GlyphClassifier, optional

    Returns
    -------
    LabelReading or None
        ``None`` if the ink does not form ``<number> <unit>``.
    """
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return None
    classifier = classifier or GlyphClassifier.default()
    glyphs = segment_glyphs(mask)
    if not 2 <= len(glyphs) <= 12:
        return None

    # value_nm -> [summed weight, weight of best combination, its text, its similarity]
    readings = {}
    for split in range(max(1, len(glyphs) - MAX_UNIT_PARTS), len(glyphs)):
        number, unit = glyphs[:split], merge_glyphs(glyphs[split:])
        # Digits all have the same height and stand on the baseline; the
        # decimal point is much smaller and therefore disturbs neither.
        digit_height = float(max(g.height for g in number))
        tall = [g for g in number if g.height >= 0.6 * digit_height]
        baseline = float(np.median([g.y1 for g in tall]))

        options = []
        for position, glyph in enumerate(number):
            if _is_point(glyph, digit_height, baseline):
                options.append([(".", 1.0, 1.0)])
                continue
            choices = []
            for name, probability, similarity in _candidates(
                    classifier.digits.classify(glyph, digit_height, baseline)):
                typical = name in "12345" if position == 0 else name == "0"
                choices.append((name, probability * (1.0 if typical else ATYPICAL_DIGIT_WEIGHT),
                                similarity))
            options.append(choices)
        unit_options = _candidates(classifier.units.classify(unit, digit_height, baseline))
        if not unit_options or not all(options):
            continue

        for combination in itertools.product(*options):
            text = "".join(name for name, _, _ in combination)
            if not _NUMBER_RE.match(text):
                continue
            for unit_name, unit_probability, unit_similarity in unit_options:
                label = u"%s %s" % (text, unit_name)
                value = units.parse_length(label)
                if value is None:
                    continue
                weight = unit_probability
                for _, probability, _ in combination:
                    weight *= probability
                similarity = min([s for _, _, s in combination] + [unit_similarity])
                entry = readings.setdefault(value, [0.0, 0.0, label, similarity])
                entry[0] += weight
                if weight > entry[1]:
                    entry[1:] = [weight, label, similarity]
    if not readings:
        return None
    total = sum(entry[0] for entry in readings.values())
    value, entry = max(readings.items(), key=lambda item: item[1][0])
    return LabelReading(entry[2], value, entry[0] / total, entry[3])
