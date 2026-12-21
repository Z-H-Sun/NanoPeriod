#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build ``src/_glyph_data.py``, the trained data of the label reader.

This is a developer tool; NanoPeriod itself never runs it.  It renders the
ten digits and the units (nm, um, µm, mm) with every font it can find, in
regular/bold/italic styles and at many sizes, *without* anti-aliasing
(scale-bar labels are bilevel).  Each rendering is reduced to the same
features the reader computes at run time (``glyphs.glyph_features``).
From these samples the tool derives, separately for digits and for units,

* a softmax regression (multinomial logistic regression, L2 regularised,
  fitted with L-BFGS), stored with the feature standardisation folded into
  the weights, and
* a few prototype shapes per symbol (k-means centroids of the grids).

Usage::

    python tools/build_glyph_data.py              # rebuild the data module
    python tools/build_glyph_data.py --evaluate   # leave-one-family-out test only

The evaluation holds out one font *family* at a time, trains on the remaining
families and reads whole labels rendered with the held-out family, i.e. it
measures how well the reader copes with fonts it has never seen.

The shipped data was built on Windows 11 (Arial, Arial Narrow, Tahoma,
Verdana, Segoe UI, Microsoft Sans Serif, Calibri, Trebuchet, Times New Roman,
Courier New, Consolas, Lucida Console, Georgia, Franklin Gothic, Candara,
Corbel, Bahnschrift) plus the DejaVu Sans fonts bundled with Matplotlib.
"""

from __future__ import print_function

import argparse
import io
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import optimize
from scipy.cluster.vq import kmeans2

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)

import glyphs
import units  # noqa: E402  (needs SRC on the path)

MICRO = glyphs.MICRO
DIGITS = u"0123456789"
#: rendered text -> unit name reported by the reader
UNIT_TEXTS = ((u"nm", u"nm"), (MICRO + u"m", MICRO + u"m"), (u"um", MICRO + u"m"), (u"mm", u"mm"))
SIZES = (10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 32, 40)
PROTOTYPES_PER_SYMBOL = 8
L2 = 1e-3
#: Each sample is repeated this often with jittered line metrics, because the
#: reader estimates digit height and baseline from the label itself.
JITTER_COPIES = 2
JITTER_SIGMA = 0.04
SEED = 20261128

# family -> font file stems (regular, bold, italic, bold italic where present)
FAMILIES = (
    ("arial", ("arial", "arialbd", "ariali", "arialbi")),
    ("arial narrow", ("ARIALN", "ARIALNB", "ARIALNI", "ARIALNBI")),
    ("tahoma", ("tahoma", "tahomabd")),
    ("verdana", ("verdana", "verdanab", "verdanai", "verdanaz")),
    ("segoe ui", ("segoeui", "segoeuib", "segoeuii", "segoeuiz")),
    ("ms sans serif", ("micross",)),
    ("calibri", ("calibri", "calibrib", "calibrii", "calibriz")),
    ("trebuchet", ("trebuc", "trebucbd", "trebucit", "trebucbi")),
    ("times", ("times", "timesbd", "timesi", "timesbi")),
    ("courier new", ("cour", "courbd", "couri", "courbi")),
    ("consolas", ("consola", "consolab", "consolai", "consolaz")),
    ("lucida console", ("lucon",)),
    ("georgia", ("georgia", "georgiab")),
    ("franklin gothic", ("framd", "framdit")),
    ("candara", ("candara",)),
    ("corbel", ("corbel",)),
    ("bahnschrift", ("bahnschrift",)),
    ("dejavu sans", ("DejaVuSans", "DejaVuSans-Bold", "DejaVuSans-Oblique",
                     "DejaVuSans-BoldOblique")),
)

TEST_LABELS = (u"100 nm", u"200 nm", u"300 nm", u"400 nm", u"500 nm", u"20 nm", u"30 nm",
               u"2 nm", u"1 " + MICRO + u"m", u"2 " + MICRO + u"m", u"3 " + MICRO + u"m",
               u"5 " + MICRO + u"m", u"10 " + MICRO + u"m", u"20 " + MICRO + u"m",
               u"50 " + MICRO + u"m", u"100 " + MICRO + u"m", u"200 " + MICRO + u"m",
               u"1 mm", u"2 mm", u"1.5 " + MICRO + u"m", u"2.00um", u"10um",
               # values a round-number prior must not "correct":
               u"60 nm", u"80 nm", u"700 nm", u"900 nm", u"46 nm", u"138 nm")


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def font_directories():
    """Directories searched for ``<stem>.ttf``."""
    found = []
    windir = os.environ.get("WINDIR")
    if windir:
        found.append(os.path.join(windir, "Fonts"))
    found += ["/usr/share/fonts/truetype/msttcorefonts", "/usr/share/fonts/truetype/dejavu",
              "/Library/Fonts", "/System/Library/Fonts/Supplemental"]
    try:
        import matplotlib
        found.append(os.path.join(matplotlib.get_data_path(), "fonts", "ttf"))
    except ImportError:
        pass
    return [d for d in found if os.path.isdir(d)]


def find_font(stem, directories):
    for directory in directories:
        for name in (stem + ".ttf", stem.lower() + ".ttf", stem + ".TTF"):
            path = os.path.join(directory, name)
            if os.path.exists(path):
                return path
    return None


def render(text, font, size):
    """Bilevel rendering of *text*; returns a boolean ink mask."""
    picture = Image.new("1", (size * (len(text) + 3), size * 3), 0)
    ImageDraw.Draw(picture).text((size, size // 2), text, fill=1, font=font)
    return np.asarray(picture, dtype=bool)


def collect_samples(verbose=True):
    """Render every symbol with every font.

    Returns
    -------
    (digit_samples, unit_samples) : two lists of dict
        Each record holds the font, the symbol name and its features.
    """
    directories = font_directories()
    digit_samples, unit_samples = [], []
    for family, stems in FAMILIES:
        for stem in stems:
            path = find_font(stem, directories)
            if path is None:
                if verbose:
                    print("  font not found, skipped: %s" % stem)
                continue
            for size in SIZES:
                font = ImageFont.truetype(path, size)
                zero = render(u"0", font, size)
                rows = np.flatnonzero(zero.any(axis=1))
                digit_height = float(rows[-1] - rows[0] + 1)
                baseline = float(rows[-1] + 1)

                def record(glyph, name, grid, with_holes):
                    cells, vector = glyphs.glyph_features(glyph, grid, digit_height, baseline,
                                                          with_holes)
                    return {"family": family, "path": path, "size": size, "name": name,
                            "cells": cells.ravel().astype(np.float64), "vector": vector,
                            "aspect": float(np.exp(vector[cells.size]))}

                for char in DIGITS:
                    pieces = glyphs.segment_glyphs(render(char, font, size))
                    if len(pieces) == 1:        # a digit broken at this size teaches nothing
                        digit_samples.append(record(pieces[0], char, glyphs.DIGIT_GRID, True))
                for text, name in UNIT_TEXTS:
                    pieces = glyphs.segment_glyphs(render(text, font, size))
                    if 1 <= len(pieces) <= glyphs.MAX_UNIT_PARTS:
                        unit_samples.append(record(glyphs.merge_glyphs(pieces), name,
                                                   glyphs.UNIT_GRID, False))
    return digit_samples, unit_samples


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_softmax(features, targets, classes, l2=L2):
    """Fit ``softmax(features . W + b)`` by L-BFGS; returns ``(W, b)``."""
    count, dimension = features.shape
    onehot = np.eye(classes)[targets]

    def objective(parameters):
        weights = parameters[:dimension * classes].reshape(dimension, classes)
        bias = parameters[dimension * classes:]
        logits = features.dot(weights) + bias
        logits -= logits.max(axis=1, keepdims=True)
        probability = np.exp(logits)
        probability /= probability.sum(axis=1, keepdims=True)
        loss = (-np.log(probability[np.arange(count), targets] + 1e-300).mean()
                + 0.5 * l2 * (weights ** 2).sum())
        gradient = (probability - onehot) / count
        return loss, np.concatenate([(features.T.dot(gradient) + l2 * weights).ravel(),
                                     gradient.sum(axis=0)])

    result = optimize.minimize(objective, np.zeros(dimension * classes + classes), jac=True,
                               method="L-BFGS-B", options={"maxiter": 500})
    return (result.x[:dimension * classes].reshape(dimension, classes),
            result.x[dimension * classes:])


def make_prototypes(samples, clusters=PROTOTYPES_PER_SYMBOL, seed=SEED):
    """k-means centroids of the grids of each symbol: ``[(name, aspect, cells)]``."""
    rng = np.random.RandomState(seed)
    prototypes = []
    for name in sorted(set(s["name"] for s in samples)):
        members = [s for s in samples if s["name"] == name]
        cells = np.array([s["cells"] for s in members])
        log_aspect = np.log([s["aspect"] for s in members])
        features = np.hstack([cells, 1.5 * log_aspect[:, None]])
        k = min(clusters, len(members))
        _, assignment = kmeans2(features, k, minit="++", seed=rng, iter=40)
        for cluster in range(k):
            chosen = assignment == cluster
            if chosen.any():
                prototypes.append((name, float(np.exp(log_aspect[chosen].mean())),
                                   cells[chosen].mean(axis=0)))
    return prototypes


def build_model(samples, grid, with_holes, seed=SEED):
    """Train a :class:`glyphs.SymbolModel` on *samples*."""
    names = sorted(set(s["name"] for s in samples))
    index = dict((name, i) for i, name in enumerate(names))
    features = np.array([s["vector"] for s in samples])
    targets = np.array([index[s["name"]] for s in samples])
    cells = grid[0] * grid[1]

    # Jitter the two line-metric features (relative height and descent).
    rng = np.random.RandomState(seed)
    stacked, stacked_targets = [features], [targets]
    for _ in range(JITTER_COPIES):
        noisy = features.copy()
        noisy[:, cells + 1:cells + 3] += rng.normal(0.0, JITTER_SIGMA, (len(features), 2))
        stacked.append(noisy)
        stacked_targets.append(targets)
    features, targets = np.vstack(stacked), np.concatenate(stacked_targets)

    mean = features.mean(axis=0)
    spread = features.std(axis=0) + 1e-3
    weights, bias = train_softmax((features - mean) / spread, targets, len(names))
    # Fold the standardisation into the weights: logits = x . W' + b'.
    folded = weights / spread[:, None]
    folded_bias = bias - (mean / spread).dot(weights)

    shapes = make_prototypes(samples)
    columns, rows = grid
    prototypes = glyphs.PrototypeSet([p[0] for p in shapes],
                                     np.array([p[2] for p in shapes]).reshape(-1, rows, columns),
                                     [p[1] for p in shapes])
    model = glyphs.SymbolModel(grid, names, folded, folded_bias, prototypes, with_holes)
    model.shapes = shapes                       # kept for write_module()
    return model


def build_classifier(digit_samples, unit_samples):
    return glyphs.GlyphClassifier(build_model(digit_samples, glyphs.DIGIT_GRID, True),
                                  build_model(unit_samples, glyphs.UNIT_GRID, False))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(digit_samples, unit_samples, verbose=True):
    """Leave-one-family-out test of whole labels; returns the counters."""
    families = sorted(set(s["family"] for s in digit_samples))
    counts = {"labels": 0, "wrong": 0, "wrong_confident": 0, "unreadable": 0,
              "doubtful": 0, "confident_correct": 0}
    by_family, examples = {}, []
    for family in families:
        classifier = build_classifier([s for s in digit_samples if s["family"] != family],
                                      [s for s in unit_samples if s["family"] != family])
        tally = by_family.setdefault(family, [0, 0, 0, 0, 0])   # ok, doubtful, unreadable, wrong, silent
        fonts = sorted(set((s["path"], s["size"]) for s in digit_samples if s["family"] == family))
        for path, size in fonts:
            font = ImageFont.truetype(path, size)
            for label in TEST_LABELS:
                truth = units.parse_length(label)
                reading = glyphs.read_label(render(label, font, size), classifier)
                counts["labels"] += 1
                if reading is None:
                    counts["unreadable"] += 1
                    tally[2] += 1
                elif abs(reading.value_nm - truth) > 1e-9 * truth:
                    counts["wrong"] += 1
                    counts["wrong_confident"] += reading.confident
                    tally[3] += 1
                    tally[4] += reading.confident
                    if reading.confident:
                        examples.append((os.path.basename(path), size, label, reading))
                elif reading.confident:
                    counts["confident_correct"] += 1
                    tally[0] += 1
                else:
                    counts["doubtful"] += 1
                    tally[1] += 1
    if verbose:
        total = float(counts["labels"])
        print("Leave-one-family-out over %d font families, %d labels" % (len(families), total))
        print("  correct and confident : %5d  (%.2f %%)"
              % (counts["confident_correct"], 100 * counts["confident_correct"] / total))
        print("  correct but doubtful  : %5d  (%.2f %%)"
              % (counts["doubtful"], 100 * counts["doubtful"] / total))
        print("  not readable          : %5d  (%.2f %%)"
              % (counts["unreadable"], 100 * counts["unreadable"] / total))
        print("  wrong, flagged        : %5d  (%.2f %%)"
              % (counts["wrong"] - counts["wrong_confident"],
                 100 * (counts["wrong"] - counts["wrong_confident"]) / total))
        print("  wrong and confident   : %5d  (%.2f %%)   <- silent errors"
              % (counts["wrong_confident"], 100 * counts["wrong_confident"] / total))
        print("  %-16s %7s %8s %10s %6s %6s" % ("family", "correct", "doubtful", "unreadable",
                                                "wrong", "silent"))
        for family in families:
            print("  %-16s %7d %8d %10d %6d %6d" % ((family,) + tuple(by_family[family])))
        for example in examples[:30]:
            print("    silent error: %s %d px  %r -> %r" % example)
    return counts


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def _number_lines(values, per_line=10):
    texts = [u"%.5g" % v for v in values]
    return [u"        " + u", ".join(texts[i:i + per_line]) + u","
            for i in range(0, len(texts), per_line)]


def _model_block(name, model):
    lines = [u"%s = {" % name,
             u'    "names": (%s),' % u", ".join(u'u"%s"' % n.replace(MICRO, u"\\u00b5")
                                                for n in model.names),
             u'    # softmax regression, %d features x %d symbols, row by row'
             % model.weights.shape,
             u'    "weights": (']
    lines += _number_lines(model.weights.ravel())
    lines += [u"    ),", u'    "bias": (']
    lines += _number_lines(model.bias)
    lines += [u"    ),", u"    # (symbol, aspect ratio, cells)", u'    "prototypes": (']
    for symbol, aspect, cells in model.shapes:
        text = u"".join(u"%x" % int(round(15 * min(max(v, 0.0), 1.0))) for v in cells)
        lines.append(u'        (u"%s", %.3f,\n         "%s"),'
                     % (symbol.replace(MICRO, u"\\u00b5"), aspect, text))
    lines += [u"    ),", u"}"]
    return lines


def write_module(classifier, path, families, sample_count):
    lines = [
        u"# -*- coding: utf-8 -*-",
        u'"""Trained data of the scale-bar label reader (see ``glyphs.py``).',
        u"",
        u"GENERATED FILE - do not edit.  Rebuild with ``python tools/build_glyph_data.py``.",
        u"",
        u"For the digits and for the units this module holds a softmax regression",
        u"(``weights``/``bias``, with the feature standardisation folded in) and a few",
        u"prototype shapes per symbol.  The cells of a prototype are listed row by row",
        u"as one hexadecimal digit (0-f) of ink coverage each.",
        u"",
        u"Trained on %d renderings from %d font families: %s."
        % (sample_count, len(families), u", ".join(families)),
        u'"""',
        u"",
        u"DIGIT_GRID = (%d, %d)   # columns, rows" % glyphs.DIGIT_GRID,
        u"UNIT_GRID = (%d, %d)   # columns, rows" % glyphs.UNIT_GRID,
        u"",
    ]
    lines += _model_block(u"DIGITS", classifier.digits) + [u""]
    lines += _model_block(u"UNITS", classifier.units)
    with io.open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(u"\n".join(lines) + u"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--evaluate", action="store_true",
                        help="only run the leave-one-family-out test")
    arguments = parser.parse_args()
    digit_samples, unit_samples = collect_samples()
    families = sorted(set(s["family"] for s in digit_samples))
    print("%d digit and %d unit samples from %d font families"
          % (len(digit_samples), len(unit_samples), len(families)))
    if not digit_samples:
        parser.exit(1, "No fonts found.\n")
    if arguments.evaluate:
        evaluate(digit_samples, unit_samples)
        return
    classifier = build_classifier(digit_samples, unit_samples)
    target = os.path.join(SRC, "_glyph_data.py")
    write_module(classifier, target, families, len(digit_samples) + len(unit_samples))
    print("wrote %s (%.1f kB)" % (target, os.path.getsize(target) / 1024.0))


if __name__ == "__main__":
    main()
