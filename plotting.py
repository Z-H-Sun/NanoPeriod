# -*- coding: utf-8 -*-
"""The result figure: 2-D power spectrum and azimuthal profile side by side.

Only :class:`matplotlib.figure.Figure` objects are created here; no backend
and no pyplot are involved, so the same figure can be embedded in a Qt or Tk
canvas or simply saved to a file.

Design notes
------------
* Axes are in physical units (cycles per nm or per µm, chosen to suit the
  result); uncalibrated images fall back to pixels.
* The spectrum is drawn on a logarithmic colour scale and has a colour bar.
  The default is a single-hue ramp (light = little power, dark = much
  power): one hue, monotonic, readable with any colour vision and in print
  (:data:`SPECTRUM_COLORS`).  :data:`PRESET_COLORMAPS` offers a few
  alternatives, which (like the default) turn round in the dark scheme.
* The profile shows the curve the Gaussian was fitted to, ``k**n I(k)`` with
  the weighting ``n`` of the result (see :mod:`spectrum`).
* The profile is drawn with a logarithmic power axis and a linear frequency
  axis by default, which shows the peak, its skirts and the background
  together; :data:`SCALES` lists the alternatives.  The Gaussian is fitted
  to linear power whatever the axes.  With a linear frequency axis the view
  is limited to the neighbourhood of the peak; a logarithmic one also shows
  the rise towards low frequencies.
* The top axis of the profile repeats the frequency axis as spacing
  ``d = 1/k``.  It is the same quantity in another unit, not a second scale.
* What the fit contributes (the circle in the spectrum; the fitted peak, its
  background and the line at the fitted k0 in the profile) is drawn with
  ordinary, labelled lines.  They therefore appear in the "Customize" dialog
  of Matplotlib's toolbar, where colour, style and width can be changed, and
  each of them can be hidden and shown again (:func:`fit_artists`; the
  mouse handling is in :mod:`gui_result_panel`).
* The circle has the colour of the fit and a half-transparent white outline
  (a "stroke"), which separates it from dark and from orange-yellow parts of
  any colour map without hiding the spectrum underneath.
* Colours identify things (measured profile: blue, fit: orange); all text
  stays in neutral ink.  The numbers are in the title and legend, so nothing
  depends on telling colours apart.
* Moving the mouse over either plot shows the frequency, the corresponding
  spacing and the power in the toolbar's read-out.
"""

import math
import os

import matplotlib
import numpy as np
from matplotlib import font_manager, patheffects
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.text import Annotation
from matplotlib.textpath import TextToPath
from matplotlib.ticker import FixedLocator, Formatter, FuncFormatter, MaxNLocator
from matplotlib.transforms import Bbox, IdentityTransform, ScaledTranslation

import units
from compat import (constrained_figure, font_key, get_colormap, keep_drawn_layout,
                    layout_at_next_draw, pause_layout, prepare_clear, registered_colormaps,
                    run_layout_once)
from spectrum import MIN_PEAK_BIN

__all__ = ["new_figure", "result_figure", "draw_result", "draw_spectrum", "draw_profile",
           "SPECTRUM_COLORS", "DARK_SPECTRUM_COLORS", "PRESET_COLORMAPS", "OWN_COLORMAPS",
           "COLORMAP_ALIASES", "resolve_colormap", "SCALES", "DEFAULT_SCALE", "DEFAULT_COLORMAP",
           "weighting_label", "colormap_exists", "colormap_names", "colormap_colors",
           "fit_artists", "peak_markers", "FIT_PARTS", "FEATURED_COLORMAPS", "SERIES_FIT", "heading",
           "adapt_layout", "style_legends", "save_plot", "PLOTS", "PNG_DPI",
           "font_families", "current_font", "use_font", "steady_colorbar_ticks",
           "fit_spectrum_title", "settle_layout", "defer_layout", "keep_layout",
           "note_picture", "NOTE_BOX_ALPHA", "NOTE_SIZES", "SCHEMES", "set_scheme",
           "DEFAULT_SCHEME", "PALETTES"]

# -- palette (a validated reference palette; text never wears a data colour) --
SURFACE = "#ffffff"
INK = "#191919"                 # titles
INK_SECONDARY = "#666666"       # tick labels, axis titles, legend
INK_HIDDEN = "#b5b5b5"          # legend entry of a line that is hidden
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES_DATA = "#257de0"         # categorical slot 1: the measured profile
DARK_SURFACE = "#2e2e2e"
DARK_INK = "#efefef"
DARK_INK_SECONDARY = "#a6a6a6"
DARK_INK_HIDDEN = "#5f5f5f"
DARK_GRID = "#404040"
DARK_AXIS = "#626262"
DARK_SERIES_DATA = "#338ced"
#: The marker of the primary peak while another one is fitted: a pale fill in
#: the hue of the data with an outline in the ink of tick labels (a deep fill
#: on a dark figure), against the neutral markers of the other peaks; close to
#: the background, as the open triangle that stands for it in the notes.
PRIMARY_MARKER = "#dcebfa"
DARK_PRIMARY_MARKER = "#1f364d"
#: Categorical slot 2: what the fit drew (the circle in the spectrum; the
#: fitted peak, its background, the line at the fitted k0 and its band in the
#: profile).  This is the default of the ``fit_color`` arguments below.
SERIES_FIT = "#f47230"
#: Outline around the circle in the spectrum: color (same as figure background,
#: 40% transparent) and width in points on both sides of the line.
RING_STROKE_ALPHA = 0.6
RING_STROKE_WIDTH = 1.5

# -- sizes, in points: fixed, since the layout is made for them (never taken
# -- from Matplotlib's settings, which a user's matplotlibrc may change) -----
#: Text: titles of the plots and the heading of the figure; axis labels;
#: tick labels, offset texts ("1e5") and legends.
TITLE_SIZE = 11
LABEL_SIZE = 10
SMALL_SIZE = 9
#: Distance between an axis label and the tick labels.
LABEL_PAD = 4.0
#: Tick marks, major and minor: length, width, and the distance of their labels.
MAJOR_TICKS = dict(length=3, width=0.8, pad=3.5)
MINOR_TICKS = dict(length=2, width=0.6, pad=3.4)
#: Width of the frame (spines, the outline of the color bar) and of the grid.
AXIS_WIDTH = 0.8
GRID_WIDTH = 0.8
#: Width of the measured profile, the Gaussian, the circle and the line at the
#: fitted k0 (about 2 px on screen); of the background.
LINE_WIDTH = 1.5
BACKGROUND_WIDTH = 1.0
#: Dash patterns, ``(offset, (on, off))`` in units of the line width (Matplotlib
#: scales them by it): the circle (Matplotlib's "--"), the line at the peak
#: position (dots), the background.
CIRCLE_DASHES = (0, (3.7, 1.6))
CENTER_DASHES = (0, (1, 1.4))
BACKGROUND_DASHES = (0, (5, 3))
#: The profile less the noise floor scatters about zero where only noise is
#: left, and the flat field leaves the first rings near zero.  On a logarithmic
#: power axis the bottom is therefore taken from this percentile of the positive
#: values shown (not from the smallest one), as the color range of the spectrum
#: is (lower if a peak in view would lie below it).
LOG_BOTTOM_PERCENTILE = 10
#: Markers of the other peaks in the profile: size in a plot roomy enough for
#: the normal legend and in a smaller one (where the legend is compact, see
#: draw_profile), width of their ring, and width of the outline of the
#: primary peak's marker (see PRIMARY_MARKER).
PEAK_MARKER_SIZE = 10
COMPACT_MARKER_SIZE = 7
PEAK_MARKER_EDGE = 1.5
PRIMARY_MARKER_EDGE = 1.0
#: Gap in points between the tip of a peak's marker and the curve below it
#: (its highest point within PEAK_MARKER_RINGS rings of the peak's, whatever
#: the size of the marker and the scale of the axis).
PEAK_MARKER_GAP = 3.0
PEAK_MARKER_RINGS = 2
#: A note over a figure (:func:`note_picture`): the opacity of the box behind
#: it, which has the figure's background color (a little translucent), and the
#: sizes of its title and its text in points.  The text has the color of titles.
NOTE_BOX_ALPHA = 0.85
NOTE_SIZES = (12, 9)
#: What can be hidden and shown again, in the order of :func:`fit_artists`:
#: the circle in the spectrum; the fitted peak, the line at the fitted k0
#: (with the band of one standard deviation) and the background in the profile.
FIT_PARTS = ("circle", "fit", "center", "background")
#: One-hue ramp for the power spectrum, light (low) to dark (high).
SPECTRUM_COLORS = ("#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd",
                   "#1757ac", "#0e3d7e", "#082a5c")
#: The same hue for a dark figure, from its background (low) up to light blue
#: (high), so that the weak background recedes as it does on white.  Not the
#: exact reverse of the ramp above (that is ``"default_r"``): it starts at the
#: dark surface of the figure and stops short of white.
DARK_SPECTRUM_COLORS = ("#2e2e2e", "#082a5c", "#0e3d7e", "#1757ac", "#2370cd",
                        "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd")

#: Color schemes of a result figure: light (the colors above) and dark, for a
#: window in dark mode (where a white figure would glare).  The dark surface
#: is that of the image panels (``gui_image_panel.BACKGROUND``); the inks and
#: the chrome are the reference palette's dark steps, a little lighter where
#: that surface (lighter than the palette's own) would swallow them; the
#: measured profile takes the dark step of its hue.  The color of the fit is
#: the user's (``fit_color``) and the same in both.  The colors of the spectrum
#: depend on the scheme too, see :data:`PRESET_COLORMAPS`.
SCHEMES = ("light", "dark")
DEFAULT_SCHEME = "light"
PALETTES = {
    "light": dict(surface=SURFACE, ink=INK, ink_secondary=INK_SECONDARY,
                  ink_hidden=INK_HIDDEN, grid=GRID, axis=AXIS, data=SERIES_DATA,
                  primary_marker=PRIMARY_MARKER),
    "dark": dict(surface=DARK_SURFACE, ink=DARK_INK, ink_secondary=DARK_INK_SECONDARY,
                 ink_hidden=DARK_INK_HIDDEN, grid=DARK_GRID, axis=DARK_AXIS, data=DARK_SERIES_DATA,
                 primary_marker=DARK_PRIMARY_MARKER)
}

#: Colors of the power spectrum.  The presets of the menu (capitalized) follow
#: the scheme: much power is dark on a light figure and bright on a dark one,
#: while little power, which is most of the picture, is close to the
#: background.  Name -> (colour map in the light scheme, in the dark one).
PRESET_COLORMAPS = {"Default": ("default", "default_dark"), "Grayscale": ("gray_r", "gray"),
                    "Viridis": ("viridis_r", "viridis"), "Inferno": ("inferno_r", "inferno")}
#: The presets in the order in which they are offered first.
FEATURED_COLORMAPS = ("Default", "Grayscale", "Viridis", "Inferno")
DEFAULT_COLORMAP = "Default"
#: Any other name is a colour map as it is, in either scheme: one of
#: Matplotlib's (``"viridis"``, ``"magma_r"``, ...), one of our own ramps
#: (``"default"`` of :data:`SPECTRUM_COLORS`, ``"default_dark"`` of
#: :data:`DARK_SPECTRUM_COLORS`, and as Matplotlib does, their exact reverses
#: ``"..._r"``), or a preset with a small initial (``"grayscale"`` is
#: ``"gray"``).  Only the first letter of a preset's name tells which is meant.
OWN_COLORMAPS = {"default": SPECTRUM_COLORS, "default_dark": DARK_SPECTRUM_COLORS}
OWN_COLORMAPS.update(dict((name + "_r", colors[::-1])
                          for name, colors in list(OWN_COLORMAPS.items())))
COLORMAP_ALIASES = {"grayscale": "gray"}
#: Axis scales offered for the profile: name -> (power axis logarithmic?,
#: frequency axis logarithmic?).
SCALES = {"log-log": (True, True), "log-linear": (True, False), "linear-linear": (False, False)}
DEFAULT_SCALE = "log-linear"

#: Share of the figure width given to the spectrum (with its color bar): as
#: much as the height of the figure plus SPECTRUM_EXTRA_INCHES for labels and
#: color bar, within these limits (see :func:`fit_columns`).
MAX_SPECTRUM_SHARE = 1.0 / 2.25
MIN_SPECTRUM_SHARE = 0.25
SPECTRUM_EXTRA_INCHES = 0.5

#: Spacing of the constrained layout: around the plots 0.08 inches, which is
#: 8 pixels on the screen (Matplotlib shows 100 dots per inch of the figure,
#: at 100 % scaling), as much as the margins of the toolbar and the texts
#: below the figure in the result window, which itself has none (Matplotlib's
#: default is 0.04167 inches); between the plots 2 % of the figure
#: (Matplotlib's default).  The heading of the figure keeps the same distance
#: from its left edge.  Then where the plots are before the layout runs (it
#: starts from there, which moves the result a little).  Set here rather than
#: taken from Matplotlib's settings.
LAYOUT_PADS = dict(w_pad=0.08, h_pad=0.08, wspace=0.02, hspace=0.02)
SUBPLOT_PARAMS = dict(left=0.125, right=0.9, bottom=0.11, top=0.88, wspace=0.2, hspace=0.2)
#: Distance of a title from its axes (Matplotlib's default), and the height of
#: one line of a legend above the axes, in points.
TITLE_PAD = 6.0
LEGEND_LINE = 15.0
#: Width in inches that "Power spectrum" and the legend of the circle need
#: side by side, for a first guess (see fit_spectrum_title); and the least
#: gap between the two, in points.
TITLE_AND_LEGEND_INCHES = 2.75
TITLE_LEGEND_GAP = 6.0
#: The heading above the plots keeps at least this distance (points) from the
#: title of the profile on its line; its file name is shortened for that.
HEADING_GAP = 12.0
#: The legend of the profile: its rough size in inches (width, height) and its
#: spacing, normally and in a plot too small for that (less than LEGEND_ROOM
#: times the legend in either direction).
LEGEND_SIZE = (1.45, 0.95)
NORMAL_LEGEND = dict(handlelength=2.2, handletextpad=0.8, labelspacing=0.5, borderpad=0.4,
                     borderaxespad=0.5)
COMPACT_LEGEND_SIZE = (1.2, 0.75)
COMPACT_LEGEND = dict(handlelength=1.4, handletextpad=0.5, labelspacing=0.25, borderpad=0.2,
                      borderaxespad=0.2)
LEGEND_ROOM = 2.2
#: The color bar of the spectrum in fractions of the spectrum's axes: left,
#: bottom, width, height.
COLORBAR_BOX = (1.03, 0.0, 0.05, 1.0)

_NICE = (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)


def _frequency_unit(result):
    """``(length label, mathtext frequency label, pixels per length unit)``."""
    label, per_pixel = result.length_unit
    return label, u"%s$^{-1}$" % label, 1.0 / per_pixel


def weighting_label(weighting, mathtext=True):
    """Name of the weighted profile: ``I(k)``, ``kI(k)``, ``k^2 I(k)``, ...

    With *mathtext* the result is for Matplotlib (``$k^2 I(k)$``); without,
    plain text with superscript characters, for menus and read-outs.
    """
    if mathtext:
        return (u"$I(k)$", u"$k\\,I(k)$", u"$k^2 I(k)$", u"$k^3 I(k)$")[weighting]
    return (u"I(k)", u"kI(k)", u"k\u00b2I(k)", u"k\u00b3I(k)")[weighting]


def fit_artists(figure):
    """The parts of a result figure that show the fit.

    Returns
    -------
    list of (str, matplotlib.axes.Axes, list of Artist)
        Name (one of :data:`FIT_PARTS`), the axes, and the artists of that
        part.  The first artist is a labelled line; its label is the text of
        the legend entry that explains the part.
    """
    found = []
    for ax in figure.get_axes():
        for name, artists in getattr(ax, "nanoperiod_fit_artists", ()):
            found.append((name, ax, artists))
    return found


def _size_peak_marker(marker, size):
    """Give a peak's marker (a downward triangle on the curve at the peak,
    see :func:`draw_profile`) the *size* in points, lifted so that its tip
    stays :data:`PEAK_MARKER_GAP` above the curve: by half the triangle and
    half its outline, plus the gap."""
    ax = marker.axes
    lift = 0.5 * size + 0.5 * marker.get_markeredgewidth() + PEAK_MARKER_GAP
    marker.set_markersize(size)
    marker.set_transform(ax.transData + ScaledTranslation(0.0, lift / 72.0,
                                                          ax.figure.dpi_scale_trans))


def peak_markers(figure):
    """The markers of the peaks in a result figure that are not fitted (see
    :func:`draw_profile`): a list of ``(index into result.peaks, marker)``."""
    found = []
    for ax in figure.get_axes():
        found.extend(getattr(ax, "nanoperiod_peak_markers", ()))
    return found


def colormap_exists(name):
    """Whether *name* can be used as the colour map of the spectrum: a key of
    :data:`PRESET_COLORMAPS` or :data:`COLORMAP_ALIASES`, one of
    :data:`OWN_COLORMAPS`, or the name of a colour map registered with
    Matplotlib (``"plasma"``, ``"magma_r"``, ...)."""
    if name in PRESET_COLORMAPS or name in COLORMAP_ALIASES or name in OWN_COLORMAPS:
        return True
    try:
        get_colormap(name)
    except ValueError:
        return False
    return True


def colormap_names():
    """Every colour map that can be chosen for the spectrum, for a list.

    Returns
    -------
    list of (str or None)
        :data:`FEATURED_COLORMAPS`, then ``None`` (a separator), then all
        colour maps as they are in alphabetical order: those registered with
        Matplotlib, reversed variants (``..._r``) included (``"viridis"`` as
        well: unlike the preset ``"Viridis"`` it does not depend on the
        scheme), and our own ``"default"`` and ``"default_dark"``.
    """
    # (Not the reverses of our own ramps: "default_r" is close to
    # "default_dark", and "default_dark_r" of little use.  They can still be
    # given by name.)
    own = [name for name in OWN_COLORMAPS if not name.endswith("_r")]
    others = sorted(set(registered_colormaps()) | set(own),
                    key=lambda name: (name.lower(), name))
    return list(FEATURED_COLORMAPS) + [None] + others


def colormap_colors(name, count=256, scheme=DEFAULT_SCHEME):
    """The colours of a colour map from its low end to its high end.

    Parameters
    ----------
    name : str
        See :func:`colormap_exists`.
    count : int
    scheme : str
        For a preset: the scheme whose colour map is meant.

    Returns
    -------
    ndarray of uint8, shape (count, 3)
        Red, green, blue; e.g. for drawing a colour bar in a dialog.
    """
    target = _spectrum_cmap(name, scheme)
    if not callable(target):                                # a name, not a colour map
        target = get_colormap(target)
    colors = np.asarray(target(np.linspace(0.0, 1.0, int(count))))[:, :3]
    return np.rint(255.0 * np.clip(colors, 0.0, 1.0)).astype(np.uint8)


def resolve_colormap(name, scheme=DEFAULT_SCHEME):
    """The name of the colour map meant by *name* (see :func:`colormap_exists`)
    in the *scheme*: a preset becomes that scheme's colour map, an alias the
    colour map it stands for; any other name stays as it is."""
    if name in PRESET_COLORMAPS:
        return PRESET_COLORMAPS[name][scheme == "dark"]
    return COLORMAP_ALIASES.get(name, name)


def _spectrum_cmap(name, scheme=DEFAULT_SCHEME):
    """The colour map for *name* in the *scheme* (see :func:`resolve_colormap`):
    a colour map of our own, or the name of one of Matplotlib's."""
    target = resolve_colormap(name, scheme)
    if target in OWN_COLORMAPS:
        return LinearSegmentedColormap.from_list(target, OWN_COLORMAPS[target])
    return target


def _palette(figure):
    """The colors of a figure's scheme (see :data:`PALETTES`), as chosen by
    :func:`draw_result`; light for any other figure."""
    return PALETTES[getattr(figure, "nanoperiod_scheme", DEFAULT_SCHEME)]


def _style_axes(ax):
    """Recessive axes: hairline grid, grey spines, neutral tick labels."""
    colors = _palette(ax.figure)
    ax.set_facecolor(colors["surface"])
    ax.grid(True, color=colors["grid"], linewidth=GRID_WIDTH, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(colors["axis"])
        ax.spines[side].set_linewidth(AXIS_WIDTH)
    _style_ticks(ax)
    ax.xaxis.label.set_color(colors["ink_secondary"])
    ax.yaxis.label.set_color(colors["ink_secondary"])


def _style_ticks(ax):
    """Tick marks and their labels, recessive: grey, 9 pt.  Minor ticks
    (on a logarithmic axis, with labels when zoomed in) and the offset text
    of an axis ("1e5", or "+4e-2" far zoomed in) are set here too, instead
    of taking Matplotlib's defaults."""
    colors = _palette(ax.figure)
    ax.tick_params(colors=colors["ink_secondary"], labelsize=SMALL_SIZE, **MAJOR_TICKS)
    ax.tick_params(which="minor", colors=colors["ink_secondary"], labelsize=SMALL_SIZE,
                   **MINOR_TICKS)
    for axis in (ax.xaxis, ax.yaxis):
        axis.get_offset_text().set(fontsize=SMALL_SIZE, color=colors["ink_secondary"])


def _nice(value):
    """Round a positive number to a nearby 'nice' value (1, 1.2, 1.5, 2, ...)."""
    exponent = math.floor(math.log10(value))
    mantissa = value / 10.0 ** exponent
    return min(_NICE, key=lambda n: abs(n - mantissa)) * 10.0 ** exponent


def _spacing_ticks(q_max, count=6):
    """Spacings whose frequencies are spread evenly over ``(0, q_max]``."""
    ticks = []
    for i in range(1, count + 1):
        spacing = _nice(count / (i * q_max))
        if 1.0 / spacing <= q_max and all(abs(spacing - t) > 1e-9 * spacing for t in ticks):
            ticks.append(spacing)
    return sorted(ticks)


def _log_spacing_ticks(q_min, q_max, count=6):
    """Spacings spread evenly over a logarithmic frequency axis."""
    ticks = []
    ratio = (q_max / q_min) ** (1.0 / (count - 1))
    for i in range(count):
        spacing = _nice(1.0 / (q_min * ratio ** i))
        if q_min <= 1.0 / spacing <= q_max and all(abs(spacing - t) > 1e-9 * spacing
                                                   for t in ticks):
            ticks.append(spacing)
    return sorted(ticks)


# ---------------------------------------------------------------------------
# Left: the 2-D power spectrum
# ---------------------------------------------------------------------------
#: Least gap between two tick labels of the spectrum, in units of their font size.
TICK_LABEL_GAP = 0.8


class _FittingLocator(MaxNLocator):
    """Ticks every 1, 2, 4 or 5 times a power of ten (not 2.5, whose labels
    need a digit more), as many as *most* but no more than their labels can
    stand side by side without running into each other (with
    :data:`TICK_LABEL_GAP` between them); in a very narrow view every 2nd,
    5th, 10th, ... of the fewest ticks, down to a single one.

    The labels are measured as they will be written (the axis's formatter,
    its font) against the length of the axis as it is drawn.  The ticks are
    chosen while the figure is drawn, after the layout has been settled, so
    this holds for any size of the figure and any part of the spectrum
    zoomed into (a narrow one has long labels in little room), without
    drawing anything twice.
    """

    def __init__(self, most=5):
        super(_FittingLocator, self).__init__(nbins=most, steps=[1, 2, 4, 5, 10])
        self.most = most

    def tick_values(self, vmin, vmax):
        axis = self.axis
        if axis is None or getattr(axis, "axes", None) is None or vmin == vmax:
            return super(_FittingLocator, self).tick_values(vmin, vmax)
        try:
            length = axis.axes.bbox.width if axis.axis_name == "x" else axis.axes.bbox.height
            ticks_shown = axis.get_major_ticks(1)
            font = ticks_shown[0].label1.get_fontproperties() if ticks_shown else None
        except (AttributeError, IndexError, RuntimeError):
            font = None
        if font is None or not length > 0:
            return super(_FittingLocator, self).tick_values(vmin, vmax)
        low, high = min(vmin, vmax), max(vmin, vmax)
        pixels_per_unit = length / (high - low)
        to_pixels = axis.figure.dpi / 72.0
        gap = TICK_LABEL_GAP * font.get_size_in_points() * to_pixels
        slack = 1e-9 * (high - low)
        key = font_key(font)

        def fits(ticks):
            """Whether the labels of the ticks inside the view stand apart."""
            shown = [t for t in ticks if low - slack <= t <= high + slack]
            if len(shown) < 2:
                return True
            labels = axis.major.formatter.format_ticks(shown)
            sizes = []
            for label in labels:
                width, height = _label_size(label, font, key)
                sizes.append((width if axis.axis_name == "x" else height) * to_pixels)
            room = (shown[1] - shown[0]) * pixels_per_unit
            return all(0.5 * (a + b) + gap <= room for a, b in zip(sizes, sizes[1:]))

        try:
            for bins in range(self.most, 0, -1):
                self.set_params(nbins=bins)
                ticks = super(_FittingLocator, self).tick_values(vmin, vmax)
                if fits(ticks):
                    return ticks
        finally:
            self.set_params(nbins=self.most)
        # Even the fewest ticks Matplotlib offers do not fit (a very narrow
        # view): take every 2nd, 5th, 10th, ... step, down to a single tick.
        step = float(ticks[1] - ticks[0]) if len(ticks) > 1 else high - low
        for factor in (2, 5, 10, 20, 50, 100):
            wide = step * factor
            first = math.ceil((low - slack) / wide) * wide
            candidate = np.arange(first, high + slack, wide)
            candidate[np.abs(candidate) < 1e-9 * wide] = 0.0         # no "-0.00"
            if fits(candidate):
                return candidate
        return candidate[:1]


_TEXT_TO_PATH = TextToPath()
_LABEL_SIZES = {}


def _label_size(label, font, key):
    """Width and height (points) of a tick label in *font* (described by
    *key*); remembered, since the same labels come up in every drawing."""
    size = _LABEL_SIZES.get((label, key))
    if size is None:
        if len(_LABEL_SIZES) > 2000:
            _LABEL_SIZES.clear()
        width, height, _ = _TEXT_TO_PATH.get_text_width_height_descent(
            label, font, label.count(u"$") >= 2)
        size = _LABEL_SIZES[(label, key)] = (width, height)
    return size


class _SteadyFormatter(Formatter):
    """Tick labels with a fixed number of decimals: as many as the ticks of
    a range *narrowest* wide need with *locator*."""

    def __init__(self, locator, narrowest):
        self.locator = locator
        self.narrowest = float(narrowest)

    def digits(self):
        """The number of decimals (asked anew each time: how many ticks fit
        depends on the length of the color bar on the screen)."""
        ticks = self.locator.tick_values(0.0, self.narrowest)
        step = float(ticks[1] - ticks[0]) if len(ticks) > 1 else self.narrowest
        if not step > 0:
            return 0
        return max(0, -int(math.floor(math.log10(step) + 1e-9)))

    def __call__(self, x, pos=None):
        text = u"%.*f" % (self.digits(), x)
        if text.lstrip(u"-").strip(u"0.") == u"":
            text = text.lstrip(u"-")                    # no "-0.0"
        if matplotlib.rcParams["axes.unicode_minus"]:
            text = text.replace(u"-", u"−")
        return text


def steady_colorbar_ticks(bar, narrowest):
    """Keep the number of decimals in the labels of a color bar (*bar*)
    while its range changes, down to a range *narrowest* wide.

    Matplotlib chooses the ticks anew for every range, and with them the
    decimals: they may go from one to two and back to one while the range
    only narrows, since a step of 0.25 sometimes fits best.  Here the steps
    are 1, 2 or 5 times a power of ten, so that narrowing never asks for
    fewer decimals, and every label has the decimals of the narrowest range.
    """
    locator = MaxNLocator(nbins="auto", steps=[1, 2, 5, 10])
    bar.locator = locator
    bar.formatter = _SteadyFormatter(locator, narrowest)
    bar.update_ticks()


def draw_spectrum(ax, result, colormap=DEFAULT_COLORMAP, fit_color=SERIES_FIT,
                  full_range=False):
    """Draw the central part of the 2-D power spectrum into *ax*, or with
    *full_range* the whole spectrum (all frequencies up to the Nyquist limit)
    if the result has it; the result then keeps it (``result.whole(keep=
    True)``) until ``result.forget_whole()``.

    *colormap* is a preset of :data:`PRESET_COLORMAPS` (whose colours depend
    on the scheme of the figure) or any colour map (see
    :func:`colormap_exists`).  The color range is that of the central part either way.

    The orientation matches the image: the frequency axes point right and
    down, so a feature of the spectrum lies in the direction in which the
    pattern repeats in the micrograph.

    Returns the image artist (for a colour bar).
    """
    colors = _palette(ax.figure)
    length, per_length, pixels_per_unit = _frequency_unit(result)
    view = result.view
    whole = result.whole(keep=True) if full_range and hasattr(result, "whole") else None
    shown = whole if whole is not None else view
    rows, cols = shown.shape
    step_y = result.view_step[0] * pixels_per_unit
    step_x = result.view_step[1] * pixels_per_unit
    # Zero frequency sits at index [rows // 2, cols // 2]; cells are centred.
    left, right = -(cols // 2 + 0.5) * step_x, (cols - cols // 2 - 0.5) * step_x
    top, bottom = -(rows // 2 + 0.5) * step_y, (rows - rows // 2 - 0.5) * step_y

    fit = result.fit
    floor = max(float(view.max()) * 1e-12, 1e-300)
    log_power = np.log10(np.maximum(view, floor))
    # Colour range: from the weak background up to a few times the ring's
    # mean power (single Fourier pixels scatter around the ring average).
    # The background is taken from the pixels above zero: less the noise
    # floor, many pixels of noise are at or below it, drawn in the lowest color.
    positive = view > 0
    low = float(np.percentile(log_power[positive] if positive.any() else log_power, 20))
    # (The height of the ring is that of the peak in the unweighted, smoothed
    # profile, so that the picture does not depend on the weighting of the fit.
    # Without a peak: up to the strongest pixels but a few.)
    if result.peak is not None:
        height = result.peak.height - (getattr(result, "noise_floor", None) or 0.0)
        high = math.log10(6.0 * max(height, 1e-300))
    else:
        high = float(np.percentile(log_power, 99.9))
    high = min(max(high, low + 0.5), float(log_power.max()))
    if shown is not view:
        log_power = np.log10(np.maximum(shown, np.float32(floor)))
    scheme = getattr(ax.figure, "nanoperiod_scheme", DEFAULT_SCHEME)
    image = ax.imshow(log_power, cmap=_spectrum_cmap(colormap, scheme), vmin=low, vmax=high,
                      origin="upper",
                      extent=(left, right, bottom, top), interpolation="nearest",
                      aspect="equal")

    ax.set_autoscale_on(False)                  # the view is that of the image
    ax.nanoperiod_fit_artists = []
    if fit is not None:
        q0 = fit.center * pixels_per_unit
        # The circle is a line (not a patch), so that Matplotlib's "Customize"
        # dialog lists it and its colour and style can be changed there.
        turn = np.linspace(0.0, 2.0 * math.pi, 361)
        circle = Line2D(q0 * np.cos(turn), q0 * np.sin(turn), color=fit_color,
                        linewidth=LINE_WIDTH, linestyle=CIRCLE_DASHES, zorder=3,
                        label=u"Fitted $k_0$")
        circle.set_path_effects([
            patheffects.withStroke(linewidth=LINE_WIDTH + 2.0 * RING_STROKE_WIDTH,
                                   foreground=colors["surface"], alpha=RING_STROKE_ALPHA)])
        ax.add_line(circle)
        ax.nanoperiod_fit_artists = [("circle", [circle])]
        # What the circle is: directly above the plot, on the right.  The
        # title is on the same line on the left, or one line higher in a
        # narrow figure (see adapt_layout).
        legend = ax.legend([circle], [circle.get_label()], loc="lower right",
                           bbox_to_anchor=(1.0, 1.0), borderaxespad=0.0, borderpad=0.2,
                           frameon=False, fontsize=SMALL_SIZE, handlelength=2.2,
                           handletextpad=0.8)
        for text in legend.get_texts():
            text.set_color(colors["ink_secondary"])
    # As many ticks as their labels leave room for (a zoomed-in part has long
    # labels in little room).
    ax.xaxis.set_major_locator(_FittingLocator(5))
    ax.yaxis.set_major_locator(_FittingLocator(5))
    ax.set_xlabel(u"$k_x$ (%s)" % per_length, fontsize=LABEL_SIZE, labelpad=LABEL_PAD)
    ax.set_ylabel(u"$k_y$ (%s)" % per_length, fontsize=LABEL_SIZE, labelpad=LABEL_PAD)
    ax.set_title(u"Power spectrum", loc="left", color=colors["ink"], fontsize=TITLE_SIZE,
                 pad=TITLE_PAD)
    _style_ticks(ax)
    for spine in ax.spines.values():
        spine.set_color(colors["axis"])
        spine.set_linewidth(AXIS_WIDTH)
    ax.xaxis.label.set_color(colors["ink_secondary"])
    ax.yaxis.label.set_color(colors["ink_secondary"])

    def read_out(x, y):
        q = math.hypot(x, y)
        # Three significant digits with trailing zeros, signed where values
        # may be negative: the text keeps its length while the pointer moves.
        # (No spacing at k = 0: "NaN" keeps the parts of the text in place.)
        spacing = u"%#.3g" % (1.0 / q) if q > 0 else u"NaN"
        return u"k = (%+#.3g, %+#.3g) %s⁻¹   |k| = %#.3g   1/k = %s %s" % (
            x, y, length, q, spacing, length)

    ax.format_coord = read_out
    return image


# ---------------------------------------------------------------------------
# Right: the azimuthal profile with the fit
# ---------------------------------------------------------------------------
def draw_profile(ax, result, scale=DEFAULT_SCALE, fit_color=SERIES_FIT, grid=True,
                 full_range=False):
    """Draw the (weighted) azimuthal profile and the fitted Gaussian into *ax*.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    result : spectrum.SpectrumResult
        Its ``weighting`` decides which curve is shown: ``k**n I(k)``.
    scale : str
        A key of :data:`SCALES`: ``"log-linear"`` (logarithmic power over
        linear frequency, the default), ``"log-log"`` or ``"linear-linear"``.
        The fit itself is always made on linear power.
    """
    colors = _palette(ax.figure)
    log_scale, log_frequency = SCALES[scale]
    length, per_length, pixels_per_unit = _frequency_unit(result)
    fit = result.fit
    q = result.frequency * pixels_per_unit
    if fit is None:
        full_range = True                       # no peak to frame: everything
    else:
        q0, sigma = fit.center * pixels_per_unit, fit.sigma * pixels_per_unit
    profile = result.weighted_profile
    curve = weighting_label(result.weighting)

    # View: up to a little beyond the second harmonic, at least six standard
    # deviations past the peak, never beyond the Nyquist limit.  A linear
    # frequency axis starts at zero, and the power axis then ignores the rise
    # towards zero frequency; a logarithmic one starts at the first ring that
    # is drawn and shows that rise.
    # With *full_range* everything is shown instead: all frequencies up to the
    # Nyquist limit and the whole range of the curve, from the first ring on
    # (ring 0 is the mean, which was removed).
    # A peak chosen in place of the primary one (see SpectrumResult.with_peak):
    # the view takes in the primary peak too, as if it were fitted (its width
    # from its full width at half prominence).
    start = 1 if full_range else MIN_PEAK_BIN - 1
    q_max = float(q[-1]) if full_range else \
        min(float(q[-1]), max(2.6 * q0, q0 + 6.0 * sigma))
    q_min = float(q[start]) if log_frequency else 0.0
    first_visible = start if (log_frequency or full_range) else fit.first
    if not full_range and getattr(result, "other_peak", False):
        primary = result.peak
        step = float(result.frequency[1] - result.frequency[0])
        p0, p_sigma = primary.frequency, primary.fwhm * step / 2.3548
        q_max = min(float(q[-1]), max(q_max, 2.6 * p0 * pixels_per_unit,
                                      (p0 + 6.0 * p_sigma) * pixels_per_unit))
        first_visible = max(start, min(first_visible, primary.index - int(
            math.ceil(primary.smoothed_fwhm))))
    visible = (q <= q_max) & (np.arange(len(q)) >= first_visible)
    shown = profile[visible]
    if log_scale:
        # From a little below the weak visible rings to a little above the
        # peak; a rise towards zero frequency runs off the top.  Values at or
        # below zero (see LOG_BOTTOM_PERCENTILE) are left out of the curve.
        # The peaks in view always lie above the bottom.
        top = 2.5 * float(shown.max())
        positive = shown[shown > 0]
        bottom = 0.6 * float(np.percentile(positive, LOG_BOTTOM_PERCENTILE)) \
            if len(positive) else top * 1e-4
        heights = [float(profile[peak.index]) for peak in result.peaks if visible[peak.index]]
        heights = [height for height in heights if height > 0]
        if heights:
            bottom = min(bottom, 0.5 * min(heights))
    else:
        # Down to zero, or a little below where the profile, less the noise
        # floor, scatters below it.
        top = 1.2 * float(shown.max())
        bottom = min(0.0, 1.2 * float(shown.min()))

    _style_axes(ax)
    if not grid:
        ax.grid(False)
    # A closed frame on the right, without ticks (the top is the spacing axis).
    ax.spines["right"].set_visible(True)
    ax.spines["right"].set_color(colors["axis"])
    ax.spines["right"].set_linewidth(AXIS_WIDTH)
    drawn = np.where(profile > 0, profile, np.nan) if log_scale else profile
    data_line, = ax.plot(q[start:], drawn[start:], color=colors["data"],
                         linewidth=LINE_WIDTH, solid_joinstyle="round", zorder=3,
                         label=u"%s profile" % curve)
    ax.nanoperiod_fit_artists = []
    fit_lines = []                              # the parts of the fit the legend names
    if fit is not None:
        band = ax.axvspan(q0 - sigma, q0 + sigma, color=fit_color, alpha=0.10, linewidth=0,
                          zorder=1)
        window = np.linspace(result.frequency[fit.first], result.frequency[fit.last], 300)
        model, background = fit(window), fit.background(window)
        if log_scale:
            # A straight background may dip below zero at the ends of the
            # window; that part cannot be drawn on a logarithmic axis.
            model = np.where(model > 0, model, np.nan)
            background = np.where(background > 0, background, np.nan)
        fit_line, = ax.plot(window * pixels_per_unit, model, color=fit_color,
                            linewidth=LINE_WIDTH, zorder=4, label=u"Fitted peak")
        center_line = ax.axvline(q0, color=fit_color, linewidth=LINE_WIDTH,
                                 linestyle=CENTER_DASHES, zorder=2,
                                 label=u"Fitted $k_0$ ($\\pm\\sigma$)")
        background_line, = ax.plot(window * pixels_per_unit, background, color=fit_color,
                                   linewidth=BACKGROUND_WIDTH, linestyle=BACKGROUND_DASHES,
                                   zorder=4, label=u"Background")
        # The band belongs to the line at the fitted k0: they go together.
        ax.nanoperiod_fit_artists = [("fit", [fit_line]), ("center", [center_line, band]),
                                     ("background", [background_line])]
        fit_lines = [fit_line, background_line, center_line]

    # Other significant peaks: small neutral markers with a surface ring,
    # all of them, also outside the view (a pan may bring them in).  Without
    # a fit the fitted one too (no line marks it): where the search looked.
    # The primary peak, if another one is fitted, stands out (see
    # PRIMARY_MARKER).  A click on a marker fits that peak (see
    # gui_result_panel); the figure keeps them as (index into result.peaks,
    # marker) in nanoperiod_peak_markers.
    selected = getattr(result, "selected", result.primary)
    ax.nanoperiod_peak_markers = []
    for index, peak in enumerate(result.peaks):
        near = profile[max(peak.index - PEAK_MARKER_RINGS, 0):peak.index + PEAK_MARKER_RINGS + 1]
        height = float(near.max())
        if (index != selected or fit is None) and (height > 0 or not log_scale):
            if index == result.primary and index != selected:
                style = dict(color=colors["primary_marker"], markeredgecolor=colors["ink_secondary"],
                             markeredgewidth=PRIMARY_MARKER_EDGE)
            else:
                style = dict(color=colors["ink_secondary"], markeredgecolor=colors["surface"],
                             markeredgewidth=PEAK_MARKER_EDGE)
            marker, = ax.plot([peak.frequency * pixels_per_unit], [height], marker="v",
                              linestyle="none", zorder=5, **style)
            _size_peak_marker(marker, PEAK_MARKER_SIZE)
            ax.nanoperiod_peak_markers.append((index, marker))

    if log_frequency:
        ax.set_xscale("log")
    ax.set_xlim(q_min, q_max)
    if log_scale:
        ax.set_yscale("log")
    ax.set_ylim(bottom, top)
    ax.set_xlabel(u"Spatial frequency $k$ (%s)" % per_length, fontsize=LABEL_SIZE,
                  labelpad=LABEL_PAD)
    ax.set_ylabel(u"Azimuthally averaged power %s (a.u.)" % curve, fontsize=LABEL_SIZE,
                  labelpad=LABEL_PAD)
    # (draw_result puts the heading of the figure at the height of this title.)
    ax.nanoperiod_title = ax.set_title(u"Azimuthal profile", loc="left", color=colors["ink"],
                                       fontsize=TITLE_SIZE, pad=TITLE_PAD)
    # The numbers are in the heading of the figure; the dotted line and the
    # shaded band mark k0 and k0 +- sigma, and the top axis reads them off as
    # spacings.
    # Short entries, so that the legend covers little of the curve: the
    # profile, the fitted peak, its background, the fitted k0.
    entries = [data_line] + fit_lines

    def place_legend(axes_width, axes_height):
        """(Re)make the legend for a plot of about this size in inches: in
        the corner where it covers the least of the curves, never anywhere
        else, and with less padding if the plot is small.  The markers of
        the peaks are smaller in a small plot too."""
        compact = (axes_width < LEGEND_ROOM * LEGEND_SIZE[0]
                   or axes_height < LEGEND_ROOM * LEGEND_SIZE[1])
        for _, marker in ax.nanoperiod_peak_markers:
            _size_peak_marker(marker, COMPACT_MARKER_SIZE if compact else PEAK_MARKER_SIZE)
        size = COMPACT_LEGEND_SIZE if compact else LEGEND_SIZE
        across, up = min(size[0] / axes_width, 1.0), min(size[1] / axes_height, 1.0)
        # The curves in fractions of the axes (which needs no renderer).
        to_axes = ax.transScale + ax.transLimits
        with np.errstate(invalid="ignore", divide="ignore"):
            points = np.vstack([to_axes.transform(line.get_xydata())
                                for line in [data_line] + fit_lines[:1]])
            peak = to_axes.transform([(q0, top)])[0, 0] if fit is not None else None
        points = points[np.isfinite(points).all(axis=1)]
        best, least = "upper right", None
        for corner in ("upper right", "upper left", "lower right", "lower left"):
            x0 = 1.0 - across if "right" in corner else 0.0
            y0 = 1.0 - up if "upper" in corner else 0.0
            covered = int(((points[:, 0] >= x0) & (points[:, 0] <= x0 + across) &
                           (points[:, 1] >= y0) & (points[:, 1] <= y0 + up)).sum())
            if peak is not None and x0 <= peak <= x0 + across:
                covered += 5                    # the line at the fitted k0 runs through
            if least is None or covered < least:
                best, least = corner, covered
        # A legend entry looks like its line; hidden lines keep their entries.
        hidden = [line for line in entries if not line.get_visible()]
        for line in hidden:
            line.set_visible(True)
        legend = ax.legend(entries, [line.get_label() for line in entries], loc=best,
                           frameon=False, fontsize=SMALL_SIZE,
                           **(COMPACT_LEGEND if compact else NORMAL_LEGEND))
        for line in hidden:
            line.set_visible(False)
        for text in legend.get_texts():
            text.set_color(colors["ink_secondary"])
        return legend

    ax.nanoperiod_place_legend = place_legend
    place_legend(5.0, 3.5)                      # until adapt_layout knows the size

    # The same axis expressed as spacing d = 1/k.  (Secondary axes came with
    # Matplotlib 3.1, the oldest release supported.)
    def invert(value):
        # d = 1/k.  A linear frequency axis starts at zero, where the spacing is
        # infinite; Matplotlib needs finite limits, so clamp very close to it.
        return 1.0 / np.maximum(np.asarray(value, dtype=float), 1e-9 * q_max)

    upper = ax.secondary_xaxis("top", functions=(invert, invert))
    ticks = _log_spacing_ticks(q_min, q_max) if log_frequency else _spacing_ticks(q_max)
    upper.xaxis.set_major_locator(FixedLocator(ticks))
    upper.xaxis.set_minor_locator(FixedLocator([]))
    upper.xaxis.set_major_formatter(FuncFormatter(lambda v, _: units.format_number(v, 3)))
    upper.set_xlabel(u"Spacing $1/k$ (%s)" % length, color=colors["ink_secondary"],
                     fontsize=LABEL_SIZE, labelpad=LABEL_PAD)
    _style_ticks(upper)
    upper.spines["top"].set_color(colors["axis"])
    upper.spines["top"].set_linewidth(AXIS_WIDTH)

    def read_out(x, y):
        # (As for the spectrum, see draw_spectrum; no spacing at k <= 0.)
        spacing = u"%#.3g" % (1.0 / x) if x > 0 else u"NaN"
        return u"k = %#.3g %s⁻¹   1/k = %s %s   %s = %#.3g" % (
            x, length, spacing, length, weighting_label(result.weighting, mathtext=False), y)

    ax.format_coord = read_out


# ---------------------------------------------------------------------------
# The figure
# ---------------------------------------------------------------------------
def heading(result, name=None):
    """The result as it is written above the plots, e.g.
    ``"sample.tif: $L_0 = (30.07 \\pm 6.17)$ nm"`` (Matplotlib mathtext).

    ``L_0`` is the characteristic spacing with four significant digits; the
    number after the plus-minus sign is its standard deviation, with the same
    number of decimals.  Without a fit: "no peak found" or "peak not fitted"
    (the reason is in the text below the figure).
    """
    if not result.has_fit:
        text = u"no peak found" if result.peak is None else u"peak not fitted"
        return u"%s: %s" % (name, text) if name else text
    decimals = max(0, 3 - int(math.floor(math.log10(abs(result.spacing)))))
    text = u"$L_0 = (%.*f \\pm %.*f)$ %s" % (decimals, result.spacing, decimals,
                                             result.spacing_sd, result.length_unit[0])
    return u"%s: %s" % (name, text) if name else text


def _middle_cut(name, kept):
    """*name* with only *kept* of its characters, an ellipsis in their place
    in the middle (one character more before it than after it for an odd
    number): file names often differ only towards their end."""
    if kept >= len(name):
        return name
    start = (kept + 1) // 2
    return name[:start] + u"\u2026" + name[len(name) - (kept - start):]


class _Heading(Annotation):
    """The heading above the plots (see :func:`draw_result`), ``"name:
    result"`` as :func:`heading` writes it, with the name shortened in the
    middle (``"sample-B\u2026-01.tif"``, see :func:`_middle_cut`) where the
    whole heading would come closer than :data:`HEADING_GAP` to the title of
    the profile, further right on its line.  The result itself is never
    shortened.

    It is fitted whenever it is drawn, with the renderer of that drawing:
    at any size of the figure and in any font, without a second drawing (the
    heading takes no part in the layout, so its text changes nothing else).
    """

    #: Fits remembered at most (one for each room, font and resolution); with
    #: one more, the oldest goes.
    FITS = 64

    def __init__(self, name, result_text, title, *args, **kwargs):
        self._name = name or u""
        self._result_text = result_text
        self._title = title                     # the title of the profile (Text)
        self._fits = {}                         # (room, font, dpi) -> text
        super(_Heading, self).__init__(self._with_name(len(self._name)), *args, **kwargs)

    def _with_name(self, kept):
        """The heading with *kept* characters of the name."""
        if not self._name:
            return self._result_text
        return u"%s: %s" % (_middle_cut(self._name, kept), self._result_text)

    def draw(self, renderer):
        if self.get_visible() and self._name:
            self.set_text(self._fitted(renderer))
        super(_Heading, self).draw(renderer)

    def _fitted(self, renderer):
        """The heading with as much of the name as fits."""
        whole = self._with_name(len(self._name))
        self.set_text(whole)
        left = self.get_window_extent(renderer).x0      # (aligned left: any text)
        room = (self._title.get_window_extent(renderer).x0 - left
                - renderer.points_to_pixels(HEADING_GAP))
        key = (room, font_key(self.get_fontproperties()), renderer.points_to_pixels(72.0))
        if key in self._fits:
            return self._fits[key]

        def fits(kept):
            self.set_text(self._with_name(kept))
            return self.get_window_extent(renderer).width <= room

        if fits(len(self._name)):
            text = whole
        else:
            # The most characters that fit (none if not even the ellipsis
            # does), by bisection: some log2(length) measurements, a few
            # milliseconds even for a very long name, and only for a room
            # not met before.
            low, high = 0, len(self._name) - 1
            while low < high:
                middle = (low + high + 1) // 2
                if fits(middle):
                    low = middle
                else:
                    high = middle - 1
            text = self._with_name(low)
        if len(self._fits) >= self.FITS:
            # The oldest goes: dicts keep the order of insertion (a rule
            # since Python 3.7, and so in CPython 3.6 already).
            del self._fits[next(iter(self._fits))]
        self._fits[key] = text
        return text


def adapt_layout(figure, settle=True):
    """Adapt a result figure to its size.  Call this again whenever the
    figure has changed its size.

    * The width is shared between the two plots.  The spectrum is square, so
      the column it needs is about as wide as the figure is high (plus room
      for its labels and color bar).  In a wide figure a fixed share would
      leave that column mostly empty, with the spectrum in its middle;
      instead the spectrum gets what it needs, at most its usual share, and
      the profile takes the rest.
    * The legend of the profile goes to the corner where it covers the least
      of the curves, and is set more tightly in a small plot.
    * The title of the spectrum stands on the line of its legend or one line
      higher, as predicted for this size from what :func:`fit_spectrum_title`
      measured after the last drawing (which depends on the sizes of texts as
      drawn), or as guessed the first time (:func:`_guess_spectrum_title`).
    * Then the figure is laid out once and the layout kept
      (:func:`settle_layout`), or, if not *settle*, by the next drawing
      (:func:`defer_layout`; :func:`keep_layout` must follow that drawing).

    The sizes of texts and plots are estimates (no renderer is needed), which
    is good enough for these decisions.
    """
    grid = getattr(figure, "nanoperiod_grid", None)
    width, height = figure.get_size_inches()
    if grid is None or width <= 0 or height <= 0:
        return
    share = min(max((height + SPECTRUM_EXTRA_INCHES) / width, MIN_SPECTRUM_SHARE),
                MAX_SPECTRUM_SHARE)
    grid.set_width_ratios([share, 1.0 - share])
    spectrum_axes, profile_axes = figure.nanoperiod_axes
    figure.nanoperiod_share = share
    profile_axes.nanoperiod_place_legend(max((1.0 - share) * width - 1.0, 0.1),
                                         max(height - 1.35, 0.1))
    style_legends(figure)
    _guess_spectrum_title(figure)
    if settle:
        settle_layout(figure)
    else:
        defer_layout(figure)


def settle_layout(figure):
    """Lay a result figure out once (one round of Matplotlib's constrained
    layout) and keep that layout for all following drawings.

    Left on, constrained layout runs again in every drawing.  It measures
    the texts around each plot where they are and fits the plots into what
    is left; but the spectrum must stay square, so Matplotlib then shrinks it
    within the place it was given, which moves its tick labels, and the next
    drawing measures them anew.  Every drawing (a new color range, a color
    chosen in the "Customize" dialog, a line hidden) thus moved the plots a
    little more, by less each time, until the layout came to rest.  Run once
    and then switched off, the layout may be a pixel or two from that rest,
    but nothing moves until the next call: for a new figure, a new size of
    it, or a title that moves to another line.
    """
    if not run_layout_once(figure):
        return
    for ax in figure.axes:
        ax.apply_aspect()


def defer_layout(figure):
    """Have the next drawing of a result figure lay it out, instead of
    laying it out now as :func:`settle_layout` does; call
    :func:`keep_layout` after that drawing, which keeps the layout.

    The layout then runs inside the drawing, with its renderer: the texts
    are measured once for both.  And if the drawing does not come (the
    canvas of the result window skips the drawing for a size that is
    already gone while the window is still being resized), neither does
    the layout, which takes as long as the drawing itself.
    """
    if layout_at_next_draw(figure):
        figure.nanoperiod_deferred = True


def keep_layout(figure):
    """After a drawing of the figure: keep the layout that drawing made, if
    :func:`defer_layout` had asked for one (the automatic layout is switched
    off again, as :func:`settle_layout` does).  Returns whether it had."""
    if not getattr(figure, "nanoperiod_deferred", False):
        return False
    figure.nanoperiod_deferred = False
    keep_drawn_layout(figure)
    return True


def _spectrum_title(ax):
    """The title of the spectrum: Matplotlib's left title of its axes."""
    return getattr(ax, "_left_title", ax.title)


def _raise_spectrum_title(figure, higher):
    """Put the title of the spectrum on the line of its legend, or one line
    higher (*higher*)."""
    colors = _palette(figure)
    figure.nanoperiod_axes[0].set_title(u"Power spectrum", loc="left", color=colors["ink"],
                                        fontsize=TITLE_SIZE,
                                        pad=TITLE_PAD + (LEGEND_LINE if higher else 0.0))
    figure.nanoperiod_title_raised = bool(higher)


def _picture_estimate(figure):
    """A rough estimate of the room (inches) the layout gives the picture of
    the spectrum at the figure's present size, from the share of its column,
    without a renderer (the room the labels take is guessed): ``(width,
    height, proportion)``, the last the height / width of the part shown,
    which the picture keeps within that room; ``None`` for a figure without
    size."""
    width, height = figure.get_size_inches()
    if width <= 0 or height <= 0:
        return None
    ax = figure.nanoperiod_axes[0]
    share = getattr(figure, "nanoperiod_share", MAX_SPECTRUM_SHARE)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    proportion = abs(y1 - y0) / abs(x1 - x0) if x1 != x0 else 1.0
    return share * width - 1.45, height - 1.25, proportion


def _picture_width(estimate, errors=(0.0, 0.0)):
    """The width of the picture of the spectrum that fills what it can of
    the room :func:`_picture_estimate` estimated, corrected by *errors*
    (across, down; inches); also whether the width of the room limits it
    (rather than the height)."""
    room_width, room_height, proportion = estimate
    across = room_width + errors[0]
    if proportion <= 0:
        return across, True
    down = (room_height + errors[1]) / proportion
    return min(across, down), across <= down


def _guess_spectrum_title(figure):
    """Decide before the drawing whether the title of the spectrum and its
    legend fit side by side.

    After a drawing, :func:`fit_spectrum_title` has measured what the two
    need side by side, and how far the estimate of the picture's room
    (:func:`_picture_estimate`) was off, across and down separately: the
    picture may be limited by the width of its column at one size and by
    the height of the window at another, and the margins the estimate
    guesses are not equally wrong across and down.  The picture at the new
    size is the estimate corrected by these errors.  Before the first
    drawing only the estimate and :data:`TITLE_AND_LEGEND_INCHES` are known,
    which cannot know the width of the tick labels or of the texts in the
    font in use.  A wrong guess costs a second layout and drawing:
    fit_spectrum_title then moves the title.
    """
    estimate = _picture_estimate(figure)
    if estimate is None:
        return
    shown = getattr(figure, "nanoperiod_show_legend", True)
    measured = getattr(figure, "nanoperiod_title_fit", None)
    if measured is not None:
        need, errors = measured
        higher = shown and _picture_width(estimate, errors)[0] < need
    else:
        higher = shown and _picture_width(estimate)[0] < TITLE_AND_LEGEND_INCHES
    _raise_spectrum_title(figure, higher)


def fit_spectrum_title(figure, renderer=None):
    """After the figure has been drawn: put the title of the spectrum one
    line higher if it and the legend above the spectrum have run into each
    other (or come closer than :data:`TITLE_LEGEND_GAP`), and back on the
    legend's line if they fit side by side.

    The two are measured as they were drawn, so the decision holds for any
    size of the figure, any font, any width of the tick labels, and any part
    of the spectrum zoomed into (which keeps its proportions and so may be
    narrower than its column).  Only the horizontal extents count, and these
    do not depend on the line the title is on.

    Returns
    -------
    bool
        Whether the title has moved; the figure must then be drawn again.
    """
    axes = getattr(figure, "nanoperiod_axes", None)
    if axes is None:
        return False
    ax = axes[0]
    legend = ax.get_legend()
    higher = False
    if legend is not None and legend.get_visible():
        try:
            title = _spectrum_title(ax).get_window_extent(renderer)
            box = legend.get_window_extent(renderer)
        except (RuntimeError, TypeError, AttributeError):       # not drawn yet
            return False
        gap = TITLE_LEGEND_GAP * figure.dpi / 72.0
        higher = title.x1 + gap > box.x0
        # For the next size (_guess_spectrum_title): the width the title,
        # the gap and the legend need side by side (the title starts at the
        # picture's left edge, the legend ends at its right edge), and the
        # errors of the estimate of the picture's room, in inches.  Only the
        # dimension that limits the picture shows its error (the room the
        # layout gives is not known: in Matplotlib 3.3 the axes' original
        # position is not it); the other keeps what was learned before.
        picture = ax.get_window_extent(renderer)
        estimate = _picture_estimate(figure)
        if estimate is not None and picture.width > 0:
            need = (title.x1 - picture.x0) + gap + (picture.x1 - box.x0)
            measured = getattr(figure, "nanoperiod_title_fit", None)
            across, down = measured[1] if measured is not None else (0.0, 0.0)
            drawn = picture.width / figure.dpi
            room_width, room_height, proportion = estimate
            if _picture_width(estimate, (across, down))[1]:
                across = drawn - room_width
            else:
                down = drawn * proportion - room_height
            figure.nanoperiod_title_fit = (need / figure.dpi, (across, down))
    if higher == getattr(figure, "nanoperiod_title_raised", None):
        return False
    _raise_spectrum_title(figure, higher)
    return True


def new_figure(figsize=(11.5, 4.9), scheme=DEFAULT_SCHEME):
    """An empty figure of the right size and layout for :func:`draw_result`,
    in the color *scheme* (see :func:`set_scheme`; :func:`draw_result` sets
    the scheme of each result).

    Returns
    -------
    matplotlib.figure.Figure
        A figure without a canvas; attach one to show or save it.
    """
    from matplotlib.figure import SubplotParams
    figure = constrained_figure(LAYOUT_PADS, figsize=figsize,
                                subplotpars=SubplotParams(**SUBPLOT_PARAMS))
    set_scheme(figure, scheme)
    return figure


def set_scheme(figure, scheme):
    """Give a result *figure* the color *scheme* (one of :data:`SCHEMES`):
    its background, and the scheme its texts and notes are drawn in (see
    :func:`note_picture`), also while it is empty."""
    try:
        colors = PALETTES[scheme]
    except KeyError:
        raise ValueError("Unknown color scheme: %r" % (scheme,))
    figure.nanoperiod_scheme = scheme
    figure.set_facecolor(colors["surface"])


def result_figure(result, title=None, figsize=(11.5, 4.9), scale=DEFAULT_SCALE,
                  colormap=DEFAULT_COLORMAP, fit_color=SERIES_FIT, grid=True, legend=True,
                  full_range=False, scheme=DEFAULT_SCHEME):
    """Build a new figure showing *result* (see :func:`draw_result`), with an
    Agg canvas, drawn once to place the title of the spectrum
    (:func:`fit_spectrum_title`)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    figure = draw_result(new_figure(figsize), result, title, scale, colormap, fit_color, grid,
                         legend, full_range, scheme)
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    if fit_spectrum_title(figure, canvas.get_renderer()):
        settle_layout(figure)
    return figure


def font_families():
    """Names of the font families Matplotlib can use, in alphabetical order."""
    names = set(entry.name for entry in font_manager.fontManager.ttflist)
    return sorted(names, key=lambda name: (name.lower(), name))


def current_font():
    """Name of the font family in which text is drawn at present."""
    return font_manager.FontProperties().get_name()


#: Settings of Matplotlib that :func:`use_font` changes, with their values
#: when this module was loaded.
_FONT_SETTINGS = ("font.family", "mathtext.fontset", "mathtext.rm", "mathtext.it",
                  "mathtext.bf", "mathtext.fallback")
_FONT_DEFAULTS = dict((key, matplotlib.rcParams[key]) for key in _FONT_SETTINGS
                      if key in matplotlib.rcParams)


def use_font(family=None):
    """Draw all text of figures made from now on in the font *family* (a
    name from :func:`font_families`); ``None`` returns to the default.

    Only the family changes; sizes and weights stay as designed.  Symbols
    inside formulas (``k_0``, the plus-minus sign, sigma) are taken from the
    same font where it has them, and from Matplotlib's own otherwise.  This
    changes settings of Matplotlib as a whole, because formulas look them up
    when they are drawn, not when the text is created.
    """
    matplotlib.rcParams.update(_FONT_DEFAULTS)
    if family:
        wanted = {"font.family": [family], "mathtext.fontset": "custom", "mathtext.rm": family,
                  "mathtext.it": family + ":italic", "mathtext.bf": family + ":bold",
                  "mathtext.fallback": "cm"}
        matplotlib.rcParams.update(dict((key, value) for key, value in wanted.items()
                                        if key in _FONT_DEFAULTS))


def note_picture(title, text=None, dpi=100.0, scheme=None):
    """A note to be shown over a figure, drawn as the figure's text is: in
    the font of :func:`use_font`, with the same fallbacks for missing
    letters and the same rendering.  *title* is bold and *text* (or
    nothing) below it smaller, both centered, on a rounded box.  The colors
    are those of the figure in *scheme* (:data:`SCHEMES`; None:
    :data:`DEFAULT_SCHEME`): the text in the color of titles, on a box of
    the background color, a little translucent (:data:`NOTE_BOX_ALPHA`).

    Returns
    -------
    ndarray, shape (H, W, 4), uint8
        The note in RGBA, transparent around the box, at *dpi* (the sizes are
        in points, as for the figure's own text).
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import FancyBboxPatch

    figure = Figure(dpi=dpi)
    FigureCanvasAgg(figure)
    figure.patch.set_visible(False)
    colors = PALETTES[DEFAULT_SCHEME if scheme is None else scheme]
    lines = []
    for line, size, weight in zip((title, text), NOTE_SIZES, ("bold", "normal")):
        if line:
            lines.append(figure.text(0.5, 0.0, line, fontsize=size, fontweight=weight,
                                     color=colors["ink"], ha="center", va="top", zorder=2))
    renderer = figure.canvas.get_renderer()
    extents = [line.get_window_extent(renderer) for line in lines]
    unit = NOTE_SIZES[0] * dpi / 72.0        # the title's size: margins, gap, corners
    gap = 0.25 * unit
    width = int(math.ceil(max(extent.width for extent in extents) + 2.0 * unit))
    height = int(math.ceil(sum(extent.height for extent in extents) + gap * (len(lines) - 1)
                           + unit))
    figure.set_size_inches((width + 0.01) / dpi, (height + 0.01) / dpi)    # whole pixels
    top = height - 0.5 * unit
    for line, extent in zip(lines, extents):
        line.set_y(top / height)
        top -= extent.height + gap
    figure.add_artist(FancyBboxPatch(
        (0.0, 0.0), width, height, transform=IdentityTransform(),
        boxstyle="round,pad=0,rounding_size=" + str(gap), linewidth=0,
        facecolor=colors["surface"], alpha=NOTE_BOX_ALPHA, zorder=1))
    figure.canvas.draw()
    return np.array(figure.canvas.buffer_rgba(), dtype=np.uint8)


def style_legends(figure):
    """Bring the legends of a result figure in line with its state: they are
    shown or not as a whole (``draw_result(..., legend=...)``), and the entry
    of a part of the fit that is hidden (see :func:`fit_artists`) is written
    in a fainter color."""
    colors = _palette(figure)
    show = getattr(figure, "nanoperiod_show_legend", True)
    # (All legends of the plots, also of a plot without parts of the fit.)
    for ax in getattr(figure, "nanoperiod_axes", ()):
        legend = ax.get_legend()
        if legend is not None:
            legend.set_visible(show)
    for name, ax, artists in fit_artists(figure):
        legend = ax.get_legend()
        if legend is None:
            continue
        for text in legend.get_texts():
            if text.get_text() == artists[0].get_label():
                text.set_color(colors["ink_secondary"] if artists[0].get_visible()
                               else colors["ink_hidden"])


#: The plots of a result figure that can be saved on their own, by name.
PLOTS = ("spectrum", "profile")
#: Resolution of a plot saved as a PNG image, dots per inch.
PNG_DPI = 300
#: Margin around a saved plot, inches.
SAVE_MARGIN = 0.05


def save_plot(figure, which, path, dpi=None, outlines=False):
    """Save one of the two plots of a result figure, as it is shown.

    The plot is cut out of the figure with everything that belongs to it:
    axes, labels, title, legend and (for the spectrum) the color bar, in the
    state they are in, i.e. with hidden parts of the fit hidden and with
    whatever was changed in Matplotlib's "Customize" dialog.  The heading of
    the figure is not part of either plot.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        A figure drawn by :func:`draw_result` that has a canvas.
    which : str
        ``"spectrum"`` or ``"profile"``.
    path : str
        The file to write: ``.png`` gives a PNG image with a transparent
        background, ``.svg`` an SVG drawing.  (In the dark scheme the texts
        are light; for a white page draw the figure light.)
    dpi : float, optional
        Resolution of a PNG image (default: :data:`PNG_DPI`).
    outlines : bool
        In an SVG drawing, text normally stays text: it can be edited, and it
        is set in the fonts of whoever views the file.  With *outlines* the
        letters are converted to shapes, which look the same everywhere but
        are no longer text.

    Raises
    ------
    ValueError
        For another file type.
    """
    kind = os.path.splitext(path)[1].lower()
    if which not in PLOTS or kind not in (".png", ".svg"):
        raise ValueError("Cannot save the %s as %r; use a .png or .svg file." % (which, path))
    ax = figure.nanoperiod_axes[PLOTS.index(which)]
    figure.canvas.draw()                        # the positions of this very moment
    box = ax.get_tightbbox(figure.canvas.get_renderer())
    box = box.transformed(figure.dpi_scale_trans.inverted()).padded(SAVE_MARGIN)
    # Everything else is hidden while the file is written: a cut-out would
    # only crop the picture, and an SVG file would still contain the other
    # plot outside its frame.  The layout is frozen meanwhile, or the plot
    # that remains would spread over the figure.
    others = [other for other in figure.nanoperiod_axes if other is not ax]
    heading = getattr(figure, "nanoperiod_heading", None)
    if heading is not None:
        others.append(heading)
    shown = [artist.get_visible() for artist in others]
    resume = pause_layout(figure)
    for artist in others:
        artist.set_visible(False)
    try:
        if kind == ".png":
            figure.savefig(path, format="png", dpi=dpi or PNG_DPI, transparent=True,
                           bbox_inches=box)
        else:
            with matplotlib.rc_context({"svg.fonttype": "path" if outlines else "none"}):
                figure.savefig(path, format="svg", dpi=dpi or PNG_DPI, transparent=True, bbox_inches=box)
    finally:
        for artist, visible in zip(others, shown):
            artist.set_visible(visible)
        resume()


def draw_result(figure, result, title=None, scale=DEFAULT_SCALE, colormap=DEFAULT_COLORMAP,
                fit_color=SERIES_FIT, grid=True, legend=True, full_range=False,
                scheme=DEFAULT_SCHEME):
    """Draw the result into *figure*, replacing whatever it showed before.

    A window can thus keep one figure (and its canvas and toolbar) and have
    it redrawn for every new analysis.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Preferably from :func:`new_figure`.
    result : spectrum.SpectrumResult
    title : str, optional
        What the result belongs to (typically the file name); it precedes
        the result in the heading above the plots (see :func:`heading`).
    fit_color : colour
        Colour of everything the fit drew (default: :data:`SERIES_FIT`).
    grid : bool
        Whether the profile has grid lines.
    legend : bool
        Whether the legends of both plots are shown.
    full_range : bool
        Show the whole spectrum and the whole profile (all frequencies, the
        whole range of the curve) instead of the neighborhood of the peak.
    scale : str
        Axis scales of the profile, a key of :data:`SCALES`.
    colormap : str
        Colours of the spectrum: a preset of :data:`PRESET_COLORMAPS`, which
        depends on *scheme*, or any colour map (see :func:`colormap_exists`).
    scheme : str
        ``"light"`` or ``"dark"`` (:data:`SCHEMES`): the background, texts,
        frames and grid of the figure, the color of the measured profile and
        the default colors of the spectrum (:data:`PALETTES`).

    Returns
    -------
    matplotlib.figure.Figure
        The same *figure*.
    """
    prepare_clear(figure)                       # (settle_layout switched the layout off)
    figure.clear()
    set_scheme(figure, scheme)
    colors = PALETTES[scheme]
    spectrum_axes, profile_axes = figure.subplots(1, 2)
    figure.nanoperiod_grid = spectrum_axes.get_subplotspec().get_gridspec()
    figure.nanoperiod_axes = (spectrum_axes, profile_axes)
    if not result.has_fit:
        # No peak to frame and no fit to explain: the whole spectrum and
        # profile, without legends (the profile's would name the curve only).
        full_range, legend = True, False
    image = draw_spectrum(spectrum_axes, result, colormap, fit_color, full_range)
    # The color bar is attached to the spectrum itself (not to its cell of the
    # layout), so it is exactly as high as the picture at any size of the figure.
    bar = figure.colorbar(image, cax=spectrum_axes.inset_axes(COLORBAR_BOX))
    bar.set_label(u"log$_{10}$ power (a.u.)", color=colors["ink_secondary"], fontsize=LABEL_SIZE,
                  labelpad=LABEL_PAD)
    _style_ticks(bar.ax)
    bar.outline.set_edgecolor(colors["axis"])
    bar.outline.set_linewidth(AXIS_WIDTH)
    figure.nanoperiod_spectrum = (image, bar)   # for changing the color range
    draw_profile(profile_axes, result, scale, fit_color, grid, full_range)
    figure.nanoperiod_show_legend = bool(legend)
    # The heading: at the left edge of the figure, on the line of the title of
    # the profile.  That title stands above the spacing axis and therefore
    # higher than the title of the spectrum, so the line is free on the left
    # and no row of its own is needed.  (The vertical position is taken from
    # the title itself when the figure is drawn: the two texts share their
    # baseline.  The heading takes no part in the layout, or it would push
    # the profile aside.)
    line = profile_axes.nanoperiod_title

    def baseline(renderer):
        """A box whose lower edge is the baseline of the profile's title."""
        box = line.get_window_extent(renderer)
        descent = renderer.get_text_width_height_descent(
            line.get_text(), line.get_fontproperties(), False)[2]
        return Bbox.from_bounds(box.x0, box.y0 + descent, box.width, 1.0)

    # (What Axes.annotate does, with a heading that fits itself to its line.)
    text = _Heading(title, heading(result), line, xy=(LAYOUT_PADS["w_pad"], 0.0),
                    xycoords=(figure.dpi_scale_trans, baseline),
                    ha="left", va="baseline", color=colors["ink"], fontsize=TITLE_SIZE,
                    annotation_clip=False)
    text.set_transform(IdentityTransform())
    profile_axes.add_artist(text)
    text.set_clip_on(False)                     # (add_artist clips to the plot)
    text.set_in_layout(False)
    figure.nanoperiod_heading = text
    adapt_layout(figure)
    return figure
