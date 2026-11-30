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
  (:data:`SPECTRUM_COLORS`).  :data:`COLORMAPS` offers a few alternatives.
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
* What the fit contributes (the circle in the spectrum; the Gaussian, its
  baseline and the line at the peak position in the profile) is drawn with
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

import matplotlib
import numpy as np
from matplotlib import cm, patheffects
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

import units
from compat import constrained_figure
from spectrum import MIN_PEAK_BIN

__all__ = ["new_figure", "result_figure", "draw_result", "draw_spectrum", "draw_profile",
           "SPECTRUM_COLORS", "COLORMAPS", "SCALES", "DEFAULT_SCALE", "DEFAULT_COLORMAP",
           "weighting_label", "colormap_exists", "colormap_names", "colormap_colors",
           "fit_artists", "FIT_PARTS", "FEATURED_COLORMAPS", "SERIES_FIT"]

# -- palette (a validated reference palette; text never wears a data colour) --
SURFACE = "#ffffff"
INK = "#191919"                 # titles
INK_SECONDARY = "#666666"       # tick labels, axis titles, legend
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES_DATA = "#257de0"         # categorical slot 1: the measured profile
#: Categorical slot 2: what the fit drew (the circle in the spectrum; the
#: Gaussian, its baseline, the line at the peak position and its band in the
#: profile).  This is the default of the ``fit_color`` arguments below.
SERIES_FIT = "#f47230"
#: Outline around the circle in the spectrum: colour (white, 40% transparent)
#: and width in points on either side of the line.
RING_STROKE = (1.0, 1.0, 1.0, 0.6)
RING_STROKE_WIDTH = 1.5
#: What can be hidden and shown again, in the order of :func:`fit_artists`:
#: the circle in the spectrum; the Gaussian, the line at the peak position
#: (with the band of one standard deviation) and the baseline in the profile.
FIT_PARTS = ("circle", "fit", "center", "baseline")
#: One-hue ramp for the power spectrum, light (low) to dark (high).
SPECTRUM_COLORS = ("#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd",
                   "#1757ac", "#0e3d7e", "#082a5c")

#: Colour maps offered for the power spectrum: name -> Matplotlib colour map
#: (``None`` is the ramp of :data:`SPECTRUM_COLORS`).  Any other name is
#: handed to Matplotlib as it is.
COLORMAPS = {"default": None, "grayscale": "gray", "viridis": "viridis", "inferno": "inferno"}
DEFAULT_COLORMAP = "default"
#: The same, in the order in which they are offered first.
FEATURED_COLORMAPS = ("default", "grayscale", "viridis", "inferno")
#: Axis scales offered for the profile: name -> (power axis logarithmic?,
#: frequency axis logarithmic?).
SCALES = {"log-log": (True, True), "log-linear": (True, False), "linear-linear": (False, False)}
DEFAULT_SCALE = "log-linear"

LINE_WIDTH = 1.5                # points, about 2 px on screen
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


def colormap_exists(name):
    """Whether *name* can be used as the colour map of the spectrum: a key of
    :data:`COLORMAPS` or the name of a colour map registered with Matplotlib
    (``"plasma"``, ``"magma_r"``, ...)."""
    if name in COLORMAPS:
        return True
    registry = getattr(matplotlib, "colormaps", None)       # Matplotlib 3.5 and later
    if registry is not None:
        return name in registry
    try:
        cm.get_cmap(name)
    except (ValueError, TypeError):
        return False
    return True


def colormap_names():
    """Every colour map that can be chosen for the spectrum, for a list.

    Returns
    -------
    list of (str or None)
        :data:`FEATURED_COLORMAPS`, then ``None`` (a separator), then all
        other colour maps registered with Matplotlib in alphabetical order,
        reversed variants (``..._r``) included.
    """
    registry = getattr(matplotlib, "colormaps", None)       # Matplotlib 3.5 and later
    known = list(registry) if registry is not None else list(getattr(cm, "cmap_d", {}))
    others = sorted((name for name in known if name not in FEATURED_COLORMAPS),
                    key=lambda name: (name.lower(), name))
    return list(FEATURED_COLORMAPS) + [None] + others


def colormap_colors(name, count=256):
    """The colours of a colour map from its low end to its high end.

    Parameters
    ----------
    name : str
        A key of :data:`COLORMAPS` or the name of a Matplotlib colour map.
    count : int

    Returns
    -------
    ndarray of uint8, shape (count, 3)
        Red, green, blue; e.g. for drawing a colour bar in a dialog.
    """
    target = _spectrum_cmap(name)
    if not callable(target):                                # a name, not a colour map
        registry = getattr(matplotlib, "colormaps", None)
        target = registry[target] if registry is not None else cm.get_cmap(target)
    colors = np.asarray(target(np.linspace(0.0, 1.0, int(count))))[:, :3]
    return np.rint(255.0 * np.clip(colors, 0.0, 1.0)).astype(np.uint8)


def _spectrum_cmap(name):
    """The colour map for a name of :data:`COLORMAPS` (or of Matplotlib)."""
    target = COLORMAPS.get(name, name)
    if target is None:
        return LinearSegmentedColormap.from_list("nanoperiod_power", SPECTRUM_COLORS)
    return target


def _style_axes(ax):
    """Recessive axes: hairline grid, grey spines, neutral tick labels."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=3, width=0.8)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)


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
def draw_spectrum(ax, result, colormap=DEFAULT_COLORMAP, fit_color=SERIES_FIT):
    """Draw the central part of the 2-D power spectrum into *ax*.

    *colormap* is a key of :data:`COLORMAPS` or the name of any Matplotlib
    colour map.

    The orientation matches the image: the frequency axes point right and
    down, so a feature of the spectrum lies in the direction in which the
    pattern repeats in the micrograph.

    Returns the image artist (for a colour bar).
    """
    length, per_length, pixels_per_unit = _frequency_unit(result)
    view = result.view
    rows, cols = view.shape
    step_y = result.view_step[0] * pixels_per_unit
    step_x = result.view_step[1] * pixels_per_unit
    # Zero frequency sits at index [rows // 2, cols // 2]; cells are centred.
    left, right = -(cols // 2 + 0.5) * step_x, (cols - cols // 2 - 0.5) * step_x
    top, bottom = -(rows // 2 + 0.5) * step_y, (rows - rows // 2 - 0.5) * step_y

    fit = result.fit
    log_power = np.log10(np.maximum(view, max(float(view.max()) * 1e-12, 1e-300)))
    # Colour range: from the weak background up to a few times the ring's
    # mean power (single Fourier pixels scatter around the ring average).
    low = float(np.percentile(log_power, 20))
    # (The height of the ring is that of the peak in the unweighted, smoothed
    # profile, so that the picture does not depend on the weighting of the fit.)
    high = math.log10(6.0 * max(result.peak.height, 1e-300))
    high = min(max(high, low + 0.5), float(log_power.max()))
    image = ax.imshow(log_power, cmap=_spectrum_cmap(colormap), vmin=low, vmax=high,
                      origin="upper",
                      extent=(left, right, bottom, top), interpolation="nearest",
                      aspect="equal")

    q0 = fit.center * pixels_per_unit
    # The circle is a line (not a patch), so that Matplotlib's "Customize"
    # dialog lists it and its colour and style can be changed there.
    turn = np.linspace(0.0, 2.0 * math.pi, 361)
    circle = Line2D(q0 * np.cos(turn), q0 * np.sin(turn), color=fit_color,
                    linewidth=LINE_WIDTH, linestyle="--", zorder=3,
                    label=u"Fitted peak position $k_0$")
    circle.set_path_effects([
        patheffects.withStroke(linewidth=LINE_WIDTH + 2.0 * RING_STROKE_WIDTH,
                               foreground=RING_STROKE)])
    ax.set_autoscale_on(False)                  # the view is that of the image
    ax.add_line(circle)
    ax.nanoperiod_fit_artists = [("circle", [circle])]
    # What the circle is, above the plot on the right (the title is on the left).
    legend = ax.legend([circle], [circle.get_label()], loc="lower right",
                       bbox_to_anchor=(1.0, 1.0), borderaxespad=0.0, borderpad=0.2,
                       frameon=False, fontsize=9, handlelength=2.2)
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel(u"$k_x$ (%s)" % per_length)
    ax.set_ylabel(u"$k_y$ (%s)" % per_length)
    ax.set_title(u"Power spectrum", loc="left", color=INK, fontsize=11)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=3, width=0.8)
    for spine in ax.spines.values():
        spine.set_color(AXIS)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)

    def read_out(x, y):
        q = math.hypot(x, y)
        spacing = (u"1/k = %s %s" % (units.format_number(1.0 / q, 4), length)) if q > 0 else u""
        return u"k = (%.4g, %.4g) %s⁻¹   |k| = %.4g   %s" % (
            x, y, length, q, spacing)

    ax.format_coord = read_out
    return image


# ---------------------------------------------------------------------------
# Right: the azimuthal profile with the fit
# ---------------------------------------------------------------------------
def draw_profile(ax, result, scale=DEFAULT_SCALE, fit_color=SERIES_FIT):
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
    log_scale, log_frequency = SCALES[scale]
    length, per_length, pixels_per_unit = _frequency_unit(result)
    fit = result.fit
    q = result.frequency * pixels_per_unit
    q0, sigma = fit.center * pixels_per_unit, fit.sigma * pixels_per_unit
    profile = result.weighted_profile
    curve = weighting_label(result.weighting)

    # View: up to a little beyond the second harmonic, at least six standard
    # deviations past the peak, never beyond the Nyquist limit.  A linear
    # frequency axis starts at zero, and the power axis then ignores the rise
    # towards zero frequency; a logarithmic one starts at the first ring that
    # is drawn and shows that rise.
    q_max = min(float(q[-1]), max(2.6 * q0, q0 + 6.0 * sigma))
    q_min = float(q[MIN_PEAK_BIN - 1]) if log_frequency else 0.0
    first_visible = MIN_PEAK_BIN - 1 if log_frequency else fit.first
    visible = (q <= q_max) & (np.arange(len(q)) >= first_visible)
    if log_scale:
        # From a little below the weakest visible ring to a little above the
        # peak; the rise towards zero frequency runs off the top.
        bottom = 0.6 * max(float(profile[visible].min()), 1e-300)
        top = 2.5 * float(profile[visible].max())
    else:
        bottom, top = 0.0, 1.2 * float(profile[visible].max())

    _style_axes(ax)
    # A closed frame on the right, without ticks (the top is the spacing axis).
    ax.spines["right"].set_visible(True)
    ax.spines["right"].set_color(AXIS)
    band = ax.axvspan(q0 - sigma, q0 + sigma, color=fit_color, alpha=0.10, linewidth=0,
                      zorder=1)
    ax.plot(q[MIN_PEAK_BIN - 1:], profile[MIN_PEAK_BIN - 1:], color=SERIES_DATA,
            linewidth=LINE_WIDTH, solid_joinstyle="round", zorder=3, label=u"Azimuthal average")
    window = np.linspace(result.frequency[fit.first], result.frequency[fit.last], 300)
    model, baseline = fit(window), fit.baseline(window)
    if log_scale:
        # A straight baseline may dip below zero at the ends of the window;
        # that part cannot be drawn on a logarithmic axis.
        model = np.where(model > 0, model, np.nan)
        baseline = np.where(baseline > 0, baseline, np.nan)
    fit_line, = ax.plot(window * pixels_per_unit, model, color=fit_color,
                        linewidth=LINE_WIDTH, zorder=4, label=u"Gaussian fit on linear baseline")
    center_line = ax.axvline(q0, color=fit_color, linewidth=LINE_WIDTH, linestyle=":", zorder=2,
                             label=u"Peak position $k_0$ ($\\pm\\sigma$ shaded)")
    base_line, = ax.plot(window * pixels_per_unit, baseline, color=fit_color, linewidth=1.0,
                         linestyle="--", zorder=4, label=u"Baseline")
    # The band belongs to the line at the peak position: they go together.
    ax.nanoperiod_fit_artists = [("fit", [fit_line]), ("center", [center_line, band]),
                                 ("baseline", [base_line])]

    # Other significant peaks: small neutral markers with a surface ring.
    for index, peak in enumerate(result.peaks):
        height = float(profile[peak.index])
        if index != result.primary and peak.frequency * pixels_per_unit <= q_max and height < top:
            ax.plot([peak.frequency * pixels_per_unit],
                    [height * 1.5 if log_scale else height + 0.04 * top], marker="v",
                    markersize=7, color=INK_SECONDARY, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, linestyle="none", zorder=5)

    if log_frequency:
        ax.set_xscale("log")
    ax.set_xlim(q_min, q_max)
    if log_scale:
        ax.set_yscale("log")
    ax.set_ylim(bottom, top)
    ax.set_xlabel(u"Spatial frequency $k$ (%s)" % per_length)
    ax.set_ylabel(u"Azimuthally averaged power %s (a.u.)" % curve)
    ax.set_title(u"Azimuthal profile:  %s" % result.summary(), loc="left", color=INK,
                 fontsize=11)
    # The numbers are in the title; the dotted line and the shaded band mark
    # k0 and k0 +- sigma, and the top axis reads them off as spacings.
    legend = ax.legend(loc="upper right", frameon=False, fontsize=9, handlelength=2.2)
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)

    # The same axis expressed as spacing d = 1/k.
    if hasattr(ax, "secondary_xaxis"):
        def invert(value):
            # d = 1/k.  A linear frequency axis starts at zero, where the spacing is
            # infinite; Matplotlib needs finite limits, so clamp very close to it.
            return 1.0 / np.maximum(np.asarray(value, dtype=float), 1e-9 * q_max)

        upper = ax.secondary_xaxis("top", functions=(invert, invert))
        ticks = _log_spacing_ticks(q_min, q_max) if log_frequency else _spacing_ticks(q_max)
        upper.xaxis.set_major_locator(FixedLocator(ticks))
        upper.xaxis.set_minor_locator(FixedLocator([]))
        upper.xaxis.set_major_formatter(FuncFormatter(lambda v, _: units.format_number(v, 3)))
        upper.set_xlabel(u"Spacing $1/k$ (%s)" % length, color=INK_SECONDARY)
        upper.tick_params(colors=INK_SECONDARY, labelsize=9, length=3, width=0.8)
        upper.spines["top"].set_color(AXIS)

    def read_out(x, y):
        spacing = (u"1/k = %s %s" % (units.format_number(1.0 / x, 4), length)) if x > 0 else u""
        return u"k = %.4g %s⁻¹   %s   %s = %.4g" % (
            x, length, spacing,
            weighting_label(result.weighting, mathtext=False), y)

    ax.format_coord = read_out


# ---------------------------------------------------------------------------
# The figure
# ---------------------------------------------------------------------------
def new_figure(figsize=(11.5, 4.9)):
    """An empty figure of the right size and layout for :func:`draw_result`.

    Returns
    -------
    matplotlib.figure.Figure
        A figure without a canvas; attach one to show or save it.
    """
    return constrained_figure(figsize=figsize, facecolor=SURFACE)


def result_figure(result, title=None, figsize=(11.5, 4.9), scale=DEFAULT_SCALE,
                  colormap=DEFAULT_COLORMAP, fit_color=SERIES_FIT):
    """Build a new figure showing *result* (see :func:`draw_result`)."""
    return draw_result(new_figure(figsize), result, title, scale, colormap, fit_color)


def draw_result(figure, result, title=None, scale=DEFAULT_SCALE, colormap=DEFAULT_COLORMAP,
                fit_color=SERIES_FIT):
    """Draw the result into *figure*, replacing whatever it showed before.

    A window can thus keep one figure (and its canvas and toolbar) and have
    it redrawn for every new analysis.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Preferably from :func:`new_figure`.
    result : spectrum.SpectrumResult
    title : str, optional
        Heading above both plots (typically the file name).
    fit_color : colour
        Colour of everything the fit drew (default: :data:`SERIES_FIT`).
    scale : str
        Axis scales of the profile, a key of :data:`SCALES`.
    colormap : str
        Colours of the spectrum, a key of :data:`COLORMAPS` (or the name of a
        Matplotlib colour map).

    Returns
    -------
    matplotlib.figure.Figure
        The same *figure*.
    """
    figure.clear()
    spectrum_axes, profile_axes = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1.0, 1.25]})
    image = draw_spectrum(spectrum_axes, result, colormap, fit_color)
    bar = figure.colorbar(image, ax=spectrum_axes, shrink=0.82, pad=0.02)
    bar.set_label(u"log$_{10}$ power (a.u.)", color=INK_SECONDARY)
    bar.ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=3, width=0.8)
    bar.outline.set_edgecolor(AXIS)
    draw_profile(profile_axes, result, scale, fit_color)
    if title:
        figure.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")
    return figure
