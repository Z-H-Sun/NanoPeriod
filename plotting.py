# -*- coding: utf-8 -*-
"""The result figure: 2-D power spectrum and azimuthal profile side by side.

Only :class:`matplotlib.figure.Figure` objects are created here; no backend
and no pyplot are involved, so the same figure can be embedded in a Qt or Tk
canvas or simply saved to a file.

Design notes
------------
* Axes are in physical units (cycles per nm or per µm, chosen to suit the
  result); uncalibrated images fall back to pixels.
* The spectrum is drawn on a logarithmic colour scale with a single-hue ramp
  (light = little power, dark = much power) and has a colour bar.  A
  one-hue, monotonic ramp is readable with any colour vision and in print;
  change :data:`SPECTRUM_COLORS` to restyle it.
* The profile is drawn with a logarithmic power axis by default, which shows
  the peak, its skirts and the background together (``draw_profile`` also
  takes ``yscale="linear"``).  The Gaussian is fitted to linear power either
  way.  The view is limited to the neighbourhood of the peak.
* The top axis of the profile repeats the frequency axis as spacing
  ``d = 1/q``.  It is the same quantity in another unit, not a second scale.
* Colours identify things (measured profile: blue, fit: orange); all text
  stays in neutral ink.  The numbers are in the title and legend, so nothing
  depends on telling colours apart.
* Moving the mouse over either plot shows the frequency, the corresponding
  spacing and the power in the toolbar's read-out.
"""

import math

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

import units
from compat import constrained_figure
from spectrum import MIN_PEAK_BIN

__all__ = ["new_figure", "result_figure", "draw_result", "draw_spectrum", "draw_profile",
           "SPECTRUM_COLORS"]

# -- palette (a validated reference palette; text never wears a data colour) --
SURFACE = "#ffffff"
INK = "#191919"                 # titles
INK_SECONDARY = "#666666"       # tick labels, axis titles, legend
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES_DATA = "#257de0"         # categorical slot 1: the measured profile
SERIES_FIT = "#f47230"          # categorical slot 2: the fitted model
#: One-hue ramp for the power spectrum, light (low) to dark (high).
SPECTRUM_COLORS = ("#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd",
                   "#1757ac", "#0e3d7e", "#082a5c")

LINE_WIDTH = 1.5                # points, about 2 px on screen
_NICE = (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)


def _frequency_unit(result):
    """``(length label, mathtext frequency label, pixels per length unit)``."""
    label, per_pixel = result.length_unit
    return label, u"%s$^{-1}$" % label, 1.0 / per_pixel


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


# ---------------------------------------------------------------------------
# Left: the 2-D power spectrum
# ---------------------------------------------------------------------------
def draw_spectrum(ax, result):
    """Draw the central part of the 2-D power spectrum into *ax*.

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
    high = math.log10(6.0 * max(fit.amplitude + fit.base, 1e-300))
    high = min(max(high, low + 0.5), float(log_power.max()))
    cmap = LinearSegmentedColormap.from_list("nanoperiod_power", SPECTRUM_COLORS)
    image = ax.imshow(log_power, cmap=cmap, vmin=low, vmax=high, origin="upper",
                      extent=(left, right, bottom, top), interpolation="nearest",
                      aspect="equal")

    q0 = fit.center * pixels_per_unit
    ax.add_patch(Circle((0.0, 0.0), q0, fill=False, edgecolor=SERIES_FIT,
                        linewidth=LINE_WIDTH, linestyle=(0, (4, 3))))
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel(u"$q_x$ (%s)" % per_length)
    ax.set_ylabel(u"$q_y$ (%s)" % per_length)
    ax.set_title(u"Power spectrum", loc="left", color=INK, fontsize=11)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=3, width=0.8)
    for spine in ax.spines.values():
        spine.set_color(AXIS)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)

    def read_out(x, y):
        q = math.hypot(x, y)
        spacing = (u"1/q = %s %s" % (units.format_number(1.0 / q, 4), length)) if q > 0 else u""
        return u"qx = %.4g, qy = %.4g %s   |q| = %.4g   %s" % (
            x, y, per_length.replace("$^{-1}$", u"⁻¹"), q, spacing)

    ax.format_coord = read_out
    return image


# ---------------------------------------------------------------------------
# Right: the azimuthal profile with the fit
# ---------------------------------------------------------------------------
def draw_profile(ax, result, yscale="log"):
    """Draw the azimuthal profile and the fitted Gaussian into *ax*.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    result : spectrum.SpectrumResult
    yscale : str
        ``"log"`` (default) or ``"linear"`` power axis.  The fit itself is
        always made on linear power.
    """
    length, per_length, pixels_per_unit = _frequency_unit(result)
    fit = result.fit
    q = result.frequency * pixels_per_unit
    q0, sigma = fit.center * pixels_per_unit, fit.sigma * pixels_per_unit
    profile = result.profile

    # View: from zero to a little beyond the second harmonic, at least six
    # standard deviations past the peak, never beyond the Nyquist limit.
    q_max = min(float(q[-1]), max(2.6 * q0, q0 + 6.0 * sigma))
    visible = (q <= q_max) & (np.arange(len(q)) >= fit.first)
    log_scale = yscale == "log"
    if log_scale:
        # From a little below the weakest visible ring to a little above the
        # peak; the rise towards zero frequency runs off the top.
        bottom = 0.6 * max(float(profile[visible].min()), 1e-300)
        top = 2.5 * float(profile[visible].max())
    else:
        bottom, top = 0.0, 1.2 * float(profile[visible].max())

    _style_axes(ax)
    ax.axvspan(q0 - sigma, q0 + sigma, color=SERIES_FIT, alpha=0.10, linewidth=0, zorder=1)
    ax.plot(q[MIN_PEAK_BIN - 1:], profile[MIN_PEAK_BIN - 1:], color=SERIES_DATA,
            linewidth=LINE_WIDTH, solid_joinstyle="round", zorder=3, label=u"Azimuthal average")
    window = np.linspace(result.frequency[fit.first], result.frequency[fit.last], 300)
    ax.plot(window * pixels_per_unit, fit(window), color=SERIES_FIT, linewidth=LINE_WIDTH,
            zorder=4, label=u"Gaussian fit on linear baseline")
    baseline = fit.baseline(window)
    if log_scale:
        baseline = np.where(baseline > 0, baseline, np.nan)   # cannot be drawn on a log axis
    ax.plot(window * pixels_per_unit, baseline, color=SERIES_FIT, linewidth=1.0,
            linestyle=(0, (4, 3)), zorder=4, label=u"Baseline")
    ax.axvline(q0, color=SERIES_FIT, linewidth=1.0, zorder=2)

    # Other significant peaks: small neutral markers with a surface ring.
    for index, peak in enumerate(result.peaks):
        height = float(profile[peak.index])
        if index != result.primary and peak.frequency * pixels_per_unit <= q_max and height < top:
            ax.plot([peak.frequency * pixels_per_unit],
                    [height * 1.5 if log_scale else height + 0.04 * top], marker="v",
                    markersize=7, color=INK_SECONDARY, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, linestyle="none", zorder=5)

    ax.set_xlim(0.0, q_max)
    if log_scale:
        ax.set_yscale("log")
    ax.set_ylim(bottom, top)
    ax.set_xlabel(u"Spatial frequency $q$ (%s)" % per_length)
    ax.set_ylabel(u"Azimuthally averaged power (a.u.)")
    ax.set_title(u"Azimuthal profile:  %s" % result.summary(), loc="left", color=INK,
                 fontsize=11)
    # The numbers are in the title; the vertical line and the shaded band mark
    # q0 and q0 +- sigma, and the top axis reads them off as spacings.
    legend = ax.legend(loc="upper right", frameon=False, fontsize=9, handlelength=2.2)
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)

    # The same axis expressed as spacing d = 1/q.
    if hasattr(ax, "secondary_xaxis"):
        def invert(value):
            # d = 1/q.  The frequency axis starts at zero, where the spacing is
            # infinite; Matplotlib needs finite limits, so clamp very close to it.
            return 1.0 / np.maximum(np.asarray(value, dtype=float), 1e-9 * q_max)

        upper = ax.secondary_xaxis("top", functions=(invert, invert))
        upper.xaxis.set_major_locator(FixedLocator(_spacing_ticks(q_max)))
        upper.xaxis.set_major_formatter(FuncFormatter(lambda v, _: units.format_number(v, 3)))
        upper.set_xlabel(u"Spacing $1/q$ (%s)" % length, color=INK_SECONDARY)
        upper.tick_params(colors=INK_SECONDARY, labelsize=9, length=3, width=0.8)
        upper.spines["top"].set_color(AXIS)

    def read_out(x, y):
        spacing = (u"1/q = %s %s" % (units.format_number(1.0 / x, 4), length)) if x > 0 else u""
        return u"q = %.4g %s   %s   power = %.4g" % (
            x, per_length.replace("$^{-1}$", u"⁻¹"), spacing, y)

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


def result_figure(result, title=None, figsize=(11.5, 4.9)):
    """Build a new figure showing *result* (see :func:`draw_result`)."""
    return draw_result(new_figure(figsize), result, title)


def draw_result(figure, result, title=None):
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

    Returns
    -------
    matplotlib.figure.Figure
        The same *figure*.
    """
    figure.clear()
    spectrum_axes, profile_axes = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1.0, 1.25]})
    image = draw_spectrum(spectrum_axes, result)
    bar = figure.colorbar(image, ax=spectrum_axes, shrink=0.82, pad=0.02)
    bar.set_label(u"log$_{10}$ power (a.u.)", color=INK_SECONDARY)
    bar.ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=3, width=0.8)
    bar.outline.set_edgecolor(AXIS)
    draw_profile(profile_axes, result)
    if title:
        figure.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")
    return figure
