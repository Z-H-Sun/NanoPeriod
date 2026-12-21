# -*- coding: utf-8 -*-
"""Fourier analysis of a region: power spectrum, azimuthal average, peak fit.

The steps
---------
0. **Flat field** (:func:`flat_field`).  Brightness that varies slowly across
   the region (uneven illumination or charging, but also real variations of
   the film's thickness or of the density of domains) puts power into the
   first few rings, a steep rise towards zero frequency that can dwarf the
   peak.  A Gaussian blur of the region, whose standard deviation is twice
   the spacing (:data:`FLAT_FIELD_PERIODS`), is subtracted before the
   spectrum is taken; the blur reflects the region at its borders.  This is
   a high-pass filter that leaves the frequencies of the peak untouched (at
   the peak it passes ``1 - exp(-8 pi**2)`` of the amplitude) and removes
   the rise.  The spacing is not known beforehand: a first pass through
   all steps on the region as it is finds it, and is kept with the result
   (:attr:`SpectrumResult.first_pass`).  Without a peak in that first pass
   the region is analyzed as it is.

   A high-pass filter turns a profile that falls steeply towards higher
   frequencies (the rise) into a hump where its response rises, well below
   the peak.  So the second pass looks for peaks only from half the
   frequency of the first pass's primary peak on (``1 / sigma``, the
   reciprocal of :data:`FLAT_FIELD_PERIODS` spacings), and a fit window
   ends below where the filter starts to remove power
   (:data:`PASSBAND_EDGE`), at a quarter of that frequency.

1. **Power spectrum** (:func:`power_spectrum`).  The mean is removed and the
   region is multiplied by a separable Hann window, which suppresses the
   streaks that the abrupt image borders would otherwise spread along the
   frequency axes.  The mean is taken with the window as weight, so that the
   windowed data sum to exactly zero and nothing leaks out of the zero
   frequency.  The squared modulus of the FFT is divided by the sum of the
   squared window, which makes white noise of variance ``s**2`` come out as a
   flat spectrum of height ``s**2`` whatever the size of the region.

2. **Azimuthal average** (:func:`radial_profile`).  Fourier pixels are sorted
   into rings by their distance from the origin, i.e. by spatial frequency
   ``k = 1/d`` in cycles per pixel.  The ring width is one frequency step of
   the *shorter* side of the region (the coarser of the two resolutions) and
   only frequencies up to the Nyquist limit (0.5 cycles/px) are used.  Each
   ring is represented by the mean power and the mean radius of its pixels.
   Detector noise does not depend on the image, so its power adds to that
   of the image; white noise adds the same amount everywhere.  That **noise
   floor** is measured as the median of the ring averages above
   :data:`NOISE_FLOOR_FREQUENCY` (0.4 cycles/px, where real micrographs show
   nothing but noise) and subtracted from the profile that is shown, fitted
   and saved (see :func:`noise_floor`); values below zero are left as they
   are.  The peak search and the choice of the fit window work on the
   profile as measured: they take its logarithm.  The 2-D spectrum that is
   shown and saved is lowered by the floor too, pixel by pixel (many pixels
   of noise then fall below zero).  A turned region was resampled by
   :func:`roi.extract` with a cubic spline, which damps the noise towards
   the Nyquist limit (by up to a third at 10 degrees): there the profile is
   divided by that known damping (:func:`resampling_noise`) to find the
   floor, and the floor times the damping is what is subtracted.  :func:`corrected_region`
   shows the region with both corrections: its Fourier amplitudes multiplied,
   ring by ring, by ``sqrt(g)`` with ``g(k) = max(I(k) - C, 0) / I(k)`` (``I``
   as measured, ``C`` the floor), so that the power of a ring is the profile
   less the floor where that is positive.

3. **Peak search** (:func:`find_peaks`).  The profile is smoothed (on a
   logarithmic power scale) with a Gaussian whose width grows in proportion
   to the frequency: 3 % of the ring radius, at least one ring.  A ring of a
   real, imperfectly ordered pattern is grainy, because a few large domains
   dominate it, and the average over a ring then shows spikes; constant
   relative smoothing removes those ripples from a broad ring while leaving
   the well separated harmonics of an ordered pattern apart.  Local maxima
   of the smoothed profile that stand out statistically are the candidates.
   The *primary* peak is the ring that carries the most power above its
   surroundings: prominence x width x frequency, the last factor being the
   circumference of the ring.  This measure favours a broad structural ring
   over the steep rise towards zero frequency (slow brightness variations)
   and over sharp isolated spikes (periodic interference).  Well-ordered
   patterns show harmonics; if the strongest ring sits at two, three or four
   times the frequency of another significant ring, the lower one is taken
   as the fundamental.

4. **Gaussian fit** (:func:`fit_peak`).  A Gaussian on a straight background is
   fitted to the *unsmoothed* profile, less the noise floor, in a window
   around the primary peak
   (ordinary least squares on linear power).  The window reaches 2.5 full
   widths at half maximum (about 6 standard deviations) to each side, so
   that both flanks and enough background are included for the result not to
   depend on the exact window.  It stops at the valley
   that separates the peak from the rise towards zero frequency, and at the
   valley towards a neighbouring peak if that valley is deep; a shallow dip
   only separates ripples of one and the same ring and is ignored.

   Instead, Hosemann's paracrystal model (:func:`fit_paracrystal`) can be
   fitted in the same window: lines at spacings drawn independently from a
   Gaussian distribution of mean L0 and standard deviation SD, whose peak is
   not Gaussian but Lorentzian-like, with a width that grows as SD**2.  A
   Gaussian fitted to such a peak gives an SD that is too small; the
   paracrystal model gives L0 and SD directly, but reads too high if the
   pattern is ordered over a short range only (bends and grain boundaries
   broaden the peak as well).

5. **Spacing.**  With the fitted position ``k0`` and width ``sigma_k``, the
   characteristic spacing is ``d = 1 / k0`` and its standard deviation follows
   from first-order error propagation, ``sigma_d = sigma_k / k0**2``.

Weighting
---------
The spatial frequency is written ``k = 1/d`` (cycles per length, without the
factor 2 pi of scattering vectors; the variables in this module still call
it ``frequency``).  The azimuthal average ``I(k)`` is the mean power on a
ring.  A ring of radius ``k`` holds power in proportion to its circumference,
so the power per unit of ``k`` is ``k I(k)``; ``k**2 I(k)`` and ``k**3 I(k)``
are the weightings customary for three-dimensional scattering and for
Porod-type plots.  The Gaussian can be fitted to any of the four curves
``k**n I(k)``, n = 0 ... 3 (:data:`WEIGHTINGS`); a higher power moves the
maximum of a broad peak to a slightly higher frequency.  *Which* ring is the
primary peak, and the window in which it is fitted, are always decided on
the unweighted profile, so that the choice of the weighting changes the
fitted numbers but never the peak that is measured.

What the width means
--------------------
``sigma_d`` is the standard deviation of the spacing under the assumption
that the periods are Gaussian distributed.  The measured ring width also
contains the finite size of ordered domains and the frequency resolution of
the region itself (a Hann window broadens every feature by about
``0.6 / N`` cycles/px for a region of ``N`` pixels).  A note is attached when
the fitted width approaches that limit.

All frequencies inside this module are in cycles per pixel;
:class:`SpectrumResult` converts to physical units.
"""

import copy
import io
import math

import numpy as np
from scipy import ndimage, optimize, signal

import display
import units
from compat import dct2, fft, irfft2, rfft2, rfftfreq

__all__ = ["MIN_SIDE", "WEIGHTINGS", "FIT_MODELS", "Peak", "PeakFit", "ParacrystalFit",
           "fit_paracrystal", "lattice_factor", "SpectrumResult", "AnalysisError",
           "power_spectrum", "radial_profile", "whole_spectrum", "find_peaks", "fit_peak",
           "analyze", "write_table", "write_spectrum", "FIT_CURVES", "flat_field",
           "noise_floor", "FLAT_FIELD_PERIODS", "NOISE_FLOOR_FREQUENCY", "passband_frequency",
           "corrected_region", "resampling_noise", "flat_fielded", "PEAK_NOTES"]

#: Smallest region side (pixels) accepted for analysis.
MIN_SIDE = 32
#: Powers n of the frequency by which the profile may be multiplied before
#: the fit: the curve fitted is ``k**n * I(k)``.
WEIGHTINGS = (0, 1, 2, 3)
#: Models that can be fitted to the peak: a Gaussian on a straight background
#: (:func:`fit_peak`), or Hosemann's paracrystal model (:func:`fit_paracrystal`).
FIT_MODELS = ("gaussian", "paracrystal")
#: The range of SD/L0 the paracrystal model may take.
PARACRYSTAL_SPREAD = (0.005, 0.7)
#: Evaluations of the paracrystal model allowed for each start of the fit.
PARACRYSTAL_EVALUATIONS = 3000
#: Notes on the fit (see :func:`_notes`): a peak narrower than this many
#: times the frequency resolution of the region is not resolved; a fit
#: window that reaches less than this many widths of the peak to one side
#: cuts that flank short; above this SD/L0 the SD of a Gaussian, from
#: first-order propagation, is approximate.
FIT_PEAK_NARROW = 2.0
FIT_WINDOW_NARROW = 1.5
GAUSSIAN_BROAD = 0.20
#: Above this SD/L0 the first peak of a paracrystal merges into the rise
#: towards zero frequency, and its fit is unreliable (a note says so).
PARACRYSTAL_BROAD = 0.25
#: The curve fitted for each weighting, as written to files (plain text;
#: ``plotting.weighting_label`` gives the label of the plots).
FIT_CURVES = ("I(k)", "kI(k)", "k^2I(k)", "k^3I(k)")
#: Rings below this index are ignored when looking for peaks: they hold the
#: mean and the slowest brightness variations, and too few pixels.
MIN_PEAK_BIN = 3
#: Smoothing applied to the logarithm of the profile before the peak search:
#: a Gaussian whose standard deviation is this fraction of the ring number
#: (i.e. of the frequency), but at least SMOOTHING_BINS rings.
RELATIVE_SMOOTHING = 0.03
SMOOTHING_BINS = 1.0
#: A local maximum must rise above its surroundings by this fraction of its
#: own height ...
MIN_RELATIVE_PROMINENCE = 0.2
#: ... and by this many standard deviations of the ring average.
MIN_SIGNIFICANCE = 4.0
#: A fundamental is accepted below the strongest ring if it carries at least
#: this fraction of the strongest ring's power.
MIN_FUNDAMENTAL_POWER = 0.03
#: Half-width of the fit window in units of the peak's full width at half
#: maximum (2.5 FWHM is about 6 standard deviations).  On real micrographs
#: the fitted position and width stop changing once the window exceeds about
#: 2 FWHM; narrower windows fit only the core of a grainy ring and report too
#: small a width.
FIT_WINDOW_FWHM = 2.5
#: A neighbouring peak limits the fit window only if the profile between the
#: two drops below this fraction of the lower of the two peaks; otherwise the
#: neighbour is a ripple on the same ring.
SEPARATE_VALLEY = 0.5
#: Standard deviation, in rings, of the response of the Hann window.
WINDOW_SIGMA_BINS = 0.6
#: The blur subtracted by :func:`flat_field` has a standard deviation of this
#: many spacings (found by a first pass, see :func:`analyze`).
FLAT_FIELD_PERIODS = 2.0
#: A fit window of the flat-fielded region starts at this frequency times
#: ``1 / sigma`` at the lowest, i.e. at ``1 / (2 sigma)``, a quarter of the
#: frequency of the first pass's peak (see :func:`passband_frequency`).
PASSBAND_EDGE = 0.5
#: The noise floor is measured above this frequency (cycles per pixel) ...
NOISE_FLOOR_FREQUENCY = 0.4
#: The model of resampled noise (:func:`resampling_noise`) averages each ring
#: over this many directions (of half a turn) and adds up this many copies of
#: the spectrum on either side along each axis.
RESAMPLING_ANGLES = 90
RESAMPLING_COPIES = 2
#: ... on at least this many rings, away from the peaks found there, and only
#: if the profile is flat there: the medians of the lower and the upper half of
#: all rings above that frequency differ by at most this fraction (medians, so
#: that a narrow peak there does not count).  (On the sample micrographs
#: they agree within 2%, but where a peak's tail or the roll-off of the
#: detector reaches that far the profile still falls, e.g. by 39% for a
#: spacing of 5 pixels.)
NOISE_FLOOR_RINGS = 5
NOISE_FLOOR_FLATNESS = 0.1

_FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))


class AnalysisError(ValueError):
    """The region cannot be analysed (too small, no peak, fit failed).

    The message may come with the same in plain ASCII as a second argument
    (:attr:`plain`, for the console).
    """

    def __str__(self):
        return u"%s" % self.args[0] if self.args else u""

    @property
    def plain(self):
        """The message in plain ASCII (the message itself if it has no other)."""
        return self.args[1] if len(self.args) > 1 else str(self)


class Peak(object):
    """A local maximum of the azimuthal profile.

    Attributes
    ----------
    index : int
        Ring number.
    frequency : float
        Mean radius of the ring, cycles per pixel.
    height : float
        Smoothed profile value at the maximum.
    prominence : float
        Height above the higher of the two neighbouring valleys.
    fwhm : float
        Full width at half prominence in rings, corrected for the smoothing.
    power : float
        Relative power of the ring: prominence x width x frequency, all
        measured on the smoothed profile.
    """

    def __init__(self, index, frequency, height, prominence, fwhm, smoothed_fwhm=None):
        self.index = int(index)
        self.frequency = float(frequency)
        self.height = float(height)
        self.prominence = float(prominence)
        self.fwhm = float(fwhm)
        self.smoothed_fwhm = float(fwhm if smoothed_fwhm is None else smoothed_fwhm)
        self.power = self.prominence * self.smoothed_fwhm * self.frequency

    def __repr__(self):
        return "Peak(ring %d, q=%.5f /px, period %.2f px, prominence %.3g, fwhm %.1f)" % (
            self.index, self.frequency, 1.0 / self.frequency, self.prominence, self.fwhm)


class PeakFit(object):
    """Gaussian on a straight background, fitted to the (weighted) profile.

    The model is ``amplitude * exp(-(q - center)**2 / (2 * sigma**2))
    + base + slope * (q - center)`` with ``q`` in cycles per pixel.

    Attributes
    ----------
    center, sigma : float
        Position and standard deviation of the Gaussian, cycles per pixel.
    amplitude, base, slope : float
        Peak height above the background; background value and slope at the
        centre.
    center_error, sigma_error : float
        One-standard-deviation uncertainties from the least-squares fit
        (``nan`` if they could not be estimated).
    first, last : int
        First and last ring of the fit window (inclusive).
    cut : bool
        Whether the window was cut short at its lower end where the flat
        field starts to remove power (see :func:`fit_peak`).
    """

    #: The model (one of :data:`FIT_MODELS`).
    model = "gaussian"

    def __init__(self, center, sigma, amplitude, base, slope, center_error, sigma_error,
                 first, last, cut=False):
        self.center = float(center)
        self.sigma = float(sigma)
        self.amplitude = float(amplitude)
        self.base = float(base)
        self.slope = float(slope)
        self.center_error = float(center_error)
        self.sigma_error = float(sigma_error)
        self.first = int(first)
        self.last = int(last)
        self.cut = bool(cut)

    @property
    def width(self):
        """The width of the peak, its standard deviation (cycles/px), as
        :meth:`ParacrystalFit.width` gives it for that model."""
        return self.sigma

    def spread_of_width(self, width):
        """The SD (pixels) at this spacing whose peak would be *width* wide
        (as :attr:`width`, cycles/px): ``width / k0**2``."""
        return width / self.center ** 2

    def background(self, frequency):
        """The straight background at the given frequencies (cycles/px)."""
        return self.base + self.slope * (np.asarray(frequency, dtype=float) - self.center)

    def __call__(self, frequency):
        """Model value at the given frequencies (cycles/px)."""
        frequency = np.asarray(frequency, dtype=float)
        gauss = self.amplitude * np.exp(-0.5 * ((frequency - self.center) / self.sigma) ** 2)
        return gauss + self.background(frequency)


class ParacrystalFit(object):
    """Hosemann's paracrystal model, fitted to the (weighted) profile.

    Lines follow one another at spacings drawn independently from a Gaussian
    distribution of mean L0 (:attr:`spacing`) and standard deviation SD
    (:attr:`spread`).  The model is ``amplitude * (q * L0)**-beta * S(q) +
    background``, with ``S(q) = (1 - f**2) / (1 - 2 f cos(2 pi q L0) + f**2)``
    and ``f = exp(-2 pi**2 q**2 SD**2)`` (see :func:`lattice_factor`), ``q``
    in cycles per pixel.  The power law stands for the profile of a single
    line and the blur of the image, and takes up the weighting.

    To the rest of the program it is a fit like :class:`PeakFit`: its
    :attr:`center` is k0 = 1/L0 and its :attr:`sigma` is SD/L0**2, so that
    ``1 / center`` and ``sigma / center**2`` give L0 and SD back.  Its
    :meth:`background` is the power law and the constant: the decay there
    would be without the peak (``S = 1``).

    Attributes
    ----------
    spacing, spread : float
        L0 and SD, pixels.
    spacing_error, spread_error : float
        One-standard-deviation uncertainties from the least-squares fit
        (``nan`` if they could not be estimated).
    beta, amplitude, constant : float
        Power of the power law, its value at ``q = 1 / L0``, and the constant
        (b).
    first, last : int
        First and last ring of the fit window (inclusive).
    cut : bool
        Whether the window was cut short at its lower end (see :func:`fit_peak`).
    """

    #: The model (one of :data:`FIT_MODELS`).
    model = "paracrystal"

    def __init__(self, spacing, spread, beta, amplitude, constant, spacing_error,
                 spread_error, first, last, cut=False):
        self.spacing = float(spacing)
        self.spread = float(spread)
        self.beta = float(beta)
        self.amplitude = float(amplitude)
        self.constant = float(constant)
        self.spacing_error = float(spacing_error)
        self.spread_error = float(spread_error)
        self.first = int(first)
        self.last = int(last)
        self.cut = bool(cut)

    @property
    def center(self):
        """k0 = 1/L0, cycles per pixel."""
        return 1.0 / self.spacing

    @property
    def sigma(self):
        """SD/L0**2 (SD in frequency), cycles per pixel."""
        return self.spread / self.spacing ** 2

    @property
    def center_error(self):
        """The uncertainty of L0 in frequency, cycles per pixel."""
        return self.spacing_error / self.spacing ** 2

    @property
    def width(self):
        """The width of the peak (cycles/px): the standard deviation of a
        Gaussian of the same half width.  It is not :attr:`sigma`: the peak
        of a paracrystal is Lorentzian-like, its half width
        ``(1 - f) / (2 pi L0 sqrt(f))`` with ``f = exp(-2 pi**2 (SD/L0)**2)``,
        about ``pi (SD/L0)**2 k0``, much less than ``sigma = (SD/L0) k0``."""
        f = math.exp(-2.0 * math.pi ** 2 * (self.spread / self.spacing) ** 2)
        half = (1.0 - f) / (2.0 * math.pi * self.spacing * math.sqrt(f))
        return 2.0 * half / _FWHM_PER_SIGMA

    def spread_of_width(self, width):
        """The SD (pixels) at this spacing whose peak would be *width* wide
        (as :attr:`width`, cycles/px): :attr:`width` solved for SD.  With
        ``h = 2 pi L0`` times the half width, ``sqrt(f)`` is the positive
        root of ``u**2 + h u - 1``."""
        h = 2.0 * math.pi * self.spacing * 0.5 * _FWHM_PER_SIGMA * width
        root = 0.5 * (math.sqrt(h * h + 4.0) - h)
        return self.spacing * math.sqrt(-math.log(root * root) / (2.0 * math.pi ** 2))

    def background(self, frequency):
        """The decay without the peak, the power law and the constant, at
        the given frequencies (cycles/px, above zero)."""
        frequency = np.asarray(frequency, dtype=float)
        return self.amplitude * (frequency * self.spacing) ** -self.beta + self.constant

    def __call__(self, frequency):
        """Model value at the given frequencies (cycles/px, above zero)."""
        frequency = np.asarray(frequency, dtype=float)
        return self.amplitude * (frequency * self.spacing) ** -self.beta * \
            lattice_factor(frequency, self.spacing, self.spread) + self.constant


def lattice_factor(frequency, spacing, spread):
    """``S(q)`` of :class:`ParacrystalFit`: the power of a stack of lines at
    independent spacings of mean *spacing* and standard deviation *spread*,
    relative to the power of the lines alone (1 far from the peaks)."""
    f = np.exp(-2.0 * np.pi ** 2 * (np.asarray(frequency, dtype=float) * spread) ** 2)
    return (1.0 - f ** 2) / (1.0 - 2.0 * f * np.cos(2.0 * np.pi * frequency * spacing) + f ** 2)


# ---------------------------------------------------------------------------
# Step 1: power spectrum
# ---------------------------------------------------------------------------
def power_spectrum(region):
    """Windowed power spectrum of an image region, the half of it that
    holds everything (the power of a real image is the same at k and -k).

    Parameters
    ----------
    region : ndarray, shape (h, w)
        Grey levels.

    Returns
    -------
    ndarray of float32, shape (h, w // 2 + 1)
        Power in the layout of the real FFT (``rfft2``): zero frequency at
        index [0, 0], all ``k_y`` along the rows (``fftfreq(h)``) and the
        ``k_x >= 0`` along the columns (``rfftfreq(w)``).  The width *w*
        cannot be told from this shape alone (``w`` and ``w + 1`` may give
        the same), so it goes along wherever the half goes;
        :func:`whole_spectrum` makes the full spectrum of it.  Single
        precision is ample here, and with the half the memory needed for a
        large region is a quarter of a full spectrum in double precision.
    """
    region = np.asarray(region)
    if region.ndim != 2 or min(region.shape) < MIN_SIDE:
        raise AnalysisError(u"The region must be at least %d\u00d7%d pixels." % (MIN_SIDE, MIN_SIDE),
                            u"The region must be at least %d x %d pixels." % (MIN_SIDE, MIN_SIDE))
    height, width = region.shape
    # The window is the product of two 1-D ones, so its sums follow from
    # theirs; no full-size temporary arrays beyond what is needed.
    rows, columns = np.hanning(height), np.hanning(width)
    window = np.outer(rows.astype(np.float32), columns.astype(np.float32))
    data = region.astype(np.float32, copy=False)
    if not np.isfinite(data).all():
        raise AnalysisError("The region contains invalid values.")
    weight = float(rows.sum()) * float(columns.sum())
    mean = float((data * window).sum(dtype=np.float64)) / weight
    centered = data - np.float32(mean)
    centered *= window
    del window
    transform = rfft2(centered)
    del centered
    power = transform.real ** 2
    power += transform.imag ** 2
    del transform
    power /= float((rows ** 2).sum()) * float((columns ** 2).sum())
    return power.astype(np.float32, copy=False)


def flat_field(region, sigma):
    """The region less a Gaussian blur of itself (step 0 of the module).

    Parameters
    ----------
    region : ndarray, shape (h, w)
        Grey levels.
    sigma : float
        Standard deviation of the blur, in pixels.

    Returns
    -------
    ndarray of float32, shape (h, w)
        What is left, around zero.

    Notes
    -----
    The region is reflected at its borders (``d c b a | a b c d``, which is
    ``scipy.ndimage.gaussian_filter(..., mode="reflect")``), so that the
    blur does not sag towards the borders.  With that extension the blur is
    a product in the domain of the discrete cosine transform: coefficient
    ``u`` of a side of ``n`` pixels belongs to the frequency ``u / (2 n)``
    and is multiplied by the Gaussian's response ``exp(-2 pi**2 sigma**2
    k**2)``.  It takes two transforms whatever *sigma*.

    Those transforms are slow for a side with a large prime factor (2762 =
    2 x 1381 takes four times as long as 3000), so the region is first
    extended at its far borders, by the same reflection, to a size that
    transforms fast.  That changes nothing within the reach of the blur
    (4 *sigma*, where its weights are below 0.03%): the extension reflects
    the region at least that far, or doubles it, which reflected again at
    its end is the reflection of the region itself.
    """
    data = np.asarray(region, dtype=np.float32)
    height, width = data.shape
    reach = int(math.ceil(4.0 * sigma))
    padding = [min(fft.next_fast_len(size + min(reach, size)), 2 * size) - size
               for size in (height, width)]
    extended = np.pad(data, ((0, padding[0]), (0, padding[1])), mode="symmetric") \
        if any(padding) else data
    coefficients = dct2(extended)
    del extended
    for axis, size in enumerate(coefficients.shape):
        k = np.arange(size) / (2.0 * size)
        response = np.exp(-2.0 * math.pi ** 2 * sigma ** 2 * k ** 2).astype(np.float32)
        coefficients *= response[:, None] if axis == 0 else response[None, :]
    blur = dct2(coefficients, inverse=True)[:height, :width]
    del coefficients
    return data - blur


def passband_frequency(sigma):
    """The frequency (cycles per pixel) from which on a fit window of the
    region flat-fielded with a blur of *sigma* pixels lies:
    :data:`PASSBAND_EDGE` ``/ sigma``.  There the filter passes ``(1 -
    exp(-2 pi**2 sigma**2 k**2))**2 = (1 - exp(-pi**2 / 2))**2 = 0.9857`` of
    the power, and more above."""
    return PASSBAND_EDGE / sigma


# ---------------------------------------------------------------------------
# Step 2: azimuthal average
# ---------------------------------------------------------------------------
def radial_profile(power, width=None):
    """Average a power spectrum over rings of constant spatial frequency.

    Parameters
    ----------
    power : ndarray, shape (h, w // 2 + 1) or (h, w)
        Half the power, as returned by :func:`power_spectrum`, with
        *width*; or, without *width*, the full power in FFT layout.  Both
        give the same rings: every column of the half but the first (and,
        for an even *width*, the last) stands for itself and its mirror
        image, and so counts twice.
    width : int, optional
        The width of the region (of the full spectrum).

    Returns
    -------
    frequency : ndarray
        Mean radius of each ring in cycles per pixel.
    profile : ndarray
        Mean power of each ring.
    counts : ndarray of int
        Number of Fourier pixels in each ring.

    Notes
    -----
    Ring ``k`` collects the pixels whose radius rounds to ``k * dq`` with
    ``dq = 1 / min(h, w)``.  Ring 0 is the zero frequency.
    """
    height, columns = power.shape
    fy = fft.fftfreq(height).astype(np.float32)
    if width is None:
        width = columns
        fx = fft.fftfreq(width).astype(np.float32)
        twice = None
    else:
        fx = rfftfreq(width).astype(np.float32)
        if len(fx) != columns:
            raise ValueError("A half spectrum of %d columns does not belong to a width of %d."
                             % (columns, width))
        twice = np.full(columns, 2.0)
        twice[0] = 1.0
        if width % 2 == 0:
            twice[-1] = 1.0                     # the Nyquist column is its own mirror image
    radius = np.hypot(fy[:, None], fx[None, :])
    step = 1.0 / min(height, width)
    ring = np.rint(radius / np.float32(step)).astype(np.int32)
    inside = radius <= 0.5
    ring, radius, values = ring[inside], radius[inside], power[inside]
    if twice is None:
        counts = np.bincount(ring)
    else:
        weight = np.broadcast_to(twice, power.shape)[inside]
        counts = np.rint(np.bincount(ring, weights=weight)).astype(np.int64)
        radius, values = radius * weight, values * weight
    filled = counts > 0
    frequency = np.bincount(ring, weights=radius)[filled] / counts[filled]
    profile = np.bincount(ring, weights=values)[filled] / counts[filled]
    return frequency, profile, counts[filled]


def resampling_noise(angle, frequency):
    """How the resampling of a region turned by *angle* degrees (a cubic
    spline, see :func:`roi.extract`) changes the power of white noise, ring
    by ring: 1 without a change, less towards the Nyquist limit.

    The spline through the pixels has the response ``Phi(f)``, per axis
    ``sinc(f)**4 * 3 / (2 + cos(2 pi f))``, its power spectrum (for noise of
    unit power) ``Phi**2``.  It is sampled on the turned grid of the region,
    whose points fall on all positions between the pixels alike, so that the
    copies of that spectrum at the multiples of the sampling frequency add up
    in power: ``sum over m of Phi**2(R (k + m))``, averaged over each ring.
    On white noise this agrees with the measured profile within about 1 %
    above 0.4 cycles/px, at any angle.  A quarter turn is no resampling (the
    pixels are only rearranged): there the function is not to be used.

    Parameters
    ----------
    angle : float
    frequency : ndarray
        The mean radius of each ring (cycles per pixel).

    Returns
    -------
    ndarray of float
    """
    turn = math.radians(angle)
    cos, sin = math.cos(turn), math.sin(turn)
    theta = (np.arange(RESAMPLING_ANGLES) + 0.5) * (math.pi / RESAMPLING_ANGLES)
    kx = np.asarray(frequency, dtype=float)[:, None] * np.cos(theta)[None, :]
    ky = np.asarray(frequency, dtype=float)[:, None] * np.sin(theta)[None, :]
    total = np.zeros_like(kx)
    reach = RESAMPLING_COPIES
    for mx in range(-reach, reach + 1):
        for my in range(-reach, reach + 1):
            x, y = kx + mx, ky + my
            response = 1.0
            for f in (cos * x - sin * y, sin * x + cos * y):
                response = response * (np.sinc(f) ** 4 * 3.0 / (2.0 + np.cos(2.0 * math.pi * f)))
            total += response ** 2
    return total.mean(axis=1)


def noise_floor(frequency, profile, peaks=(), shape=None):
    """The noise floor of a profile: the median of the ring averages from
    :data:`NOISE_FLOOR_FREQUENCY` up to the Nyquist limit, leaving out the
    rings within a fit window of a peak (see :func:`fit_peak`).

    The median of the ring *averages*, not of the single Fourier pixels: the
    power of a pixel of noise is exponentially distributed, and the median
    of those is only ``ln 2`` (0.69) of their mean, whereas a ring average
    of many pixels scatters symmetrically about it.

    Parameters
    ----------
    frequency, profile : ndarray
        As returned by :func:`radial_profile`.
    peaks : sequence of Peak
    shape : ndarray, optional
        How the noise varies from ring to ring (:func:`resampling_noise`):
        the profile is divided by it first, and the floor is that of white
        noise before the resampling.

    Returns
    -------
    float or None
        None if fewer than :data:`NOISE_FLOOR_RINGS` rings are left (a small
        region, or peaks up to the Nyquist limit), or if the profile is not
        flat there (:data:`NOISE_FLOOR_FLATNESS`): then it is not noise alone.
    """
    step = frequency[1] - frequency[0] if len(frequency) > 1 else 1.0
    band = frequency >= NOISE_FLOOR_FREQUENCY
    used = band.copy()
    for peak in peaks:
        reach = FIT_WINDOW_FWHM * peak.smoothed_fwhm * step
        used &= np.abs(frequency - peak.frequency) > reach
    if used.sum() < NOISE_FLOOR_RINGS:
        return None
    if shape is not None:
        profile = profile / shape
    values = profile[band]                      # (in order of frequency)
    half = len(values) // 2
    lower, upper = float(np.median(values[:half])), float(np.median(values[half:]))
    if not (upper > 0 and abs(lower / upper - 1.0) <= NOISE_FLOOR_FLATNESS):
        return None
    return float(np.median(profile[used]))


def _ring_table(frequency, values, step):
    """*values* of the rings of a profile as a table over all ring numbers
    (*step* the ring width, cycles per pixel); rings missing from the
    profile get the values of their neighbors."""
    numbers = np.rint(frequency / step).astype(np.int64)
    return np.interp(np.arange(numbers[-1] + 1), numbers, values).astype(np.float32)


def _ring_gains(frequency, profile, floor, step):
    """The gain ``g = max(I - C, 0) / I`` of every ring number (see the
    module's step 2), from the *profile* less the *floor* ``C`` (a number,
    or one for each ring), or None without a floor.  *step* is the ring
    width (cycles per pixel)."""
    if floor is None:
        return None
    measured = profile + floor
    gain = np.where(measured > 0, np.maximum(profile, 0.0) / np.where(measured > 0, measured, 1.0),
                    0.0)
    return _ring_table(frequency, gain, step)


def _per_ring(block, fy, fx, step, table, subtract=False):
    """Multiply *block* in place, pixel by pixel, by the value of its ring in
    *table* (by ring number; beyond the last ring, i.e. in the corners past
    the Nyquist limit, the last value), or with *subtract* take that value
    off.  *fy* and *fx* are the frequencies of its rows and columns (cycles
    per pixel).  Done in slices of rows, so that the temporary arrays stay
    small."""
    fx = fx.astype(np.float32)[None, :]
    last = len(table) - 1
    for start in range(0, block.shape[0], 256):
        rows = fy[start:start + 256].astype(np.float32)[:, None]
        ring = np.rint(np.hypot(rows, fx) / np.float32(step)).astype(np.int32)
        np.minimum(ring, last, out=ring)
        if subtract:
            block[start:start + 256] -= table[ring]
        else:
            block[start:start + 256] *= table[ring]
    return block


def _centered_frequencies(count, size):
    """Frequencies of the rows (or columns) of a block of *count* centered
    on zero frequency (at index ``count // 2``), for a side of *size* px."""
    return (np.arange(count) - count // 2) / float(size)


def _less_floor(block, frequency, floor, step, size):
    """Take the noise *floor* (a number, or one for each ring of the
    profile at *frequency*) off a 2-D *block* of the spectrum centered on
    zero frequency, in place; *size* is ``(height, width)`` of the region."""
    if np.ndim(floor) == 0:
        block -= np.float32(floor)
        return block
    rows, columns = block.shape
    return _per_ring(block, _centered_frequencies(rows, size[0]),
                     _centered_frequencies(columns, size[1]), step,
                     _ring_table(frequency, floor, step), subtract=True)


def _centered(half, rows, columns):
    """A block of the full spectrum around zero frequency, made from the
    *half* of :func:`power_spectrum` with slices alone (the power at
    ``(-ky, -kx)`` is that at ``(ky, kx)``).

    *rows* and *columns* are the frequency indices ``(first, end)`` that
    the block covers, ``first <= 0 < end``: rows ``k_y`` from ``first`` to
    ``end - 1`` (in units of ``1/h``), columns ``k_x`` likewise (``1/w``);
    zero frequency lands at ``[-rows[0], -columns[0]]``.  At most one
    period (``end - first <= h``), and no ``|k_x|`` beyond the half.
    """
    height = half.shape[0]
    (y0, y1), (x0, x1) = rows, columns
    part = np.empty((y1 - y0, x1 - x0), half.dtype)
    # k_x >= 0: straight from the half; its rows k_y < 0 sit at the end.
    part[:-y0, -x0:] = half[height + y0:, :x1]
    part[-y0:, -x0:] = half[:y1, :x1]
    # k_x < 0: the mirror image of (-k_y, -k_x), so rows and columns run
    # backward: k_y <= 0 from row -k_y, k_y > 0 from row h - k_y.
    part[:1 - y0, :-x0] = half[-y0::-1, -x0:0:-1]
    part[1 - y0:, :-x0] = half[height - 1:height - y1:-1, -x0:0:-1]
    return part


def whole_spectrum(half, width):
    """The full power spectrum made from the *half* of :func:`power_spectrum`
    (of a region *width* pixels wide): shape (h, w), zero frequency in the
    middle (at ``[h // 2, w // 2]``, as after ``fftshift``)."""
    height = half.shape[0]
    return _centered(half, (-(height // 2), height - height // 2),
                     (-(width // 2), width - width // 2))


# ---------------------------------------------------------------------------
# Step 3: peak search
# ---------------------------------------------------------------------------
def _smoothing_widths(count):
    """Standard deviation of the smoothing kernel, in rings, for every ring."""
    return np.maximum(SMOOTHING_BINS, RELATIVE_SMOOTHING * np.arange(count))


def _smooth(profile):
    """Smooth the profile for the peak search.

    Two properties matter.  The smoothing acts on the *logarithm* of the
    power: the profile spans many decades (it rises steeply towards zero
    frequency), and on a linear scale the huge low-frequency values would
    bleed into their neighbours.  And the kernel width grows in proportion
    to the ring number (see :data:`RELATIVE_SMOOTHING`), so that ripples are
    judged relative to the frequency at which they occur.
    """
    floor = max(float(profile.max()) * 1e-12, 1e-300)
    log_profile = np.log(np.maximum(profile, floor))
    widths = _smoothing_widths(len(profile))
    if np.all(widths == widths[0]):
        return np.exp(ndimage.gaussian_filter1d(log_profile, widths[0], mode="nearest"))
    smooth = np.empty_like(log_profile)
    last = len(profile) - 1
    for ring, width in enumerate(widths):
        reach = int(math.ceil(4.0 * width))
        offsets = np.arange(-reach, reach + 1)
        kernel = np.exp(-0.5 * (offsets / width) ** 2)
        # Positions beyond the ends repeat the end values ("nearest").
        smooth[ring] = np.dot(kernel, log_profile[np.clip(ring + offsets, 0, last)]) / kernel.sum()
    return np.exp(smooth)


def find_peaks(frequency, profile, counts, lowest=None):
    """Find the peaks of an azimuthal profile and choose the primary one.

    Parameters
    ----------
    frequency, profile, counts : ndarray
        As returned by :func:`radial_profile`.
    lowest : float, optional
        Ignore peaks below this frequency (cycles per pixel).

    Returns
    -------
    peaks : list of Peak
        Significant peaks, ordered by frequency.
    primary : int
        Index into *peaks* of the primary peak.

    Raises
    ------
    AnalysisError
        If the profile has no significant peak.
    """
    if len(profile) < MIN_PEAK_BIN + 8:
        raise AnalysisError("The region is too small to resolve a peak.")
    smooth = _smooth(profile)
    searched = smooth[MIN_PEAK_BIN:]
    found, properties = signal.find_peaks(searched, prominence=0)
    if len(found) == 0:
        raise AnalysisError("The spectrum shows no peak; the region may not be periodic.")
    prominence = properties["prominences"]
    widths = signal.peak_widths(searched, found, rel_height=0.5,
                                prominence_data=(prominence, properties["left_bases"],
                                                 properties["right_bases"]))[0]
    found = found + MIN_PEAK_BIN
    kernel = _smoothing_widths(len(profile))[found]

    # Statistical scatter of a ring average.  The power of a single Fourier
    # pixel scatters by 100 % of its mean.  A ring of n pixels holds n / 2
    # independent values (the spectrum of a real image is point-symmetric),
    # the Hann window correlates neighbours (about a factor 2.25 fewer), and
    # a Gaussian kernel of standard deviation s averages over 3.5 s rings.
    effective = np.maximum(counts[found] / (2.0 * 2.25) * 3.5 * kernel, 1.0)
    scatter = smooth[found] / np.sqrt(effective)
    significant = ((prominence >= MIN_RELATIVE_PROMINENCE * smooth[found]) &
                   (prominence >= MIN_SIGNIFICANCE * scatter))
    if not significant.any():
        raise AnalysisError("No peak stands out from the fluctuations of the spectrum; "
                            "the region may not be periodic.")
    # The smoothing broadens a peak; remove its share (in quadrature) to
    # estimate the true width.
    intrinsic = np.sqrt(np.maximum(widths ** 2 - (_FWHM_PER_SIGMA * kernel) ** 2, 1.0))
    candidates = [Peak(i, frequency[i], smooth[i], p, w, s)
                  for i, p, w, s in zip(found[significant], prominence[significant],
                                        intrinsic[significant], widths[significant])
                  if lowest is None or frequency[i] >= lowest]
    if not candidates:
        raise AnalysisError("No peak stands out from the fluctuations of the spectrum; "
                            "the region may not be periodic.")

    # Ripples on the flank of a stronger peak are not separate rings.
    candidates.sort(key=lambda peak: -peak.power)
    peaks = []
    for peak in candidates:
        if all(abs(peak.index - other.index) > 0.5 * other.smoothed_fwhm for other in peaks):
            peaks.append(peak)
    strongest = peaks[0]
    peaks.sort(key=lambda peak: peak.index)

    # Harmonics: prefer a fundamental at 1/2, 1/3 or 1/4 of the strongest ring.
    step = frequency[1] - frequency[0] if len(frequency) > 1 else 1.0
    primary = strongest
    for peak in peaks:
        if peak.index >= strongest.index:
            break
        order = int(round(strongest.frequency / peak.frequency))
        tolerance = max(1.5 * step, 0.03 * strongest.frequency)
        if (2 <= order <= 4 and abs(strongest.frequency - order * peak.frequency) <= tolerance
                and peak.power >= MIN_FUNDAMENTAL_POWER * strongest.power):
            primary = peak
            break
    return peaks, peaks.index(primary)


# ---------------------------------------------------------------------------
# Step 4: Gaussian fit
# ---------------------------------------------------------------------------
def _fit_window(frequency, profile, peaks, primary, floor=None, lowest=None):
    """The window of a fit to the peak *primary*, ``(first, last, cut)``:
    its first and last ring (inclusive), and whether it was cut short at
    *lowest*.  It is found on the profile as it was measured (with the
    *floor*), the same for every model and weighting (see :func:`fit_peak`).

    Raises
    ------
    AnalysisError
        If too few rings remain around the peak.
    """
    peak = peaks[primary]
    smooth = _smooth(profile if floor is None else profile + floor)
    # The width as seen on the smoothed profile sets the window.  For a peak
    # narrower than the smoothing kernel this is wider than the peak itself,
    # which is intended: such peaks typically stand on a broad skirt, and a
    # window that ends inside the skirt would mistake it for the background.
    half = max(4, int(math.ceil(FIT_WINDOW_FWHM * peak.smoothed_fwhm)))
    # Never reach beyond the valley that separates the peak from the rise
    # towards zero frequency, nor below *lowest*.
    start = MIN_PEAK_BIN
    if lowest is not None:
        start = min(max(start, int(np.searchsorted(frequency, lowest))), peak.index)
    valley = start + int(np.argmin(smooth[start:peak.index + 1]))
    first = max(valley, peak.index - half)
    last = min(len(profile) - 1, peak.index + half)
    # Stop at the valley towards a neighbouring peak, but only at a deep one:
    # a shallow dip separates mere ripples of the same ring.
    for other in peaks:
        if other is peak or not first <= other.index <= last:
            continue
        low, high = sorted((other.index, peak.index))
        dip = low + int(np.argmin(smooth[low:high + 1]))
        if smooth[dip] > SEPARATE_VALLEY * min(smooth[other.index], smooth[peak.index]):
            continue
        if other.index < peak.index:
            first = max(first, dip)
        else:
            last = min(last, dip)
    # Cut short by *lowest*: the window starts there, and would have reached
    # further down (decided only now, as a neighbor may have moved the start).
    cut = lowest is not None and first == start and peak.index - half < start
    if last - first < 6 or min(peak.index - first, last - peak.index) < 2:
        raise AnalysisError("Too few points around the peak for a fit; enlarge the region.")
    return first, last, cut


def fit_peak(frequency, profile, peaks, primary, weighting=0, floor=None, lowest=None):
    """Fit a Gaussian on a linear background to the primary peak.

    Parameters
    ----------
    frequency, profile : ndarray
        The azimuthal profile (unsmoothed), less *floor*.
    peaks : list of Peak
    primary : int
        Index of the peak to fit.
    weighting : int
        The curve fitted is ``frequency**weighting * profile`` (see
        :data:`WEIGHTINGS`).  The fit window is found on the unweighted
        profile whatever the weighting.
    floor : float, ndarray or None
        The noise floor that was subtracted from *profile* (see
        :func:`noise_floor`), a number or one for each ring.  The window is found on the profile as it was
        measured, with the floor, as the peaks were (its logarithm is
        smoothed); the fit is made to *profile*.
    lowest : float, optional
        The window starts at this frequency (cycles per pixel) at the
        lowest: below it the flat field removes power (see
        :func:`passband_frequency`).  :attr:`PeakFit.cut` tells whether the
        window would otherwise have reached further down.

    Returns
    -------
    PeakFit

    Raises
    ------
    AnalysisError
        If the window is too small or the fit does not converge.
    """
    peak = peaks[primary]
    first, last, cut = _fit_window(frequency, profile, peaks, primary, floor, lowest)

    # Fit in ring units and normalised power: a well-conditioned problem.
    step = frequency[1] - frequency[0]
    x = (frequency[first:last + 1] - frequency[peak.index]) / step
    y = profile[first:last + 1] * frequency[first:last + 1] ** weighting
    scale = float(y.max() - y.min())
    if not scale > 0:
        raise AnalysisError("The peak has no contrast.")
    y = y / scale

    def model(x, amplitude, center, sigma, base, slope):
        return amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2) + base + slope * x

    span = float(x[-1] - x[0])
    sigma0 = min(max(peak.fwhm / _FWHM_PER_SIGMA, 0.4), 0.45 * span)
    start = [float(y.max() - y.min()), 0.0, sigma0, float(y.min()), 0.0]
    lower = [0.0, 0.5 * x[0], 0.2, -np.inf, -np.inf]
    upper = [np.inf, 0.5 * x[-1], 0.5 * span, np.inf, np.inf]
    try:
        best, covariance = optimize.curve_fit(model, x, y, p0=start, bounds=(lower, upper),
                                              maxfev=20000)
    except (RuntimeError, ValueError) as error:
        raise AnalysisError("The Gaussian fit did not converge (%s)." % error)
    amplitude, center, sigma, base, slope = best
    errors = np.sqrt(np.clip(np.diag(covariance), 0, np.inf)) if np.all(np.isfinite(covariance)) \
        else np.full(5, np.nan)
    return PeakFit(center=frequency[peak.index] + center * step, sigma=sigma * step,
                   amplitude=amplitude * scale,
                   # base and slope refer to x = 0, i.e. the peak ring; move
                   # the reference point to the fitted centre.
                   base=(base + slope * center) * scale, slope=slope * scale / step,
                   center_error=errors[1] * step, sigma_error=errors[2] * step,
                   first=first, last=last, cut=cut)


def fit_paracrystal(frequency, profile, peaks, primary, weighting=0, floor=None, lowest=None):
    """Fit Hosemann's paracrystal model (:class:`ParacrystalFit`) to the
    peak *primary*, in the window of :func:`fit_peak` (the parameters are the
    same).  The weighting changes the curve fitted, but its power is taken
    up by the power law of the model: L0 and SD hardly depend on it, unless
    the peak is broad.

    Returns
    -------
    ParacrystalFit

    Raises
    ------
    AnalysisError
        If the window is too small or the fit does not converge.
    """
    peak = peaks[primary]
    first, last, cut = _fit_window(frequency, profile, peaks, primary, floor, lowest)
    # Fit in units of the peak's frequency and normalised power: L0 in
    # units of 1/k (about 1) and SD relative to L0.
    k = frequency[peak.index]
    x = frequency[first:last + 1] / k
    y = profile[first:last + 1] * frequency[first:last + 1] ** weighting
    scale = float(y.max() - y.min())
    if not scale > 0:
        raise AnalysisError("The peak has no contrast.")
    y = y / scale

    def model(x, spacing, relative, beta, amplitude, background):
        return amplitude * (x * spacing) ** -beta * \
            lattice_factor(x, spacing, relative * spacing) + background

    # The half width of the peak is about pi (SD/L0)**2 k: a start for SD,
    # and two more to be safe from a local minimum.
    width = peak.fwhm * (frequency[1] - frequency[0]) / k
    starts = sorted(set([float(np.clip(math.sqrt(width / (2.0 * math.pi)), 0.02, 0.5)),
                         0.1, 0.25]))
    lower = [1.0 / x[-1], PARACRYSTAL_SPREAD[0], -np.inf, 0.0, -np.inf]
    upper = [1.0 / x[0], PARACRYSTAL_SPREAD[1], np.inf, np.inf, np.inf]
    best = None
    error = None
    for relative in starts:
        top = float(lattice_factor(1.0, 1.0, relative))
        amplitude = 1.0 / max(top - 1.0, 1e-6)
        start = [1.0, relative, 0.0, amplitude, float(y.min()) - amplitude]
        try:
            values, covariance = optimize.curve_fit(model, x, y, p0=start,
                                                    bounds=(lower, upper),
                                                    maxfev=PARACRYSTAL_EVALUATIONS)
        except (RuntimeError, ValueError) as failure:
            error = failure
            continue
        residual = float(np.sum((model(x, *values) - y) ** 2))
        if best is None or residual < best[0]:
            best = (residual, values, covariance)
    if best is None:
        raise AnalysisError("The paracrystal model did not converge (%s)." % error)
    spacing, relative, beta, amplitude, background = best[1]
    covariance = best[2]
    errors = np.sqrt(np.clip(np.diag(covariance), 0, np.inf)) if np.all(np.isfinite(covariance)) \
        else np.full(5, np.nan)
    return ParacrystalFit(spacing=spacing / k, spread=relative * spacing / k, beta=beta,
                          amplitude=amplitude * scale, constant=background * scale,
                          spacing_error=errors[0] / k,
                          spread_error=math.hypot(errors[1] * spacing, errors[0] * relative) / k,
                          first=first, last=last, cut=cut)


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------
class SpectrumResult(object):
    """Everything :func:`analyze` found out about a region.

    Frequencies are stored in cycles per pixel; the ``*_physical`` helpers and
    the spacing properties convert with the pixel size.

    Attributes
    ----------
    shape : (int, int)
        ``(height, width)`` of the analysed region in pixels.
    nm_per_pixel : float or None
        Pixel size; ``None`` if the image is uncalibrated (lengths in pixels).
    frequency, profile, counts : ndarray
        The azimuthal profile (see :func:`radial_profile`), the profile less
        *noise_floor*.
    noise_floor : float or None
        The noise floor subtracted from *profile* (see :func:`noise_floor`);
        None if none was (the profile is then as measured).
    subtraction_off : bool
        Whether the spectral subtraction was switched off: no floor was then
        measured or subtracted (*noise_floor* is None, as it is when the
        subtraction was on but no floor could be measured).
    filter_off : bool
        Whether the flat field was switched off (*flat_field* is then None,
        as it is when it was on but no peak set the blur).
    noise_shape : ndarray or None
        For a turned region, how resampling it changed the noise ring by
        ring (:func:`resampling_noise`): what was subtracted is the floor
        times this (:attr:`floor_values`).  None for an upright region.
    flat_field : float or None
        Standard deviation in pixels of the blur subtracted from the region
        before the spectrum was taken (see :func:`flat_field`); None if the
        region was analyzed as it was.
    first_pass : SpectrumResult or None
        With a flat field, the analysis of the region as it was (the first
        pass, which set the blur), complete with its own spectrum, noise
        floor and fit, in the same weighting and pixel size; None without.
    flat_region : ndarray of float32 or None
        With a flat field, the region as flat-fielded for the analysis
        (:func:`flat_field`), for :func:`corrected_region`, so that it is
        not flat-fielded a second time; shared by the results derived from
        this one.  None without a flat field.
    ignored_peaks : int
        With a flat field, how many peaks below ``1 / sigma`` (half the
        frequency of the first pass's peak) were ignored.
    peaks : list of Peak
        All significant peaks, ordered by frequency (empty if none was found).
    primary : int or None
        Index of the primary peak in *peaks* (None if none was found).
    selected : int or None
        Index in *peaks* of the peak that was fitted: the primary one, or
        another one chosen with :meth:`with_peak`.
    weighting : int
        The fit was made to ``frequency**weighting * profile``.
    model : str
        The model fitted, one of :data:`FIT_MODELS`.
    fit : PeakFit, ParacrystalFit or None
        In units of the weighted profile (see :attr:`weighted_profile`);
        None if no peak was found or the fit failed (see *problem*).
    problem : str or None
        Why there is no fit (the message of the :class:`AnalysisError`), or
        None.  The spectrum and the profile are there either way.
    view : ndarray, shape (m, n)
        Central part of the 2-D power spectrum, zero frequency in the middle
        (at ``view[m // 2, n // 2]``), for display.
    view_step : (float, float)
        Frequency step of *view* (and of the whole spectrum) along y and x,
        cycles per pixel.
    spectrum : ndarray, shape (h, w // 2 + 1), or None
        Half the 2-D power spectrum (float32), as :func:`power_spectrum`
        gives it (of the flat-fielded region), as measured.  :meth:`whole`
        makes the full one, and *view* is a part of that: both less the
        noise floor (*noise_floor*).
    notes, plain_notes : list of str
        Remarks on the reliability of the result, made from the fit and
        the peaks whenever they are asked for (see :data:`PEAK_NOTES`).
    """

    def __init__(self, shape, nm_per_pixel, frequency, profile, counts, peaks, primary, fit,
                 view, view_step, weighting=0, spectrum=None, problem=None,
                 noise_floor=None, flat_field=None, first_pass=None, ignored_peaks=0,
                 noise_shape=None, subtraction_off=False, filter_off=False, selected=None,
                 model="gaussian"):
        self.weighting = int(weighting)
        self.model = model
        self.selected = primary if selected is None else int(selected)
        self.noise_floor = noise_floor
        self.subtraction_off = bool(subtraction_off)
        self.filter_off = bool(filter_off)
        self.noise_shape = noise_shape
        self.flat_field = flat_field
        self.first_pass = first_pass
        self.flat_region = None
        self.ignored_peaks = int(ignored_peaks)
        self.problem = problem
        self.shape = (int(shape[0]), int(shape[1]))
        self.nm_per_pixel = nm_per_pixel
        self.frequency = frequency
        self.profile = profile
        self.counts = counts
        self.peaks = peaks
        self.primary = primary
        self.fit = fit
        self.view = view
        self.view_step = view_step
        self.spectrum = spectrum
        # The full spectrum while it is kept (see whole()); shared by the
        # results derived from this one, which have the same spectrum.
        self._kept = [None]

    def whole(self, keep=False):
        """The full 2-D power spectrum (see :func:`whole_spectrum`), or
        ``None`` if the result does not have the spectrum.

        It is made anew each time, unless it is kept: *keep* keeps it (also
        for the results made from this one with :meth:`reweighted` and
        :meth:`with_pixel_size`) until :meth:`forget_whole`.
        """
        whole = self._kept[0]
        if whole is None and self.spectrum is not None:
            whole = whole_spectrum(self.spectrum, self.shape[1])
            if self.noise_floor is not None:
                _less_floor(whole, self.frequency, self.floor_values, self.ring_step, self.shape)
            if keep:
                self._kept[0] = whole
        return whole

    @property
    def ring_step(self):
        """Width of the rings of the profile, cycles per pixel."""
        return 1.0 / min(self.shape)

    @property
    def ring_gains(self):
        """The gain ``g`` of every ring number for the noise floor, by whose
        square root :func:`corrected_region` multiplies the Fourier
        amplitudes (see the module's step 2), or None without a floor."""
        return _ring_gains(self.frequency, self.profile, self.floor_values, self.ring_step)

    def forget_whole(self):
        """Stop keeping the full spectrum (see :meth:`whole`)."""
        self._kept[0] = None

    def _derived(self, other):
        other._kept = self._kept
        other.flat_region = self.flat_region
        return other

    # -- weighting ---------------------------------------------------------
    @property
    def weighted_profile(self):
        """The curve the Gaussian was fitted to: ``frequency**weighting *
        profile`` (frequency in cycles per pixel; arbitrary units anyway)."""
        if self.weighting == 0:
            return self.profile
        return self.profile * self.frequency ** self.weighting

    def _replace(self, **changes):
        """A copy with some attributes changed (sharing the spectrum, and the
        full spectrum while it is kept)."""
        other = copy.copy(self)
        other.__dict__.update(changes)
        return other

    def with_subtraction(self, on):
        """The same analysis with the spectral subtraction on or off (and so
        its first pass): switched on, the floor is measured (only now) and
        taken off the profile and the 2-D spectrum; switched off, it is added
        back; the fit is redone either way (the window and the peaks stay).
        ``self`` if nothing changes."""
        first_pass = self.first_pass.with_subtraction(on) if self.first_pass else None
        if on != self.subtraction_off:
            return self if first_pass is self.first_pass else \
                self._replace(first_pass=first_pass)
        floor = noise_floor(self.frequency, self.profile, self.peaks, self.noise_shape) if on \
            else self.noise_floor
        if floor is None:
            # On, but no floor could be measured; or off with none subtracted.
            return self._replace(subtraction_off=not on, first_pass=first_pass)
        values = floor if self.noise_shape is None else floor * self.noise_shape
        profile = self.profile - values if on else self.profile + values
        fit, problem = _fit_selected(self.frequency, profile, self.peaks, self.selected,
                                     self.weighting, values if on else None, self._fit_lowest(),
                                     self.model)
        if self.primary is None:
            problem = self.problem
        view = _less_floor(self.view.copy(), self.frequency, values if on else -values,
                           self.ring_step, self.shape)
        other = self._replace(profile=profile, fit=fit, problem=problem, view=view,
                              noise_floor=floor if on else None, subtraction_off=not on,
                              first_pass=first_pass)
        other._kept = [None]                    # (the full spectrum changes with it)
        return other

    def reweighted(self, weighting):
        """The same analysis with the Gaussian fitted to another weighting
        of the profile (see :data:`WEIGHTINGS`).

        The spectrum, the profile and the choice of the primary peak are
        reused; only the fit is redone.

        Returns
        -------
        SpectrumResult
            A new result (``self`` if the weighting is the same).  If the
            fit fails for that weighting (or no peak was found), it has no
            fit, and :attr:`problem` says why.
        """
        weighting = _check_weighting(weighting)
        if weighting == self.weighting:
            return self
        fit, problem = _fit_selected(self.frequency, self.profile, self.peaks, self.selected,
                                     weighting, self.floor_values, self._fit_lowest(), self.model)
        if self.primary is None:
            problem = self.problem              # (no peak: the reason stays the same)
        first_pass = self.first_pass.reweighted(weighting) if self.first_pass else None
        return self._derived(SpectrumResult(
            self.shape, self.nm_per_pixel, self.frequency, self.profile, self.counts, self.peaks,
            self.primary, fit, self.view, self.view_step, weighting, self.spectrum,
            problem, self.noise_floor, self.flat_field, first_pass, self.ignored_peaks,
            self.noise_shape, self.subtraction_off, self.filter_off, self.selected, self.model))

    def remodeled(self, model):
        """The same analysis with another model fitted to the peak (see
        :data:`FIT_MODELS`); only the fit is redone, as by :meth:`reweighted`.

        Returns
        -------
        SpectrumResult
            A new result (``self`` if the model is the same).  If the fit
            fails (or no peak was found), it has no fit, and :attr:`problem`
            says why.
        """
        model = _check_model(model)
        if model == self.model:
            return self
        fit, problem = _fit_selected(self.frequency, self.profile, self.peaks, self.selected,
                                     self.weighting, self.floor_values, self._fit_lowest(), model)
        if self.primary is None:
            problem = self.problem              # (no peak: the reason stays the same)
        first_pass = self.first_pass.remodeled(model) if self.first_pass else None
        return self._replace(fit=fit, problem=problem, model=model, first_pass=first_pass)

    def peak_index(self, number):
        """The index into :attr:`peaks` of the peak numbered *number*: 0 for
        the primary peak, 1, 2, ... for the others in order of frequency
        (as the notes list them); None if there is no such peak."""
        if self.primary is None or number < 0:
            return None
        order = [self.primary] + [index for index in range(len(self.peaks))
                                  if index != self.primary]
        return order[number] if number < len(order) else None

    def with_peak(self, index):
        """The same analysis with the peak *index* (into :attr:`peaks`)
        fitted instead of the one fitted now: the fit and, if
        its circle would lie outside, a wider :attr:`view` (the color range
        stays that of the primary peak).  ``self`` if that peak is fitted
        already.  If the fit fails, the result has no fit, and
        :attr:`problem` says why."""
        if index == self.selected:
            return self
        if not 0 <= index < len(self.peaks):
            raise ValueError("No peak %r: %d peaks were found." % (index, len(self.peaks)))
        fit, problem = _fit_selected(self.frequency, self.profile, self.peaks, index,
                                     self.weighting, self.floor_values, self._fit_lowest(),
                                     self.model)
        view = self.view
        if fit is not None and self.spectrum is not None:
            shown = min(view.shape[0] // 2 * self.view_step[0],
                        view.shape[1] // 2 * self.view_step[1])
            needed = min(0.5, max(1.25 * fit.center, fit.center + 3.0 * fit.sigma))
            if needed > shown:
                view = _central_view(self.spectrum, self.shape[1], needed)
                if self.noise_floor is not None:
                    _less_floor(view, self.frequency, self.floor_values, self.ring_step,
                                self.shape)
        return self._replace(fit=fit, problem=problem, view=view, selected=index)

    @property
    def notes(self):
        """Remarks on the reliability of the result, for the result window:
        on the fit and the further peaks, these with the marks that point at
        them in the profile (see :data:`PEAK_NOTES`); on the peaks found if
        the fit failed; none without peaks."""
        return self._notes(False)

    @property
    def plain_notes(self):
        """:attr:`notes` in plain ASCII, without the marks that point at the
        peaks in the profile, for files and the console."""
        return self._notes(True)

    def _notes(self, ascii):
        # The notes give lengths in the unit of the result: for the result
        # window as it is shown (µm), for files and the console in ASCII.
        if self.selected is None:
            return []
        unit = self._length_unit(ascii)
        if self.fit is not None:
            return _notes(self.frequency, self.fit, self.peaks, self.selected, unit,
                          self.primary, ascii)
        return _unfitted_notes(self.peaks, self.selected, unit, self.primary, ascii)

    @property
    def fitted_peak(self):
        """The :class:`Peak` that was fitted, or tried to be (None if no peak
        was found): :attr:`peak` unless another one was chosen."""
        return self.peaks[self.selected] if self.selected is not None else None

    @property
    def other_peak(self):
        """Whether a peak other than the primary one is fitted (see :meth:`with_peak`)."""
        return self.selected != self.primary

    def with_pixel_size(self, nm_per_pixel):
        """The same result presented with another pixel size; ``None`` gives
        all lengths in pixels.  Nothing is recomputed."""
        if nm_per_pixel == self.nm_per_pixel:
            return self
        first_pass = self.first_pass.with_pixel_size(nm_per_pixel) if self.first_pass else None
        return self._replace(nm_per_pixel=nm_per_pixel, first_pass=first_pass)

    def _fit_lowest(self):
        """Where a fit window must start at the lowest (see :func:`fit_peak`)."""
        return passband_frequency(self.flat_field) if self.flat_field else None

    @property
    def floor_values(self):
        """What was subtracted from the profile for the noise floor: the floor,
        for a turned region times :attr:`noise_shape` (one for each ring);
        None without."""
        if self.noise_floor is None or self.noise_shape is None:
            return self.noise_floor
        return self.noise_floor * self.noise_shape

    @property
    def measured_profile(self):
        """The profile as measured on the region as it was: without the flat
        field (the first pass's) and without subtracting a noise floor."""
        plain = self.first_pass or self
        return plain.profile if plain.noise_floor is None else plain.profile + plain.floor_values

    def corrections(self, ascii=False):
        """What was done to the region and the profile beyond the plain
        analysis, as two texts in the unit of the result: ``(background,
        noise)``, the flat field (with the peaks it made ignored and a fit
        window it cut short) and the noise floor.  With *ascii* in plain
        ASCII (for the console)."""
        unit, per_pixel = self._length_unit(ascii)
        if self.filter_off:
            filtered = u"Gaussian high-pass filter off"
        elif self.flat_field is None:
            filtered = u"no filter (no peak in a first pass to set the blur)"
        else:
            blur = units.format_number(self.flat_field * per_pixel, 3)
            filtered = (u"Gaussian high-pass filter, sigma = %s %s" if ascii
                        else u"Gaussian high-pass filter, \u03c3 = %s %s") % (blur, unit)
            if self.ignored_peaks:
                filtered += (u"; %d peak%s below 1/sigma ignored" if ascii
                             else u"; %d peak%s below 1/\u03c3 ignored") % (
                    self.ignored_peaks, "" if self.ignored_peaks == 1 else "s")
            if self.fit is not None and self.fit.cut:
                filtered += (u"; fit window cut at %s/sigma" if ascii
                             else u"; fit window cut at %s/\u03c3") % PASSBAND_EDGE
        frequency = units.format_number(NOISE_FLOOR_FREQUENCY / per_pixel, 3)
        above = (u"%s 1/%s" if ascii else u"%s %s\u207b\u00b9") % (frequency, unit)
        if self.subtraction_off:
            noise = u"spectral subtraction off"
        elif self.noise_floor is None:
            noise = u"no spectral subtraction (the spectrum does not level off above k = %s)" \
                % above
        else:
            noise = u"spectral subtraction, by the median above k = %s" % above
            if self.selected is not None:
                peak = self.fitted_peak
                floor = self.floor_values
                floor = floor if np.ndim(floor) == 0 else floor[peak.index]
                noise += u" (%s%% of the peak)" % units.format_number(
                    100.0 * floor / peak.height, 2)
            if self.noise_shape is not None:
                noise += u", corrected for the resampling of the turned region"
        return filtered, noise

    # -- spacing -----------------------------------------------------------
    @property
    def has_fit(self):
        """Whether the model was fitted (else :attr:`problem` says why);
        the spacing properties below are None without one."""
        return self.fit is not None

    @property
    def peak(self):
        """The primary :class:`Peak` (None if no peak was found)."""
        return self.peaks[self.primary] if self.primary is not None else None

    @property
    def spacing_px(self):
        """Characteristic spacing ``1 / k0`` in pixels."""
        return 1.0 / self.fit.center if self.fit is not None else None

    @property
    def spacing_sd_px(self):
        """Standard deviation of the spacing, ``sigma_k / k0**2``, in pixels."""
        return self.fit.sigma / self.fit.center ** 2 if self.fit is not None else None

    @property
    def spacing_error_px(self):
        """Uncertainty of the *mean* spacing from the fit, in pixels."""
        return self.fit.center_error / self.fit.center ** 2 if self.fit is not None else None

    @property
    def relative_sd(self):
        """``sigma_d / d`` (equal to ``sigma_k / k0``)."""
        return self.fit.sigma / self.fit.center if self.fit is not None else None

    # -- units -------------------------------------------------------------
    @property
    def is_calibrated(self):
        return self.nm_per_pixel is not None

    @property
    def length_unit(self):
        """``(label, units per pixel)`` used to present lengths.

        The unit is chosen so that the spacing is a handy number (nm, µm,
        ...); for an uncalibrated image it is ``("px", 1.0)``.  Without a
        fit, a spacing in the middle of what the region can show stands in
        (``sqrt(2 w)`` pixels, between the Nyquist limit and the width).
        """
        return self._length_unit(False)

    @property
    def ascii_length_unit(self):
        """:attr:`length_unit` with a plain ASCII label (``"um"`` for
        micrometers), for files."""
        return self._length_unit(True)

    def _length_unit(self, ascii):
        if not self.is_calibrated:
            return "px", 1.0
        typical = self.spacing_px if self.fit is not None else math.sqrt(2.0 * self.shape[1])
        label, nm_per_unit = units.pick_unit(typical * self.nm_per_pixel, ascii)
        return label, self.nm_per_pixel / nm_per_unit

    @property
    def spacing(self):
        """Characteristic spacing in :attr:`length_unit` (None without a fit)."""
        return self.spacing_px * self.length_unit[1] if self.fit is not None else None

    @property
    def spacing_sd(self):
        """Standard deviation of the spacing in :attr:`length_unit` (None
        without a fit)."""
        return self.spacing_sd_px * self.length_unit[1] if self.fit is not None else None

    def summary(self, ascii=False):
        """Result in one line, e.g. ``"Spacing 29.99 nm, SD 5.93 nm (20%)"``;
        without a fit ``"No result: "`` and why (:attr:`problem`).  With
        *ascii* the unit in plain ASCII (``"um"``, for the console).

        The spacing is given with four significant digits and the standard
        deviation with the same number of decimals.
        """
        if self.fit is None:
            return u"No result: " + (self.problem or u"No fit.")
        label = self._length_unit(ascii)[0]
        decimals = max(0, 3 - int(math.floor(math.log10(abs(self.spacing)))))
        return u"Spacing %.*f %s, SD %.*f %s (%.0f%%)" % (
            decimals, self.spacing, label, decimals, self.spacing_sd, label,
            100.0 * self.relative_sd)


def _central_view(half, width, half_extent):
    """Cut the low-frequency center out of the *half* spectrum of
    :func:`power_spectrum` (of a region *width* pixels wide), straight from
    the half (no full spectrum is made).

    Returns a new array with zero frequency at ``[m // 2, n // 2]``,
    covering frequencies up to about *half_extent* (cycles/px) in both
    directions.
    """
    height = half.shape[0]
    ny = min(height // 2, max(8, int(math.ceil(half_extent * height))))
    nx = min(width // 2, max(8, int(math.ceil(half_extent * width))))
    return _centered(half, (-ny, ny), (-nx, nx))


def _check_model(model):
    if model not in FIT_MODELS:
        raise ValueError("The model must be one of %s." % (FIT_MODELS,))
    return model


def _check_weighting(weighting):
    if weighting not in WEIGHTINGS:
        raise ValueError("The weighting must be one of %s." % (WEIGHTINGS,))
    return int(weighting)


def _notes(frequency, fit, peaks, selected, unit, primary=None, ascii=False):
    """Remarks on the reliability of a fit of the peak *selected*; the
    further peaks they name mark the *primary* one if that is another.
    Lengths are given in *unit*, ``(label, units per pixel)`` as
    :attr:`SpectrumResult.length_unit`.  With *ascii* (for files and the
    console) the texts are plain ASCII, without the marks of the profile
    (see :data:`PEAK_NOTES`)."""
    label, per_pixel = unit
    step = frequency[1] - frequency[0]
    notes = []
    resolution = WINDOW_SIGMA_BINS * step
    # (The width of the peak, not sigma: for the paracrystal model they differ.)
    test_val = FIT_PEAK_NARROW * resolution
    if fit.width < test_val:
        # Said as the smallest SD the region can tell, not as the width of
        # the peak: for the paracrystal model that width is not sigma.
        smallest = fit.spread_of_width(test_val) * per_pixel
        notes.append(u"The frequency resolution of this region cannot tell an SD below %s %s; "
                     u"the SD here is thus an upper limit. A larger region may resolve it better."
                     % (units.format_number(smallest, 3), label))
    if fit.model == "paracrystal":
        if fit.sigma / fit.center > PARACRYSTAL_BROAD:
            notes.append(u"The spread is large (SD more than %d%% of the spacing); the peak "
                         u"may thus merge into the rise towards zero frequency and render the "
                         u"paracrystal fit unreliable." % round(100 * PARACRYSTAL_BROAD))
    elif fit.sigma / fit.center > GAUSSIAN_BROAD:
        notes.append(u"The peak is broad (SD more than %d%% of the spacing); the SD from first-"
                     u"order propagation is only approximate."  % round(100 * GAUSSIAN_BROAD))
    # (Rare: the window is set by the width of the peak, and only a valley
    # towards a neighboring peak or the rise towards zero frequency can cut
    # it this short.)
    test_val = fit.width * FIT_WINDOW_NARROW
    if min(fit.center - frequency[fit.first], frequency[fit.last] - fit.center) < test_val:
        frequency_label = (u"1/%s" if ascii else u"%s\u207b\u00b9") % label
        notes.append(u"The fit window covers too little range (less than %s %s) on one side "
                     u"of the peak; the spacing and SD may be inaccurate."
                     % (units.format_number(test_val / per_pixel, 3), frequency_label))
    notes.extend(_nyquist_notes(fit.center))
    if len(peaks) > 1:
        notes.append(_further_peaks(peaks, selected, unit, primary, ascii))
    return notes


#: The notes that name peaks, in two sets, by *ascii*: without the marks the
#: profile shows for the peaks that are not fitted (True: for files and the
#: console, which have no profile to point at), and with them (False: for the
#: result window, see plotting.draw_profile; a light triangle for the primary
#: peak while another one is fitted, dark ones for the others).
PEAK_NOTES = {
    True: dict(
        further=u"%d further peak%s at spacing %s %s",
        primary=u"The primary peak is at spacing %s %s",
        single=u"A peak was found at spacing %s %s but could not be fitted.",
        primary_unfitted=u"The primary peak at spacing %s %s could not be fitted; "
                         u"%d further peak%s at spacing %s %s.",
        selected_unfitted=u"The selected peak at spacing %s %s could not be fitted."),
    False: dict(
        further=u"%d further peak%s (\u25bc) at spacing %s %s",
        primary=u"The primary peak (\u25bd) is at spacing %s %s",
        single=u"A peak (\u25bc) was found at spacing %s %s but could not be fitted.",
        primary_unfitted=u"The primary peak (\u25bc) at spacing %s %s could not be fitted; "
                         u"%d further peak%s (\u25bc) at spacing %s %s.",
        selected_unfitted=u"The selected peak (\u25bc) at spacing %s %s could not be fitted.")
}


def _further_peaks(peaks, selected, unit, primary=None, ascii=False):
    """The peaks other than *selected*, as spacings, in a note: ``"2 further
    peaks (▼) at spacing 30.12; 15.06 nm."`` (no commas, which a CSV file
    would take for separators); if *primary* is another one,
    ``"The primary peak (▽) is at spacing 30.12 nm; 1 further peak (▼) at
    ..."`` (in plain ASCII without the marks with *ascii*, see
    :data:`PEAK_NOTES`), in *unit* (see :func:`_notes`)."""
    texts = PEAK_NOTES[bool(ascii)]
    label, per_pixel = unit
    spacing = lambda peak: units.format_number(per_pixel / peak.frequency, 4)
    others = [spacing(peak) for index, peak in enumerate(peaks)
              if index != selected and index != primary]
    further = texts["further"] % (len(others), "" if len(others) == 1 else "s",
                                  "; ".join(others), label)
    if primary is None or primary == selected:
        return further + u"."
    head = texts["primary"] % (spacing(peaks[primary]), label)
    return head + (u"; " + further + u"." if others else u".")


#: A peak at a spacing of fewer pixels than this is close to the Nyquist
#: limit (2 pixels): the pattern is barely sampled.
NYQUIST_NOTE_PIXELS = 3.0


def _nyquist_notes(frequency):
    """A remark on a peak at *frequency* (cycles per pixel) close to the
    Nyquist limit, if it is: there a larger region does not help (it adds no
    rings beyond the peak), a finer pixel size does."""
    if frequency * NYQUIST_NOTE_PIXELS <= 1.0:
        return []
    return [u"The peak lies close to the Nyquist limit (a spacing of %s px; the limit is "
            u"2 px): the pattern is barely sampled. A micrograph at a higher "
            u"magnification would measure it better than a larger region."
            % units.format_number(1.0 / frequency, 3)]


def analyze(region, nm_per_pixel=None, weighting=0, turned=None, filtered=True,
            subtracted=True, model="gaussian"):
    """Measure the characteristic spacing of an image region.

    Parameters
    ----------
    region : ndarray, shape (h, w)
        Upright grey-level image (see :func:`roi.extract`).
    nm_per_pixel : float, optional
        Pixel size.  Without it all lengths are reported in pixels.
    weighting : int
        Fit the Gaussian to ``k**weighting * I(k)`` (see :data:`WEIGHTINGS`).
    turned : float, optional
        The angle (degrees) of a region that was resampled to make it
        upright (see :func:`roi.extract`; not for a quarter turn), for the
        noise floor (:func:`resampling_noise`).
    filtered : bool
        Flat-field the region (step 0), with a first pass to set the blur;
        otherwise the first pass is the result (:attr:`SpectrumResult.
        filter_off`), and :func:`flat_fielded` can add the second later.
    subtracted : bool
        Measure and subtract the noise floor (spectral subtraction); without
        it no floor is measured, and :meth:`SpectrumResult.with_subtraction`
        switches it on later.
    model : str
        The model fitted to the peak, one of :data:`FIT_MODELS`
        (:meth:`SpectrumResult.remodeled` switches).

    Returns
    -------
    SpectrumResult
        If no peak stands out, or the fit fails, the result has the
        spectrum and the profile but no fit (:attr:`SpectrumResult.problem`
        says why).

    Raises
    ------
    AnalysisError
        If the region is too small or holds invalid values (there is then
        nothing to show).
    """
    weighting = _check_weighting(weighting)
    model = _check_model(model)
    # First pass, on the region as it is: the spacing sets the blur of the
    # flat field (step 0).
    plain = _analyze_once(region, nm_per_pixel, weighting, turned=turned, model=model,
                          subtracted=subtracted)
    return flat_fielded(region, plain) if filtered else plain._replace(filter_off=True)


def flat_fielded(region, plain):
    """The second pass of :func:`analyze`: *region* flat-fielded with a blur
    of :data:`FLAT_FIELD_PERIODS` spacings of the first pass *plain* (the
    analysis of *region* as it is, with the spectral subtraction on or off
    as it has it), which the result keeps (:attr:`SpectrumResult.first_pass`).  Without a peak in
    *plain*, *plain* itself (as filtered: no blur could be set)."""
    plain = plain._replace(filter_off=False)
    if plain.primary is None:
        return plain
    sigma = FLAT_FIELD_PERIODS / plain.peak.frequency
    flat = flat_field(region, sigma)
    result = _analyze_once(flat, plain.nm_per_pixel, plain.weighting, sigma, plain.noise_shape,
                           model=plain.model, subtracted=not plain.subtraction_off)
    result.first_pass = plain
    result.flat_region = flat
    return result


def _analyze_once(region, nm_per_pixel, weighting, sigma=None, shape=None, turned=None,
                  model="gaussian", subtracted=True):
    """One pass of :func:`analyze` on *region* (flat-fielded with a blur of
    *sigma* pixels, or as it is), ignoring peaks below *1/sigma*.  The noise
    of a turned region has the *shape* of :func:`resampling_noise`, which is
    computed for the angle *turned* if not given (also without the
    subtraction, for switching it on later).  The noise floor is measured and
    subtracted only if *subtracted*."""
    power = power_spectrum(region)
    width = region.shape[1]
    frequency, profile, counts = radial_profile(power, width)
    if shape is None and turned is not None:
        shape = resampling_noise(turned, frequency)
    lowest = 1.0 / sigma if sigma is not None else None
    try:
        peaks, primary = find_peaks(frequency, profile, counts, lowest)
        problem = None
    except AnalysisError as error:
        peaks, primary, problem = [], None, u"%s" % error
    ignored = 0
    if lowest is not None:
        try:
            ignored = sum(peak.frequency < lowest
                          for peak in find_peaks(frequency, profile, counts)[0])
        except AnalysisError:
            pass
    floor = noise_floor(frequency, profile, peaks, shape) if subtracted else None
    values = None if floor is None else floor if shape is None else floor * shape
    if floor is not None:
        profile = profile - values
    fit_lowest = passband_frequency(sigma) if sigma else None
    fit, fit_problem = _fit_selected(frequency, profile, peaks, primary, weighting, values,
                                     fit_lowest, model)
    if primary is not None:
        problem = fit_problem
    # The extent of the 2-D view is taken from the unweighted Gaussian fit, so
    # that it depends on neither the weighting nor the model; a failure of
    # that fit is no obstacle.  Without any fit the whole spectrum is shown
    # (there is no peak to frame).
    plain = fit
    if primary is not None and (weighting != 0 or model != "gaussian"):
        try:
            plain = fit_peak(frequency, profile, peaks, primary, floor=values,
                             lowest=fit_lowest)
        except AnalysisError:
            pass
    if plain is None:
        extent = 0.5
    else:
        extent = min(0.5, max(3.0 * plain.center, plain.center + 6.0 * plain.sigma))

    # Half the 2-D spectrum is kept (for "Full range" and for saving it),
    # and the part worth looking at is shown.
    view = _central_view(power, width, extent)
    if floor is not None:
        _less_floor(view, frequency, values, 1.0 / min(region.shape), region.shape)
    view_step = (1.0 / region.shape[0], 1.0 / width)
    return SpectrumResult(region.shape, nm_per_pixel, frequency, profile, counts, peaks,
                          primary, fit, view, view_step, weighting, power, problem,
                          floor, sigma, ignored_peaks=ignored, noise_shape=shape,
                          subtraction_off=not subtracted, model=model)


def corrected_region(region, result):
    """The region as the analysis of *result* corrected it: flat-fielded
    (if the result was, with its blur) and with the noise floor taken off
    (if one was subtracted): its Fourier amplitudes multiplied, ring by ring,
    by ``sqrt(g)``, so that the power of every ring is the profile less the
    floor (see the module's step 2).  Without the Hann window of the
    analysis, which would darken the borders.  The flat field is the one
    of the analysis (:attr:`SpectrumResult.flat_region`), not made again.

    Parameters
    ----------
    region : ndarray, shape (h, w)
        The region that was analyzed (the same pixels).
    result : SpectrumResult
        Its analysis, or the first pass of it.

    Returns
    -------
    ndarray of float32, shape (h, w)
        Around zero where the region was flat-fielded or the floor taken
        off; the region as it is if neither was.

    Raises
    ------
    ValueError
        If the region is not the one analyzed (another shape).
    """
    region = np.asarray(region)
    if region.shape != result.shape:
        raise ValueError(u"The region (%d\u00d7%d px) is not the one analyzed (%d\u00d7%d px)."
                         % (region.shape[1], region.shape[0], result.shape[1], result.shape[0]))
    if result.flat_field is None:
        data = region.astype(np.float32)        # (a copy)
    elif result.flat_region is not None:
        data = result.flat_region
    else:
        data = flat_field(region, result.flat_field)
    gains = result.ring_gains
    if gains is None:
        return data.copy() if data is result.flat_region else data
    height, width = data.shape
    transform = rfft2(data)
    del data
    _per_ring(transform, fft.fftfreq(height), rfftfreq(width), result.ring_step,
              np.sqrt(gains))
    corrected = irfft2(transform, s=(height, width))
    return corrected.astype(np.float32, copy=False)


def _fit_selected(frequency, profile, peaks, selected, weighting, floor, lowest=None,
                  model="gaussian"):
    """Fit *model* to the peak *selected*: ``(fit, problem)``; without a peak
    ``(None, None)``; if the fit fails ``(None, why)``.  *profile* is less
    the noise *floor*, and the window starts at *lowest* at the lowest (see
    :func:`fit_peak`)."""
    if selected is None:
        return None, None
    fit = fit_paracrystal if model == "paracrystal" else fit_peak
    try:
        return fit(frequency, profile, peaks, selected, weighting, floor, lowest), None
    except AnalysisError as error:
        return None, u"%s" % error


def _unfitted_notes(peaks, selected, unit, primary=None, ascii=False):
    """Where the peaks are that were found but not fitted, as spacings
    (like the note on further peaks of :func:`_notes`): the peak *selected*
    for the fit (the *primary* one if not given otherwise) and the others,
    in plain ASCII without the marks of the profile with *ascii* (see
    :data:`PEAK_NOTES`), in *unit* (see :func:`_notes`); none without peaks."""
    if selected is None:
        return []
    texts = PEAK_NOTES[bool(ascii)]
    primary = selected if primary is None else primary
    label, per_pixel = unit
    spacing = lambda peak: units.format_number(per_pixel / peak.frequency, 4)
    nyquist = _nyquist_notes(peaks[selected].frequency)
    if len(peaks) == 1:
        return [texts["single"] % (spacing(peaks[selected]), label)] + nyquist
    if selected == primary:
        others = [spacing(peak) for index, peak in enumerate(peaks) if index != selected]
        return [texts["primary_unfitted"] % (spacing(peaks[selected]), label, len(others),
                                             "" if len(others) == 1 else "s",
                                             "; ".join(others), label)] + nyquist
    return [texts["selected_unfitted"] % (spacing(peaks[selected]), label),
            _further_peaks(peaks, selected, unit, primary, ascii)] + nyquist


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def write_table(result, path, delimiter=",", title=None, remarks=()):
    """Write the azimuthal profile of a result, with its fit, as a text table.

    The file starts with lines beginning with ``#`` that say what the
    numbers are and what the fit gave (most programs can be told to skip
    such lines, e.g. ``comment="#"`` in pandas).  They hold no commas (but
    in a path), so that a spreadsheet keeps each of them in one cell.  Then come one line of
    column names and one line per ring of the spectrum:

    ==============  ==========================================================
    ``k``           spatial frequency, in 1/unit (the unit of the result)
    ``spacing``     ``1/k`` in that unit (empty for the zero frequency)
    ``I``           azimuthally averaged power less the noise floor (the
                    head says how much), arbitrary units
    ``raw I``       the same as measured on the region as it was: without
                    the flat field and the noise floor
                    (:attr:`SpectrumResult.measured_profile`)
    ``k^nI(k)``     the weighted curve that was fitted (only if ``n > 0``)
    ``pixels``      number of Fourier pixels averaged in the ring
    ``fit``         the fitted model, inside the fit window (empty outside,
                    and everywhere without a fit)
    ``background``  the background of the model alone, inside the fit
                    window: the straight line under the Gaussian, or the
                    decay of the paracrystal model without the peak
    ==============  ==========================================================

    Parameters
    ----------
    result : SpectrumResult
        Lengths are written in its unit (``result.with_pixel_size(None)``
        gives a table in pixels).
    path : str
    delimiter : str
        ``","`` for a CSV file, a tab for a TSV file.
    title : str, optional
        What the result belongs to (the path of the image).
    remarks : sequence of str
        Further lines for the head of the file, e.g. the analyzed region.

    The file is plain ASCII (``um`` for micrometers), so it opens correctly
    whatever encoding a program assumes: a *title* or *remarks* with other
    characters (a file name) have them written as escapes such as
    ``\\u00e9``.
    """
    unit, per_pixel = result.ascii_length_unit
    fit = result.fit
    weighting = result.weighting
    curve = FIT_CURVES[weighting]
    number = lambda value: "%.8g" % value

    head = [u"NanoPeriod: azimuthally averaged power spectrum"]
    if title:
        head.append(u"Image: %s" % title)
    head.extend(remarks)
    head.append(u"Region analyzed: %d x %d px" % (result.shape[1], result.shape[0]))
    head.append(u"Pixel size: %s nm/px" % number(result.nm_per_pixel)
                if result.nm_per_pixel else u"Pixel size: unknown (lengths in pixels)")
    head.append(u"Unit of length: %s; k = 1/spacing in 1/%s" % (unit, unit))
    if result.filter_off:
        head.append(u"Flat field: off")
    elif result.flat_field is None:
        head.append(u"Flat field: none (no peak found in a first pass)")
    else:
        head.append(u"Flat field: a Gaussian blur of sigma = %s px subtracted from the region "
                    u"before the FFT" % number(result.flat_field))
    if result.subtraction_off:
        head.append(u"Spectral subtraction from I: off")
    elif result.noise_floor is None:
        head.append(u"Spectral subtraction from I: none (the spectrum does not level off above "
                    u"k = %s 1/px)" % NOISE_FLOOR_FREQUENCY)
    elif result.noise_shape is None:
        head.append(u"Spectral subtraction from I: a noise floor of %s (a.u.); the median "
                    u"of the ring averages above k = %s 1/px" % (number(result.noise_floor),
                                                                 NOISE_FLOOR_FREQUENCY))
    else:
        head.append(u"Spectral subtraction from I: a noise floor of %s (a.u.) multiplied by the "
                    u"damping of noise due to the cubic resampling of the turned region; the floor "
                    u"is the median of the ring averages above k = %s 1/px divided by that damping"
                    % (number(result.noise_floor), NOISE_FLOOR_FREQUENCY))
    if result.other_peak:
        head.append(u"Peak fitted: a selected one in place of the primary peak (at k = %s 1/%s)"
                    % (number(result.peak.frequency / per_pixel), unit))
    elif result.selected is not None:
        head.append(u"Peak fitted: the primary peak")
    # The fit, in the same order for both models: what was fitted where, the
    # model and its background, then what they gave, the parameters last.
    paracrystal = result.model == "paracrystal"
    name = u"Paracrystal model (Hosemann)" if paracrystal else u"Gaussian"
    if fit is None:
        head.append(u"No %s fitted: %s" % (u"paracrystal model" if paracrystal else u"Gaussian",
                                           result.problem))
    else:
        head.append(u"%s fitted to $%s$ between k = %s and %s 1/%s" % (
            name, curve, number(result.frequency[fit.first] / per_pixel),
            number(result.frequency[fit.last] / per_pixel), unit))
    if fit is not None and paracrystal:
        head.append(u"Model: A (k L0)^-beta S(k) + b; S(k) = (1 - f^2)/(1 - 2 f cos(2 pi k L0) "
                    u"+ f^2); f = exp(-2 pi^2 k^2 SD^2)")
        head.append(u"Background: A (k L0)^-beta + b (the model without the peak: S = 1)")
        head.append(u"Spacing L0 = %s %s; SD = %s %s; fit uncertainty of L0 = %s %s"
                    % (number(result.spacing), unit, number(result.spacing_sd), unit,
                       number(result.spacing_error_px * per_pixel), unit))
        head.append(u"Fitted k0 = 1/L0 = %s 1/%s; sigma = SD/L0^2 = %s 1/%s" % (
            number(fit.center / per_pixel), unit, number(fit.sigma / per_pixel), unit))
        head.append(u"Parameters: A = %s (a.u.); beta = %s; b = %s (a.u.)" % (
            number(fit.amplitude), number(fit.beta), number(fit.constant)))
    elif fit is not None:
        head.append(u"Model: A exp(-(k - k0)^2/(2 sigma^2)) + c + s (k - k0)")
        head.append(u"Background: c + s (k - k0) (the straight line under the Gaussian)")
        head.append(u"Spacing L0 = 1/k0 = %s %s; SD = sigma/k0^2 = %s %s; "
                    u"fit uncertainty of L0 = %s %s"
                    % (number(result.spacing), unit, number(result.spacing_sd), unit,
                       number(result.spacing_error_px * per_pixel), unit))
        head.append(u"Fitted k0 = %s 1/%s; standard deviation sigma = %s 1/%s" % (
            number(fit.center / per_pixel), unit, number(fit.sigma / per_pixel), unit))
        # (The slope per unit of k in the unit of the table.)
        head.append(u"Parameters: A = %s (a.u.); c = %s (a.u.); s = %s (a.u. %s)" % (
            number(fit.amplitude), number(fit.base), number(fit.slope * per_pixel), unit))
    head.extend(u"Note: %s" % note for note in result.plain_notes)

    head.append(u"Raw I: the profile as measured without the flat field and the spectral "
                u"subtraction")
    columns = [u"k (1/%s)" % unit, u"spacing (%s)" % unit, u"I (a.u.)", u"raw I (a.u.)"]
    raw = result.measured_profile
    if weighting:
        columns.append(u"%s (a.u.)" % curve)
    columns.extend([u"pixels", u"fit (a.u.)", u"background (a.u.)"])
    weighted = result.weighted_profile
    lines = [u"# " + line for line in head] + [delimiter.join(columns)]
    for index, frequency in enumerate(result.frequency):
        k = frequency / per_pixel
        row = [number(k), number(1.0 / k) if k > 0 else u"", number(result.profile[index]),
               number(raw[index])]
        if weighting:
            row.append(number(weighted[index]))
        row.append(u"%d" % result.counts[index])
        inside = fit is not None and fit.first <= index <= fit.last
        row.append(number(float(fit(frequency))) if inside else u"")
        row.append(number(float(fit.background(frequency))) if inside else u"")
        lines.append(delimiter.join(row))
    with io.open(path, "w", encoding="ascii", errors="backslashreplace", newline="") as stream:
        stream.write(u"\n".join(lines) + u"\n")



def corrected_picture(region, result):
    """:func:`corrected_region` in 8 bits (:func:`display.to_uint8`), as the
    main window shows it over the region and Copy region copies it."""
    return display.to_uint8(corrected_region(region, result))


def write_spectrum(result, path):
    """Write the whole 2-D power spectrum of a result, with what it takes to
    use it, as an uncompressed NumPy archive (``.npz``; ``numpy.load``
    reads it back, without ``allow_pickle``).

    ======================  ==================================================
    ``power``               the full spectrum as analyzed (float32, shape
                            (h, w) for a region of h x w pixels): linear
                            power, arbitrary units, of the flat-fielded,
                            Hann-windowed region, unweighted, less the
                            noise floor (so that many pixels of noise are
                            below zero), zero frequency at ``[h // 2, w // 2]``
    ``k_extent``            ``(kx_min, kx_max, ky_min, ky_max)`` of *power*
                            in cycles per pixel: the outer edges of the
                            outer cells (row ``i`` is centered on ``k_y =
                            (i - h // 2) / h``, column ``j`` on ``k_x =
                            (j - w // 2) / w``); with ``origin="lower"`` it
                            is Matplotlib's ``imshow(..., extent=...)``, so
                            that each value sits at its frequency
    ``pixel_size``          the pixel size in ``length_unit``, so that
                            ``k_extent / pixel_size`` is in 1/``length_unit``
    ``length_unit``         the unit the result is given in (``"nm"``,
                            ``"um"``, ``"mm"``, ...); ``"px"`` with a
                            ``pixel_size`` of 1 if the image is uncalibrated
    ``k0``, ``sigma``       the fitted k0 and standard deviation sigma of the
                            fit, cycles per pixel (NaN without a fit): of the
                            Gaussian, or 1/L0 and SD/L0**2 of the
                            paracrystal model
    ``is_primary``          whether that is the primary peak (False for one
                            chosen in place of it, see
                            :meth:`SpectrumResult.with_peak`, and without
                            peaks)
    ``fit_model``           the model fitted, one of :data:`FIT_MODELS`
    ``fitted_to``           the curve that the model was fitted to, one of
                            :data:`FIT_CURVES` (e.g. ``"k^2I(k)"``)
    ``flat_field_sigma``    standard deviation in pixels of the blur
                            subtracted before the FFT (NaN: none)
    ``noise_floor``         the noise floor subtracted from the profile (NaN:
                            none), in the units of *power*
    ======================  ==================================================

    Raises
    ------
    ValueError
        If the result does not have the spectrum.
    """
    power = result.whole()
    if power is None:
        raise ValueError("This result does not have the whole spectrum.")
    height, width = power.shape
    # Zero frequency at [h // 2, w // 2]; the cells are centered on their
    # frequencies (as in plotting.draw_spectrum).
    extent = np.array([-(width // 2 + 0.5) / width, (width - width // 2 - 0.5) / width,
                       -(height // 2 + 0.5) / height, (height - height // 2 - 0.5) / height])
    unit, per_pixel = result.ascii_length_unit
    with open(path, "wb") as stream:          # (np.savez would add ".npz" to another name)
        np.savez(stream, power=power, k_extent=extent, pixel_size=float(per_pixel),
                 length_unit=str(unit),
                 k0=float(result.fit.center) if result.fit is not None else float("nan"),
                 sigma=float(result.fit.sigma) if result.fit is not None else float("nan"),
                 is_primary=bool(result.selected is not None and not result.other_peak),
                 fit_model=str(result.model), fitted_to=FIT_CURVES[result.weighting],
                 flat_field_sigma=_or_nan(result.flat_field),
                 noise_floor=_or_nan(result.noise_floor))


def _or_nan(value):
    return float("nan") if value is None else float(value)
