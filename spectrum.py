# -*- coding: utf-8 -*-
"""Fourier analysis of a region: power spectrum, azimuthal average, peak fit.

The steps
---------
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

4. **Gaussian fit** (:func:`fit_peak`).  A Gaussian on a straight baseline is
   fitted to the *unsmoothed* profile in a window around the primary peak
   (ordinary least squares on linear power).  The window reaches 2.5 full
   widths at half maximum (about 6 standard deviations) to each side, so
   that both flanks and enough baseline are included for the result not to
   depend on the exact window.  It stops at the valley
   that separates the peak from the rise towards zero frequency, and at the
   valley towards a neighbouring peak if that valley is deep; a shallow dip
   only separates ripples of one and the same ring and is ignored.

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

import io
import math

import numpy as np
from scipy import ndimage, optimize, signal

import units
from compat import fft

__all__ = ["MIN_SIDE", "WEIGHTINGS", "Peak", "PeakFit", "SpectrumResult", "AnalysisError",
           "power_spectrum", "radial_profile", "find_peaks", "fit_peak", "analyze",
           "write_table"]

#: Smallest region side (pixels) accepted for analysis.
MIN_SIDE = 32
#: Powers n of the frequency by which the profile may be multiplied before
#: the fit: the curve fitted is ``k**n * I(k)``.
WEIGHTINGS = (0, 1, 2, 3)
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

_FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))


class AnalysisError(ValueError):
    """The region cannot be analysed (too small, no peak, fit failed)."""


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
    """Gaussian on a straight baseline, fitted to the (weighted) profile.

    The model is ``amplitude * exp(-(q - center)**2 / (2 * sigma**2))
    + base + slope * (q - center)`` with ``q`` in cycles per pixel.

    Attributes
    ----------
    center, sigma : float
        Position and standard deviation of the Gaussian, cycles per pixel.
    amplitude, base, slope : float
        Peak height above the baseline; baseline value and slope at the centre.
    center_error, sigma_error : float
        One-standard-deviation uncertainties from the least-squares fit
        (``nan`` if they could not be estimated).
    first, last : int
        First and last ring of the fit window (inclusive).
    """

    def __init__(self, center, sigma, amplitude, base, slope, center_error, sigma_error,
                 first, last):
        self.center = float(center)
        self.sigma = float(sigma)
        self.amplitude = float(amplitude)
        self.base = float(base)
        self.slope = float(slope)
        self.center_error = float(center_error)
        self.sigma_error = float(sigma_error)
        self.first = int(first)
        self.last = int(last)

    def baseline(self, frequency):
        """Baseline value at the given frequencies (cycles/px)."""
        return self.base + self.slope * (np.asarray(frequency, dtype=float) - self.center)

    def __call__(self, frequency):
        """Model value at the given frequencies (cycles/px)."""
        frequency = np.asarray(frequency, dtype=float)
        gauss = self.amplitude * np.exp(-0.5 * ((frequency - self.center) / self.sigma) ** 2)
        return gauss + self.baseline(frequency)


# ---------------------------------------------------------------------------
# Step 1: power spectrum
# ---------------------------------------------------------------------------
def power_spectrum(region):
    """Windowed power spectrum of an image region.

    Parameters
    ----------
    region : ndarray, shape (h, w)
        Grey levels.

    Returns
    -------
    ndarray of float32, shape (h, w)
        Power in the layout of the FFT (zero frequency at index [0, 0]).
        Single precision is ample here and halves the memory needed for
        large regions.
    """
    region = np.asarray(region)
    if region.ndim != 2 or min(region.shape) < MIN_SIDE:
        raise AnalysisError("The region must be at least %d x %d pixels." % (MIN_SIDE, MIN_SIDE))
    height, width = region.shape
    window = np.outer(np.hanning(height), np.hanning(width)).astype(np.float32)
    data = region.astype(np.float32)
    if not np.isfinite(data).all():
        raise AnalysisError("The region contains invalid values.")
    weight = float(window.sum(dtype=np.float64))
    mean = float((data * window).sum(dtype=np.float64)) / weight
    transform = fft.fft2((data - np.float32(mean)) * window)
    power = transform.real ** 2 + transform.imag ** 2
    power /= float((window.astype(np.float64) ** 2).sum())
    return power.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Step 2: azimuthal average
# ---------------------------------------------------------------------------
def radial_profile(power):
    """Average a power spectrum over rings of constant spatial frequency.

    Parameters
    ----------
    power : ndarray, shape (h, w)
        Power in FFT layout, as returned by :func:`power_spectrum`.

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
    height, width = power.shape
    fy = fft.fftfreq(height).astype(np.float32)
    fx = fft.fftfreq(width).astype(np.float32)
    radius = np.hypot(fy[:, None], fx[None, :])
    step = 1.0 / min(height, width)
    ring = np.rint(radius / np.float32(step)).astype(np.int32)
    inside = radius <= 0.5
    ring, radius, values = ring[inside], radius[inside], power[inside]
    counts = np.bincount(ring)
    filled = counts > 0
    frequency = np.bincount(ring, weights=radius)[filled] / counts[filled]
    profile = np.bincount(ring, weights=values)[filled] / counts[filled]
    return frequency, profile, counts[filled]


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


def find_peaks(frequency, profile, counts):
    """Find the peaks of an azimuthal profile and choose the primary one.

    Parameters
    ----------
    frequency, profile, counts : ndarray
        As returned by :func:`radial_profile`.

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
                                        intrinsic[significant], widths[significant])]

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
def fit_peak(frequency, profile, peaks, primary, weighting=0):
    """Fit a Gaussian on a linear baseline to the primary peak.

    Parameters
    ----------
    frequency, profile : ndarray
        The azimuthal profile (unsmoothed).
    peaks : list of Peak
    primary : int
        Index of the peak to fit.
    weighting : int
        The curve fitted is ``frequency**weighting * profile`` (see
        :data:`WEIGHTINGS`).  The fit window is found on the unweighted
        profile whatever the weighting.

    Returns
    -------
    PeakFit

    Raises
    ------
    AnalysisError
        If the window is too small or the fit does not converge.
    """
    peak = peaks[primary]
    smooth = _smooth(profile)
    # The width as seen on the smoothed profile sets the window.  For a peak
    # narrower than the smoothing kernel this is wider than the peak itself,
    # which is intended: such peaks typically stand on a broad skirt, and a
    # window that ends inside the skirt would mistake it for the baseline.
    half = max(4, int(math.ceil(FIT_WINDOW_FWHM * peak.smoothed_fwhm)))
    # Never reach beyond the valley that separates the peak from the rise
    # towards zero frequency.
    valley = MIN_PEAK_BIN + int(np.argmin(smooth[MIN_PEAK_BIN:peak.index + 1]))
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
    if last - first < 6 or min(peak.index - first, last - peak.index) < 2:
        raise AnalysisError("Too few points around the peak for a fit; enlarge the region.")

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
                   first=first, last=last)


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
        The azimuthal profile (see :func:`radial_profile`).
    peaks : list of Peak
        All significant peaks, ordered by frequency.
    primary : int
        Index of the primary peak in *peaks*.
    weighting : int
        The fit was made to ``frequency**weighting * profile``.
    fit : PeakFit
        In units of the weighted profile (see :attr:`weighted_profile`).
    view : ndarray, shape (m, n)
        Central part of the 2-D power spectrum, zero frequency in the middle
        (at ``view[m // 2, n // 2]``), for display.
    view_step : (float, float)
        Frequency step of *view* along y and x, cycles per pixel.
    notes : list of str
        Remarks on the reliability of the result.
    """

    def __init__(self, shape, nm_per_pixel, frequency, profile, counts, peaks, primary, fit,
                 view, view_step, notes, weighting=0):
        self.weighting = int(weighting)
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
        self.notes = list(notes)

    # -- weighting ---------------------------------------------------------
    @property
    def weighted_profile(self):
        """The curve the Gaussian was fitted to: ``frequency**weighting *
        profile`` (frequency in cycles per pixel; arbitrary units anyway)."""
        if self.weighting == 0:
            return self.profile
        return self.profile * self.frequency ** self.weighting

    def reweighted(self, weighting):
        """The same analysis with the Gaussian fitted to another weighting
        of the profile (see :data:`WEIGHTINGS`).

        The spectrum, the profile and the choice of the primary peak are
        reused; only the fit and the notes that depend on it are redone.

        Returns
        -------
        SpectrumResult
            A new result (``self`` if the weighting is the same).

        Raises
        ------
        AnalysisError
            If the fit fails for that weighting.
        """
        weighting = _check_weighting(weighting)
        if weighting == self.weighting:
            return self
        fit = fit_peak(self.frequency, self.profile, self.peaks, self.primary, weighting)
        notes = _notes(self.frequency, fit, self.peaks, self.primary, self.nm_per_pixel)
        return SpectrumResult(self.shape, self.nm_per_pixel, self.frequency, self.profile,
                              self.counts, self.peaks, self.primary, fit, self.view,
                              self.view_step, notes, weighting)

    def with_pixel_size(self, nm_per_pixel):
        """The same result presented with another pixel size; ``None`` gives
        all lengths in pixels.  Nothing is recomputed but the notes that
        mention lengths."""
        if nm_per_pixel == self.nm_per_pixel:
            return self
        notes = _notes(self.frequency, self.fit, self.peaks, self.primary, nm_per_pixel)
        return SpectrumResult(self.shape, nm_per_pixel, self.frequency, self.profile,
                              self.counts, self.peaks, self.primary, self.fit, self.view,
                              self.view_step, notes, self.weighting)

    # -- spacing -----------------------------------------------------------
    @property
    def peak(self):
        """The primary :class:`Peak`."""
        return self.peaks[self.primary]

    @property
    def spacing_px(self):
        """Characteristic spacing ``1 / k0`` in pixels."""
        return 1.0 / self.fit.center

    @property
    def spacing_sd_px(self):
        """Standard deviation of the spacing, ``sigma_k / k0**2``, in pixels."""
        return self.fit.sigma / self.fit.center ** 2

    @property
    def spacing_error_px(self):
        """Uncertainty of the *mean* spacing from the fit, in pixels."""
        return self.fit.center_error / self.fit.center ** 2

    @property
    def relative_sd(self):
        """``sigma_d / d`` (equal to ``sigma_k / k0``)."""
        return self.fit.sigma / self.fit.center

    # -- units -------------------------------------------------------------
    @property
    def is_calibrated(self):
        return self.nm_per_pixel is not None

    @property
    def length_unit(self):
        """``(label, units per pixel)`` used to present lengths.

        The unit is chosen so that the spacing is a handy number (nm, µm,
        ...); for an uncalibrated image it is ``("px", 1.0)``.
        """
        if not self.is_calibrated:
            return "px", 1.0
        label, nm_per_unit = units.pick_unit(self.spacing_px * self.nm_per_pixel)
        return label, self.nm_per_pixel / nm_per_unit

    @property
    def spacing(self):
        """Characteristic spacing in :attr:`length_unit`."""
        return self.spacing_px * self.length_unit[1]

    @property
    def spacing_sd(self):
        """Standard deviation of the spacing in :attr:`length_unit`."""
        return self.spacing_sd_px * self.length_unit[1]

    def summary(self):
        """Result in one line, e.g. ``"spacing 29.99 nm, SD 5.93 nm (20 %)"``.

        The spacing is given with four significant digits and the standard
        deviation with the same number of decimals.
        """
        label = self.length_unit[0]
        decimals = max(0, 3 - int(math.floor(math.log10(abs(self.spacing)))))
        return u"spacing %.*f %s, SD %.*f %s (%.0f %%)" % (
            decimals, self.spacing, label, decimals, self.spacing_sd, label,
            100.0 * self.relative_sd)


def _central_view(power, half_extent):
    """Cut the low-frequency centre out of an FFT-layout spectrum.

    Returns the array with zero frequency at ``[m // 2, n // 2]`` covering
    frequencies up to about *half_extent* (cycles/px) in both directions.
    """
    height, width = power.shape
    ny = min(height // 2, max(8, int(math.ceil(half_extent * height))))
    nx = min(width // 2, max(8, int(math.ceil(half_extent * width))))
    rows = np.r_[height - ny:height, 0:ny]
    cols = np.r_[width - nx:width, 0:nx]
    return power[np.ix_(rows, cols)]


def _check_weighting(weighting):
    if weighting not in WEIGHTINGS:
        raise ValueError("The weighting must be one of %s." % (WEIGHTINGS,))
    return int(weighting)


def _notes(frequency, fit, peaks, primary, nm_per_pixel):
    """Remarks on the reliability of a fit."""
    step = frequency[1] - frequency[0]
    notes = []
    resolution = WINDOW_SIGMA_BINS * step
    if fit.sigma < 2.0 * resolution:
        notes.append(u"The peak is about as narrow as the frequency resolution of this region "
                     u"allows, so the spacing SD is an upper limit; a larger region resolves "
                     u"it better.")
    if fit.sigma / fit.center > 0.2:
        notes.append(u"The peak is broad (SD more than 20 % of the spacing); the SD from "
                     u"first-order propagation is approximate.")
    if min(fit.center - frequency[fit.first], frequency[fit.last] - fit.center) < 1.5 * fit.sigma:
        notes.append(u"The fit window covers less than 1.5 standard deviations on one side "
                     u"of the peak.")
    if len(peaks) > 1:
        others = [units.format_number(1.0 / p.frequency * (nm_per_pixel or 1.0), 4)
                  for i, p in enumerate(peaks) if i != primary]
        notes.append(u"%d further peak%s at spacing %s %s." % (
            len(others), "" if len(others) == 1 else "s", ", ".join(others),
            "nm" if nm_per_pixel else "px"))
    return notes


def analyze(region, nm_per_pixel=None, weighting=0):
    """Measure the characteristic spacing of an image region.

    Parameters
    ----------
    region : ndarray, shape (h, w)
        Upright grey-level image (see :func:`roi.extract`).
    nm_per_pixel : float, optional
        Pixel size.  Without it all lengths are reported in pixels.
    weighting : int
        Fit the Gaussian to ``k**weighting * I(k)`` (see :data:`WEIGHTINGS`).

    Returns
    -------
    SpectrumResult

    Raises
    ------
    AnalysisError
        If the region is too small, shows no peak, or the fit fails.
    """
    weighting = _check_weighting(weighting)
    power = power_spectrum(region)
    frequency, profile, counts = radial_profile(power)
    peaks, primary = find_peaks(frequency, profile, counts)
    # The extent of the 2-D view is taken from the unweighted fit, so that it
    # does not depend on the weighting; a failure of that fit is no obstacle.
    fit = fit_peak(frequency, profile, peaks, primary, weighting)
    try:
        plain = fit if weighting == 0 else fit_peak(frequency, profile, peaks, primary)
    except AnalysisError:
        plain = fit
    notes = _notes(frequency, fit, peaks, primary, nm_per_pixel)

    # Keep only the part of the 2-D spectrum that is worth looking at.
    extent = min(0.5, max(3.0 * plain.center, plain.center + 6.0 * plain.sigma))
    view = _central_view(power, extent)
    view_step = (1.0 / power.shape[0], 1.0 / power.shape[1])
    return SpectrumResult(region.shape, nm_per_pixel, frequency, profile, counts, peaks,
                          primary, fit, view, view_step, notes, weighting)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def write_table(result, path, delimiter=",", title=None, remarks=()):
    """Write the azimuthal profile of a result, with its fit, as a text table.

    The file starts with lines beginning with ``#`` that say what the
    numbers are and what the fit gave (most programs can be told to skip
    such lines, e.g. ``comment="#"`` in pandas).  Then come one line of
    column names and one line per ring of the spectrum:

    ==============  ==========================================================
    ``k``           spatial frequency, in 1/unit (the unit of the result)
    ``spacing``     ``1/k`` in that unit (empty for the zero frequency)
    ``I``           azimuthally averaged power, arbitrary units
    ``k^n*I``       the weighted curve that was fitted (only if ``n > 0``)
    ``pixels``      number of Fourier pixels averaged in the ring
    ``fit``         the fitted Gaussian on its baseline, inside the fit
                    window (empty outside)
    ``baseline``    the baseline alone, inside the fit window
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

    The table itself is plain ASCII (``um`` for micrometers), so it opens
    correctly whatever encoding a program assumes.  The file is UTF-8, which
    only matters for a *title* or *remarks* with other characters.
    """
    unit, per_pixel = result.length_unit
    unit = unit.replace(u"\u00b5", u"u").replace(u"\u03bc", u"u")
    fit = result.fit
    weighting = result.weighting
    curve = ("I(k)", "k*I(k)", "k^2*I(k)", "k^3*I(k)")[weighting]
    number = lambda value: "%.8g" % value

    head = [u"NanoPeriod: azimuthally averaged power spectrum"]
    if title:
        head.append(u"image: %s" % title)
    head.extend(remarks)
    head.append(u"region analyzed: %d x %d px" % (result.shape[1], result.shape[0]))
    head.append(u"pixel size: %s nm/px" % number(result.nm_per_pixel)
                if result.nm_per_pixel else u"pixel size: unknown (lengths in pixels)")
    head.append(u"unit of length: %s; k = 1/spacing in 1/%s" % (unit, unit))
    head.append(u"Gaussian on a linear baseline fitted to %s between k = %s and %s" % (
        curve, number(result.frequency[fit.first] / per_pixel),
        number(result.frequency[fit.last] / per_pixel)))
    head.append(u"peak position k0 = %s 1/%s, standard deviation sigma = %s 1/%s" % (
        number(fit.center / per_pixel), unit, number(fit.sigma / per_pixel), unit))
    head.append(u"spacing L0 = 1/k0 = %s %s, SD = sigma/k0^2 = %s %s, fit uncertainty of L0 = %s %s"
                % (number(result.spacing), unit, number(result.spacing_sd), unit,
                   number(result.spacing_error_px * per_pixel), unit))
    head.extend(u"note: %s" % note for note in result.notes)

    columns = [u"k (1/%s)" % unit, u"spacing (%s)" % unit, u"I (a.u.)"]
    if weighting:
        columns.append(u"%s (a.u.)" % curve)
    columns.extend([u"pixels", u"fit (a.u.)", u"baseline (a.u.)"])
    weighted = result.weighted_profile
    lines = [u"# " + line for line in head] + [delimiter.join(columns)]
    for index, frequency in enumerate(result.frequency):
        k = frequency / per_pixel
        row = [number(k), number(1.0 / k) if k > 0 else u"", number(result.profile[index])]
        if weighting:
            row.append(number(weighted[index]))
        row.append(u"%d" % result.counts[index])
        inside = fit.first <= index <= fit.last
        row.append(number(float(fit(frequency))) if inside else u"")
        row.append(number(float(fit.baseline(frequency))) if inside else u"")
        lines.append(delimiter.join(row))
    with io.open(path, "w", encoding="utf-8", newline="") as stream:
        stream.write(u"\n".join(lines) + u"\n")
