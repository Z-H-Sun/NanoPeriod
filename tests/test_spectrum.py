# -*- coding: utf-8 -*-
"""Fourier analysis on textures whose spectrum is known by construction."""

import io
import os

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

import plotting
import roi
import spectrum
import synthetic
import units
from compat import legend_handles


def test_power_spectrum_normalisation():
    """White noise of variance s**2 gives a flat spectrum of height s**2,
    whatever the size of the region, and the mean leaves no trace."""
    rng = np.random.RandomState(1)
    for shape in ((128, 128), (96, 200)):
        power = spectrum.power_spectrum(1000.0 + rng.normal(0.0, 5.0, shape))
        assert power.shape == (shape[0], shape[1] // 2 + 1)       # half of it
        assert power.mean() == pytest.approx(25.0, rel=0.08)
        assert power[0, 0] < 1e-3


def test_radial_profile_of_a_single_wave():
    y, x = np.mgrid[0:256, 0:256]
    wave = np.cos(2 * np.pi * (0.10 * x + 0.05 * y))         # |q| = 0.1118 cycles/px
    frequency, profile, counts = spectrum.radial_profile(spectrum.power_spectrum(wave), 256)
    assert frequency[0] == 0 and frequency[-1] <= 0.5
    assert np.all(np.diff(frequency) > 0)
    assert frequency[np.argmax(profile[3:]) + 3] == pytest.approx(np.hypot(0.10, 0.05), abs=0.004)
    assert counts.sum() == np.count_nonzero(
        np.hypot(*np.meshgrid(np.fft.fftfreq(256), np.fft.fftfreq(256))) <= 0.5)


@pytest.mark.parametrize("shape", [(64, 64), (65, 64), (64, 65), (65, 67), (96, 200)])
def test_half_spectrum_is_the_whole(shape):
    """The half spectrum holds everything: mirrored, it is the power of the
    full FFT, and it gives the same rings as the full spectrum, for even
    and odd sizes."""
    rng = np.random.RandomState(4)
    region = 100.0 + rng.normal(size=shape)
    half = spectrum.power_spectrum(region)
    height, width = shape
    whole = spectrum.whole_spectrum(half, width)
    window = np.outer(np.hanning(height), np.hanning(width))
    mean = (region * window).sum() / window.sum()
    transform = np.fft.fft2((region - mean) * window)
    full = np.fft.fftshift(np.abs(transform) ** 2 / (window ** 2).sum())
    assert whole.shape == shape and whole.dtype == np.float32
    assert np.abs(whole - full).max() < 1e-4 * full.max()          # (single precision)
    assert whole[height // 2, width // 2] == half[0, 0]
    # The same rings from the half (with its width) as from the full one.
    unshifted = np.fft.ifftshift(whole)
    for mine, theirs in zip(spectrum.radial_profile(half, width),
                            spectrum.radial_profile(unshifted)):
        assert np.allclose(mine, theirs, rtol=1e-6)
    assert np.array_equal(spectrum.radial_profile(half, width)[2],
                          spectrum.radial_profile(unshifted)[2])
    with pytest.raises(ValueError):
        spectrum.radial_profile(half, width + 2)


def test_view_is_the_middle_of_the_whole():
    image = synthetic.ring_texture((300, 413), 0.08, 0.008, seed=2)
    result = spectrum.analyze(image)
    whole = result.whole()
    rows, cols = result.view.shape
    height, width = result.shape
    assert np.array_equal(whole[height // 2 - rows // 2:height // 2 + rows // 2,
                                width // 2 - cols // 2:width // 2 + cols // 2], result.view)
    assert result.whole() is not whole                     # made anew: not kept ...
    kept = result.whole(keep=True)
    assert result.whole() is kept and result.with_pixel_size(3.0).whole() is kept   # ... until kept
    result.forget_whole()
    assert result.whole() is not kept


@pytest.mark.parametrize("q0, sigma", [(0.07, 0.006), (0.065, 0.012), (0.15, 0.010),
                                       (0.03, 0.003)])
def test_ring_is_recovered(q0, sigma):
    """Position within 1 %, width within 15 %, for narrow and broad rings."""
    image = synthetic.ring_texture((700, 1000), q0, sigma, seed=3, noise_sigma=6.0, slow=20.0)
    result = spectrum.analyze(image)
    assert result.fit.center == pytest.approx(q0, rel=0.01)
    assert result.fit.sigma == pytest.approx(sigma, rel=0.15)
    assert result.spacing_px == pytest.approx(1.0 / q0, rel=0.01)
    assert result.spacing_sd_px == pytest.approx(sigma / q0 ** 2, rel=0.16)
    assert result.relative_sd == pytest.approx(sigma / q0, rel=0.16)
    assert len(result.peaks) == 1 and result.primary == 0
    assert result.fit.first < result.peak.index < result.fit.last


def test_flat_field_is_a_reflecting_gaussian_high_pass():
    """The flat field is the region less its Gaussian blur, reflected at the
    borders as in ``ndimage.gaussian_filter(mode="reflect")``, also for a
    side that is slow to transform and for a blur wider than the region; it
    removes a slow brightness variation and keeps the periodic pattern."""
    from scipy import ndimage
    rng = np.random.RandomState(7)
    for shape, sigma in (((97, 131), 3.0), ((277, 413), 25.0), ((64, 90), 200.0)):
        region = ndimage.gaussian_filter(rng.normal(0.0, 1.0, shape), 2.0) * 40.0 + 100.0
        region += np.linspace(0.0, 30.0, shape[1])[None, :]          # a ramp
        flat = spectrum.flat_field(region, sigma)
        expected = region - ndimage.gaussian_filter(region, sigma, mode="reflect")
        assert flat.dtype == np.float32 and flat.shape == shape
        assert np.abs(flat - expected).max() < 1e-4 * np.ptp(region)
    image = synthetic.ring_texture((300, 420), 0.15, 0.01, seed=8, noise_sigma=0.0, slow=40.0)
    before = spectrum.radial_profile(spectrum.power_spectrum(image), 420)[1]
    after = spectrum.radial_profile(
        spectrum.power_spectrum(spectrum.flat_field(image, 2.0 / 0.15)), 420)[1]
    assert after[1] < 0.01 * before[1] and after[2] < 0.05 * before[2]   # the rise is gone
    ring = int(round(0.15 * 300))
    assert after[ring] == pytest.approx(before[ring], rel=0.01)          # the peak stays


def test_noise_floor_is_the_level_of_white_noise():
    """White noise of variance s**2 adds s**2 to the profile; the floor is
    found above 0.4 cycles/px from the ring averages and subtracted.  Where
    the profile is not flat there, or too few rings are free of peaks, none
    is."""
    image = synthetic.ring_texture((512, 600), 0.08, 0.008, seed=9, noise_sigma=6.0, slow=20.0)
    result = spectrum.analyze(image)
    assert result.noise_floor == pytest.approx(36.0, rel=0.03)
    frequency = result.frequency
    measured = spectrum.radial_profile(spectrum.power_spectrum(
        spectrum.flat_field(image, result.flat_field)), 600)[1]
    assert np.allclose(result.profile + result.noise_floor, measured)
    assert abs(np.median(result.profile[frequency >= 0.4])) < 1.0     # about zero there
    # Not flat: a profile still falling above 0.4 (a tail, a roll-off).
    falling = 36.0 * (1.0 + 10.0 * (0.5 - frequency))         # 72 at 0.4, 36 at 0.5
    assert spectrum.noise_floor(frequency, falling) is None
    assert spectrum.noise_floor(frequency, np.full(len(frequency), 36.0)) == 36.0
    # A peak whose fit window covers the band leaves too few rings.
    wide = spectrum.Peak(200, 0.45, 1.0, 1.0, 60.0, smoothed_fwhm=60.0)
    assert spectrum.noise_floor(frequency, np.full(len(frequency), 36.0), [wide]) is None
    # The floor does not change the Gaussian (its background takes a constant),
    # only the curve: the same fit on the profile with or without it.
    plain = spectrum.fit_peak(frequency, measured, result.peaks, result.primary,
                              lowest=spectrum.passband_frequency(result.flat_field))
    assert result.fit.center == pytest.approx(plain.center, rel=1e-6)
    assert result.fit.sigma == pytest.approx(plain.sigma, rel=1e-6)
    assert (result.fit.first, result.fit.last) == (plain.first, plain.last)


def test_analysis_flat_fields_with_twice_the_spacing():
    """The blur of the flat field is twice the spacing found by a first pass;
    derived results keep both corrections; a region without a peak in the
    first pass is analyzed as it is."""
    image = synthetic.ring_texture((400, 500), 0.05, 0.005, seed=10, noise_sigma=4.0, slow=30.0)
    result = spectrum.analyze(image, 2.0)
    assert result.flat_field == pytest.approx(2.0 / 0.05, rel=0.03)
    raw = spectrum.radial_profile(spectrum.power_spectrum(image), 500)[1]
    assert result.profile[2] + result.noise_floor < 0.05 * raw[2]
    for other in (result.reweighted(2), result.with_pixel_size(None)):
        assert other.flat_field == result.flat_field
        assert other.noise_floor == result.noise_floor
        assert other.profile is result.profile
    # The first pass is a whole analysis of the region as it was, also in
    # the derived results; the raw profile comes from it.
    first = result.first_pass
    assert first.flat_field is None and first.first_pass is None and first.has_fit
    assert first.spacing == pytest.approx(result.spacing, rel=0.01)
    assert np.allclose(result.measured_profile, raw)
    assert result.reweighted(2).first_pass.weighting == 2
    assert result.with_pixel_size(None).first_pass.nm_per_pixel is None
    noise = np.random.RandomState(11).normal(100.0, 5.0, (200, 200))
    plain = spectrum.analyze(noise)
    assert not plain.has_fit and plain.flat_field is None and plain.first_pass is None
    assert plain.noise_floor == pytest.approx(25.0, rel=0.05)
    assert plain.corrections()[0] == u"no filter (no peak in a first pass to set the blur)"


def test_flat_field_ignores_the_hump_it_makes():
    """The high-pass turns a steep rise into a hump well below the peak: in
    the flat-fielded region peaks below half the first pass's frequency are
    ignored, and a fit window does not reach below where the filter removes
    power.  The corrections say both."""
    # The passband: 98.6% of the power from 1 / (2 sigma) on.
    sigma = 40.0
    k = spectrum.passband_frequency(sigma)
    assert k == pytest.approx(0.5 / sigma)
    assert (1.0 - np.exp(-2.0 * np.pi ** 2 * sigma ** 2 * k ** 2)) ** 2 == pytest.approx(0.9857,
                                                                                          abs=1e-4)
    # A low peak below the limit is not a candidate.
    image = synthetic.ring_texture((400, 500), 0.05, 0.005, seed=12, noise_sigma=2.0)
    y, x = np.mgrid[0:400, 0:500]
    image = image + 30.0 * np.cos(2 * np.pi * 0.014 * x)          # far below 0.05 / 2 (and no
    # integer fraction of it, which would be taken for the fundamental)
    frequency, profile, counts = spectrum.radial_profile(spectrum.power_spectrum(image), 500)
    every = spectrum.find_peaks(frequency, profile, counts)[0]
    assert any(peak.frequency < 0.02 for peak in every)
    bounded = spectrum.find_peaks(frequency, profile, counts, lowest=0.025)[0]
    assert bounded and all(peak.frequency >= 0.025 for peak in bounded)
    result = spectrum.analyze(image)
    assert result.fit.center == pytest.approx(0.05, rel=0.02)
    assert result.ignored_peaks >= 1 and all(p.frequency >= 0.025 for p in result.peaks)
    assert u"; 1 peak below 1/\u03c3 ignored" in result.corrections()[0]
    # In plain ASCII for the console.
    filtered, noise = result.corrections(ascii=True)
    assert u"; 1 peak below 1/sigma ignored" in filtered and u", sigma = " in filtered
    assert u" 1/px" in noise and all(ord(c) < 128 for c in filtered + noise)
    # A broad peak: the window stops at the passband instead of 2.5 FWHM down.
    broad = synthetic.ring_texture((500, 600), 0.06, 0.016, seed=13, noise_sigma=3.0, slow=30.0)
    wide = spectrum.analyze(broad)
    limit = spectrum.passband_frequency(wide.flat_field)
    assert wide.fit.cut and wide.frequency[wide.fit.first] >= limit
    assert wide.frequency[wide.fit.first - 1] < limit
    assert wide.corrections()[0].endswith(u"; fit window cut at 0.5/\u03c3")
    assert wide.corrections(ascii=True)[0].endswith(u"; fit window cut at 0.5/sigma")
    assert wide.reweighted(1).fit.first >= wide.fit.first          # (also when refitted)


def test_spectrum_less_the_noise_floor():
    """The 2-D spectrum shown and saved is lowered by the floor, pixel by
    pixel, so that its ring averages are the profile (both below zero where
    there is only noise); the half spectrum is kept as measured.  The gains
    of the corrected region lie between 0 and 1."""
    image = synthetic.ring_texture((300, 420), 0.08, 0.008, seed=14, noise_sigma=8.0, slow=20.0)
    result = spectrum.analyze(image)
    assert result.noise_floor is not None and (result.profile < 0).any()
    whole = result.whole()
    assert whole.min() < 0.0
    rings = spectrum.radial_profile(np.fft.ifftshift(whole))[1]
    assert np.allclose(rings, result.profile, rtol=1e-4, atol=1e-5 * result.profile.max())
    measured = spectrum.radial_profile(result.spectrum, 420)[1]
    assert np.allclose(measured, result.profile + result.noise_floor, rtol=1e-5)
    rows, cols = result.view.shape                                   # the view is a part of it
    assert np.array_equal(whole[150 - rows // 2:150 + rows // 2, 210 - cols // 2:210 + cols // 2],
                          result.view)
    gains = result.ring_gains
    assert gains.min() == 0.0 and gains.max() <= 1.0
    measured_gains = np.maximum(result.profile, 0.0) / measured
    assert gains[:len(measured_gains)] == pytest.approx(measured_gains, rel=1e-5, abs=1e-7)


def test_corrected_region_takes_off_the_noise():
    """The corrected region is the flat-fielded region with its Fourier
    amplitudes multiplied by sqrt(g) of their rings: closer to the pattern
    without noise than the flat-fielded region alone.  Without corrections
    it is the region as it is; another region is refused."""
    from compat import rfft2
    clean = synthetic.ring_texture((300, 420), 0.08, 0.01, seed=16, noise_sigma=0.0)
    noisy = clean + np.random.RandomState(17).normal(0.0, 25.0, clean.shape)
    result = spectrum.analyze(noisy)
    corrected = spectrum.corrected_region(noisy, result)
    flat = spectrum.flat_field(noisy, result.flat_field)
    assert corrected.dtype == np.float32 and corrected.shape == noisy.shape
    target = spectrum.flat_field(clean, result.flat_field)
    correlation = lambda a, b: np.corrcoef(a.ravel(), b.ravel())[0, 1]
    assert correlation(corrected, target) > correlation(flat, target) + 0.1
    assert corrected.std() < 0.8 * flat.std()                        # the noise is gone
    # Exactly sqrt(g) of the ring, e.g. at the pixel of the peak's ring on the x axis.
    column = int(round(result.fit.center * 420))
    ring = int(round(column / 420.0 / result.ring_step))
    ratio = rfft2(corrected)[0, column] / rfft2(flat)[0, column]
    assert abs(ratio) == pytest.approx(np.sqrt(result.ring_gains[ring]), rel=1e-3)
    # The flat field is the analysis's, kept by the result and the results
    # made from it, not made again; and it is not changed.
    assert np.array_equal(result.flat_region, flat) and result.first_pass.flat_region is None
    original = spectrum.flat_field
    spectrum.flat_field = None
    try:
        for derived in (result.reweighted(2), result.with_subtraction(False),
                        result.with_pixel_size(2.0)):
            assert derived.flat_region is result.flat_region
        assert np.array_equal(spectrum.corrected_region(noisy, result), corrected)
        unsubtracted = spectrum.corrected_region(noisy, result.with_subtraction(False))
    finally:
        spectrum.flat_field = original
    assert np.array_equal(unsubtracted, flat) and unsubtracted is not result.flat_region
    # Neither correction: the region as it is.
    plain = spectrum.SpectrumResult(noisy.shape, None, result.frequency, result.profile,
                                    result.counts, [], None, None, result.view, result.view_step)
    assert np.allclose(spectrum.corrected_region(noisy, plain), noisy.astype(np.float32))
    with pytest.raises(ValueError):
        spectrum.corrected_region(noisy[:200], result)


def test_noise_of_a_turned_region_allows_for_the_resampling():
    """A turned region is resampled with a cubic spline, which damps the
    noise towards the Nyquist limit; the model predicts that damping, and
    with the angle the floor is found as for an upright region (without it,
    the profile does not level off and no floor is subtracted)."""
    rng = np.random.RandomState(23)
    noise = rng.normal(0.0, 10.0, (1000, 1000))
    region = roi.extract(noise, roi.RotatedRect(500, 500, 600, 450, 25.0))
    frequency, profile = spectrum.radial_profile(spectrum.power_spectrum(region), 600)[:2]
    model = spectrum.resampling_noise(25.0, frequency)
    band = frequency >= 0.4
    assert model[band].min() < 0.8 and model[frequency < 0.1][1:].min() > 0.98
    assert np.median(profile[band] / 100.0 / model[band]) == pytest.approx(1.0, abs=0.03)
    image = synthetic.ring_texture((1000, 1000), 0.08, 0.008, seed=24, noise_sigma=8.0)
    turned = roi.extract(image, roi.RotatedRect(500, 500, 600, 450, 25.0))
    assert spectrum.analyze(turned).noise_floor is None
    result = spectrum.analyze(turned, turned=25.0)
    assert result.noise_floor == pytest.approx(64.0, rel=0.05)
    assert result.noise_shape is not None and len(result.noise_shape) == len(result.frequency)
    assert result.floor_values == pytest.approx(result.noise_floor * result.noise_shape)
    first = result.first_pass                       # (measured: before the flat field)
    assert np.allclose(result.measured_profile, first.profile + first.floor_values)
    # The 2-D spectrum is lowered ring by ring by the same amounts.
    rings = spectrum.radial_profile(np.fft.ifftshift(result.whole()))[1]
    assert np.allclose(rings, result.profile, rtol=1e-3, atol=1e-4 * result.profile.max())
    for other in (result.reweighted(1), result.with_pixel_size(2.0), result.first_pass):
        assert other.noise_shape is not None
    assert result.corrections()[1].endswith(u", corrected for the resampling of the turned region")


def test_corrections_can_be_switched():
    """Without the filter the first pass is the result; flat_fielded adds the
    second pass later, as analyze would have made it.  The spectral
    subtraction measures the floor only when it is on, and switches back and
    forth, also in the first pass, in the 2-D spectrum and in the fit."""
    image = synthetic.ring_texture((300, 420), 0.08, 0.008, seed=25, noise_sigma=6.0, slow=20.0)
    both = spectrum.analyze(image)
    plain = spectrum.analyze(image, filtered=False)
    assert plain.filter_off and plain.flat_field is None and plain.first_pass is None
    assert plain.corrections()[0] == u"Gaussian high-pass filter off"
    later = spectrum.flat_fielded(image, plain)
    assert not later.filter_off and later.flat_field == both.flat_field
    assert later.fit.center == both.fit.center and later.first_pass.spacing == plain.spacing
    off = spectrum.analyze(image, subtracted=False)
    assert off.subtraction_off and off.noise_floor is None
    assert off.first_pass.subtraction_off and off.first_pass.noise_floor is None
    assert not both.subtraction_off
    assert np.allclose(off.profile, both.profile + both.noise_floor)
    assert np.allclose(off.view, both.view + np.float32(both.noise_floor), atol=1e-3)
    assert np.allclose(off.whole(), both.whole() + np.float32(both.noise_floor), atol=1e-3)
    assert off.corrections()[1] == u"spectral subtraction off"
    assert off.ring_gains is None
    back = off.with_subtraction(True)                       # measured only now
    assert back.noise_floor == both.noise_floor and not back.subtraction_off
    assert back.first_pass.noise_floor == both.first_pass.noise_floor
    assert np.allclose(back.profile, both.profile) and back.fit.center == pytest.approx(
        both.fit.center, rel=1e-9)
    assert both.with_subtraction(True) is both
    weighted = off.reweighted(2)
    assert weighted.noise_floor is None and weighted.subtraction_off
    assert both.with_subtraction(False).with_subtraction(True).noise_floor == both.noise_floor
    assert off.with_subtraction(False) is off
    # The table says the same as the result window: off, or none and why.
    assert off.corrections()[1] == u"spectral subtraction off"


def test_subtraction_on_without_a_floor_says_none(tmp_path):
    """Switched on but no floor measured (the spectrum does not level off):
    none, and why; switched off, off."""
    image = synthetic.ring_texture((300, 420), 0.08, 0.008, seed=25, noise_sigma=6.0)
    on = spectrum.analyze(image, filtered=False)
    none = on._replace(noise_floor=None)          # (as if none could be measured)
    path = str(tmp_path / "table.csv")
    spectrum.write_table(none, path)
    head = io.open(path, encoding="utf-8").read()
    assert u"# Spectral subtraction from I: none (the spectrum does not level off above k = " \
        u"0.4 1/px)\n" in head
    assert none.corrections()[1].startswith(u"no spectral subtraction (the spectrum does not "
                                            u"level off above k = ")
    spectrum.write_table(on.with_subtraction(False), path)
    assert u"# Spectral subtraction from I: off\n" in io.open(path, encoding="utf-8").read()
    spectrum.write_table(spectrum.analyze(image, filtered=False, subtracted=False), path)
    assert u"# Flat field: off\n# Spectral subtraction from I: off\n" in \
        io.open(path, encoding="utf-8").read()


def test_window_cut_only_where_it_starts_at_the_limit():
    """The fit window counts as cut by the flat field only if it really starts
    at the lowest frequency allowed; a deep valley towards a lower neighbor
    that moves its start up is no cut."""
    rings = np.arange(200)
    frequency = rings / 400.0
    gauss = lambda center, width, height: height * np.exp(-0.5 * ((rings - center) / width) ** 2)
    # The primary peak at ring 60, a neighbor at ring 30 beyond a deep valley
    # (a little background in it, so that the lowest point is at ring 20).
    profile = 0.5 + gauss(60, 4.0, 100.0) + gauss(30, 3.0, 100.0) + gauss(45, 4.0, 2.0)
    primary = spectrum.Peak(60, frequency[60], 100.0, 99.0, 9.4, smoothed_fwhm=20.0)
    neighbor = spectrum.Peak(30, frequency[30], 100.0, 99.0, 7.1, smoothed_fwhm=8.0)
    lowest = frequency[20]
    alone = spectrum.fit_peak(frequency, profile, [primary], 0, lowest=lowest)
    assert alone.first == 20 and alone.cut                        # down to the limit
    beside = spectrum.fit_peak(frequency, profile, [neighbor, primary], 1, lowest=lowest)
    assert 35 < beside.first < 50 and not beside.cut               # at the valley instead


def test_physical_units():
    image = synthetic.ring_texture((512, 512), 0.08, 0.008, seed=4)
    pixels = spectrum.analyze(image)
    assert not pixels.is_calibrated and pixels.length_unit == ("px", 1.0)
    assert pixels.spacing == pytest.approx(12.5, rel=0.01)
    assert pixels.summary().startswith("Spacing 12.") and " px" in pixels.summary()
    nm = spectrum.analyze(image, nm_per_pixel=4.0)
    assert nm.length_unit == ("nm", 4.0)
    assert nm.spacing == pytest.approx(50.0, rel=0.01)
    assert nm.spacing_sd == pytest.approx(4.0 * pixels.spacing_sd, rel=1e-6)
    micron = spectrum.analyze(image, nm_per_pixel=400.0)     # 5 um spacing
    assert micron.length_unit[0] == u"µm" and micron.spacing == pytest.approx(5.0, rel=0.01)


def test_non_square_and_rotated_regions_agree():
    image = synthetic.ring_texture((600, 900), 0.09, 0.008, seed=5)
    whole = spectrum.analyze(image)
    strip = spectrum.analyze(image[100:400, 50:850])
    turned = spectrum.analyze(roi.extract(image, roi.RotatedRect(450, 300, 500, 300, 33.0)))
    assert strip.shape == (300, 800) and turned.shape == (300, 500)
    for other in (strip, turned):
        assert other.spacing_px == pytest.approx(whole.spacing_px, rel=0.015)
        assert other.fit.sigma == pytest.approx(whole.fit.sigma, rel=0.25)


def test_grainy_ring_is_fitted_as_a_whole():
    """A spike on the flank of a ring (one strong grain) must not shrink the
    fit window to the core of the peak."""
    image = synthetic.ring_texture((700, 1000), 0.07, 0.012, seed=6)
    y, x = np.mgrid[0:700, 0:1000]
    image = image + 12.0 * np.cos(2 * np.pi * (0.085 * x + 0.02 * y))    # |q| = 0.0873
    result = spectrum.analyze(image)
    assert result.fit.center == pytest.approx(0.07, rel=0.04)
    assert result.fit.sigma == pytest.approx(0.012, rel=0.25)
    assert result.fit.last >= result.peak.index + 15


def test_harmonics_fundamental_is_primary():
    """Edge-brightened lines: the second harmonic is stronger than the
    fundamental, yet the fundamental gives the pitch."""
    y, x = np.mgrid[0:512, 0:768]
    phase = 2 * np.pi * (0.05 * x + 0.02 * y)
    rng = np.random.RandomState(7)
    image = 100 + 6 * np.cos(phase) + 20 * np.cos(2 * phase) + rng.normal(0, 3, phase.shape)
    result = spectrum.analyze(image)
    fundamental = np.hypot(0.05, 0.02)
    assert len(result.peaks) >= 2
    assert result.spacing_px == pytest.approx(1.0 / fundamental, rel=0.01)
    strongest = max(result.peaks, key=lambda p: p.power)
    assert strongest.frequency == pytest.approx(2 * fundamental, rel=0.02)
    assert any("further peak" in note for note in result.notes)
    assert any("resolution" in note for note in result.notes)            # perfectly sharp lines
    # Peak numbers (--peak): #0 the primary peak, then the others by frequency.
    others = [index for index in range(len(result.peaks)) if index != result.primary]
    assert result.peak_index(0) == result.primary
    assert [result.peak_index(n) for n in range(1, len(result.peaks))] == others
    assert result.peak_index(len(result.peaks)) is None and result.peak_index(-1) is None


def test_interference_spike_is_not_the_primary_peak():
    image = synthetic.ring_texture((600, 800), 0.06, 0.008, seed=8, contrast=15.0)
    y, x = np.mgrid[0:600, 0:800]
    image = image + 1.5 * np.cos(2 * np.pi * 0.31 * x)       # weak mains-like interference
    result = spectrum.analyze(image)
    assert result.spacing_px == pytest.approx(1 / 0.06, rel=0.015)


def test_failures_are_reported_as_analysis_errors():
    """Only a region that cannot be analyzed at all raises; one without a
    peak gives a result without a fit."""
    rng = np.random.RandomState(9)
    result = spectrum.analyze(rng.normal(100, 10, (400, 400)))   # white noise: nothing periodic
    assert not result.has_fit and result.problem
    with pytest.raises(spectrum.AnalysisError):
        spectrum.analyze(np.zeros((20, 200)))                # too small
    with pytest.raises(spectrum.AnalysisError):
        spectrum.analyze(np.full((200, 200), np.nan))


def test_result_figure(tmp_path):
    image = synthetic.ring_texture((400, 600), 0.08, 0.008, seed=10)
    for scale, unit in ((2.5, "nm"), (None, "px")):
        result = spectrum.analyze(image, scale)
        figure = plotting.result_figure(result, title="test image")
        FigureCanvasAgg(figure)
        target = tmp_path / ("figure_%s.png" % unit)
        figure.savefig(str(target), dpi=60)
        assert target.stat().st_size > 5000
        axes = figure.get_axes()
        assert "(%s$^{-1}$)" % unit in axes[0].get_xlabel()
        assert "(%s$^{-1}$)" % unit in axes[1].get_xlabel()
        # The numbers are in the heading, after the name; the plots have plain titles.
        assert axes[1].get_title(loc="left") == "Azimuthal profile"
        assert axes[0].get_title(loc="left") == "Power spectrum"
        text = figure.nanoperiod_heading.get_text()
        spacing, sd = result.summary().split()[1], result.summary().split()[4]
        assert text == u"test image: $L_0 = (%s \\pm %s)$ %s" % (spacing, sd, unit)
        assert plotting.heading(result) == text[len("test image: "):]
        assert figure._suptitle is None and figure.nanoperiod_heading.get_fontsize() == 11
        # On the line of the profile's title, at the left edge of the figure.
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        box = figure.nanoperiod_heading.get_window_extent(renderer)
        line = axes[1].nanoperiod_title.get_window_extent(renderer)
        assert figure.nanoperiod_heading.get_va() == "baseline"   # the two share a baseline
        assert box.y0 == pytest.approx(line.y0, abs=4) and box.x0 < 0.03 * figure.bbox.width
        assert box.x1 < line.x0                                  # they do not run into each other
        above = axes[0].title.get_window_extent(renderer)
        assert box.y0 > above.y1                                 # clear of "Power spectrum"
        # Hovering reports frequency and spacing in physical units.
        text = axes[1].format_coord(result.fit.center / result.length_unit[1], 1.0)
        assert "1/k = %s" % ("%#.3g" % result.spacing)[:3] in text and unit in text
        # Fixed widths: three significant digits, signed where negative values
        # occur; "NaN" for the spacing at k = 0.
        assert axes[0].format_coord(0.0, 0.0) == u"k = (+0.00, +0.00) %s⁻¹   |k| = 0.00   " \
            u"1/k = NaN %s" % (unit, unit)


def test_real_sample_spacing(sample):
    """Regression values for the sample micrographs (whole micrograph)."""
    import databar
    from sem_image import SEMImage
    from conftest import SAMPLE_SPACINGS
    path, nm_per_pixel = sample[0], sample[1]
    expected = SAMPLE_SPACINGS.get(os.path.basename(path))
    if expected is None:
        pytest.skip("no reference spacing for this sample (not a periodic pattern)")
    image = SEMImage.load(path)
    layout = databar.analyze_layout(image.codes)
    result = spectrum.analyze(image.gray[layout.content.slices], nm_per_pixel)
    assert result.spacing == pytest.approx(expected[0], abs=0.02)
    assert result.spacing_sd == pytest.approx(expected[1], abs=0.02)


# ---------------------------------------------------------------------------
# weighting, scales, colour maps
# ---------------------------------------------------------------------------
def test_paracrystal_fit_finds_the_model_it_is_made_of():
    """On a profile that is the paracrystal model itself, the fit gives back
    L0 and SD; k0 and sigma are 1/L0 and SD/L0**2, and the fit is drawn
    like the Gaussian (model and background)."""
    frequency = np.arange(257) / 512.0
    spacing, spread, beta = 16.0, 2.4, 1.5
    with np.errstate(divide="ignore", invalid="ignore"):
        model = 1000.0 * (frequency * spacing) ** -beta * \
            spectrum.lattice_factor(frequency, spacing, spread) + 5.0
    model[0] = model[1]
    counts = np.maximum(1, np.round(2 * np.pi * np.arange(257))).astype(float)
    peaks, primary = spectrum.find_peaks(frequency, model, counts)
    for weighting in spectrum.WEIGHTINGS:
        fit = spectrum.fit_paracrystal(frequency, model / frequency.clip(1e-9) ** weighting,
                                       peaks, primary, weighting)
        assert fit.model == "paracrystal"
        assert fit.spacing == pytest.approx(spacing, rel=0.005)
        assert fit.spread == pytest.approx(spread, rel=0.02)
        assert (fit.center, fit.sigma) == pytest.approx((1.0 / fit.spacing,
                                                         fit.spread / fit.spacing ** 2))
        inside = frequency[fit.first:fit.last + 1]
        assert fit(inside) == pytest.approx(model[fit.first:fit.last + 1], rel=0.01)
        assert np.all(fit.background(inside) < fit(inside).max())


def test_paracrystal_model_on_lines_at_random_spacings():
    """Lines at independent spacings: the paracrystal model finds their
    mean and spread, the Gaussian a much smaller spread; the model is kept
    through the other ways of redoing the fit, and switched back and forth."""
    image, spacings = synthetic.paracrystal_lines((1024, 1024), 16.0, 1.6, band=64, seed=1)
    drawn = spacings.std() / spacings.mean()
    result = spectrum.analyze(image, None, 1, filtered=False, model="paracrystal")
    assert result.model == result.fit.model == "paracrystal"
    assert result.spacing == pytest.approx(spacings.mean(), rel=0.02)
    assert abs(result.relative_sd - drawn) < 0.03
    gaussian = result.remodeled("gaussian")
    assert gaussian.model == gaussian.fit.model == "gaussian"
    assert gaussian.relative_sd < 0.5 * result.relative_sd
    assert gaussian.remodeled("paracrystal").spacing == pytest.approx(result.spacing)
    assert result.remodeled("paracrystal") is result
    for other in (result.reweighted(2), result.with_subtraction(False),
                  result.with_pixel_size(2.0)):
        assert other.model == other.fit.model == "paracrystal"
    # The filter's second pass and its first pass fit the model too.
    filtered = spectrum.analyze(image, None, 1, model="paracrystal")
    assert filtered.fit.model == filtered.first_pass.fit.model == "paracrystal"
    assert filtered.remodeled("gaussian").first_pass.model == "gaussian"
    with pytest.raises(ValueError):
        spectrum.analyze(image, None, 1, model="lorentzian")
    with pytest.raises(ValueError):
        result.remodeled("lorentzian")


def test_notes_for_the_paracrystal_model():
    """The notes measure the paracrystal peak by its own width, which is not
    its sigma, and give its broad peak a note of its own."""
    frequency = np.arange(257) / 512.0                   # k0 = 1/16 px: ring 32

    def fit(relative, first=20, last=60):
        return spectrum.ParacrystalFit(16.0, relative * 16.0, 1.0, 1.0, 0.0, 0.1, 0.1, first, last)

    def notes(fit):
        return spectrum._notes(frequency, fit, [None], 0, ("px", 1.0))

    broad = notes(fit(0.3))
    assert any(note.startswith(u"The spread is large (SD more than 25% of the spacing); the peak "
                               u"may thus merge into the rise towards zero frequency") for note in broad)
    assert not any(u"first-order propagation" in note for note in broad)
    assert not any(note.startswith(u"The spread is large") for note in notes(fit(0.2)))
    # A sharp peak is unresolved although its sigma is not.
    sharp = fit(0.06)
    resolution = spectrum.WINDOW_SIGMA_BINS / 512.0
    assert sharp.width < 2.0 * resolution < sharp.sigma
    smallest = sharp.spread_of_width(2.0 * resolution)
    assert sharp.spread < smallest
    assert u"The frequency resolution of this region cannot tell an SD below %s px; the SD here " \
        u"is thus an upper limit." % units.format_number(smallest, 3) in notes(sharp)[0]
    # The inverse of the width, for either model.
    assert sharp.spread_of_width(sharp.width) == pytest.approx(sharp.spread)
    # The window, in widths of the peak: 6 rings to each side are enough for
    # SD/L0 = 20% (a width of 3.5 rings, a sigma of 6.4), 3 are not.
    assert not any(u"fit window" in note for note in notes(fit(0.2, 26, 38)))
    assert any(u"fit window" in note for note in notes(fit(0.2, 29, 38)))
    # In the unit of the result: as shown on screen, or in ASCII.
    short = fit(0.2, 29, 38)
    window = 1.5 * short.width / 0.1
    shown = spectrum._notes(frequency, short, [None], 0, (u"\u00b5m", 0.1))
    plain = spectrum._notes(frequency, short, [None], 0, (u"um", 0.1), ascii=True)
    assert u"(less than %s \u00b5m\u207b\u00b9) on one side of the peak; the spacing and SD " \
        u"may be inaccurate." % units.format_number(window, 3) in shown[0]
    assert u"(less than %s 1/um)" % units.format_number(window, 3) in plain[0]
    assert all(ord(character) < 128 for character in plain[0])
    # A Gaussian's width is its sigma.
    gaussian = spectrum.PeakFit(0.0625, 0.01, 1.0, 0.0, 0.0, 0.001, 0.001, 20, 60)
    assert gaussian.width == gaussian.sigma
    assert gaussian.spread_of_width(gaussian.width) == pytest.approx(0.01 / 0.0625 ** 2)


def test_notes_give_lengths_in_the_unit_of_the_result():
    """A spacing of micrometers: the notes say µm in the result window and
    um in files and on the console, as the result does."""
    image, spacings = synthetic.paracrystal_lines((512, 512), 16.0, 0.8, band=32, seed=4)
    result = spectrum.analyze(image, 100.0, 1, filtered=False)      # 1.6 µm
    assert result.length_unit[0] == u"\u00b5m" and len(result.peaks) > 1
    further = [note for note in result.notes if u"further peak" in note][0]
    plain = [note for note in result.plain_notes if u"further peak" in note][0]
    assert further.endswith(u" \u00b5m.") and plain.endswith(u" um.")
    assert not any(u" nm" in note for note in result.notes + result.plain_notes)


def test_table_head_of_either_model(tmp_path):
    """The head of the table says the same things in the same order for both
    models (the model, its background, the results, the parameters), and
    holds no commas, which a spreadsheet would take for separators."""
    image, spacings = synthetic.paracrystal_lines((512, 512), 16.0, 1.6, band=32, seed=2)
    gaussian = spectrum.analyze(image, 2.0, 1, filtered=False)
    for result, model in ((gaussian, u"Gaussian"),
                          (gaussian.remodeled("paracrystal"), u"Paracrystal model (Hosemann)")):
        path = str(tmp_path / "table.csv")
        spectrum.write_table(result, path)
        head = [line[2:] for line in io.open(path, encoding="utf-8").read().split("\n")
                if line.startswith("# ")]
        titles = [line.split(" ")[0] for line in head]
        start = head.index([line for line in head if line.startswith(model + u" fitted to $kI(k)$ "
                                                                     u"between k = ")][0])
        assert titles[start + 1:start + 6] == [u"Model:", u"Background:", u"Spacing", u"Fitted",
                                               u"Parameters:"]
        assert head[start].endswith(u" 1/nm")
        assert not any(u"," in line for line in head), [line for line in head if u"," in line]
    # Plain ASCII, whatever the title: other characters as escapes.
    spectrum.write_table(gaussian, path, title=u"C:\\data\\sample_\u0151.tif")
    raw = open(path, "rb").read()
    assert all(byte < 128 for byte in bytearray(raw))
    assert b"# Image: C:\\data\\sample_\\u0151.tif\n" in raw


def test_weighting_refits_the_same_peak():
    image = synthetic.ring_texture((500, 700), 0.08, 0.012, seed=5)
    plain = spectrum.analyze(image, 2.0)
    assert plain.weighting == 0 and plain.weighted_profile is plain.profile
    assert plain.reweighted(0) is plain
    centres = [plain.fit.center]
    for n in (1, 2, 3):
        again = plain.reweighted(n)
        direct = spectrum.analyze(image, 2.0, weighting=n)
        assert again.weighting == direct.weighting == n
        # Redoing only the fit gives what a complete analysis gives ...
        assert again.fit.center == pytest.approx(direct.fit.center, rel=1e-9)
        assert again.fit.sigma == pytest.approx(direct.fit.sigma, rel=1e-9)
        # ... of the same data, the same peak, in the same window.
        assert again.profile is plain.profile and again.view is plain.view
        assert again.primary == plain.primary
        assert (again.fit.first, again.fit.last) == (plain.fit.first, plain.fit.last)
        assert direct.view.shape == plain.view.shape
        assert np.allclose(again.weighted_profile, plain.profile * plain.frequency ** n)
        # The model describes the weighted curve.
        k = plain.frequency[plain.peak.index]
        assert again.fit(k) == pytest.approx(again.weighted_profile[plain.peak.index], rel=0.3)
        centres.append(again.fit.center)
    # A higher power of k moves the maximum of a broad peak to higher k, a little.
    assert centres == sorted(centres) and centres[-1] < 1.1 * centres[0]
    for bad in (4, -1, 1.5, "1"):
        with pytest.raises(ValueError):
            spectrum.analyze(image, 2.0, weighting=bad)
        with pytest.raises(ValueError):
            plain.reweighted(bad)


def test_long_file_name_shortened_in_the_middle():
    """A heading that would run into the title of the profile keeps the
    result whole and shortens the file name in the middle, keeping its start
    and its end; at a larger width it is whole again.  The fit follows every
    drawing (any width)."""
    image = synthetic.ring_texture((200, 200), 0.08, 0.008, seed=10)
    result = spectrum.analyze(image, 2.5)
    name = u"sample-B-overview-0042-region-north-" + u"x" * 40 + u"-site-1.tif"
    figure = plotting.result_figure(result, title=name)
    FigureCanvasAgg(figure)
    title = figure.nanoperiod_axes[1].nanoperiod_title
    heading = figure.nanoperiod_heading
    whole = u"%s: %s" % (name, plotting.heading(result))

    def check(width):
        figure.set_size_inches(width, 4.9)
        plotting.adapt_layout(figure)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        gap = renderer.points_to_pixels(plotting.HEADING_GAP)
        assert heading.get_window_extent(renderer).x1 + gap <= title.get_window_extent(renderer).x0
        return heading.get_text()

    text = check(8.0)
    shown, rest = text.split(u": ", 1)
    assert rest == plotting.heading(result)
    start, end = shown.split(u"\u2026")
    assert name.startswith(start) and name.endswith(end) and end.endswith(u"-1.tif")
    assert len(start) - len(end) in (0, 1)
    assert check(40.0) == whole
    assert check(8.0) == text                   # the same again at the same width
    narrower = check(6.5)
    assert len(narrower) < len(text)
    # (Pieces of a name: the ellipsis takes the place of what is cut out.)
    assert plotting._middle_cut(u"abcdefg", 4) == u"ab\u2026fg"
    assert plotting._middle_cut(u"abcdefg", 3) == u"ab\u2026g"
    assert plotting._middle_cut(u"abcdefg", 0) == u"\u2026"
    assert plotting._middle_cut(u"abc", 3) == u"abc"


def test_profile_readout_at_zero_frequency():
    """The profile's readout keeps its parts in place: "NaN" for the spacing
    at k <= 0, three significant digits otherwise."""
    from matplotlib.figure import Figure
    result = spectrum.analyze(synthetic.ring_texture((200, 200), 0.08, 0.008, seed=10))
    figure = Figure()
    FigureCanvasAgg(figure)
    ax = figure.add_subplot(111)
    plotting.draw_profile(ax, result, "linear-linear")
    assert ax.format_coord(0.0, 1.0).startswith(u"k = 0.00 px⁻¹   1/k = NaN px   ")
    assert ax.format_coord(0.1, 1.0).startswith(u"k = 0.100 px⁻¹   1/k = 10.0 px   ")


def test_profile_scales_and_labels():
    from matplotlib.figure import Figure
    image = synthetic.ring_texture((400, 600), 0.08, 0.008, seed=10)
    result = spectrum.analyze(image, 2.5)
    assert plotting.DEFAULT_SCALE == "log-linear" and plotting.DEFAULT_COLORMAP == "Default"
    for scale, (log_power, log_frequency) in plotting.SCALES.items():
        for n in spectrum.WEIGHTINGS:
            figure = Figure()
            FigureCanvasAgg(figure)
            ax = figure.add_subplot(111)
            plotting.draw_profile(ax, result.reweighted(n), scale)
            figure.canvas.draw()
            assert ax.get_yscale() == ("log" if log_power else "linear")
            assert ax.get_xscale() == ("log" if log_frequency else "linear")
            assert (ax.get_xlim()[0] > 0) == log_frequency
            assert plotting.weighting_label(n) in ax.get_ylabel()
            assert plotting.weighting_label(n, mathtext=False) in ax.format_coord(0.03, 1.0)
            assert "$k$" in ax.get_xlabel()
    assert [plotting.weighting_label(n, mathtext=False) for n in spectrum.WEIGHTINGS] \
        == [u"I(k)", u"kI(k)", u"k\u00b2I(k)", u"k\u00b3I(k)"]
    with pytest.raises(KeyError):
        plotting.draw_profile(ax, result, "linear-log")


def test_no_peak_gives_a_result_without_a_fit(tmp_path):
    """Noise: no peak, no fit; the spectrum (all of it) and the profile are
    there, the reason too, and a figure can be drawn and saved."""
    result = spectrum.analyze(synthetic.noise((256, 256), seed=1), 2.0)
    assert not result.has_fit and result.peaks == [] and result.primary is None
    assert result.peak is None and result.fit is None and result.notes == []
    assert "peak" in result.problem and result.summary().startswith("No result: ")
    assert (result.spacing, result.spacing_sd, result.relative_sd) == (None, None, None)
    assert result.view.shape == (256, 256)                    # the whole spectrum
    assert result.reweighted(2).problem == result.problem
    assert result.with_pixel_size(None).problem == result.problem
    figure = plotting.result_figure(result, title="noise.tif")
    assert plotting.heading(result, "noise.tif") == "noise.tif: no peak found"
    assert plotting.fit_artists(figure) == []
    spectrum.write_table(result, str(tmp_path / "noise.csv"))
    spectrum.write_spectrum(result, str(tmp_path / "noise.npz"))
    assert np.isnan(np.load(str(tmp_path / "noise.npz"))["k0"])


def test_fitted_peak_close_to_the_nyquist_limit_has_a_note():
    """A spacing of fewer than 3 pixels is barely sampled; a fitted result
    says so (and an ordinary one does not)."""
    close = spectrum.analyze(synthetic.ring_texture((300, 300), 0.36, 0.01, seed=2), 2.0)
    assert close.has_fit and close.spacing_px < spectrum.NYQUIST_NOTE_PIXELS
    assert [note for note in close.notes if "Nyquist" in note]
    usual = spectrum.analyze(synthetic.ring_texture((300, 300), 0.08, 0.008, seed=2), 2.0)
    assert usual.has_fit and not [note for note in usual.notes if "Nyquist" in note]


def test_peak_found_but_not_fitted():
    """A ring at the Nyquist limit in a small region: its peak is found, but
    there are too few rings beyond it for a fit.  The figure marks the peak
    (with the others' marker) and draws no fit; the plots show everything."""
    image = synthetic.ring_texture((96, 96), 0.48, 0.004, seed=1)
    result = spectrum.analyze(image, 2.0)
    assert len(result.peaks) == 1 and result.primary == 0 and result.peak.frequency > 0.45
    assert not result.has_fit and result.problem.startswith("Too few points")
    # A note says where the peak is, in the unit of the result.
    spacing = 1.0 / result.peak.frequency
    assert result.notes[0] == (u"A peak (\u25bc) was found at spacing %s nm but could not be "
                               u"fitted." % units.format_number(2.0 * spacing, 4))
    assert result.with_pixel_size(None).notes[0].endswith(
        u"%s px but could not be fitted." % units.format_number(spacing, 4))
    # ... and that a larger region would not help: it is at the Nyquist limit.
    # There no noise floor can be told apart either.
    assert len(result.notes) == 2 and result.noise_floor is None
    assert result.notes[1].startswith(u"The peak lies close to the Nyquist limit (a spacing "
                                      u"of %s px;" % units.format_number(spacing, 3))
    assert result.corrections()[1].startswith(u"no spectral subtraction (the spectrum does not "
                                              u"level off above k = ")
    # With further peaks, the note names the primary one and the others.
    peaks = [spectrum.Peak(10, 0.1, 1.0, 1.0, 2.0), spectrum.Peak(40, 0.4, 1.0, 1.0, 2.0)]
    notes = spectrum._unfitted_notes(peaks, 1, ("px", 1.0))
    assert notes[0] == (u"The primary peak (\u25bc) at spacing 2.5 px could not be fitted; "
                        u"1 further peak (\u25bc) at spacing 10 px.")
    assert spectrum._unfitted_notes(peaks, 1, ("px", 1.0), ascii=True)[0] == (
        u"The primary peak at spacing 2.5 px could not be fitted; 1 further peak at "
        u"spacing 10 px.")
    assert len(notes) == 2 and "Nyquist" in notes[1]                 # 2.5 px: close to it
    assert spectrum._unfitted_notes(peaks, 0, ("px", 1.0))[1:] == []       # 10 px: not
    assert spectrum._unfitted_notes([], None, ("nm", 2.0)) == []
    figure = plotting.result_figure(result, title="nyquist.tif")
    assert plotting.heading(result, "nyquist.tif") == "nyquist.tif: peak not fitted"
    profile = figure.nanoperiod_axes[1]
    markers = [line for line in profile.get_lines() if line.get_marker() == "v"]
    assert len(markers) == 1
    assert markers[0].get_xdata()[0] == pytest.approx(result.peak.frequency / 2.0)
    assert profile.get_xlim()[1] == pytest.approx(result.frequency[-1] / 2.0)
    assert all(ax.get_legend() is None or not ax.get_legend().get_visible()
               for ax in figure.nanoperiod_axes)


def test_spectrum_colormaps():
    image = synthetic.ring_texture((400, 600), 0.08, 0.008, seed=10)
    result = spectrum.analyze(image, 2.5)
    names, limits = {}, set()
    for key in plotting.FEATURED_COLORMAPS + ("default", "grayscale", "viridis"):
        for scheme in plotting.SCHEMES:
            figure = plotting.result_figure(result, colormap=key, scheme=scheme)
            FigureCanvasAgg(figure)
            figure.canvas.draw()
            shown = figure.get_axes()[0].images[0]
            names[key, scheme] = shown.get_cmap().name
            limits.add(tuple(shown.get_clim()))
    # The presets follow the scheme; the others are as they are.
    assert names == {("Default", "light"): "default", ("Default", "dark"): "default_dark",
                     ("Grayscale", "light"): "gray_r", ("Grayscale", "dark"): "gray",
                     ("Viridis", "light"): "viridis_r", ("Viridis", "dark"): "viridis",
                     ("Inferno", "light"): "inferno_r", ("Inferno", "dark"): "inferno",
                     ("default", "light"): "default", ("default", "dark"): "default",
                     ("grayscale", "light"): "gray", ("grayscale", "dark"): "gray",
                     ("viridis", "light"): "viridis", ("viridis", "dark"): "viridis"}
    figure = plotting.result_figure(result)
    assert len(limits) == 1                                  # only the colours differ
    assert plotting.colormap_exists("plasma") and plotting.colormap_exists("grayscale")
    assert not plotting.colormap_exists("no such map")
    # The dashed circle is explained above the spectrum; the profile has a closed frame.
    axes = figure.get_axes()
    assert [t.get_text() for t in axes[0].get_legend().get_texts()] == [u"Fitted $k_0$"]
    assert axes[1].spines["right"].get_visible() and not axes[1].yaxis.get_ticks_position() == "right"
    # The picture of the spectrum does not depend on the weighting of the fit.
    figure = plotting.result_figure(result.reweighted(3))
    assert tuple(figure.get_axes()[0].images[0].get_clim()) in limits


def test_layout_adapts_to_the_size_of_the_figure():
    image = synthetic.ring_texture((400, 600), 0.08, 0.008, seed=10)
    result = spectrum.analyze(image, 2.5)
    figure = plotting.result_figure(result, title="test image")
    FigureCanvasAgg(figure)
    spectrum_axes, profile_axes = figure.get_axes()

    def state(size):
        figure.set_size_inches(*size)
        plotting.adapt_layout(figure)
        figure.canvas.draw()
        # As the result window does after every drawing: measure, and draw
        # again if the title had to move.
        if plotting.fit_spectrum_title(figure, figure.canvas.get_renderer()):
            figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        title = spectrum_axes._left_title.get_window_extent(renderer)   # "Power spectrum"
        key = spectrum_axes.get_legend().get_window_extent(renderer)
        legend = profile_axes.get_legend()
        return title, key, legend, [round(r, 3) for r in figure.nanoperiod_grid.get_width_ratios()]

    # Roomy: title and legend of the spectrum share a line, without touching.
    title, key, legend, ratios = state((11.5, 4.9))
    assert abs(title.y0 - key.y0) < 6 and title.x1 < key.x0
    assert ratios == [0.444, 0.556] and legend.handlelength == 2.2
    # Narrow and high: side by side they would collide, so the title goes one line up.
    title, key, legend, ratios = state((6.2, 6.0))
    assert title.y0 > key.y1 - 2
    # A small plot gets a tighter legend.
    assert legend.handlelength == 1.4 and legend.borderaxespad == 0.2
    # Wide: the extra width goes to the profile.
    title, key, legend, ratios = state((19.0, 5.2))
    assert ratios[0] < 0.32 and abs(title.y0 - key.y0) < 6

    # The legend of the profile is always in a corner: the one with the least under it.
    corners = set()
    for scale in plotting.SCALES:
        for n in spectrum.WEIGHTINGS:
            figure = plotting.result_figure(result.reweighted(n), scale=scale)
            FigureCanvasAgg(figure)
            figure.canvas.draw()
            ax = figure.get_axes()[1]
            legend = ax.get_legend()
            box = legend.get_window_extent(figure.canvas.get_renderer())
            frame = ax.get_window_extent()
            at_side = min(abs(box.x0 - frame.x0), abs(box.x1 - frame.x1)) < 12
            at_end = min(abs(box.y0 - frame.y0), abs(box.y1 - frame.y1)) < 12
            assert at_side and at_end
            corners.add(legend._loc)
            # The entries stay complete and in their order.
            assert [t.get_text() for t in legend.get_texts()][1:] == [
                u"Fitted peak", u"Background", u"Fitted $k_0$ ($\\pm\\sigma$)"]
            # No point of the curves lies under it more than under any other corner
            # would (checked loosely: the curve does not pass through its middle).
            line = ax.get_lines()[0]
            points = line.get_transform().transform(line.get_xydata())
            middle = (0.5 * (box.x0 + box.x1), 0.5 * (box.y0 + box.y1))
            near = np.hypot(points[:, 0] - middle[0], points[:, 1] - middle[1])
            assert np.nanmin(near) > 8
    assert len(corners) >= 2                                 # it does move with the curve

    # A hidden line keeps its legend entry when the legend is made anew.
    lines = dict((name, artists) for name, ax, artists in plotting.fit_artists(figure))
    lines["background"][0].set_visible(False)
    plotting.adapt_layout(figure)
    legend = figure.get_axes()[1].get_legend()
    handles = legend_handles(legend)
    assert all(handle.get_visible() for handle in handles) and len(handles) == 4
    assert not lines["background"][0].get_visible()


def test_drawing_again_lays_out_like_a_new_figure():
    """A result drawn into a figure that showed one before (a new analysis,
    another option or font) is laid out as in a new figure, and still adapts
    to a new size.  (Before Matplotlib 3.4 the plots were left out of the
    layout, with a warning, and kept the proportions of the old one.)"""
    import warnings
    image = synthetic.ring_texture((300, 420), 0.08, 0.008, seed=10)
    result = spectrum.analyze(image, 2.0)

    def positions(figure):
        figure.canvas.draw()
        return [value for ax in figure.nanoperiod_axes for value in ax.get_position().bounds]

    fresh = plotting.result_figure(result, title="test image")
    figure = plotting.result_figure(result.reweighted(1), title="test image")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plotting.draw_result(figure, result, title="test image")
        assert positions(figure) == pytest.approx(positions(fresh), abs=2e-3)
        for each in (fresh, figure):
            each.set_size_inches(11.5, 3.0)
            plotting.adapt_layout(each)
        low = positions(figure)
        assert low == pytest.approx(positions(fresh), abs=2e-3)
    assert low[1] > 0.15 and low[1] + low[3] < 0.85               # room for the labels


def test_note_picture():
    """A note over the figure is a rounded, translucent box drawn by
    Matplotlib, as large as its text needs, in the font and the colors of
    the figure: dark text on a white box, or light text on a dark one."""
    note = plotting.note_picture(u"Region changed", u"Analyze again to show updated results")
    height, width = note.shape[:2]
    assert note.dtype == np.uint8 and note.shape[2] == 4
    assert 150 < width < 600 and 30 < height < 120
    assert note[0, 0, 3] == 0 and note[-1, -1, 3] == 0              # rounded corners
    box = note[height // 2, 2]                                      # the box, without text
    assert box[3] == pytest.approx(255 * plotting.NOTE_BOX_ALPHA, abs=1)
    assert box[:3].min() > 240 and (note[..., :3].max(axis=2) < 64).any()  # black text on white
    dark = plotting.note_picture(u"Region changed", u"Analyze again to show updated results",
                                 scheme="dark")
    assert dark.shape == note.shape and dark[height // 2, 2, 3] == box[3]
    assert dark[height // 2, 2, :3].max() < 80                      # a dark box
    assert (dark[..., :3].min(axis=2) > 192).any()                  # light text on it
    assert (plotting.note_picture(u"Region changed", scheme="light") ==
            plotting.note_picture(u"Region changed")).all()         # None: the default scheme
    title = plotting.note_picture(u"Region changed")
    assert title.shape[0] < height and title.shape[1] < width
    # Sizes in points: twice the resolution, twice the pixels (Matplotlib 3.11
    # spaces the letters a little differently at each resolution).
    double = plotting.note_picture(u"Region changed", dpi=200.0)
    assert double.shape[:2] == pytest.approx((2 * title.shape[0], 2 * title.shape[1]), abs=3, rel=0.03)
    plotting.use_font(u"DejaVu Serif")
    try:
        serif = plotting.note_picture(u"Region changed")
    finally:
        plotting.use_font(None)
    assert serif.shape != title.shape or (serif != title).any()


def test_text_sizes_do_not_follow_matplotlib_defaults():
    """Every text of the result figure and of a note has a size of its own
    (the program lays the figure out for them): a different default size in
    Matplotlib's settings changes nothing, also on a zoomed-in logarithmic
    axis (minor tick labels) and a linear one far zoomed in (offset text)."""
    import matplotlib
    from matplotlib.text import Text

    image = synthetic.ring_texture((300, 420), 0.08, 0.008, seed=10)
    result = spectrum.analyze(image, 2.0)

    def sizes():
        found = {}
        for scale in ("log-log", "linear-linear"):
            figure = plotting.result_figure(result, title="test image", scale=scale)
            FigureCanvasAgg(figure)
            spectrum_axes, profile_axes = figure.nanoperiod_axes
            if scale == "log-log":
                profile_axes.set_xlim(0.03, 0.05)       # less than a decade: minor labels
            else:
                profile_axes.set_xlim(0.04, 0.040001)   # an offset text
            figure.canvas.draw()
            minor = [tick.label1 for tick in profile_axes.xaxis.get_minor_ticks()]
            offset = profile_axes.xaxis.get_offset_text()
            for text in figure.findobj(Text):
                if text.get_visible() and text.get_text().strip() and                         text.get_window_extent().width > 0:
                    kind = "minor" if text in minor else "offset" if text is offset else "text"
                    found[(scale, kind, text.get_text())] = text.get_fontsize()
        found["note"] = plotting.note_picture(u"Region changed", u"Analyze again").shape
        return found

    plain = sizes()
    with matplotlib.rc_context({"font.size": 30, "xtick.labelsize": 30, "ytick.labelsize": 30,
                                "axes.labelsize": 30, "axes.titlesize": 30,
                                "legend.fontsize": 30}):
        large = sizes()
    assert large == plain
    assert set(plain[key] for key in plain if key != "note") <= {9.0, 10.0, 11.0}
    kinds = set(key[:2] for key in plain if key != "note")
    assert ("log-log", "minor") in kinds and ("linear-linear", "offset") in kinds


def two_rings(shape=(600, 800)):
    """A texture with a strong ring at 0.06 cycles/px and a weaker one at 0.13."""
    return synthetic.ring_texture(shape, 0.06, 0.006, seed=3) + synthetic.ring_texture(
        shape, 0.13, 0.008, seed=4, contrast=12.0, mean=0.0, noise_sigma=0.0)


def test_another_peak_can_be_fitted(tmp_path):
    """with_peak fits another peak in place of the primary one; the choice
    stays through the other ways of deriving a result, and the notes, the
    corrections and the table say which peak it is."""
    result = spectrum.analyze(two_rings(), 2.0)
    assert len(result.peaks) == 2 and result.selected == result.primary == 0
    assert not result.other_peak and result.fitted_peak is result.peak
    assert result.with_peak(0) is result
    with pytest.raises(ValueError):
        result.with_peak(2)
    other = result.with_peak(1)
    assert other.selected == 1 and other.other_peak and other.primary == 0
    assert other.fitted_peak is other.peaks[1] and other.peak is result.peak
    assert other.fit.center == pytest.approx(0.13, rel=0.03)
    assert other.profile is result.profile and other.view is result.view    # inside the view
    assert other.notes[-1] == u"The primary peak (\u25bd) is at spacing %s nm." % units.format_number(
        2.0 / result.peak.frequency, 4)
    assert result.notes[-1].startswith(u"1 further peak (\u25bc) at spacing ")
    # The floor in percent of the peak that is fitted.
    floor = other.corrections()[1]
    assert floor.endswith(u"%s%% of the peak)" % units.format_number(
        100.0 * other.noise_floor / other.peaks[1].height, 2))
    # Kept through another weighting, the subtraction and the pixel size.
    for derived in (other.reweighted(2), other.with_subtraction(False),
                    other.with_pixel_size(None), other.reweighted(1).with_subtraction(False)):
        assert derived.selected == 1 and derived.fit.center == pytest.approx(0.13, rel=0.05)
    assert other.with_peak(0).fit.center == result.fit.center
    # A peak whose circle would lie outside the view widens it.
    narrow = result._replace(view=spectrum._central_view(result.spectrum, 800, 0.08))
    if result.noise_floor is not None:
        spectrum._less_floor(narrow.view, result.frequency, result.floor_values,
                             result.ring_step, result.shape)
    wider = narrow.with_peak(1)
    rows, cols = wider.view.shape
    assert min(rows // 2 * wider.view_step[0], cols // 2 * wider.view_step[1]) \
        >= 1.25 * wider.fit.center - 0.01
    assert wider.view[rows // 2, cols // 2 + 3] == pytest.approx(
        result.view[result.view.shape[0] // 2, result.view.shape[1] // 2 + 3])
    # The table says so.
    path = str(tmp_path / "other.csv")
    spectrum.write_table(other, path)
    head = [line[2:] for line in open(path, encoding="ascii") if line.startswith("# ")]
    assert "Note: The primary peak is at spacing %s nm.\n" % units.format_number(
        2.0 / result.peak.frequency, 4) in head                      # (no marks in a file)
    assert any(line.startswith("Peak fitted: a selected one in place of the primary peak (at k = ")
               for line in head)
    spectrum.write_table(result, path)
    head = [line[2:] for line in open(path, encoding="ascii") if line.startswith("# ")]
    assert "Peak fitted: the primary peak\n" in head
    for chosen, primary in ((result, True), (other, False)):
        spectrum.write_spectrum(chosen, str(tmp_path / "other.npz"))
        with np.load(str(tmp_path / "other.npz")) as saved:
            assert bool(saved["is_primary"]) is primary
            assert float(saved["k0"]) == chosen.fit.center


def test_selected_peak_not_fitted_says_so():
    result = spectrum.analyze(two_rings(), 2.0)
    peaks = result.peaks
    notes = spectrum._unfitted_notes(peaks, 1, ("nm", 2.0), 0)
    assert notes[0] == u"The selected peak (\u25bc) at spacing %s nm could not be fitted." % \
        units.format_number(2.0 / peaks[1].frequency, 4)
    assert notes[1] == u"The primary peak (\u25bd) is at spacing %s nm." % \
        units.format_number(2.0 / peaks[0].frequency, 4)
    assert spectrum._unfitted_notes(peaks, 0, ("nm", 2.0))[0].startswith(u"The primary peak (\u25bc) at spacing ")


def test_slow_fft_warnings():
    """No warning with scipy.fft; without it, one (one core, double
    precision), and another if NumPy's transforms are FFTPACK's."""
    from compat import slow_fft_warnings
    assert slow_fft_warnings(scipy_fft=True, numpy_pocketfft=False) == []
    old_scipy = slow_fft_warnings(scipy_fft=False, numpy_pocketfft=True)
    assert len(old_scipy) == 1 and "SciPy" in old_scipy[0]
    both = slow_fft_warnings(scipy_fft=False, numpy_pocketfft=False)
    assert len(both) == 2 and "NumPy" in both[1]
    for warning in both:
        assert warning[0].isupper() and warning.endswith(".") and " %" not in warning


def test_transforms_on_all_cores_give_the_same_numbers():
    """With scipy.fft the transforms use all processor cores: the same
    numbers as on one, in single precision."""
    import compat
    if not compat.SCIPY_FFT:
        pytest.skip("no scipy.fft here")
    data = np.random.RandomState(3).standard_normal((300, 257)).astype(np.float32)
    many = compat.rfft2(data)
    assert many.dtype == np.complex64
    assert np.array_equal(many, compat.fft.rfft2(data, workers=1))
    assert np.array_equal(compat.irfft2(many, s=data.shape),
                          compat.fft.irfft2(many, s=data.shape, workers=1))
    assert np.array_equal(compat.dct2(data), compat.fft.dctn(data, type=2, norm="ortho", workers=1))
