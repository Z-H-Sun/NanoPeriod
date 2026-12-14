# -*- coding: utf-8 -*-
"""Fourier analysis on textures whose spectrum is known by construction."""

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
        assert "1/k = %s" % ("%.4g" % result.spacing)[:4] in text and unit in text
        assert axes[0].format_coord(0.0, 0.0).startswith("k = (0, 0) %s" % unit)


def test_real_sample_spacing(sample):
    """Regression values for the sample micrographs (whole micrograph)."""
    import databar
    from sem_image import SEMImage
    path, nm_per_pixel = sample[0], sample[1]
    expected = {"IrPS-40-1001.tif": (30.07, 6.17), "Pt100PS25-1-75-c40o30-2.tif": (55.73, 11.06),
                "Pt100PS25-1-75-c40o30-1.tif": (59.17, 14.93),
                "69oldthin-5.tif": (17.53, 0.16)}.get(path.replace("\\", "/").split("/")[-1])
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
    assert result.notes[0] == (u"A peak was found at spacing %s nm, but it could not be "
                               u"fitted." % units.format_number(2.0 * spacing, 4))
    assert result.with_pixel_size(None).notes[0].endswith(
        u"%s px, but it could not be fitted." % units.format_number(spacing, 4))
    # ... and that a larger region would not help: it is at the Nyquist limit.
    assert len(result.notes) == 2
    assert result.notes[1].startswith(u"The peak lies close to the Nyquist limit (a spacing "
                                      u"of %s px;" % units.format_number(spacing, 3))
    # With further peaks, the note names the primary one and the others.
    peaks = [spectrum.Peak(10, 0.1, 1.0, 1.0, 2.0), spectrum.Peak(40, 0.4, 1.0, 1.0, 2.0)]
    notes = spectrum._unfitted_notes(peaks, 1, None)
    assert notes[0] == (u"The primary peak, at spacing 2.5 px, could not be fitted; 1 further "
                        u"peak at spacing 10 px.")
    assert len(notes) == 2 and "Nyquist" in notes[1]                 # 2.5 px: close to it
    assert spectrum._unfitted_notes(peaks, 0, None)[1:] == []       # 10 px: not
    assert spectrum._unfitted_notes([], None, 2.0) == []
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
    assert [t.get_text() for t in axes[0].get_legend().get_texts()] == [u"Fitted peak position $k_0$"]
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
                u"Gaussian fit", u"Baseline", u"Peak $k_0$ ($\\pm\\sigma$)"]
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
    lines["baseline"][0].set_visible(False)
    plotting.adapt_layout(figure)
    legend = figure.get_axes()[1].get_legend()
    handles = legend_handles(legend)
    assert all(handle.get_visible() for handle in handles) and len(handles) == 4
    assert not lines["baseline"][0].get_visible()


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
    # Sizes in points: twice the resolution, twice the pixels.
    double = plotting.note_picture(u"Region changed", dpi=200.0)
    assert double.shape[:2] == pytest.approx((2 * title.shape[0], 2 * title.shape[1]), abs=3)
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
