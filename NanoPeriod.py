#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NanoPeriod: characteristic spacing of SEM micrographs from their Fourier transform.

Usage::

    python NanoPeriod.py [image]                  start the program (optionally with an image)
    python NanoPeriod.py --no-gui image [image..] analyse whole micrographs and print the results

``--ui-mode light|dark`` fixes the mode of the windows (by default they
follow the system).

``--weighting N``, ``--paracrystal``, ``--logscale xy|y|none``, ``--plot-mode light|dark``,
``--colormap NAME``, ``--pixel``, ``--no-grid``, ``--no-legend`` and
``--font NAME`` make the choices of the menus of the result window; they apply
to ``--no-gui`` (and its ``--figure``) as well.

Install: ``python -m pip install -r requirements.txt`` plus one Qt binding
(PyQt6 recommended).

What happens to an image
------------------------
1. The pixel size is read from the Zeiss metadata, or else from the scale bar,
   or else has to be given with ``--pixel-size``.
2. The annotation panel (footer, header, ...) is found and cropped away, and
   the remaining micrograph is shown in grey levels.
3. A region is selected: drag for a rectangle, drag a corner or a side to
   resize it; Shift makes it a square while drawing or dragging a corner, and
   Shift+drag on a side rotates it.
4. *Analyze* Fourier-transforms the region, averages the power spectrum over
   rings of constant spatial frequency, fits a Gaussian to the primary peak
   and reports the spacing and its standard deviation.

The modules
-----------
Numerical core (no GUI imports):

=================  ==========================================================
``sem_image``      loading a micrograph (palette/grey/RGB) from disk
``metadata``       pixel size from Zeiss SmartSEM TIFF tags
``databar``        locating the annotation panel and choosing the image area
``scalebar``       measuring the scale bar and reading its label
``glyphs``         the small built-in text reader used for the label
``calibration``    deciding which pixel size to use, and why
``display``        automatic brightness/contrast for viewing
``roi``            the rotatable region of interest and its mouse logic
``ruler``          the measuring line (distance and angle) and its mouse logic
``spectrum``       FFT, azimuthal average, peak search and Gaussian fit
``plotting``       the result figure (Matplotlib, backend independent)
``geometry``       rectangles and the coordinate convention
``units``          parsing and formatting of lengths
``compat``         shims for old Python/package versions
=================  ==========================================================

User interface:

===================  ========================================================
``gui_base``         the contract between program logic and a GUI toolkit
``gui_controller``   what the program does (toolkit-neutral)
``gui_image_panel``  image display and region editing (pure Matplotlib)
``gui_result_panel`` result figure: hiding/showing the fit (pure Matplotlib)
``gui_qt``           the Qt backend; ``gui_qt_compat`` hides binding differences
===================  ========================================================
"""

from __future__ import print_function

import argparse
import os
import sys

__version__ = "0.1.0"


def _pixel_size(text):
    """Parse ``--pixel-size``: ``"1.86 nm"``, ``"0.5 um"`` or a plain number of nm."""
    import units
    value = units.parse_length(text)
    if value is None:
        try:
            value = float(text.replace(",", "."))
        except ValueError:
            value = None
    if value is None or not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError(
            "expected a positive length per pixel such as '1.86 nm' or '0.5 um', got %r" % text)
    return value


#: ``--logscale`` -> name of the scale in ``plotting.SCALES`` (power-frequency).
LOGSCALES = {"xy": "log-log", "y": "log-linear", "none": "linear-linear"}


def _colormap(name):
    """The colour map asked for with ``--colormap``, or ``"Default"`` (with a
    remark) if there is no such colour map.  Upper and lower case matter:
    ``Viridis`` is the preset, which follows the plot mode, ``viridis``
    Matplotlib's colour map as it is."""
    import plotting
    if plotting.colormap_exists(name):
        return name
    print(u"Unknown color map %r; using Default." % (name,), file=sys.stderr)
    return plotting.DEFAULT_COLORMAP


def _font(name):
    """The font family asked for with ``--font`` as Matplotlib spells it, or
    ``None`` (the default, with a remark) if it does not know such a font.
    Upper and lower case do not matter."""
    if not name:
        return None
    import plotting
    known = dict((family.lower(), family) for family in plotting.font_families())
    family = known.get(name.strip().lower())
    if family is None:
        print(u"Unknown font %r; using the default." % (name,), file=sys.stderr)
    return family


def build_parser():
    parser = argparse.ArgumentParser(
        prog="NanoPeriod", description=__doc__.strip().splitlines()[0])
    parser.add_argument("images", nargs="*", metavar="image",
                        help="micrograph to open (TIFF, PNG, ...); several with --no-gui")
    parser.add_argument("--gui", default="auto", metavar="NAME",
                        help="GUI toolkit: auto (default) or qt")
    parser.add_argument("--pixel-size", type=_pixel_size, metavar="LENGTH",
                        help="pixel size, e.g. '1.86 nm'; overrides metadata and scalebar")
    parser.add_argument("--no-gui", action="store_true",
                        help="analyze the whole micrograph of each image and print the result")
    parser.add_argument("--figure", metavar="FILE",
                        help="with --no-gui and one image: save the result figure")
    parser.add_argument("--weighting", type=int, choices=(0, 1, 2, 3), default=1, metavar="N",
                        help="fit the peak to k^N I(k), N = 0, 1 (default), 2 or 3 "
                             "(menu Fitting of the result window)")
    parser.add_argument("--paracrystal", action="store_true",
                        help="fit Hosemann's paracrystal model to the peak instead of a Gaussian "
                             "(menu Fitting of the result window)")
    parser.add_argument("--filter", action="store_true",
                        help="flat-field the region with a Gaussian high-pass filter before "
                             "the FFT (switches on High-pass filter in the menu Processing)")
    parser.add_argument("--no-subtraction", action="store_true",
                        help="do not subtract the noise floor from the spectrum (switches off "
                             "Spectral subtraction in the menu Processing)")
    parser.add_argument("--no-processed", action="store_true",
                        help="do not show the processed image within the analyzed region in "
                             "the main window (switches off Show processed in the menu "
                             "Processing; no effect with --no-gui)")
    parser.add_argument("--logscale", choices=sorted(LOGSCALES), default="y",
                        help="logarithmic axes of the profile: xy (frequency and power), "
                             "y (power only, the default) or none (menu Scale)")
    parser.add_argument("--ui-mode", choices=("light", "dark"), metavar="light|dark",
                        help="draw the windows light or dark; by default as the system is set "
                             "up (with Qt 6 also following a change while the program runs)")
    parser.add_argument("--plot-mode", choices=("light", "dark"), metavar="light|dark",
                        help="color scheme of the plots: light or dark (Light and Dark in "
                             "the menu Theme); by default as the windows are drawn, "
                             "following a change of their mode (light with --no-gui)")
    parser.add_argument("--colormap", default="Default", metavar="NAME",
                        help="colors of the 2-D spectrum, case-sensitive: a preset, which "
                             "follows the plot mode (Default, the default; Grayscale, "
                             "Viridis, Inferno), or a color map as it is: default, "
                             "default_dark (and their _r), grayscale, or the name of any "
                             "Matplotlib color map (viridis, "
                             "inferno_r, ...); an unknown name falls back to Default "
                             "(menu Theme)")
    parser.add_argument("--pixel", action="store_true",
                        help="give the result and the sizes in the main window in pixels "
                             "even if the pixel size is known (switches off Physical unit in "
                             "the menu Scale and in the main window); an image then never "
                             "opens the calibration dialog by itself")
    parser.add_argument("--no-grid", action="store_true",
                        help="no grid lines in the profile (switches off Show grid in the "
                             "menu Graph)")
    parser.add_argument("--no-legend", action="store_true",
                        help="no legends in the plots (switches off Show legend in the menu "
                             "Graph)")
    parser.add_argument("--font", metavar="NAME",
                        help="font family of all text in the plots, e.g. 'Arial'; an unknown "
                             "name falls back to the default (Font... in the menu Graph)")
    parser.add_argument("--analyze", action="store_true",
                        help="run the analysis as soon as the image is loaded")
    parser.add_argument("--snapshot", metavar="FILE",
                        help="save pictures of the windows to FILE (and FILE_result) and quit; "
                             "for checking the interface without a screen")
    parser.add_argument("--quit-after", type=float, metavar="SECONDS",
                        help="close the program automatically after this time")
    parser.add_argument("--version", action="version", version="NanoPeriod " + __version__)
    return parser


def run_batch(arguments):
    """``--no-gui``: analyse whole micrographs and print one block per image."""
    import calibration
    import databar
    import spectrum
    from sem_image import ImageLoadError, SEMImage

    failures = 0
    for path in arguments.images:
        try:
            image = SEMImage.load(path)
            layout = databar.analyze_layout(image.codes, image.gray, image.max_level)
            kept = layout.content
            scale = calibration.calibrate(image, layout, arguments.pixel_size)
            result = spectrum.analyze(image.gray[kept.slices], scale.nm_per_pixel,
                                      arguments.weighting, filtered=arguments.filter,
                                      subtracted=not arguments.no_subtraction,
                                      model="paracrystal" if arguments.paracrystal else "gaussian")
        except (ImageLoadError, spectrum.AnalysisError, ValueError, OSError) as error:
            print(u"%s: FAILED: %s" % (os.path.basename(path), error))
            failures += 1
            continue
        if arguments.pixel:
            result = result.with_pixel_size(None)
        if result.has_fit:
            print(u"%s: %s" % (image.name, result.summary()))
        else:
            # A failure, as before; the figure (spectrum and profile) still follows.
            print(u"%s: FAILED: %s" % (image.name, result.problem))
            failures += 1
        removed = (u"; removed %s" % layout.describe()) if layout.has_panel else u""
        print(u"    Image: %d x %d px (%d x %d px retained)%s" % (
            image.width, image.height, kept.width, kept.height, removed))
        print(u"    Pixel size: %s" % scale.describe())
        for title, note in scale.notes:
            print(u"    Note: %s" % (note if title == calibration.NOTE else u"%s %s" % (title, note)))
        filtered, noise = result.corrections()
        print(u"    Field: %s" % filtered)
        print(u"    Noise: %s" % noise)
        for note in result.plain_notes:
            print(u"    Note: %s" % note)
        if arguments.figure:
            import plotting
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            plotting.use_font(_font(arguments.font))
            figure = plotting.result_figure(result, title=image.name,
                                            scale=LOGSCALES[arguments.logscale],
                                            colormap=_colormap(arguments.colormap),
                                            grid=not arguments.no_grid,
                                            legend=not arguments.no_legend,
                                            scheme=arguments.plot_mode or "light")
            FigureCanvasAgg(figure)
            figure.savefig(arguments.figure, dpi=150)
            print(u"    Figure: %s" % arguments.figure)
    return 1 if failures else 0


def run_gui(arguments):
    """Start the graphical program."""
    from gui_base import BackendUnavailable, load_backend
    from gui_controller import Controller

    try:
        backend = load_backend(arguments.gui, ui_mode=arguments.ui_mode)
    except BackendUnavailable as error:
        print(error, file=sys.stderr)
        return 1
    # Before the controller exists: the plots start in the scheme of the UI mode.
    problem = backend.set_ui_mode(arguments.ui_mode)
    if problem:
        print(u"--ui-mode %s: %s; ignored." % (arguments.ui_mode, problem), file=sys.stderr)
    controller = Controller(backend, arguments.pixel_size)
    # The choices of the menus of the result window, to begin with.
    controller.set_flat_field(arguments.filter)
    controller.set_spectral_subtraction(not arguments.no_subtraction)
    controller.set_show_processed(not arguments.no_processed)
    controller.set_weighting(arguments.weighting)
    controller.set_fit_model("paracrystal" if arguments.paracrystal else "gaussian")
    controller.set_profile_scale(LOGSCALES[arguments.logscale])
    if arguments.plot_mode:                 # else as the system is set up
        controller.set_result_scheme(arguments.plot_mode)
    controller.set_colormap(_colormap(arguments.colormap))
    controller.set_result_physical_unit(not arguments.pixel)
    controller.set_physical_unit(not arguments.pixel)
    controller.set_show_grid(not arguments.no_grid)
    # (Set directly: switching the legends off by the menu comes with a
    # warning, which has no place at the start of the program.)
    controller.show_legend = not arguments.no_legend
    controller.set_font(_font(arguments.font))
    controller.view.show()

    def take_snapshot():
        backend.process_events()
        for written in controller.view.snapshot(arguments.snapshot):
            print("snapshot: %s" % written)
        backend.quit()

    def start():
        loaded = bool(arguments.images) and controller.open_image(arguments.images[0])
        if loaded and arguments.analyze:
            controller.analyze()
        if arguments.snapshot:
            # Give the windows a moment to lay themselves out and draw.
            backend.call_later(400, take_snapshot)

    backend.call_later(0, start)
    if arguments.quit_after is not None:
        backend.call_later(max(0.0, arguments.quit_after) * 1000.0, backend.quit)
    return backend.run()


def main(argv=None):
    parser = build_parser()
    arguments = parser.parse_args(argv)
    from compat import slow_fft_warnings
    for warning in slow_fft_warnings():
        print(u"Warning: %s" % warning, file=sys.stderr)
    if arguments.no_gui:
        if not arguments.images:
            parser.error("--no-gui needs at least one image")
        if arguments.figure and len(arguments.images) != 1:
            parser.error("--figure needs exactly one image")
        return run_batch(arguments)
    if len(arguments.images) > 1:
        parser.error("the graphical program opens one image at a time")
    return run_gui(arguments)


if __name__ == "__main__":
    sys.exit(main())
