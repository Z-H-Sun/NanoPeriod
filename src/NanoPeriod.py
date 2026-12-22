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


def say(text, stream=None):
    """Print a line of *text* to *stream* (standard output by default).
    The program's own texts on the console are plain ASCII; anything else
    (a file name, text from a file) that the stream's encoding cannot write
    is written as an escape such as ``\\u00e9`` instead of failing: with
    the output redirected, Windows writes in the system's code page, not in
    Unicode."""
    stream = stream if stream is not None else sys.stdout
    encoding = getattr(stream, "encoding", None) or "ascii"
    print(text.encode(encoding, "backslashreplace").decode(encoding), file=stream)


def _plain(error):
    """The message of an exception in plain ASCII where it has one."""
    return getattr(error, "plain", None) or u"%s" % (error,)


def _integers(text, count, what):
    """*count* whole numbers, separated by commas, from *text*."""
    parts = text.split(",")
    try:
        numbers = [int(part) for part in parts]
    except ValueError:
        numbers = None
    if numbers is None or len(numbers) != count:
        raise argparse.ArgumentTypeError("expected %s, got %r" % (what, text))
    return numbers


def _rect(text):
    """Parse ``--scalebar``: ``"X,Y,W,H"`` in pixels of the file."""
    from geometry import Rect
    x, y, width, height = _integers(text, 4, "X,Y,W,H in pixels")
    if x < 0 or y < 0 or width < 1 or height < 1:
        raise argparse.ArgumentTypeError("expected X,Y >= 0 and W,H >= 1, got %r" % text)
    return Rect(x, y, x + width, y + height)


def _roi(text):
    """Parse ``--roi``: ``"X,Y,W,H[,ANGLE]"`` in pixels of the file, the
    rectangle turned by ANGLE degrees (clockwise) about its center."""
    from roi import RotatedRect
    parts = text.split(",")
    angle = 0.0
    if len(parts) == 5:
        try:
            angle = float(parts.pop())
        except ValueError:
            raise argparse.ArgumentTypeError("expected an angle in degrees, got %r" % text)
    x, y, width, height = _integers(u",".join(parts), 4, "X,Y,W,H[,ANGLE]")
    if x < 0 or y < 0 or width < 1 or height < 1:
        raise argparse.ArgumentTypeError("expected X,Y >= 0 and W,H >= 1, got %r" % text)
    return RotatedRect(x + 0.5 * width, y + 0.5 * height, width, height, angle)


def _crop(text):
    """Parse ``--crop``: ``"SIDE:N"``, N rows or columns at that side."""
    import databar
    side, _, size = text.partition(":")
    side = side.strip().lower()
    try:
        size = int(size)
    except ValueError:
        size = -1
    if side not in databar.CROP_SIDES or size < 1:
        raise argparse.ArgumentTypeError("expected SIDE:N with SIDE one of %s and N >= 1, got %r"
                                         % (", ".join(databar.CROP_SIDES), text))
    return side, size


def _count(text):
    """Parse a whole number >= 0 (``--peak``)."""
    try:
        value = int(text)
    except ValueError:
        value = -1
    if value < 0:
        raise argparse.ArgumentTypeError("expected a whole number >= 0, got %r" % text)
    return value


def _positive(kind):
    def parse(text):
        try:
            value = kind(text)
        except ValueError:
            value = None
        if value is None or not value > 0:
            raise argparse.ArgumentTypeError("expected a positive number, got %r" % text)
        return value
    return parse


def _color(text):
    """Parse ``--fit-color``: anything Matplotlib takes as a color, as ``#rrggbb``."""
    from matplotlib.colors import to_hex
    try:
        return to_hex(text)
    except (ValueError, TypeError):
        raise argparse.ArgumentTypeError("expected a color such as '#3366cc' or 'tab:green', "
                                         "got %r" % text)


#: Resolution of --figure without --dpi.
FIGURE_DPI = 150
#: Extensions that save numbers rather than a picture (--save-1d, --save-2d).
DATA_EXTENSIONS = {u"Profile": (".csv", ".tsv", ".tab"), u"Spectrum": (".npz",)}
#: What each output may be saved as.
OUTPUT_EXTENSIONS = {"save_1d": (".csv", ".tsv", ".tab", ".png", ".svg"),
                     "save_2d": (".npz", ".png", ".svg"), "save_region": (".png",)}
#: How many images with a failure the line on standard error names at most.
FAILED_NAMES = 5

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
    say(u"Unknown color map %r; using Default." % (name,), sys.stderr)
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
        say(u"Unknown font %r; using the default." % (name,), sys.stderr)
    return family


def build_parser():
    parser = argparse.ArgumentParser(
        prog="NanoPeriod", description=__doc__.strip().splitlines()[0])
    parser.add_argument("--version", action="version", version="NanoPeriod " + __version__)
    parser.add_argument("images", nargs="*", metavar="image",
                        help="micrograph to open (TIF, PNG, ...); with --no-gui, multiple files "
                        u"can be specified")
    parser.add_argument("--gui", default="auto", metavar="NAME",
                        help="GUI toolkit: auto (default) or qt")
    parser.add_argument("--pixel-size", type=_pixel_size, metavar="LENGTH",
                        help="pixel size, e.g. '1.86 nm'; overrides metadata and scalebar")
    parser.add_argument("--no-gui", action="store_true",
                        help="analyze the whole micrograph of each image and print the result")
    parser.add_argument("--figure", metavar="FILE",
                        help="with --no-gui: save the whole result figure (PNG, SVG, ...); "
                             "with several images, FILE must contain %%s, the name of each "
                             "image without its extension (%%%% for a percent sign)")
    parser.add_argument("--save-1d", metavar="FILE",
                        help="with --no-gui: save the profile as a table (.csv, .tsv) or a "
                             "plot (.png, .svg); "
                             "with several images, FILE must contain %%s, the name of each "
                             "image without its extension (%%%% for a percent sign)")
    parser.add_argument("--save-2d", metavar="FILE",
                        help="with --no-gui: save the whole 2-D spectrum (.npz) or its plot "
                             "(.png, .svg); "
                             "with several images, FILE must contain %%s, the name of each "
                             "image without its extension (%%%% for a percent sign)")
    parser.add_argument("--save-region", metavar="FILE",
                        help="with --no-gui: save the analyzed region as an 8-bit PNG "
                             "picture, upright, processed if a correction was applied "
                             "(unless --no-processed); "
                             "with several images, FILE must contain %%s, the name of each "
                             "image without its extension (%%%% for a percent sign)")
    parser.add_argument("--dpi", type=_positive(float), metavar="N",
                        help="resolution of saved pictures (default 300; 150 for --figure)")
    parser.add_argument("--svg-outlines", action="store_true",
                        help="in saved SVG files, letters as shapes instead of text")
    crop = parser.add_mutually_exclusive_group()
    crop.add_argument("--crop", type=_crop, metavar="SIDE:N",
                      help="crop N rows or columns off one side of the frame (top, bottom, "
                           "left or right) as its annotation panel, instead of looking for "
                           "the panel")
    crop.add_argument("--no-crop", action="store_true",
                      help="keep the whole frame")
    parser.add_argument("--scalebar", type=_rect, metavar="X,Y,W,H",
                        help="look for the scalebar in this rectangle of the file (pixels) "
                             "instead of in the annotation panel, e.g. one drawn over the image")
    parser.add_argument("--roi", type=_roi, metavar="X,Y,W,H[,ANGLE]",
                        help="the region to analyze, in pixels of the file, turned by ANGLE "
                             "degrees (clockwise) about its center; with the GUI the region "
                             "selected at first (with --analyze, the one analyzed)")
    parser.add_argument("--peak", type=_count, default=0, metavar="N",
                        help="fit peak #N: 0 (default) is the primary peak, 1, 2, ... the "
                             "others in order of frequency; if there is none, the primary "
                             "peak will be fit instead")
    parser.add_argument("--weighting", type=int, choices=(0, 1, 2, 3), default=1, metavar="N",
                        help="fit the peak to k^N I(k), N = 0, 1 (default), 2 or 3")
    parser.add_argument("--paracrystal", action="store_true",
                        help="fit Hosemann's paracrystal model to the peak instead of a Gaussian")
    parser.add_argument("--filter", action="store_true",
                        help="flat-field the region with a Gaussian high-pass filter before "
                             "the FFT")
    parser.add_argument("--no-subtraction", action="store_true",
                        help="do not subtract the noise floor from the spectrum")
    parser.add_argument("--no-processed", action="store_true",
                        help="do not show the processed image within the analyzed region in "
                             "the main window; with --no-gui, --save-region saves the region "
                             "unprocessed")
    parser.add_argument("--no-overview", action="store_true",
                        help="do not show where a zoomed view lies in the whole micrograph at "
                             "the top left of the image in the main window (no effect with "
                             "--no-gui)")
    parser.add_argument("--logscale", choices=LOGSCALES, metavar="|".join(LOGSCALES), default="y",
                        help="logarithmic axes of the profile: xy (frequency and power), "
                             "y (power only, the default) or none (menu Scale)")
    parser.add_argument("--ui-mode", choices=("light", "dark"), metavar="light|dark",
                        help="draw the windows light or dark; by default as the system is set "
                             "up (with Qt 6 also following a change while the program runs)")
    parser.add_argument("--plot-mode", choices=("light", "dark"), metavar="light|dark",
                        help="color scheme of the plots: light or dark; by default as the windows"
                             " are drawn, following a change of their mode (light with --no-gui)")
    parser.add_argument("--colormap", default="Default", metavar="NAME",
                        help="colors of the 2-D spectrum, case-sensitive: a preset, which "
                             "follows the plot mode (Default, the default; Grayscale, "
                             "Viridis, Inferno), or a color map as it is: default, "
                             "default_dark (and their _r), grayscale, or the name of any "
                             "Matplotlib color map (viridis, "
                             "inferno_r, ...); an unknown name falls back to Default "
                             "(menu Theme)")
    parser.add_argument("--pixel", action="store_true",
                        help="show the sizes in pixels in both the main window and the results"
                             "dialog even if the pixel size is known; an image then never "
                             "opens the calibration dialog by itself")
    parser.add_argument("--no-grid", action="store_true",
                        help="no grid lines in the profile")
    parser.add_argument("--no-legend", action="store_true",
                        help="no legends in the plots")
    parser.add_argument("--full-range", action="store_true",
                        help="show the whole spectrum and profile instead of the neighborhood "
                             "of the peak")
    parser.add_argument("--fit-color", type=_color, metavar="COLOR",
                        help="color of the fitted lines, e.g. '#3366cc' or 'tab:green'")
    parser.add_argument("--font", metavar="NAME",
                        help="font family of all texts in the plots, e.g. 'Arial'; an unknown "
                             "name falls back to the default")
    parser.add_argument("--analyze", action="store_true",
                        help="run the analysis as soon as the image is loaded")
    parser.add_argument("--snapshot", metavar="FILE",
                        help="[DEBUG] save pictures of the windows to FILE (and FILE_result) "
                             "and quit; for checking the interface without a screen")
    parser.add_argument("--quit-after", type=float, metavar="SECONDS",
                        help="[DEBUG] close the program automatically after this time")
    return parser


def _fit_line(arguments):
    """The choices of the analysis, said once above the blocks of --no-gui."""
    import spectrum
    model = u"Paracrystal model" if arguments.paracrystal else u"Gaussian"
    peak = u"peak #%d" % arguments.peak if arguments.peak else u"the primary peak"
    return u"Fit: %s to %s for %s; high-pass filter %s; spectral subtraction %s" % (
        model, spectrum.FIT_CURVES[arguments.weighting], peak,
        u"on" if arguments.filter else u"off", u"off" if arguments.no_subtraction else u"on")


def _missing_peak(number, count):
    """What is said when the peak *number* asked for (--peak) is not there."""
    return u"Peak #%d was asked for, but only %d peak%s found; the primary peak is fitted." % (
        number, count, u" was" if count == 1 else u"s were")


def _output(template, image_path):
    """An output file name: ``%s`` in *template* stands for the name of the
    image without its extension, ``%%`` for a percent sign (see
    :func:`_takes_name`)."""
    name = os.path.splitext(os.path.basename(image_path))[0]
    return template % name if _takes_name(template) else template % ()


def _takes_name(template):
    """Whether the output file name *template* takes the name of the image
    (:func:`_output`).  Raises :class:`ValueError` if its ``%`` signs make
    no valid template."""
    try:
        template % ()                       # (no %s: nothing to take)
        return False
    except (TypeError, ValueError):         # something takes an argument ...
        pass
    try:
        template % u""                      # ... the name, and nothing else
        return True
    except (TypeError, ValueError):
        raise ValueError("%%s stands for the name of the image and %%%% for a percent sign; "
                         "%r has another %%" % template)


def _layout(image, arguments):
    """The layout of an image as --crop or --no-crop say, else as detected."""
    import databar
    crop = _crop_choice(arguments)
    if crop is None:
        return databar.analyze_layout(image.codes, image.gray, image.max_level)
    return databar.cropped_layout(image.codes, *crop)


def _crop_choice(arguments):
    """``(side, size)`` for :func:`databar.cropped_layout`, or None to detect."""
    if arguments.no_crop:
        return ("bottom", 0)
    return arguments.crop


def _save_figure(figure, path, dpi, outlines):
    """Save the whole result figure (--figure)."""
    import matplotlib
    with matplotlib.rc_context({"svg.fonttype": "path" if outlines else "none"}):
        figure.savefig(path, dpi=dpi)


def run_batch(arguments):
    """``--no-gui``: analyse micrographs (or the region --roi gives) and
    print one block per image, after a line with the choices of the fit.
    Failures are part of the blocks; if there were any, a line on standard
    error names the images, so that they are seen with the output redirected."""
    import calibration
    import display
    import plotting
    import roi
    import spectrum
    from sem_image import ImageLoadError, SEMImage

    plotting.use_font(_font(arguments.font))
    colormap = _colormap(arguments.colormap)
    say(_fit_line(arguments))
    failed = []                             # names of the images with a failure
    for path in arguments.images:
        say(u"")
        name = os.path.basename(path)
        try:
            image = SEMImage.load(path)
            layout = _layout(image, arguments)
            kept = layout.content
            scale = calibration.calibrate(image, layout, arguments.pixel_size, arguments.scalebar)
            micrograph = image.gray[kept.slices]
            region = turned = None
            pixels = micrograph
            if arguments.roi is not None:
                given = arguments.roi
                region = roi.RotatedRect(given.cx - kept.x0, given.cy - kept.y0, given.width,
                                         given.height, given.angle)
                if not region.inside(micrograph.shape):
                    raise ValueError(u"The region given with --roi reaches outside the "
                                     u"micrograph (%d x %d px from (%d,%d) of the file)."
                                     % (kept.width, kept.height, kept.x0, kept.y0))
                pixels = roi.extract(micrograph, region)
                # A turned region is resampled (see Controller.analyze).
                turned = region.angle if region.normalized().quarter_turns is None else None
            result = spectrum.analyze(pixels, scale.nm_per_pixel, arguments.weighting, turned,
                                      filtered=arguments.filter,
                                      subtracted=not arguments.no_subtraction,
                                      model="paracrystal" if arguments.paracrystal else "gaussian")
        except (ImageLoadError, spectrum.AnalysisError, ValueError, OSError) as error:
            say(u"%s: FAILED: %s" % (name, _plain(error)))
            failed.append(name)
            continue
        missing = None
        if arguments.peak and result.primary is not None:
            index = result.peak_index(arguments.peak)
            if index is None:
                missing = _missing_peak(arguments.peak, len(result.peaks))
            else:
                result = result.with_peak(index)
        if arguments.pixel:
            result = result.with_pixel_size(None)
        if result.has_fit:
            say(u"%s: %s" % (image.name, result.summary(ascii=True)))
        else:
            # A failure, as before; the files (spectrum and profile) still follow.
            say(u"%s: FAILED: %s" % (image.name, result.problem))
            failed.append(name)
        removed = (u"; removed %s" % layout.describe(ascii=True)) if layout.has_panel else u""
        say(u"    Image: %d x %d px (%d x %d px retained)%s" % (
            image.width, image.height, kept.width, kept.height, removed))
        if arguments.roi is not None:
            given = arguments.roi
            turn = u", turned by %+.1f deg" % given.angle if given.angle else u""
            say(u"    Region: %d x %d px at (%d,%d) of the file%s" % (
                round(given.width), round(given.height), round(given.cx - 0.5 * given.width),
                round(given.cy - 0.5 * given.height), turn))
        say(u"    Pixel size: %s" % scale.describe(ascii=True))
        for title, note in scale.ascii_notes:
            say(u"    Note: %s" % (note if title == calibration.NOTE else u"%s %s" % (title, note)))
        filtered, noise = result.corrections(ascii=True)
        say(u"    Field: %s" % filtered)
        say(u"    Noise: %s" % noise)
        if missing:
            say(u"    Note: %s" % missing)
        for note in result.plain_notes:
            say(u"    Note: %s" % note)

        figure = []                         # made once, if a picture of it is wanted

        def result_figure():
            if not figure:
                figure.append(plotting.result_figure(
                    result, title=image.name, scale=LOGSCALES[arguments.logscale],
                    colormap=colormap, fit_color=arguments.fit_color or plotting.SERIES_FIT,
                    grid=not arguments.no_grid,
                    legend=not arguments.no_legend, full_range=arguments.full_range,
                    scheme=arguments.plot_mode or "light"))
            return figure[0]

        outputs = []
        if arguments.figure:
            outputs.append((u"Figure", arguments.figure))
        if arguments.save_1d:
            outputs.append((u"Profile", arguments.save_1d))
        if arguments.save_2d:
            outputs.append((u"Spectrum", arguments.save_2d))
        if arguments.save_region:
            outputs.append((u"Region picture", arguments.save_region))
        for what, template in outputs:
            target = _output(template, path)
            extension = os.path.splitext(target)[1].lower()
            extra = u""
            try:
                if what == u"Figure":
                    _save_figure(result_figure(), target, arguments.dpi or FIGURE_DPI,
                                 arguments.svg_outlines)
                elif what == u"Region picture":
                    flat_field, noise_floor = (result.flat_field is not None,
                                               result.noise_floor is not None)
                    done = [name for name, applied in ((u"high-pass filter", flat_field),
                                                       (u"spectral subtraction", noise_floor))
                            if applied]
                    if done and not arguments.no_processed:
                        picture = spectrum.corrected_picture(pixels, result)
                        extra = u" (processed: %s)" % u"; ".join(done)
                    else:
                        picture = display.apply_limits(
                            pixels, *display.native_limits(image.max_level))
                        extra = u" (unprocessed)"
                    _save_picture(picture, target)
                elif extension in DATA_EXTENSIONS[what]:
                    if what == u"Profile":
                        spectrum.write_table(result, target,
                                             u"\t" if extension in (".tsv", ".tab") else u",",
                                             title=os.path.abspath(path))
                    else:
                        spectrum.write_spectrum(result, target)
                else:
                    plotting.save_plot(result_figure(),
                                       "profile" if what == u"Profile" else "spectrum", target,
                                       arguments.dpi, arguments.svg_outlines)
            except (ValueError, OSError) as error:
                say(u"    %s: FAILED: %s" % (what, _plain(error)))
                if name not in failed[-1:]:
                    failed.append(name)
                continue
            say(u"    %s: %s%s" % (what, target, extra))
    if not failed:
        return 0
    names = u", ".join(failed[:FAILED_NAMES]) + (u", ..." if len(failed) > FAILED_NAMES else u"")
    count = len(arguments.images)
    say(u"%d of %d image%s failed (%s); see the messages in the standard output."
        % (len(failed), count, u"" if count == 1 else u"s", names), sys.stderr)
    return 1


def _save_picture(picture, path):
    """Save an 8-bit gray picture as a PNG file."""
    import numpy as np
    from PIL import Image
    Image.fromarray(np.ascontiguousarray(picture)).save(path, format="PNG")


def run_gui(arguments):
    """Start the graphical program."""
    from gui_base import BackendUnavailable, load_backend
    from gui_controller import Controller

    try:
        backend = load_backend(arguments.gui, ui_mode=arguments.ui_mode)
    except BackendUnavailable as error:
        say(u"%s" % (error,), sys.stderr)
        return 1
    # Before the controller exists: the plots start in the scheme of the UI mode.
    problem = backend.set_ui_mode(arguments.ui_mode)
    if problem:
        say(u"--ui-mode %s: %s; ignored." % (arguments.ui_mode, problem), sys.stderr)
    controller = Controller(backend, arguments.pixel_size)
    controller.crop = _crop_choice(arguments)
    controller.scalebar_region = arguments.scalebar
    # The choices of the menus of the result window, to begin with.
    controller.set_flat_field(arguments.filter)
    controller.set_spectral_subtraction(not arguments.no_subtraction)
    controller.set_show_processed(not arguments.no_processed)
    controller.set_overview(not arguments.no_overview)
    controller.set_weighting(arguments.weighting)
    controller.set_fit_model("paracrystal" if arguments.paracrystal else "gaussian")
    controller.set_profile_scale(LOGSCALES[arguments.logscale])
    if arguments.plot_mode:                 # else as the system is set up
        controller.set_result_scheme(arguments.plot_mode)
    controller.set_colormap(_colormap(arguments.colormap))
    controller.set_result_physical_unit(not arguments.pixel)
    controller.set_physical_unit(not arguments.pixel)
    controller.set_show_grid(not arguments.no_grid)
    controller.set_full_range(arguments.full_range)
    if arguments.fit_color:
        controller.set_fit_color(arguments.fit_color)
    # (Set directly: switching the legends off by the menu comes with a
    # warning, which has no place at the start of the program.)
    controller.show_legend = not arguments.no_legend
    controller.set_font(_font(arguments.font))
    controller.view.show()

    def take_snapshot():
        backend.process_events()
        for written in controller.view.snapshot(arguments.snapshot):
            say(u"snapshot: %s" % written)
        backend.quit()

    def start():
        loaded = bool(arguments.images) and controller.open_image(arguments.images[0])
        if loaded and arguments.roi is not None and not controller.select_region(arguments.roi):
            say(u"--roi: the region reaches outside the micrograph; ignored.", sys.stderr)
        if loaded and arguments.analyze and controller.analyze() is not None \
                and arguments.peak and controller.result.primary is not None:
            index = controller.result.peak_index(arguments.peak)
            if index is None:
                controller.say(_missing_peak(arguments.peak, len(controller.result.peaks)))
            else:
                controller.choose_peak(index)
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
        say(u"Warning: %s" % warning, sys.stderr)
    outputs = [(option, getattr(arguments, option)) for option in
               ("figure", "save_1d", "save_2d", "save_region") if getattr(arguments, option)]
    for option, path in outputs:
        flag = "--" + option.replace("_", "-")
        if not arguments.no_gui:
            parser.error("%s needs --no-gui" % flag)
        try:
            named = _takes_name(path)
        except ValueError as error:
            parser.error("%s: %s" % (flag, error))
        if len(arguments.images) > 1 and not named:
            parser.error("%s: with several images the file name must contain %%s (the name of "
                         "each image), or every image would overwrite the file" % flag)
        if option in OUTPUT_EXTENSIONS and \
                os.path.splitext(path)[1].lower() not in OUTPUT_EXTENSIONS[option]:
            parser.error("%s: the file must end in %s" % (flag, ", ".join(OUTPUT_EXTENSIONS[option])))
    if arguments.no_gui:
        if not arguments.images:
            parser.error("--no-gui needs at least one image")
        return run_batch(arguments)
    if len(arguments.images) > 1:
        parser.error("the graphical program opens one image at a time")
    return run_gui(arguments)


if __name__ == "__main__":
    sys.exit(main())
