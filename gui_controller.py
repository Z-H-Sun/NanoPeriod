# -*- coding: utf-8 -*-
"""What the program does, independent of the GUI toolkit.

The :class:`Controller` holds the state of a session (the loaded image, where
its annotation panel is, the pixel size, the region of interest, the latest
result) and implements the user's actions: open an image, toggle automatic
contrast, reset the region, analyse.  It talks to the screen only through a
:class:`gui_base.View` and to the image area through
:class:`gui_image_panel.ImagePanel`, so it works unchanged with any backend
and can be driven from tests without a mouse.

Flow of ``open_image``::

    SEMImage.load          read the file (palette -> grey levels)
    databar.analyze_layout find the annotation panel, choose the micrograph area
    calibration.calibrate  pixel size: metadata, else scale bar, else none
    ImagePanel.show_image  display the cropped micrograph, select all of it

The first three run in a thread of their own; if they take long, the canvas
says so meanwhile (``Controller._load``).

Viewport
--------
What the image area shows is the *viewport*: the whole micrograph at first,
or, after a double click on the outline of the region, that region alone,
upright and as large as the window allows.  Everything works the same in a
zoomed view, including zooming in further; a double click elsewhere returns
to the whole micrograph, with the former viewport selected.  The mouse wheel
enlarges and reduces the view step by step around the pointer.  The viewport is
remembered as a rectangle in micrograph coordinates, and regions drawn in a
zoomed view are converted to those coordinates before pixels are cut out, so
the data are never resampled more than once.

Flow of ``analyze``::

    roi.extract            the region as an upright array (rotation undone)
    spectrum.analyze       FFT, azimuthal average, peak search, Gaussian fit
    ResultPanel.draw       redraws the figure of the result window (plotting.draw_result)

Options of the result
---------------------
Three choices are made in the menus of the result window and kept for the
session: the *weighting* ``n`` of the curve ``k**n I(k)`` the Gaussian is
fitted to (menu "Fitting"), the axis *scales* of the profile, and the
*colour map* of the spectrum.  Changing the weighting redoes the fit of the
result on display (``SpectrumResult.reweighted``; the Fourier transform is
not repeated) and therefore changes the numbers; the other two only redraw
the figure, as does the colour of what the fit drew ("Fitted Line..." in the
menu "Theme", where the colour maps are).  A fourth, independent option at the end of the "Scale" menu,
"Physical unit", presents the result in nm (or whatever fits) or in pixels,
like the checkbox of the main window does for the sizes there.

The peak that is fitted
-----------------------
The fit is made to the primary peak of the profile, unless the user clicks
the marker of another peak in the result window (:meth:`Controller.choose_peak`);
a click on the marker of the primary peak goes back to it.  The choice is
kept for the region, by ring number, through another weighting and the
"Processing" menu (if the peaks found with the other filter setting do not
include that ring, the primary peak is fitted, until they do); a new
analysis starts with the primary peak again.  Fits take milliseconds, so
they are simply made again whenever they are needed.
"""

import contextlib
import functools
import os
import threading
import time

from matplotlib.colors import to_hex

import calibration
import databar
import display
import plotting
import roi
import ruler
import spectrum
import units
from gui_calibration import CalibrationEditor
from gui_image_panel import ImagePanel
from gui_result_panel import ResultPanel
from sem_image import ImageLoadError, SEMImage

__all__ = ["Controller", "HINT", "HINTS"]

#: What the canvas says while an image takes long to load (see ``_load``).
LOADING_TEXT = u"Loading micrograph..."
#: How often, in seconds, the program looks whether the loading is done.
LOADING_POLL = 0.02

#: Hints for the status line, by what is under the pointer (see
#: ``ImagePanel.on_context_changed``).  ``None`` is the pointer outside the image
#: area; it shows the same general hint as ``"image"``.
HINTS = {
    None: u"Left drag: select a region; right drag: measure a line. Wheel: zoom.",
    "image": u"Left drag: select a region; right drag: measure a line. Wheel: zoom.",
    "side": u"Drag to resize; Shift+drag to rotate; double-click to zoom in.",
    "corner": u"Drag to resize; Shift+drag for a square; double-click to zoom in.",
    "edge": u"Drag to move the region; double-click to zoom in.",
    "line_end": u"Drag to move this end; Shift+drag for horizontal or vertical.",
    "line": u"Drag to move the line; double-click to remove it.",
    # While dragging (see ImagePanel's drag_hints): what the keys do now.
    "drawing": u"Shift: a square. Ctrl: on release, snap to a size quick for FFT. Esc: cancel.",
    "resizing": u"Ctrl: on release, snap to a size quick for FFT. Esc: cancel.",
    "drawing_line": u"Shift: horizontal or vertical. Esc: cancel.",
    "dragging": u"Esc: cancel.",
}
HINT = HINTS["image"]
NO_IMAGE_HINT = u"Open a micrograph to begin."
#: The file types offered for saving a plot as a picture: description,
#: extension, and the options of ``plotting.save_plot`` they stand for.
PLOT_FORMATS = (
    (u"PNG image, 300 DPI", "png", {"dpi": 300}),
    (u"PNG image, 96 DPI", "png", {"dpi": 96}),
    (u"SVG, editable texts", "svg", {"outlines": False}),
    (u"SVG, text as outlines", "svg", {"outlines": True}),
)
#: The file types offered by "Save 2D..." and "Save 1D...": the numbers
#: first (``spectrum.write_spectrum`` and ``spectrum.write_table``), then
#: the pictures.
SAVE_FORMATS = {
    "spectrum": ((u"NumPy archive, whole spectrum", "npz", {}),) + PLOT_FORMATS,
    "profile": ((u"Comma-separated values", "csv", {}),
                (u"Tab-separated values", "tsv", {})) + PLOT_FORMATS,
}
#: The extensions of data files (the rest are pictures).
DATA_EXTENSIONS = {"spectrum": (".npz",), "profile": (".csv", ".tsv", ".tab")}
#: Shown when the legends of the result plots are switched off.
LEGEND_OFF_WARNING = (u"The legend entries are also the switches for the fitted lines: a line "
                      u"that is hidden (by a click on it) can only be shown again by a click "
                      u"on its legend entry.\n\nTo bring hidden lines back, show the legend "
                      u"again first.")
#: Shown over the plots of the result window once the main window shows
#: another image ("Image") or another region ("Region") than the analyzed
#: one: the title, and the text below it.
STALE_NOTE = (u"%s changed", u"Analyze again to show updated results")
#: Seconds a message of the status line (a result, what changed, a failure)
#: stays whatever the pointer does; after that, the pointer moving over the
#: image takes it away, and the hint for what is under it comes back.
MESSAGE_HOLD = 10.0
#: The status line after a correction of the Processing menu was switched for
#: a result whose region is no longer the one selected (with "Show
#: processed", which then shows nothing until the next analysis): what
#: changed (as STALE_NOTE), then this.
REAPPLY_NOTE = u"Analyze again to reapply the processing"
#: The same when a correction cannot be switched at all: the region of the
#: result no longer lies inside the micrograph (another crop), so the region
#: as analyzed is not at hand for the high-pass filter.
CANNOT_REAPPLY_NOTE = u"Analyze again to reapply the processing; the analyzed region is " \
    u"no longer inside the cropped image"
#: Over the result window while an analysis runs (as :data:`STALE_NOTE`).
PENDING_ANALYSIS_NOTE = (u"Pending analysis...", None)
#: Pixels (and degrees) by which a region may differ from the analyzed one
#: and still be the same: going through another view rounds a little.
REGION_TOLERANCE = 1e-6
#: Shown in the dialog that asks for the colour of the fit.
FIT_COLOR_TIP = (u"This color is used for the fitted circle, peak, and background, etc.\n"
                 u"To change other styles or other objects with more flexibility, you "
                 u"can use the \u201cEdit axis, curve and image parameters\u201d button "
                 u"in the toolbar below the plots, but changes made there will only "
                 "last until the figure\u2019s next redrawn.")
#: Shown in the read-out when there is no measuring line.
NO_LINE = u"\u2013"
#: Added to the general hint while a zoomed view is shown.
ZOOMED_HINT = u" Double-click: back to the whole image."
#: One notch of the mouse wheel enlarges or reduces the view by this factor.
WHEEL_FACTOR = 1.1
#: The view is never smaller than this many pixels of the micrograph in either
#: direction (the smallest region that can be drawn with the mouse).
MIN_VIEW = 8
#: How the source of the pixel size is named above the image.
SOURCE_NAMES = {
    calibration.SOURCE_METADATA: u"Zeiss metadata",
    calibration.SOURCE_SCALEBAR: u"scalebar conversion",
    calibration.SOURCE_USER: u"user input",
}


#: Which peak was fitted, the primary one or one chosen in place of it (see
#: Controller.choose_peak): in the status line ("Result: ..., Gaussian fit to
#: kI(k) at the primary peak") and in the text below the result figure
#: ("Gaussian fitted to kI(k) at the primary peak").
PEAK_NAMES = (u"primary", u"selected")
#: The models fitted to the peak (``spectrum.FIT_MODELS``), as the texts name
#: them: at the start of a text (below the result figure, "Paracrystal model
#: fitted to kI(k) ...") and within one (the status line, "..., paracrystal
#: model fit to kI(k) ...").
MODEL_NAMES = {"gaussian": (u"Gaussian", u"Gaussian"),
               "paracrystal": (u"Paracrystal model", u"paracrystal model")}
#: The names of the corrections, as the status line names those applied.
FLAT_FIELD_NAME = u"Gaussian high-pass filter"
SUBTRACTION_NAME = u"spectral subtraction"


def _busily(method):
    """Run the method under the wait cursor (``Controller._busy``)."""
    @functools.wraps(method)
    def busily(self, *args, **kwargs):
        with self._busy():
            return method(self, *args, **kwargs)
    return busily


def _peak_name(result):
    """``"primary"`` or ``"selected"``: the peak fitted to *result* (see
    :data:`PEAK_NAMES`); None if no peak was found."""
    if result.selected is None:
        return None
    return PEAK_NAMES[1] if result.other_peak else PEAK_NAMES[0]


def _applied(result):
    """``", with ... applied"`` naming the corrections that were made to
    *result* (none: nothing), for the status line."""
    names = [name for name, done in zip((FLAT_FIELD_NAME, SUBTRACTION_NAME),
                                        _corrections(result)) if done]
    return u", with %s applied" % u" and ".join(names) if names else u""


def _corrections(result):
    """What the analysis of *result* corrected: ``(flat field, noise
    floor)``, each True or False; the key of a picture of the corrected
    region (see ``Controller._show_region_image``)."""
    return result.flat_field is not None, result.noise_floor is not None


def _region_picture(pixels, result):
    """The analyzed region (*pixels*) as the analysis of *result* corrected
    it, in 8 bits, and its auto-contrast limits (see
    ``Controller._show_region_image``)."""
    picture = spectrum.corrected_picture(pixels, result)
    return picture, display.auto_contrast_limits(picture)


class Controller(object):
    """Application logic.

    Parameters
    ----------
    backend : gui_base.Backend
        The GUI toolkit to use.
    user_nm_per_pixel : float, optional
        Pixel size given by the user; replaces the automatic calibration of
        every image that is opened.

    Attributes
    ----------
    view : gui_base.View
    panel : gui_image_panel.ImagePanel
    result_panel : gui_result_panel.ResultPanel or None
        The result figure and the switching of the fit's parts; ``None``
        until the first result is shown.
    image : sem_image.SEMImage or None
        The full frame as loaded.
    layout : databar.Layout or None
        Annotation panels and the micrograph area.
    micrograph : ndarray or None
        Grey levels of the micrograph area (the frame without its panels).
    viewport : roi.RotatedRect or None
        The part of the micrograph that is displayed, in micrograph
        coordinates; ``None`` for all of it.
    gray : ndarray or None
        Grey levels of the viewport: what is displayed, upright.
    calibration : calibration.Calibration or None
    auto_contrast : bool
    result : spectrum.SpectrumResult or None
        Result of the latest successful analysis of the current image.
    weighting : int
        The peak is fitted to ``k**weighting * I(k)`` (1 by default, the
        power per unit of k).
    fit_model : str
        The model fitted to the peak, one of ``spectrum.FIT_MODELS``
        ("gaussian" by default).
    profile_scale : str
        Axis scales of the profile, a key of ``plotting.SCALES``.
    colormap : str
        Colours of the spectrum: a preset of ``plotting.PRESET_COLORMAPS``
        (capitalized, following ``result_scheme``) or any colour map as it is
        (see ``plotting.colormap_exists``).
    fit_color : str
        Colour of what the fit drew, ``"#rrggbb"``.
    result_scheme : str
        Color scheme of the result figure, ``"light"`` or ``"dark"``; it
        starts as the program's own dark mode (``Backend.dark_mode``).
    result_scheme_follows_ui : bool
        Whether the result figure follows a change of the UI mode
        (``ui_mode_changed``); no longer once a scheme was chosen
        (``set_result_scheme``: ``--plot-mode``, the menu Theme).
    result_physical_unit : bool
        Present results in physical units (True, the default) or in pixels.
        ``result`` itself always carries the pixel size of the image.
    physical_unit_choice : bool
        Show the sizes around the image in physical units (True, the
        default) or in pixels: the checkbox "Physical unit" of the main
        window, kept through images without a pixel size, while which it
        is unchecked.  Off, no image opens the calibration dialog by itself
        (see :attr:`ask_when_undetected`).
    calibration_memory : dict or None
        What the calibration dialog was left with last (see
        ``CalibrationEditor.memory``).
    ask_when_undetected : bool
        Whether an image without a pixel size (no metadata, no scale bar
        found) opens the calibration dialog at once, beginning with
        :attr:`calibration_memory` for what is missing (the crop too, if no
        panel was found); not while :attr:`physical_unit_choice` is off.
        An image with a pixel size does not, panel or not: the crop only
        serves to find the pixel size.
    """

    ask_when_undetected = True

    def __init__(self, backend, user_nm_per_pixel=None):
        self.backend = backend
        self.user_nm_per_pixel = user_nm_per_pixel
        self.image = None
        self.layout = None
        self.micrograph = None
        self.viewport = None
        self._wheel_aspect = None           # width / height of the view while the wheel zooms
        self.gray = None
        self.calibration = None
        self.auto_contrast = True           # automatic brightness/contrast, to begin with
        self.result = None
        self.result_panel = None            # created with the first result
        # Of the result: file name, width and height of the region (px), whole micrograph?
        self._result_context = None
        self._analyzed = None               # (image, region in micrograph coordinates) of the result
        # The region of the result as cut out for the analysis, if it is
        # freely turned: resampling it again takes as long as the analysis,
        # whereas an upright (or quarter-turned) one is a mere view of the
        # micrograph.  Kept until another image is opened (_show_stale) or
        # the next analysis; another crop or pixel size changes no pixel of
        # it (see _apply_calibration), and cut out again near the edge of a
        # larger micrograph it would differ a little (the margin of the
        # spline is no longer cut off by the old edge).
        self._turned_pixels = None
        self._detected = None               # the layout as detected, for the calibration dialog
        self._dialog_state = None           # what the dialog was left with for this image
        #: What the calibration dialog was left with last (see
        #: CalibrationEditor.memory), offered when a later image cannot be
        #: cropped or calibrated by itself.
        self.calibration_memory = None

        self._stale = None                  # what has changed since: "Image", "Region" or None
        # The analyzed region as the analysis corrected it, in 8 bits, shown
        # over the image while the result belongs to the region (see
        # _show_region_image): the corrections made (_corrections) ->
        # (picture, its auto-contrast limits).  Each one is made when it is
        # first to be shown (none without a correction) and kept until the
        # next analysis.
        self._region_images = {}
        # The corrections of the analysis ("Processing" menu): the Gaussian
        # (high-pass) filter, off by default, and the spectral subtraction, on;
        # and whether the region as corrected is shown ("Show processed").
        self.flat_field = False
        self.spectral_subtraction = True
        self.show_processed = True
        # Whether a zoomed view shows where it lies in the whole (--no-overview).
        self.overview = True
        # How an image is cropped: None to detect the panel, else (side, rows
        # or columns) for databar.cropped_layout (--crop, --no-crop); and
        # where its scalebar is looked for, None for the panels (--scalebar).
        self.crop = None
        self.scalebar_region = None
        # The analyses of the last region, with the filter (True) and without
        # (False), as far as made: switching the filter shows the other one,
        # made the first time it is needed (see _switch_result).
        self._results = {}
        # The peak fitted: None for the primary one, else the ring number of
        # the peak chosen (see choose_peak).
        self.peak_choice = None
        self._busy_depth = 0                # blocks under the wait cursor (_busy)
        self.weighting = 1
        self.fit_model = "gaussian"
        self.profile_scale = plotting.DEFAULT_SCALE
        self.colormap = plotting.DEFAULT_COLORMAP
        self.fit_color = plotting.SERIES_FIT    # colour of what the fit drew, "#rrggbb"
        # The result figure is dark in a dark program, where white would glare,
        # and follows the UI mode until a scheme is chosen (set_result_scheme).
        self.result_scheme = "dark" if backend.dark_mode() else "light"
        self.result_scheme_follows_ui = True
        self.show_grid = True               # grid lines in the profile
        self.show_legend = True             # legends of both plots
        self.full_range = False             # the whole spectrum and profile, not the peak's neighborhood
        self.font = None                    # font family of the result figure (None: default)
        self.result_physical_unit = True    # present results in nm (if calibrated) or in pixels
        self.physical_unit_choice = True    # show sizes in nm (if calibrated) or in pixels
        self._message = u""                 # latest result or failure, for the status line
        self._message_time = 0.0            # when it was set (time.monotonic, see MESSAGE_HOLD)
        self._context = None                # what is under the pointer
        self.view = backend.create_view(self)
        self.panel = ImagePanel(self.view, self._roi_changed, self._line_changed,
                                self._context_changed, self.zoom, self.wheel, self.reset_roi,
                                roi_options=dict(snap=True), drag_hints=True,
                                on_pointer_moved=self._pointer_moved,
                                on_scale_changed=lambda scale: self._show_scalebar())
        self.view.set_title(u"NanoPeriod")
        self.view.set_path(u"")
        self.view.set_image_loaded(False)
        self.view.set_auto_contrast(self.auto_contrast)
        self.view.set_physical_unit(False, False)
        self._show_readout()
        self._set_status(u"")

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def open_dialog(self):
        """Ask for a file and open it."""
        directory = os.path.dirname(self.image.path) if self.image and self.image.path else ""
        path = self.view.ask_open_path(directory)
        if path:
            self.open_image(path)

    def open_image(self, path):
        """Load, crop, calibrate and display an image file.

        Returns
        -------
        bool
            True on success.  On failure the problem is reported through the
            view, and the previous image stays, unless loading took long
            enough for it to be dropped already (see :meth:`_load`).
        """
        try:
            image, layout, scale = self._load(path)
        except (ImageLoadError, ValueError, OSError, MemoryError) as error:
            self.view.show_message(u"Open Image", u"%s" % error)
            return False
        self.image, self.layout, self.calibration = image, layout, scale
        self._detected = layout
        self._dialog_state = None
        self.micrograph = image.gray[layout.content.slices]
        self.viewport = None
        self.result = None
        self.view.set_title(u"%s - NanoPeriod" % image.name)
        self.view.set_path(os.path.abspath(image.path or path))
        self.view.set_image_loaded(True)
        self.view.set_physical_unit(self.physical_unit, scale.is_calibrated)
        self._show_viewport()
        # Without a pixel size, what could not be detected is asked for at
        # once, beginning with what the dialog was left with for an earlier
        # image; not while sizes are wanted in pixels anyway.  (With a pixel
        # size, from the metadata, there is nothing to ask: the crop only
        # serves to find it.)
        if not scale.is_calibrated and self.ask_when_undetected and self.physical_unit_choice:
            self.calibrate_dialog(remembered=("scale",) if layout.has_panel
                                  else ("crop", "scale"))
        return True

    def _load(self, path):
        """Read, crop and calibrate an image file, and say so if it takes long.

        The work (no GUI involved) runs in a thread of its own while this
        one waits for it.  If it is not done within half the system's
        double-click interval (250 ms by default), the old image is dropped
        and the main window looks as at the start, with :data:`LOADING_TEXT`
        in place of the hint, and the wait cursor appears; until it is done
        the windows are then kept painted, but mouse and keyboard input
        waits, so that nothing can be started in the meantime.  If it then
        fails, the start screen remains.  A quick load shows nothing at all:
        a placeholder flashing up would look like a glitch.

        Returns
        -------
        (SEMImage, databar.Layout, calibration.Calibration)

        Raises
        ------
        Whatever the loading raised.
        """
        outcome = {}
        user_nm_per_pixel = self.user_nm_per_pixel
        crop, bar_region = self.crop, self.scalebar_region

        def work():
            try:
                image = SEMImage.load(path)
                if crop is None:
                    layout = databar.analyze_layout(image.codes, image.gray, image.max_level)
                else:
                    layout = databar.cropped_layout(image.codes, *crop)
                outcome["result"] = (image, layout, calibration.calibrate(
                    image, layout, user_nm_per_pixel, bar_region))
            except BaseException as error:              # handed over to this thread
                outcome["error"] = error

        worker = threading.Thread(target=work, name="NanoPeriod loading")
        worker.daemon = True                            # never keeps the program alive
        delay = 0.5e-3 * self.backend.double_click_interval()
        started = time.time()
        shown = False
        worker.start()
        try:
            while True:
                worker.join(LOADING_POLL)
                if not worker.is_alive():
                    break
                if not shown and time.time() - started >= delay:
                    shown = True
                    self.view.set_busy(True)
                    self._forget_image(LOADING_TEXT)
                if shown:
                    self.backend.process_events(user_input=False)
        finally:
            if shown:
                self.view.set_busy(False)
                if "result" not in outcome:
                    self.panel.clear()                  # back to the start screen
        if "error" in outcome:
            raise outcome["error"]
        return outcome["result"]

    def _forget_image(self, text):
        """Drop the image, and show the main window as at the start, with
        *text* on the canvas.  (The result window keeps showing the last
        analysis; that does not need the image.)"""
        self.image = self.layout = self.calibration = self._detected = None
        self._dialog_state = None
        self.micrograph = self.gray = self.viewport = None
        self._wheel_aspect = None
        self.panel.clear(text)                          # (first: the read-outs ask it)
        self.view.set_title(u"NanoPeriod")
        self.view.set_path(u"")
        self.view.set_image_loaded(False)
        self.view.set_physical_unit(False, False)
        self._show_readout()
        self._set_status(u"")

    @property
    def physical_unit(self):
        """Whether the sizes around the image are in physical units: as
        chosen (:attr:`physical_unit_choice`), if the image is calibrated."""
        return self.physical_unit_choice and self.calibration is not None and \
            self.calibration.is_calibrated

    def set_physical_unit(self, enabled):
        """Show sizes around the image in physical units (if the image is
        calibrated) or in pixels: the checkbox "Physical unit", or --pixel.
        The choice is kept for the images to come."""
        self.physical_unit_choice = bool(enabled)
        calibrated = self.calibration is not None and self.calibration.is_calibrated
        self.view.set_physical_unit(self.physical_unit, calibrated)
        self._show_readout()

    def zoom(self, rect):
        """Change the viewport.

        Parameters
        ----------
        rect : roi.RotatedRect or None
            A region of the current view to display instead of it (turned
            upright), or ``None`` to display the whole micrograph again.  In
            the latter case the former viewport becomes the selected region.

        Returns
        -------
        bool
            True if the viewport changed.
        """
        if self.gray is None:
            return False
        self._wheel_aspect = None
        if rect is None:
            if self.viewport is None:
                return False
            previous, self.viewport = self.viewport, None
            self._show_viewport()
            self.panel.set_roi(previous)
            self._show_readout()
            return True
        if rect.normalized() == roi.RotatedRect.full(self.gray.shape):
            return False                    # this is what is shown already
        previous, self.viewport = self.viewport, self._absolute(rect)
        try:
            self._show_viewport()
        except ValueError as error:
            self.viewport = previous
            self._set_status(u"Cannot zoom in: %s" % error)
            return False
        return True

    def wheel(self, notches, x, y):
        """The mouse wheel was turned by *notches* (positive: zoom in) with
        the pointer at the point ``(x, y)`` of the view."""
        return self.zoom_by(WHEEL_FACTOR ** notches, x, y)

    def zoom_by(self, factor, x, y):
        """Enlarge (``factor > 1``) or reduce the view by *factor*, keeping
        the point ``(x, y)`` of the current view where it is on screen.

        The new view is a part of the micrograph with the proportions of the
        current one, as if a region had been drawn in the view and zoomed
        into, or the reverse.  It never reaches outside the micrograph: near
        the border it is moved inwards instead (the point then moves on
        screen), and zooming out ends at the whole micrograph.  Zooming in
        ends at :data:`MIN_VIEW` pixels.

        The selected region is kept if it lies inside the new view; otherwise
        it is cut down to the part inside it (or, where that is not possible,
        replaced by the whole new view).  The measuring line is kept if both
        its ends are inside.

        Returns
        -------
        bool
            True if the view changed.
        """
        if self.gray is None or not factor > 0 or factor == 1.0:
            return False
        rows, columns = self.gray.shape
        whole = roi.RotatedRect.full(self.micrograph.shape)
        if factor > 1.0:
            # No closer than MIN_VIEW pixels in the shorter direction; the
            # proportions of the view are kept up to there.
            factor = min(factor, min(columns, rows) / float(MIN_VIEW))
            if factor <= 1.0:
                return False                # as close as it gets
        elif self.viewport is None:
            return False                    # the whole micrograph is shown already
        # Width and height in whole pixels.  The height follows from the
        # width and the proportions the view had when the wheel was first
        # turned; taken from the rounded sizes of every step instead, the
        # proportions would drift.
        aspect = self._wheel_aspect or columns / float(rows)
        width = int(round(columns / factor))
        height = int(round(width / aspect))
        if factor > 1.0:
            width, height = min(columns, max(width, 1)), min(rows, max(height, MIN_VIEW))
            if width >= columns and height >= rows:
                return False
        else:
            width, height = max(width, columns + 1), max(height, rows + 1)
        # The point under the pointer keeps its relative place in the view.
        x, y = min(max(x, 0.0), float(columns)), min(max(y, 0.0), float(rows))
        # (On whole pixels, or rounding the edges later could undo a small step.)
        left = int(round(x - x / columns * width))
        top = int(round(y - y / rows * height))
        target = self._absolute_raw(roi.RotatedRect.from_bounds(left, top, left + width,
                                                                 top + height))
        if target.quarter_turns == 0:
            # Parallel to the micrograph: no larger than it, and moved inside.
            limit_y, limit_x = self.micrograph.shape
            if target.width > limit_x or target.height > limit_y:
                aspect = None               # cut to the micrograph: other proportions from now on
            width, height = min(target.width, limit_x), min(target.height, limit_y)
            left = min(max(target.cx - 0.5 * width, 0.0), limit_x - width)
            top = min(max(target.cy - 0.5 * height, 0.0), limit_y - height)
            target = roi.RotatedRect.from_bounds(left, top, left + width,
                                                 top + height).fitted(self.micrograph.shape)
        else:
            # A turned view cannot simply be moved inside; it is shrunk to
            # fit, and if that leaves nothing to gain the whole micrograph
            # is shown.
            aspect = None
            target = target.fitted(self.micrograph.shape)
            current = self.viewport
            if factor < 1.0 and target.width * target.height <= \
                    1.001 * current.width * current.height:
                target = whole
        new = None if target == whole else target
        if new == self.viewport:
            return False                    # nothing to gain (None == None: the whole micrograph)

        region = self._absolute_raw(self.panel.roi)
        line = self.panel.line
        ends = None
        if line is not None:
            ends = [self._absolute_point(*line.point(end)) for end in ruler.ENDS]
        previous, self.viewport = self.viewport, new
        try:
            # The wheel may bring many steps in a row: a large picture is
            # drawn in the quick way until it comes to rest.
            self._show_viewport(quick=True)
        except ValueError as error:
            self.viewport = previous
            self._set_status(u"Cannot zoom: %s" % error)
            return False
        self._wheel_aspect = aspect if new is not None else None
        self._restore_selection(region, ends)
        self._show_readout()
        return True

    def _restore_selection(self, region, ends):
        """After the view has changed: select *region* (in micrograph
        coordinates) again as far as it lies in the new view, and put the
        measuring line with the end points *ends* back if it is inside."""
        shape = self.gray.shape
        view = roi.RotatedRect.full(shape)
        if self.viewport is not None:
            region = region.relative_to(self.viewport, shape)
        if region.inside(shape, tolerance=0.5):
            self.panel.set_roi(region)
        elif region.quarter_turns is not None:
            # Parallel to the view: the part of it that is inside.
            x0, y0, x1, y1 = region.bounds()
            x0, y0 = max(x0, 0.0), max(y0, 0.0)
            x1, y1 = min(x1, float(shape[1])), min(y1, float(shape[0]))
            if x1 - x0 >= MIN_VIEW and y1 - y0 >= MIN_VIEW:
                turns = region.quarter_turns
                across, down = (y1 - y0, x1 - x0) if turns % 2 else (x1 - x0, y1 - y0)
                self.panel.set_roi(roi.RotatedRect(0.5 * (x0 + x1), 0.5 * (y0 + y1), across, down,
                                                   region.angle))
            else:
                self.panel.set_roi(view)
        # (A turned region that does not fit is given up: the whole view,
        # which show_image has selected already.)
        if ends is not None:
            points = [self._view_point(*point) for point in ends]
            if all(-0.5 <= px <= shape[1] + 0.5 and -0.5 <= py <= shape[0] + 0.5
                   for px, py in points):
                self.panel.set_line(ruler.Ruler(points[0][0], points[0][1],
                                                points[1][0], points[1][1]))

    def _absolute_raw(self, rect):
        """A rectangle of the current view in micrograph coordinates, as it
        is (it may reach outside the micrograph)."""
        if self.viewport is None:
            return rect.copy()
        return rect.within(self.viewport, self.gray.shape)

    def _absolute_point(self, x, y):
        """A point of the current view in micrograph coordinates."""
        if self.viewport is None:
            return x, y
        rows, columns = self.gray.shape
        return self.viewport.from_local(x - 0.5 * columns, y - 0.5 * rows)

    def _view_point(self, x, y):
        """A point of the micrograph in the coordinates of the current view."""
        if self.viewport is None:
            return x, y
        rows, columns = self.gray.shape
        a, b = self.viewport.to_local(x, y)
        return a + 0.5 * columns, b + 0.5 * rows

    def set_auto_contrast(self, enabled):
        """Switch between the image as saved and automatic brightness/contrast."""
        self.auto_contrast = bool(enabled)
        self.view.set_auto_contrast(self.auto_contrast)
        if self.gray is not None:
            self.panel.set_limits(*self._display_limits())
            self._show_region_image()

    def calibrate_dialog(self, remembered=()):
        """Check or change where the annotation panel is cut off and the
        pixel size, in the calibration dialog (see :mod:`gui_calibration`).

        Parameters
        ----------
        remembered : sequence of str
            Parts (``"crop"``, ``"scale"``) to begin with as the dialog was
            left for an earlier image, instead of what is in use now.

        Without *remembered* (Calibrate...), the dialog begins as it was left
        with OK for this image, if it was: the crop in use alone does not
        tell where the border line was with Crop off, nor the region.

        Returns
        -------
        bool or None
            Whether the dialog was accepted; ``None`` without an image.
        """
        if self.image is None:
            return None
        if not remembered and self._dialog_state is not None:
            editor = CalibrationEditor(self.image, self.layout, self.calibration,
                                       detected=self._detected, memory=self._dialog_state,
                                       remembered=("crop", "scale"), automatic=False)
        else:
            editor = CalibrationEditor(self.image, self.layout, self.calibration,
                                       detected=self._detected, memory=self.calibration_memory,
                                       remembered=remembered)
        if not self.view.ask_calibration(editor):
            return False
        layout, scale = editor.result()
        self.calibration_memory = self._dialog_state = editor.memory()
        self._apply_calibration(layout, scale)
        return True

    def _apply_calibration(self, layout, scale):
        """Use another crop and pixel size for the image on display.

        Neither changes a pixel: a new crop only moves the origin of the
        micrograph's coordinates by whole pixels, and the pixel size only
        scales the lengths.  So the view, the selected region and the
        measuring line stay where they are on the frame, as far as they lie
        in the new micrograph (the view else becomes all of it; the region
        and the line are cut down as by the wheel, see
        :meth:`_restore_selection`), and a result of this image stays: its
        region moves with the crop, and its lengths take the new pixel
        size.  The result window then says "Region changed" only if the
        region selected is no longer the analyzed one.
        """
        old_content = self.layout.content
        old_scale = self.calibration.nm_per_pixel
        moved = layout.content != old_content
        rescaled = scale.nm_per_pixel != old_scale
        ours = self._analyzed is not None and self._analyzed[0] is self.image
        if moved:
            # Micrograph coordinates of the new crop = those of the old one + offset.
            dx, dy = old_content.x0 - layout.content.x0, old_content.y0 - layout.content.y0
            shift = lambda rect: roi.RotatedRect(rect.cx + dx, rect.cy + dy, rect.width,
                                                 rect.height, rect.angle)
            region = self.panel.roi
            region = shift(self._absolute_raw(region)) if region is not None else None
            line = self.panel.line
            ends = None if line is None else [
                (x + dx, y + dy) for x, y in (self._absolute_point(*line.point(end))
                                              for end in ruler.ENDS)]
            viewport = shift(self.viewport) if self.viewport is not None else None
            if ours:
                self._analyzed = (self.image, shift(self._analyzed[1]))
        self.layout, self.calibration = layout, scale
        if ours and rescaled:
            self.result = self.result.with_pixel_size(scale.nm_per_pixel)
            self._results = {key: result.with_pixel_size(scale.nm_per_pixel)
                             for key, result in self._results.items()}
        changed = moved or rescaled
        self.view.set_physical_unit(self.physical_unit, scale.is_calibrated)
        if moved:
            self.micrograph = self.image.gray[layout.content.slices]
            if ours:                            # (is it all of the micrograph now?)
                analyzed = self._analyzed[1].normalized() == \
                    roi.RotatedRect.full(self.micrograph.shape)
                self._result_context = self._result_context[:3] + (analyzed,) + \
                    self._result_context[4:]
            self._wheel_aspect = None
            self.viewport = viewport
            try:
                self._show_viewport()
            except ValueError:                  # (it reaches outside the new micrograph)
                self.viewport = None
                self._show_viewport()
            if region is not None:
                self._restore_selection(region, ends)
        self._show_readout()
        if ours and changed:
            # (The lengths, "(full image)"; the main window stays in front.)
            self._show_result(front=False)
        self._show_stale()

    def select_region(self, rect):
        """Select *rect*, a :class:`roi.RotatedRect` in pixels of the file
        (as ``--roi`` gives it), as the region, with the whole micrograph
        shown.  False (and nothing changed) without an image or if it does
        not lie inside the micrograph."""
        if self.gray is None:
            return False
        content = self.layout.content
        region = roi.RotatedRect(rect.cx - content.x0, rect.cy - content.y0, rect.width,
                                 rect.height, rect.angle)
        if not region.inside(self.micrograph.shape):
            return False
        if self.viewport is not None:
            self.zoom(None)
        self.panel.set_roi(region)
        self._show_readout()
        return True

    def say(self, message):
        """Show *message* in the status line (as a result or a failure is)."""
        self._set_status(message)

    def reset_roi(self):
        """Select everything that is displayed (the whole viewport) again."""
        if self.gray is not None:
            self.panel.reset_roi()
            self._show_readout()

    @_busily
    def copy_region(self):
        """Copy the selected region to the clipboard as an 8-bit gray
        picture, one pixel for each of the micrograph, upright as
        :func:`roi.extract` cuts it out (its top side as the first row), and
        say so in a box.

        It is the region as the analysis corrected it if that is what the
        image shows over the region (see :meth:`_show_region_image`), else
        the region as it is, with the levels of the file (0 ... its maximum
        level as black ... white, not those of Auto contrast).

        Returns
        -------
        ndarray of uint8 or None
            The picture copied; None without an image or if the region
            cannot be cut out.
        """
        if self.gray is None or self.panel.roi is None:
            return None
        rect = self.panel.roi
        self._show_stale()                      # (whether the result is still of this region)
        analyzed = self.result is not None and not self._stale
        picture = None
        if analyzed and self._shows_processed(self.result):
            entry = self._region_images.get(_corrections(self.result))
            if entry is not None:
                picture = entry[0]
        processed = picture is not None
        if not processed:
            try:
                # (A freely turned region analyzed is at hand, see
                # _analyzed_pixels; any other one is cut out.)
                pixels = self._analyzed_pixels() if analyzed else None
                if pixels is None:
                    pixels = roi.extract(self.micrograph, self._absolute(rect))
            except ValueError as error:
                self.view.show_message(u"Copy Region", u"%s" % error)
                return None
            picture = display.apply_limits(pixels, *display.native_limits(self.image.max_level))
            del pixels
        self.view.copy_picture(picture)
        rows, columns = picture.shape
        size = u"%d\u00d7%d px" % (columns, rows)
        scale = self.calibration
        if scale.is_calibrated:
            (value,), unit = units.format_compact([scale.nm_per_pixel])
            size += u" at %s %s/px" % (value, unit)
        if processed:
            flat_field, noise_floor = _corrections(self.result)
            names = [name for name, done in ((u"high-pass filter", flat_field),
                                             (u"spectral subtraction", noise_floor)) if done]
            kind = u"a processed image (%s)" % u"; ".join(names)
        else:
            kind = u"an unprocessed image"
        self.view.show_message(u"Copy Region", u"Copied the region to clipboard (%s)\nas %s."
                               % (size, kind), warning=False)
        return picture

    def analyze(self):
        """Analyse the selected region and show the result.

        If the result on display is of this region of this image already
        (see :meth:`_show_stale`), nothing is computed again: the result
        window is only brought to the front (the options of the Processing
        and other menus apply to the result as soon as they are chosen).

        Returns
        -------
        spectrum.SpectrumResult or None
            ``None`` if there is no image or nothing could be analyzed (a
            region too small; the reason is shown in the status line).  If
            no peak was found or the fit failed, the result window still
            shows the spectrum and the profile (the result has no fit, and
            the status line says why).
        """
        if self.gray is None:
            return None
        if self.result is not None and self._analyzed is not None:
            self._show_stale()
            if not self._stale:
                self.view.show_result_window()
                self._set_status(self._result_status(self._shown_result()))
                return self.result
        rect = self.panel.roi
        self._set_status(u"Analyzing...")
        # The result window at once, empty, saying that its result is on the way.
        # (Its figure may still show a result of an earlier image: opening
        # another image drops the result, but the window keeps its picture.)
        # In the scheme the plots will have (it may have changed meanwhile),
        # set before the figure is cleared, which draws it.
        panel = self._result_panel()
        plotting.set_scheme(panel.figure, self.result_scheme)
        if panel.figure.get_axes():
            panel.clear()
        self.view.show_result_window(
            u"%s - NanoPeriod Results" % self.image.name if self.result is None
            else None)
        self._stale = u"Pending"                # (_show_stale puts the right note back)
        self.view.set_result_note(*PENDING_ANALYSIS_NOTE)
        self.view.set_cursor("wait")
        self.backend.process_events()
        try:
            absolute = self._absolute(rect)
            pixels = roi.extract(self.micrograph, absolute)
            # A turned region is resampled, which changes its noise (see
            # spectrum.resampling_noise); a quarter turn only moves pixels.
            turned = absolute.angle if absolute.normalized().quarter_turns is None else None
            result = spectrum.analyze(pixels, self.calibration.nm_per_pixel, self.weighting,
                                      turned, self.flat_field, self.spectral_subtraction,
                                      self.fit_model)
            images = {}
            if self._shows_processed(result):   # (from the pixels at hand)
                images[_corrections(result)] = _region_picture(pixels, result)
        except (spectrum.AnalysisError, ValueError) as error:
            if self._analyzed is None:
                self._stale = None
                self.view.set_result_note(None)
            else:
                self._show_stale()              # the result shown, as it was
            self._set_status(u"Analysis failed: %s" % error)
            return None
        finally:
            self.panel.restore_cursor()
        self.result = result
        self.peak_choice = None
        self._region_images = images
        self._turned_pixels = pixels if turned is not None else None
        del pixels
        self._results = {self.flat_field: result}
        if self.flat_field:                     # (the analysis without the filter, at hand)
            self._results[False] = (result.first_pass or result)._replace(filter_off=True)
        # What the result refers to, in words; the region and the viewport
        # may change while the result stays on display.
        region = self._absolute(rect)
        full = region.normalized() == roi.RotatedRect.full(self.micrograph.shape)
        self._result_context = (self.image.name, region.width, region.height, full,
                                os.path.abspath(self.image.path) if self.image.path
                                else self.image.name)
        self._analyzed = (self.image, region.copy())
        self._show_result()
        self._show_stale()
        return result

    def set_weighting(self, weighting):
        """Fit the Gaussian to ``k**weighting * I(k)`` (0 ... 3) from now on,
        and redo the fit of the result on display.

        Returns
        -------
        bool
            Whether the result on display (if any) has a fit for that
            weighting; if the fit failed, the result is shown without one,
            and the status line says why.
        """
        if weighting not in spectrum.WEIGHTINGS:
            raise ValueError("Unknown weighting: %r" % (weighting,))
        if self.result is not None and weighting != self.result.weighting:
            self.result = self.result.reweighted(weighting)
        self.weighting = weighting
        self._show_result()
        return self.result is None or self.result.has_fit

    def set_fit_model(self, model):
        """Fit the peak with *model* from now on, ``"gaussian"`` (a Gaussian
        on a straight background) or ``"paracrystal"`` (Hosemann's paracrystal
        model), and redo the fit of the result on display.

        Returns
        -------
        bool
            Whether the result on display (if any) has a fit with that
            model; if the fit failed, the result is shown without one, and
            the status line says why.
        """
        if model not in spectrum.FIT_MODELS:
            raise ValueError("Unknown fit model: %r" % (model,))
        if self.result is not None and model != self.result.model:
            self.result = self.result.remodeled(model)
        self.fit_model = model
        self._show_result()
        return self.result is None or self.result.has_fit

    # -- the "Processing" menu ------------------------------------------------
    def set_flat_field(self, enabled):
        """Switch the Gaussian (high-pass) filter of the analysis on or off.
        The result on display shows the analysis with or without it: kept
        from the analysis, or made from it the first time (the second pass,
        from the region as it was analyzed)."""
        self.flat_field = bool(enabled)
        self._switch_result()

    def set_spectral_subtraction(self, enabled):
        """Switch the spectral subtraction of the noise floor on or off; the
        floor measured by the analysis is taken off or added back."""
        self.spectral_subtraction = bool(enabled)
        self._switch_result()

    @_busily
    def set_show_processed(self, enabled):
        """Show the analyzed region as the analysis corrected it over the
        image, or not (see :meth:`_show_region_image`); its picture is made
        the first time it is to be shown."""
        self.show_processed = bool(enabled)
        if self.result is not None:
            self._make_region_image(self.result)
        self._show_region_image()
        self.view.set_processing_options(self.flat_field, self.spectral_subtraction,
                                         self.show_processed)

    def set_overview(self, enabled):
        """Show where a zoomed view lies in the whole micrograph, at the top
        left of the image (``ImagePanel.show_overview``), or not."""
        self.overview = bool(enabled)
        if self.gray is not None:
            self.panel.show_overview(self.micrograph.shape,
                                     self.viewport if self.overview else None)

    def _shows_processed(self, result):
        """Whether the region as the analysis of *result* corrected it is to
        be shown: with "Show processed", if something was corrected (else it
        is the region as it is)."""
        return self.show_processed and any(_corrections(result))

    @_busily
    def _switch_result(self):
        """Show the result of the last analysis with the corrections now
        chosen (see :meth:`set_flat_field`)."""
        if self.result is not None:
            base = self._results.get(self.flat_field)
            if base is None:
                pixels = self._analyzed_pixels()
                if pixels is None:
                    # (Only the filter's second pass needs the region; the
                    # option goes back to what the result shows.)
                    self.flat_field = False
                    self._show_result_options()
                    self._set_status(self._stale_line(CANNOT_REAPPLY_NOTE))
                    return
                base = self._results[True] = spectrum.flat_fielded(pixels, self._results[False])
            self.result = self._with_choice(base.reweighted(self.weighting).remodeled(
                self.fit_model).with_subtraction(self.spectral_subtraction))
            self._make_region_image(self.result)
            self._show_result()
            self._show_region_image()
            if self._stale and self.show_processed and \
                    (self.flat_field or self.spectral_subtraction):
                self._set_status(self._stale_line(REAPPLY_NOTE))
        else:
            self._show_result_options()

    def choose_peak(self, index):
        """Fit the peak *index* (into the ``peaks`` of the result on display)
        in place of the one fitted now, and show that result: a click on the
        marker of the peak in the result window.

        Returns
        -------
        bool
            Whether that peak could be fitted; if not, the result is shown
            without a fit, and the status line says why.
        """
        if self.result is None:
            return False
        peak = self.result.peaks[index]
        self.peak_choice = None if index == self.result.primary else peak.index
        self.result = self._with_choice(self.result)
        self._show_result()
        return self.result.has_fit

    def _with_choice(self, result):
        """*result* with the peak chosen (:attr:`peak_choice`) fitted: the
        primary one, or the one in the same ring if there is one."""
        index = result.primary
        if self.peak_choice is not None:
            for number, peak in enumerate(result.peaks):
                if peak.index == self.peak_choice:
                    index = number
        return result if index is None else result.with_peak(index)

    def _analyzed_pixels(self):
        """The region of the result as it was analyzed: kept if freely
        turned, else cut out again (a view); None if another image was
        opened since, or if the region no longer lies inside the micrograph
        (another crop, see :meth:`_apply_calibration`)."""
        if self._analyzed is None or self._analyzed[0] is not self.image:
            return None
        if self._turned_pixels is not None:
            return self._turned_pixels
        try:
            return roi.extract(self.micrograph, self._analyzed[1])
        except ValueError:                      # (it reaches outside the micrograph)
            return None

    def _make_region_image(self, result):
        """Make the picture of the corrected region for *result* if it is to
        be shown and there is none for its corrections yet (see
        :meth:`_show_region_image`)."""
        key = _corrections(result)
        if key in self._region_images or not self._shows_processed(result):
            return
        pixels = self._analyzed_pixels()
        if pixels is not None:
            self._region_images[key] = _region_picture(pixels, result)

    def set_profile_scale(self, scale):
        """Choose the axis scales of the profile: ``"log-log"``,
        ``"log-linear"`` (power logarithmic, frequency linear) or
        ``"linear-linear"``."""
        if scale not in plotting.SCALES:
            raise ValueError("Unknown scale: %r" % (scale,))
        self.profile_scale = scale
        self._show_result()

    def set_colormap(self, colormap):
        """Choose the colours of the 2-D spectrum: a preset of
        ``plotting.PRESET_COLORMAPS`` (capitalized; it follows the scheme of
        the figure), or any colour map as it is (``plotting.colormap_exists``:
        Matplotlib's, or "default" / "default_r"), which the menu shows as
        "Other..."."""
        if not plotting.colormap_exists(colormap):
            raise ValueError("Unknown color map: %r" % (colormap,))
        self.colormap = colormap
        self._show_result()

    def set_result_scheme(self, scheme):
        """Choose the color scheme of the result figure, ``"dark"`` or
        ``"light"`` (``plotting.SCHEMES``).  Only that figure changes, not
        the windows."""
        if scheme not in plotting.SCHEMES:
            raise ValueError("Unknown color scheme: %r" % (scheme,))
        self.result_scheme_follows_ui = False       # chosen: no longer follows the UI mode
        self.result_scheme = scheme
        self._show_result()

    def ui_mode_changed(self, dark):
        """The windows are now drawn dark (or light): the plots follow, unless
        their scheme was chosen (``--plot-mode``, the menu Theme)."""
        if self.result_scheme_follows_ui:
            scheme = "dark" if dark else "light"
            if scheme != self.result_scheme:
                self.result_scheme = scheme
                self._show_result()

    def set_result_physical_unit(self, enabled):
        """Present results (figure, numbers, status line) in physical units
        or in pixels.  An uncalibrated image is in pixels either way."""
        self.result_physical_unit = bool(enabled)
        self._show_result()

    # -- the "Graph" menu ----------------------------------------------------
    def set_show_grid(self, enabled):
        """Show or hide the grid lines of the profile."""
        self.show_grid = bool(enabled)
        self._show_result()

    def set_show_legend(self, enabled):
        """Show or hide the legends of both plots.

        The legend entries are also the switches that bring a hidden part of
        the fit back, so switching the legends off comes with a warning.
        """
        self.show_legend = bool(enabled)
        self._show_result()
        if not self.show_legend:
            self.view.show_message(u"Show Legend", LEGEND_OFF_WARNING, on_result=True)

    def set_full_range(self, enabled):
        """Show the whole 2-D spectrum and the whole azimuthal profile (all
        frequencies up to the Nyquist limit, the whole range of the curve)
        or, as usual, the neighborhood of the peak.

        The full spectrum is kept while it is shown; otherwise only half of
        it is kept (the rest follows from symmetry), which halves the memory.
        """
        self.full_range = bool(enabled)
        if not self.full_range and self.result is not None:
            self.result.forget_whole()
        self._show_result()

    def set_font(self, family):
        """Draw all text of the result figure in the font *family* (a name
        from ``plotting.font_families()``); ``None`` is the default font.
        Sizes and styles are not changed."""
        if family is not None and family not in plotting.font_families():
            raise ValueError("Unknown font: %r" % (family,))
        previous, self.font = self.font, family
        plotting.use_font(family)
        try:
            self._show_result()
            if self.result_panel is not None and self.result_panel.canvas is not None:
                self.result_panel.canvas.draw()     # a font that cannot be used shows up here
        except Exception as error:                  # (Matplotlib raises various things)
            self.font = previous
            plotting.use_font(previous)
            self._show_result()
            self.view.show_message(u"Graph Font Family",
                                   u"The font %s cannot be used: %s" % (family, error),
                                   on_result=True)
            return False
        return True

    def choose_font(self):
        """Let the user pick the font of the result figure ("Font..." in the
        menu "Graph").  Returns True if a font was chosen."""
        family = self.view.ask_font(plotting.font_families(), plotting.current_font())
        if not family:
            return False
        return self.set_font(family)

    def _shown_result(self):
        """The result as it is presented: in pixels if "Physical unit" is off."""
        if self.result is not None and not self.result_physical_unit:
            return self.result.with_pixel_size(None)
        return self.result

    def _save_suggestion(self, suffix, extension):
        """A path next to the image: ``<image name>_<suffix>.<extension>``."""
        folder = os.path.dirname(self.image.path) if self.image and self.image.path else u""
        stem = os.path.splitext(self._result_context[0])[0]
        return os.path.join(folder, u"%s_%s.%s" % (stem, suffix, extension))

    def save_plot(self, which, path=None, dpi=None, outlines=False):
        """Save the numbers or a picture of one plot of the result on
        display: the ``"spectrum"`` (menu "Save 2D...") or the ``"profile"``
        ("Save 1D...").

        Without *path* the user is asked for the file and for one of its
        :data:`SAVE_FORMATS`; with it, the extension decides:

        * ``.npz`` (spectrum): the whole 2-D power spectrum, whatever part is
          shown, with its axes, the pixel size and the fit
          (``spectrum.write_spectrum``);
        * ``.csv`` or ``.tsv`` (profile): the profile with the fit as a table,
          comma- or tab-separated, in the unit the result is shown in
          (``spectrum.write_table``);
        * ``.png`` or ``.svg``: the plot as it is shown, a PNG image with
          *dpi* (default 300) or an SVG drawing with its text as text or,
          with *outlines*, as shapes (``plotting.save_plot``).

        Returns the path written, or ``None``.
        """
        if self.result is None or self.result_panel is None:
            return None
        formats = SAVE_FORMATS[which]
        title = u"Save Power Spectrum" if which == "spectrum" else u"Save Azimuthal Profile"
        if path is None:
            path, index = self.view.ask_save_path(
                title, self._save_suggestion(which, formats[0][1]),
                [(description, extension) for description, extension, _ in formats])
            if not path:
                return None
            options = formats[index][2]
            dpi, outlines = options.get("dpi"), options.get("outlines", False)
        ext = os.path.splitext(path)[1].lower()
        picture = ext not in DATA_EXTENSIONS[which]
        self.view.set_cursor("wait")
        try:
            if picture:
                plotting.save_plot(self.result_panel.figure, which, path, dpi, outlines)
            elif which == "spectrum":
                spectrum.write_spectrum(self.result, path)
            else:
                tabs = ext in (".tsv", ".tab")
                spectrum.write_table(self._shown_result(), path, u"\t" if tabs else u",",
                                     title=self._result_context[4])    # the full path of the image
        except (ValueError, OSError) as error:
            self.view.show_message(title, u"%s" % error, on_result=True)
            return None
        finally:
            self.panel.restore_cursor()
            if picture and self.result_panel.canvas is not None:
                self.result_panel.canvas.draw_idle()        # saving changed the resolution
        self._set_status(u"Saved %s" % path)
        return path

    def choose_colormap(self):
        """Let the user pick any colour map of Matplotlib ("Other..." in the
        menu "Theme").

        Returns
        -------
        bool
            True if a colour map was chosen, False if the dialog was cancelled
            (the current one stays, and stays marked in the menu).
        """
        scheme = self.result_scheme             # the presets as they would look now
        name = self.view.ask_colormap(plotting.colormap_names(), self.colormap,
                                      lambda name: plotting.colormap_colors(name, scheme=scheme))
        if not name:
            self._show_result_options()
            return False
        self.set_colormap(name)
        return True

    def set_fit_color(self, color):
        """Choose the colour of everything the fit drew: the circle in the
        spectrum; the fitted peak, its background, the line at the fitted k0
        and its band in the profile.  *color* is anything Matplotlib accepts
        as an opaque colour (``"#3366cc"``, ``"tab:green"``, ...)."""
        try:
            self.fit_color = to_hex(color)              # "#rrggbb": transparency is dropped
        except (ValueError, TypeError):
            raise ValueError("Not a color: %r" % (color,))
        self._show_result()

    def choose_fit_color(self):
        """Let the user pick the colour of the fit ("Fitted Line..." in the
        menu "Theme").  Returns True if a colour was chosen."""
        color = self.view.ask_color(u"Fitted Line Color", self.fit_color, FIT_COLOR_TIP)
        if not color:
            return False
        self.set_fit_color(color)
        return True

    def _show_result_options(self):
        self.view.set_processing_options(self.flat_field, self.spectral_subtraction,
                                         self.show_processed)
        calibrated = self.result is None or self.result.is_calibrated
        self.view.set_result_options(self.weighting, self.profile_scale, self.colormap,
                                     self.result_physical_unit and calibrated, calibrated,
                                     self.result_scheme, self.fit_model)
        # (A result without a fit is drawn whole and without legends whatever
        # the options; they are kept for the next result.)
        fit = self.result is None or self.result.has_fit
        self.view.set_graph_options(self.show_grid, self.show_legend, self.full_range, fit)

    @_busily
    def _show_result(self, front=True):
        """(Re)draw the result on display with the current options, and mark
        the options in the menus.  Without a result only the menus are
        updated.  Not *front*: the result window stays where it is (a change
        made in the main window), else it comes to the front."""
        result = self.result
        if result is not None:
            if not self.result_physical_unit:
                result = result.with_pixel_size(None)       # the same, in pixels
            name = self._result_context[0]
            self._result_panel()
            self.result_panel.draw(result, name, self.profile_scale, self.colormap,
                                   self.fit_color, self.show_grid, self.show_legend,
                                   self.full_range, self.result_scheme)
            self.view.show_result(u"%s - NanoPeriod Results" % name,
                                  *self._result_text(result), front=front)
            self._set_status(self._result_line())
        self._show_result_options()

    @contextlib.contextmanager
    def _busy(self):
        """The wait cursor over all windows (``View.set_busy``) while the
        block runs: computing a result anew and building its figure can take
        a few tenths of a second (drawing it is the result canvas's own
        matter).  Blocks may nest; the cursor goes with the outermost."""
        self._busy_depth += 1
        if self._busy_depth == 1:
            self.view.set_busy(True)
        try:
            yield
        finally:
            self._busy_depth -= 1
            if self._busy_depth == 0:
                self.view.set_busy(False)

    @staticmethod
    def _result_status(result):
        """The status line for *result*: ``"Result: "``, the summary, the
        model, the curve and the peak fitted, and the corrections applied;
        without a fit why not."""
        summary = result.summary()
        if not result.has_fit:
            return summary
        return u"Result: %s, %s fit to %s at the %s peak%s" % (
            summary, MODEL_NAMES[result.model][1],
            plotting.weighting_label(result.weighting, mathtext=False),
            _peak_name(result), _applied(result))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _result_panel(self):
        """The result panel, with the result window made for it the first
        time (hidden): the window keeps one figure, redrawn every time."""
        if self.result_panel is None:
            self.result_panel = ResultPanel(plotting.new_figure(scheme=self.result_scheme),
                                            self.view)
            self.result_panel.peak_chosen = self.choose_peak
            self.result_panel.attach(self.view.make_result_canvas(self.result_panel.figure))
        return self.result_panel

    def _display_limits(self):
        if self.auto_contrast:
            return display.auto_contrast_limits(self.gray)
        return display.native_limits(self.image.max_level)

    def _absolute(self, rect):
        """A region of the current view in micrograph coordinates."""
        if self.viewport is None:
            return rect
        return rect.within(self.viewport, self.gray.shape).fitted(self.micrograph.shape)

    def _show_viewport(self, quick=False):
        """Display the viewport, select all of it, and refresh every text.
        With *quick*, a large picture is first shown simplified (see
        ``ImagePanel.show_image``).

        Raises :class:`ValueError` (leaving the display as it is) if the
        viewport cannot be cut out of the micrograph.
        """
        if self.viewport is None:
            gray = self.micrograph
        else:
            gray = roi.extract(self.micrograph, self.viewport)
        self.gray = gray
        self.panel.show_image(gray, self._display_limits(), quick)
        self.panel.show_overview(self.micrograph.shape, self.viewport if self.overview else None)
        self._show_readout()
        self._set_status(self._result_line())

    def _set_status(self, message):
        """Set the message of the status line: a result or a failure, or
        nothing.

        The status line shows, in this order of preference: the hint for what
        is under the pointer if that is something special (an edge, a corner,
        the measuring line); else the message; else the general hint.  A
        message gives way to the hint once it is :data:`MESSAGE_HOLD`
        seconds old and the pointer moves over the image
        (:meth:`_pointer_moved`).
        """
        if message != self._message:
            self._message_time = time.monotonic()
        self._message = message
        if self.gray is None:
            text = message or NO_IMAGE_HINT
        elif self._context in (None, "image"):
            text = message or HINTS[self._context] + (ZOOMED_HINT if self.viewport else u"")
        else:
            text = HINTS[self._context]
        self.view.set_status(text)

    def _pointer_moved(self):
        """Called by the image panel whenever the pointer moves over the
        image: a message held long enough goes (see :meth:`_set_status`)."""
        if self._message and time.monotonic() - self._message_time >= MESSAGE_HOLD:
            self._set_status(u"")

    def _context_changed(self, context):
        """Called by the image panel when the pointer moves onto something else."""
        self._context = context
        self._set_status(self._message)

    def _roi_changed(self, rect, final):
        """Called by the image panel while and after the region is edited."""
        self.view.set_roi_text(self._region_readout(rect))
        self._show_stale(rect)
        if final:                           # (a message of before goes)
            self._set_status(self._result_line())

    def _show_stale(self, rect=None):
        """Mark the result window if its result no longer belongs to what
        the main window shows: another image, or another region (*rect*, a
        region of the current view, by default the selected one; a region
        that only looks different because the view has changed is the same).
        The mark goes once the region is the analyzed one again."""
        if self._analyzed is None:
            return
        image, region = self._analyzed
        if self.image is not image:
            stale = u"Image"
            self._turned_pixels = None          # (no longer of use: see _analyzed_pixels)
        else:
            rect = rect if rect is not None else self.panel.roi
            stale = None
            if rect is not None:
                current = self._absolute(rect)
                if any(abs(getattr(current, key) - getattr(region, key)) > REGION_TOLERANCE
                       for key in ("cx", "cy", "width", "height", "angle")):
                    stale = u"Region"
        if stale != self._stale:
            self._stale = stale
            if stale:
                self.view.set_result_note(STALE_NOTE[0] % stale, STALE_NOTE[1])
            else:
                self.view.set_result_note(None)
            self._set_status(self._result_line())
        self._show_region_image(rect)

    def _stale_line(self, then):
        """``"<What> changed: <then>"`` while the result is stale (see
        :meth:`_show_stale`), else *then* alone."""
        if self._stale in (u"Image", u"Region"):
            return u"%s: %s" % (STALE_NOTE[0] % self._stale, then)
        return then

    def _result_line(self):
        """What the status line says of the result: its line (see
        :meth:`_result_status`); while it no longer belongs to the image
        or the region selected, what changed, as the note over the result
        window says; nothing without a result."""
        if self._stale in (u"Image", u"Region"):
            return self._stale_line(STALE_NOTE[1])
        if self.result is None or self._stale:
            return u""
        return self._result_status(self._shown_result())

    def _show_region_image(self, rect=None):
        """Show the analyzed region as the analysis corrected it (flat field,
        noise floor; ``spectrum.corrected_region``) over the image, on the
        selected region (*rect*, by default the panel's), as long as the
        result belongs to it: like the note of :meth:`_show_stale`, it goes
        when the region or the image changes, and comes back with the
        analyzed region.  Not without "Show processed", nor if nothing was
        corrected.  Its contrast follows Auto contrast: its own automatic
        limits, or all of its 256 levels.  The region's frame is marked as
        the analyzed one at the same times, with or without the picture."""
        rect = rect if rect is not None else self.panel.roi
        analyzed = self.result is not None and not self._stale and self.gray is not None \
            and rect is not None
        self.panel.mark_region(analyzed)
        entry = self._region_images.get(_corrections(self.result)) \
            if analyzed and self._shows_processed(self.result) else None
        if entry is None:
            self.panel.hide_region_image()
            return
        picture, automatic = entry
        self.panel.show_region_image(picture, rect, automatic if self.auto_contrast
                                     else display.native_limits(255))

    def _line_changed(self, line, final):
        """Called by the image panel while and after the measuring line is edited."""
        self.view.set_line_text(self._line_readout(line))

    def _show_readout(self):
        """Refresh every text that depends on the unit, the viewport, the
        region or the line: the two lines above the image and the read-outs
        below it."""
        self.view.set_info(*self._info_texts())
        self.view.set_roi_text(self._region_readout(self.panel.roi))
        self.view.set_line_text(self._line_readout(self.panel.line))
        self._show_scalebar()
        self._show_stale()

    def _show_scalebar(self):
        """Show the scalebar of the main window for the image as it is shown:
        the longest that fits in its room (``View.scalebar_room``), in a
        physical unit as the other sizes around the image are
        (:attr:`physical_unit`), else in pixels; none without an image."""
        scale = self.panel.screen_scale() if self.gray is not None else None
        found = None
        if scale:
            if self.physical_unit:
                size, choices = self.calibration.nm_per_pixel, units.SCALEBAR_UNITS
            else:
                size, choices = 1.0, ((u"px", 1.0),)
            found = units.scalebar_length(self.view.scalebar_room() / scale * size, choices)
        if found is None:
            self.view.set_scalebar(None)
            return
        text, length = found
        self.view.set_scalebar(text, length / size * scale)

    def _size_readout(self, width, height):
        """``"(953,715) nm"`` or ``"(512,384) px"`` for a size in pixels.

        Physical sizes get the unit (nm, \u00b5m or mm) in which the larger
        number lies between 1 and 1000, and three significant digits
        (``"(1.91,1.31) \u00b5m"``).
        """
        if self.physical_unit:
            scale = self.calibration.nm_per_pixel
            (across, down), unit = units.format_compact([width * scale, height * scale])
            return u"(%s,%s) %s" % (across, down, unit)
        return u"(%d,%d) px" % (int(round(width)), int(round(height)))

    def _region_readout(self, rect):
        """``"(953,715) nm | +12.0\u00b0"`` or ``"(512,384) px | +12.0\u00b0"``:
        width and height of the region and its rotation.

        The angle of the region is counted **clockwise** as seen on screen, in
        ``(-180, 180]``; it says where the top side of the region (the one
        with the white handle) has gone.  Note that the angle of the line is
        counted the other way round, as usual for directions.
        """
        if rect is None:
            return NO_LINE
        rect = rect.normalized()
        return u"%s | %+.1f\u00b0" % (self._size_readout(rect.width, rect.height),
                                      rect.angle + 0.0)         # no "-0.0"

    def _line_readout(self, line):
        """``"230 nm | +12.3\u00b0"`` or ``"123 px | +12.3\u00b0"``: length of
        the measuring line and its direction from the start (the white
        handle) to the end, counter-clockwise from "to the right", in
        ``(-180, 180]``; a dash without a line."""
        if line is None:
            return NO_LINE
        angle = line.angle + 0.0
        if self.physical_unit:
            (length,), unit = units.format_compact(
                [line.length * self.calibration.nm_per_pixel])
            return u"%s %s | %+.1f\u00b0" % (length, unit, angle)
        return u"%s px | %+.1f\u00b0" % (units.format_significant(line.length), angle)

    def _info_texts(self):
        """The four texts above the image: scale, scale bar, viewport, original.

        They are deliberately short.  Where exactly the pixel size comes from
        and where the panels are is told by ``calibration.describe()``,
        ``calibration.notes`` and ``layout.describe()``.
        """
        if self.gray is None:
            return NO_LINE, NO_LINE, NO_LINE, NO_LINE
        scale = self.calibration
        if scale.is_calibrated:
            (value,), unit = units.format_compact([scale.nm_per_pixel])
            scale_text = u"%s %s/px (from %s)" % (value, unit, SOURCE_NAMES[scale.source])
        else:
            scale_text = u"uncalibrated"
        bar = scale.scalebar
        if bar is None:
            bar_text = u"not found"
        else:
            if bar.label_nm:
                label, factor = units.pick_unit(bar.label_nm)
                stated = u"%s %s" % (units.format_number(bar.label_nm / factor, 4), label)
            else:
                stated = u"unread label"
            bar_text = u"%s over %d px" % (stated, int(round(bar.length_px)))
            error = scale.scalebar_error
            if error is not None:
                bar_text += (u" (%+.1f%% error)" % (100.0 * error) if scale.scalebar_consistent
                             else u" (inconsistent)")
        viewport = self._size_readout(self.gray.shape[1], self.gray.shape[0])
        if self.viewport is None or (self.viewport.normalized() ==
                                     roi.RotatedRect.full(self.micrograph.shape)):
            viewport += u" (full image)"
        original = u"%s %s" % (self._size_readout(self.image.width, self.image.height),
                               self.layout.panel_summary())
        return scale_text, bar_text, viewport, original

    def _result_text(self, result):
        """The text below the result figure: ``(headline, lines)``.

        *lines* are lists of ``(title, text)`` parts (see
        :meth:`gui_base.View.show_result`): the region that was analyzed
        ("Region:", its size in the unit of the result) and what the fit gave
        ("Result:"); then the corrections made ("Field:", the flat field,
        and "Noise:", the noise floor; ``SpectrumResult.corrections``); then one
        line per note ("Note:").

        Symbols: ``k₀`` and ``σ`` are position and standard deviation of the
        fitted Gaussian; ``L₀ = 1/k₀`` is the spacing and ``SD = σ/k₀²`` its
        standard deviation, i.e. how much the spacing *varies* within the
        region (their values are in the headline).  ``δL₀`` is something else: the uncertainty of ``L₀`` itself
        that the least-squares fit reports for the position of the peak
        (``δk₀/k₀²``), i.e. how well the *mean* spacing is determined, like the
        standard error of a mean next to a standard deviation.
        """
        label, per_pixel = result.length_unit
        frequency = u"%s⁻¹" % label
        fit = result.fit
        width, height, full = self._result_context[1:4]
        if result.is_calibrated:
            (across, down), unit = units.format_compact([width * result.nm_per_pixel,
                                                         height * result.nm_per_pixel])
            region = u"(%s, %s) %s" % (across, down, unit)
        else:
            region = u"(%d, %d) px" % (int(round(width)), int(round(height)))
        if full:
            region += u" (full image)"
        headline = result.summary()
        filtered, noise = result.corrections()
        corrections = [(u"Field:", filtered), (u"Noise:", noise)]
        if not result.has_fit:
            headline = u"No result"                 # (why: in the line below)
            lines = [[(u"Region:", region),
                      (u"Result:", u"No %s fitted to %s%s: %s" % (
                          MODEL_NAMES[result.model][1],
                          plotting.weighting_label(result.weighting, mathtext=False),
                          u" at the %s peak" % _peak_name(result) if _peak_name(result)
                          else u"", result.problem))],
                     corrections]
            lines.extend([(u"Note:", note)] for note in result.notes)
            return headline, lines
        curve = plotting.weighting_label(result.weighting, mathtext=False)
        uncertainty = units.format_number(result.spacing_error_px * per_pixel, 2)
        if result.model == "paracrystal":
            # What the model gives first: the spacing and its spread.
            fitted = u"Paracrystal model fitted to %s at the %s peak: L₀ (±SD) = (%s ± %s) %s; " \
                     u"k₀ = 1/L₀, σ = SD/L₀²; fit uncertainty δL₀ = ±%s %s" % (
                         curve, _peak_name(result), units.format_number(result.spacing, 4),
                         units.format_number(result.spacing_sd, 3), label, uncertainty, label)
        else:
            fitted = u"Gaussian fitted to %s at the %s peak: k₀ (±σ) = (%s ± %s) %s; " \
                     u"L₀ = 1/k₀, SD = σ/k₀²; fit uncertainty δL₀ = ±%s %s" % (
                         curve, _peak_name(result), units.format_number(fit.center / per_pixel, 5),
                         units.format_number(fit.sigma / per_pixel, 3), frequency, uncertainty,
                         label)
        lines = [[(u"Region:", region), (u"Result:", fitted)], corrections]
        lines.extend([(u"Note:", note)] for note in result.notes)
        return headline, lines
