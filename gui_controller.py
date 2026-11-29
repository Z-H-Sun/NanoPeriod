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

Flow of ``analyze``::

    roi.extract            the region as an upright array (rotation undone)
    spectrum.analyze       FFT, azimuthal average, peak search, Gaussian fit
    plotting.draw_result   redraws the figure of the result window
"""

import os

import calibration
import databar
import display
import plotting
import roi
import spectrum
import units
from gui_image_panel import ImagePanel
from sem_image import ImageLoadError, SEMImage

__all__ = ["Controller", "HINT"]

HINT = (u"Drag on the image to select a region; drag a corner or a side to resize it.  "
        u"Hold Shift while drawing or dragging a corner for a square; Shift+drag a side "
        u"to rotate.  Then click Analyze.")

_TIMES = u" × "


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
    image : sem_image.SEMImage or None
        The full frame as loaded.
    layout : databar.Layout or None
        Annotation panels and the micrograph area.
    gray : ndarray or None
        Grey levels of the micrograph area (what is shown and analysed).
    calibration : calibration.Calibration or None
    auto_contrast : bool
    result : spectrum.SpectrumResult or None
        Result of the latest successful analysis of the current image.
    """

    def __init__(self, backend, user_nm_per_pixel=None):
        self.backend = backend
        self.user_nm_per_pixel = user_nm_per_pixel
        self.image = None
        self.layout = None
        self.gray = None
        self.calibration = None
        self.auto_contrast = False
        self.result = None
        self._result_figure = None
        self.view = backend.create_view(self)
        self.panel = ImagePanel(self.view, self._roi_changed)
        self.view.set_title(u"NanoPeriod")
        self.view.set_image_loaded(False)
        self.view.set_auto_contrast(self.auto_contrast)
        self.view.set_info(u"No image loaded.")
        self.view.set_roi_text(u"")
        self.view.set_status(u"Open a micrograph to begin.")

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
            True on success.  On failure the previous image stays, and the
            problem is reported through the view.
        """
        try:
            image = SEMImage.load(path)
            layout = databar.analyze_layout(image.codes)
            scale = calibration.calibrate(image, layout, self.user_nm_per_pixel)
        except (ImageLoadError, ValueError, OSError, MemoryError) as error:
            self.view.show_error(u"Open image", u"%s" % error)
            return False
        self.image, self.layout, self.calibration = image, layout, scale
        self.gray = image.gray[layout.content.slices]
        self.result = None
        self.panel.show_image(self.gray, self._display_limits())
        self.view.set_title(u"%s – NanoPeriod" % image.name)
        self.view.set_image_loaded(True)
        self.view.set_info(self._info_text())
        self.view.set_roi_text(self._roi_text(self.panel.roi))
        self.view.set_status(HINT)
        return True

    def set_auto_contrast(self, enabled):
        """Switch between the image as saved and automatic brightness/contrast."""
        self.auto_contrast = bool(enabled)
        self.view.set_auto_contrast(self.auto_contrast)
        if self.gray is not None:
            self.panel.set_limits(*self._display_limits())

    def reset_roi(self):
        """Select the whole micrograph again."""
        if self.gray is not None:
            self.view.set_roi_text(self._roi_text(self.panel.reset_roi()))

    def analyze(self):
        """Analyse the selected region and show the result.

        Returns
        -------
        spectrum.SpectrumResult or None
            ``None`` if there is no image or the analysis failed (the reason
            is shown in the status line).
        """
        if self.gray is None:
            return None
        rect = self.panel.roi
        self.view.set_status(u"Analyzing…")
        self.view.set_cursor("wait")
        self.backend.process_events()
        try:
            region = roi.extract(self.gray, rect)
            result = spectrum.analyze(region, self.calibration.nm_per_pixel)
        except (spectrum.AnalysisError, ValueError) as error:
            self.view.set_status(u"Analysis failed: %s" % error)
            return None
        finally:
            self.panel.restore_cursor()
        self.result = result
        if self._result_figure is None:
            # The result window keeps one figure, which is redrawn every time.
            self._result_figure = plotting.new_figure()
            self.view.make_result_canvas(self._result_figure)
        plotting.draw_result(self._result_figure, result, title=self.image.name)
        self.view.show_result(u"%s – %s" % (self.image.name, result.summary()),
                              self._result_text(result, rect))
        self.view.set_status(u"Result: %s" % result.summary())
        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _display_limits(self):
        if self.auto_contrast:
            return display.auto_contrast_limits(self.gray)
        return display.native_limits(self.image.max_level)

    def _roi_changed(self, rect, final):
        """Called by the image panel while and after the region is edited."""
        self.view.set_roi_text(self._roi_text(rect))

    def _size_text(self, width, height):
        """``"1024 x 702 px (1.905 x 1.306 µm)"`` (pixels only when uncalibrated)."""
        text = u"%d%s%d px" % (int(round(width)), _TIMES, int(round(height)))
        scale = self.calibration.nm_per_pixel if self.calibration else None
        if scale:
            label, per_unit = units.pick_unit(max(width, height) * scale)
            text += u" (%s%s%s %s)" % (units.format_number(width * scale / per_unit, 4), _TIMES,
                                       units.format_number(height * scale / per_unit, 4), label)
        return text

    def _roi_text(self, rect):
        if rect is None:
            return u""
        rect = rect.normalized()
        text = u"Region: " + self._size_text(rect.width, rect.height)
        if not rect.is_upright:
            text += u", rotated %.1f° %s" % (
                abs(rect.angle), u"clockwise" if rect.angle > 0 else u"counter-clockwise")
        elif rect == roi.RotatedRect.full(self.gray.shape):
            text += u", whole image"
        return text

    def _info_text(self):
        image, layout = self.image, self.layout
        lines = [u"%s:  %d%s%d px;  %s" % (image.name, image.width, _TIMES, image.height,
                                             layout.describe()),
                 u"Pixel size:  %s" % self.calibration.describe()]
        lines.extend(self.calibration.notes)
        return u"\n".join(lines)

    def _result_text(self, result, rect):
        label, per_pixel = result.length_unit
        frequency = u"%s⁻¹" % label
        fit = result.fit
        lines = [
            result.summary()[0].upper() + result.summary()[1:],
            u"Peak position q₀ = %s %s, width σ = %s %s;  spacing = 1/q₀, "
            u"SD = σ/q₀²;  fit uncertainty of the spacing ±%s %s" % (
                units.format_number(fit.center / per_pixel, 5), frequency,
                units.format_number(fit.sigma / per_pixel, 3), frequency,
                units.format_number(result.spacing_error_px * per_pixel, 2), label),
            u"%s;  pixel size %s" % (self._roi_text(rect), self.calibration.describe()),
        ]
        lines.extend(u"Note: %s" % note for note in result.notes)
        return u"\n".join(lines)
