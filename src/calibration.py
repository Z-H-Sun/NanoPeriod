# -*- coding: utf-8 -*-
"""Deciding which pixel size to use, and remembering why.

Order of preference
-------------------
1. A value given explicitly by the **user** (an explicit choice always wins).
2. **Metadata** of the file (:mod:`metadata`): precise to seven
   digits for Zeiss TIFFs.
3. The **scale bar** drawn in the annotation panel
   (:mod:`scalebar`): limited to about 1 % by the whole-pixel
   length of the bar, and dependent on reading its label.
4. Nothing: the image stays **uncalibrated** and all lengths are reported in
   pixels until the user supplies a pixel size.

When both metadata and a readable scale bar exist, the two are compared and a
disagreement is reported, because it reveals a resized image or a misread
label.
"""

import metadata
import scalebar
import units

__all__ = ["SOURCE_USER", "SOURCE_METADATA", "SOURCE_SCALEBAR", "SOURCE_NONE",
           "Calibration", "calibrate", "from_dialog"]

SOURCE_USER = "user"
SOURCE_METADATA = "metadata"
SOURCE_SCALEBAR = "scalebar"
SOURCE_NONE = "none"

#: Titles of the notes (see ``Calibration.notes``): the cross-check with the
#: scalebar, a warning, and anything else.
CHECK = u"Scalebar:"
WARNING = u"WARNING:"
NOTE = u"Note:"

#: Relative difference below which a pixel size from the calibration dialog
#: (seven significant digits) counts as the same as another value.
DIALOG_PRECISION = 1e-6


class Calibration(object):
    """The physical size of one pixel, with its provenance.

    Attributes
    ----------
    nm_per_pixel : float or None
        ``None`` if the image is uncalibrated.
    source : str
        One of :data:`SOURCE_USER`, :data:`SOURCE_METADATA`,
        :data:`SOURCE_SCALEBAR`, :data:`SOURCE_NONE`.
    detail : str
        Where exactly the value comes from (for display).
    notes : list of (str, str)
        Warnings and cross-checks worth showing to the user, as ``(title,
        text)``: the title is :data:`CHECK`, :data:`WARNING` or :data:`NOTE`,
        for a view to set apart (e.g. in bold).
    scalebar : scalebar.ScaleBar or None
        The scale bar that was found, whether or not it was used.
    ascii_detail, ascii_notes
        *detail* and *notes* in plain ASCII, for the console (by default
        those themselves).
    """

    def __init__(self, nm_per_pixel, source, detail, notes=None, bar=None, ascii_detail=None,
                 ascii_notes=None):
        self.nm_per_pixel = None if nm_per_pixel is None else float(nm_per_pixel)
        self.source = source
        self.detail = detail
        self.notes = list(notes or [])
        self.scalebar = bar
        self.ascii_detail = detail if ascii_detail is None else ascii_detail
        self.ascii_notes = list(self.notes if ascii_notes is None else ascii_notes)

    @property
    def is_calibrated(self):
        return self.nm_per_pixel is not None

    @property
    def scalebar_error(self):
        """Relative deviation of the scale bar from the pixel size in use
        (``bar / used - 1``), or ``None`` if there is nothing to compare: no
        readable bar, an uncalibrated image, or the bar itself is the source.
        """
        bar = self.scalebar
        if (not self.is_calibrated or self.source == SOURCE_SCALEBAR or bar is None
                or bar.nm_per_pixel is None or bar.length_px <= 0):
            return None
        return bar.nm_per_pixel / self.nm_per_pixel - 1.0

    @property
    def scalebar_consistent(self):
        """Whether :attr:`scalebar_error` is within what a drawn bar can do
        (``None`` if there is nothing to compare)."""
        error = self.scalebar_error
        return None if error is None else abs(error) <= _bar_tolerance(self.scalebar)

    def describe(self, ascii=False):
        """One line for the user interface, e.g.
        ``"1.860833 nm/px (Zeiss metadata, ...)"``; with *ascii* in plain
        ASCII (for the console)."""
        detail = self.ascii_detail if ascii else self.detail
        if not self.is_calibrated:
            return u"uncalibrated: lengths are in pixels (%s)" % detail
        return u"%s/px (%s)" % (units.format_length(self.nm_per_pixel, 7, ascii=ascii), detail)

    def __repr__(self):
        value = "None" if self.nm_per_pixel is None else "%.7g" % self.nm_per_pixel
        return "Calibration(%s nm/px, source=%r)" % (value, self.source)


def _bar_text(bar, ascii=False):
    return u"%s over %s px" % (bar.label.ascii_text if ascii else bar.label.text,
                               units.format_number(bar.length_px, 5))


def _bar_tolerance(bar):
    """Relative deviation up to which a scale bar counts as consistent: one
    pixel of bar length is the best a drawn bar can do; 2 % are allowed on top."""
    return 0.02 + 1.0 / bar.length_px


def _compare_with_bar(value, bar, what, ascii=False):
    """Return a note ``(title, text)`` comparing *value* with the scale bar,
    or ``None``; with *ascii* in plain ASCII."""
    if bar is None or bar.nm_per_pixel is None or bar.length_px <= 0:
        return None
    difference = bar.nm_per_pixel / value - 1.0
    bar_text = _bar_text(bar, ascii)
    length = units.format_length(bar.nm_per_pixel, 5, ascii=ascii)
    if abs(difference) <= _bar_tolerance(bar):
        return CHECK, u"%s gives %s/px, %+.1f%% from the %s (consistent)." % (
            bar_text, length, 100 * difference, what)
    return WARNING, (u"The scalebar (%s = %s/px) differs from the %s by %+.1f%%. The image "
                     u"may have been resized, or the label was misread."
                     % (bar_text, length, what, 100 * difference))


def _metadata_says(found, ascii=False):
    """The note that the metadata states another pixel size; with *ascii*
    in plain ASCII."""
    return NOTE, u"The file metadata says %s/px (%s)." % (
        units.format_length(found.nm_per_pixel, 7, ascii=ascii),
        found.ascii_detail if ascii else found.detail)


def _metadata_notes(found, ascii=False):
    """The notes of a metadata reader, as notes of a calibration; with
    *ascii* in plain ASCII."""
    return [(NOTE, note) for note in (found.ascii_notes if ascii else found.notes)]


def calibrate(image, layout, user_nm_per_pixel=None, bar_region=None):
    """Determine the pixel size of a micrograph.

    Parameters
    ----------
    image : sem_image.SEMImage
    layout : databar.Layout
        Where the annotation panel is (needed to look for the scale bar).
    user_nm_per_pixel : float, optional
        Pixel size supplied by the user; overrides everything else.
    bar_region : geometry.Rect, optional
        Where to look for the scale bar instead of in the panels: a
        rectangle of the frame, which may also lie on the micrograph (a bar
        drawn over it), as in the calibration dialog
        (:func:`scalebar.find_scalebar_in`).

    Returns
    -------
    Calibration
    """
    found = metadata.pixel_size_from_metadata(image.texts, image.shape)
    bar = scalebar.find_scalebar(image, layout) if bar_region is None \
        else scalebar.find_scalebar_in(image, bar_region)

    if user_nm_per_pixel is not None:
        value = float(user_nm_per_pixel)
        if not value > 0 or value == float("inf"):
            raise ValueError("The pixel size must be a positive, finite number.")
        def notes(ascii):
            made = []
            if found is not None and abs(found.nm_per_pixel / value - 1.0) > 0.01:
                made.append(_metadata_says(found, ascii))
            note = _compare_with_bar(value, bar, "entered pixel size", ascii)
            if note:
                made.append(note)
            return made
        return Calibration(value, SOURCE_USER, u"entered by the user", notes(False), bar,
                           ascii_notes=notes(True))

    if found is not None:
        def notes(ascii):
            made = _metadata_notes(found, ascii)
            note = _compare_with_bar(found.nm_per_pixel, bar, "metadata", ascii)
            if note:
                made.append(note)
            return made
        return Calibration(found.nm_per_pixel, SOURCE_METADATA, found.detail, notes(False), bar,
                           found.ascii_detail, notes(True))

    if bar is not None and bar.nm_per_pixel is not None:
        def notes(ascii):
            made = [(NOTE, u"No pixel size in the file metadata; the scalebar is good to about "
                           u"%.1f%% (half a pixel of its length)." % (50.0 / bar.length_px))]
            if not bar.label.confident:
                made.append((WARNING, u"The scalebar label was read as \"%s\" with low "
                                      u"confidence; please check it."
                                      % (bar.label.ascii_text if ascii else bar.label.text)))
            return made
        return Calibration(bar.nm_per_pixel, SOURCE_SCALEBAR, u"scalebar, %s" % _bar_text(bar),
                           notes(False), bar, u"scalebar, %s" % _bar_text(bar, True), notes(True))

    notes = []
    if bar is not None:
        detail = u"a scalebar of %s px was found, but its label could not be read" \
            % units.format_number(bar.length_px, 5)
    elif bar_region is not None:
        detail = u"no metadata, and no scalebar recognized in the region given"
    elif layout.has_panel:
        detail = u"no metadata, and no scalebar recognized in the annotation panel"
    else:
        detail = u"no metadata and no annotation panel"
    return Calibration(None, SOURCE_NONE, detail, notes, bar)


def from_dialog(image, nm_per_pixel, bar, previous=None, typed=None):
    """The calibration the user settled on in the calibration dialog.

    Parameters
    ----------
    image : sem_image.SEMImage
    nm_per_pixel : float or None
        The pixel size in the dialog; ``None``: none (uncalibrated).
    bar : scalebar.ScaleBar or None
        The scale bar as marked in the dialog, for the cross-check.
    previous : Calibration, optional
        The calibration the dialog started from.  If the pixel size is still
        its value, its source is kept (a metadata value stays one, at full
        precision).  Else a value the metadata states (either of its
        ``options``) counts as from the metadata, one that is the bar's
        (label over length) as from the scale bar, and any other as the
        user's.
    typed : bool, optional
        For the pixel size box of the dialog: whether the user typed the
        value (then it is the user's, whatever it equals) or it is the
        bar's label over its length (then it is the scale bar's, also while
        the bar is being marked).  ``None``: decided by the value as above.

    Returns
    -------
    Calibration
    """
    if nm_per_pixel is None:
        return Calibration(None, SOURCE_NONE, u"no pixel size entered", [], bar)
    value = float(nm_per_pixel)
    if not value > 0 or value == float("inf"):
        raise ValueError("The pixel size must be a positive, finite number.")
    found = metadata.pixel_size_from_metadata(image.texts, image.shape)

    def same(other):
        # (The dialog shows seven significant digits.)
        return other is not None and abs(other / value - 1.0) <= DIALOG_PRECISION

    stated = [option for option in (found.options if found is not None else [])
              if same(option.nm_per_pixel)]
    labelled = bar is not None and bar.label is not None and bar.nm_per_pixel is not None
    if typed:
        source, detail = SOURCE_USER, u"entered by the user"
        ascii_detail = detail
    elif typed is not None and labelled:
        value, source = bar.nm_per_pixel, SOURCE_SCALEBAR
        detail, ascii_detail = u"scalebar, %s" % _bar_text(bar), u"scalebar, %s" % _bar_text(bar, True)
    elif previous is not None and previous.is_calibrated and same(previous.nm_per_pixel):
        value, source = previous.nm_per_pixel, previous.source
        detail, ascii_detail = previous.detail, previous.ascii_detail
    elif stated:
        value, source = stated[0].nm_per_pixel, SOURCE_METADATA
        detail, ascii_detail = stated[0].detail, stated[0].ascii_detail
    elif bar is not None and bar.label is not None and same(bar.nm_per_pixel):
        value, source = bar.nm_per_pixel, SOURCE_SCALEBAR
        detail, ascii_detail = u"scalebar, %s" % _bar_text(bar), u"scalebar, %s" % _bar_text(bar, True)
    else:
        source, detail = SOURCE_USER, u"entered by the user"
        ascii_detail = detail

    def notes(ascii):
        made = _metadata_notes(found, ascii) if source == SOURCE_METADATA and found is not None \
            else []
        if source == SOURCE_USER and found is not None and \
                abs(found.nm_per_pixel / value - 1.0) > 0.01:
            made.append(_metadata_says(found, ascii))
        if source == SOURCE_SCALEBAR:
            # The bar is in use: compared with the metadata, if there is any,
            # as the metadata is compared with the bar when that is in use.
            note = _compare_with_bar(found.nm_per_pixel, bar, "metadata", ascii) if found else None
        else:
            what = "metadata" if source == SOURCE_METADATA else "entered pixel size"
            note = _compare_with_bar(value, bar, what, ascii)
        if note:
            made.append(note)
        return made
    return Calibration(value, source, detail, notes(False), bar, ascii_detail, notes(True))
