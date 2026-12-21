# -*- coding: utf-8 -*-
"""Pixel size from file metadata.

Only Zeiss SmartSEM TIFFs are understood for now, but readers are pluggable:
a *reader* is a function ``reader(texts, shape)`` returning a
:class:`MetadataPixelSize` or ``None``, registered in :data:`READERS`.  Support
for other vendors can be added there without touching the callers.

Zeiss SmartSEM TIFF layout
--------------------------
SmartSEM stores its parameters as text in the private TIFF tag **34118**
(``CZ_SEM`` in *tifffile*).  Some files repeat the same text as UTF-16 in tag
**34119**.  The text is CRLF separated and consists of

1. a numeric preamble.  Its fourth line (index 3) is a pixel size in
   **metres** with seven significant digits, e.g. ``1.860833e-09``.  Older
   SmartSEM versions wrote *only* this preamble;
2. a count, followed by pairs of lines: an upper-case key and a human-readable
   ``Name = value unit`` line::

       AP_IMAGE_PIXEL_SIZE
       Image Pixel Size = 1.861 nm

Which value is the pixel size of the saved picture?
---------------------------------------------------
There is a trap here.  ``Image Pixel Size`` describes the stored bitmap.
``Pixel Size`` and the preamble value, however, both refer to a frame that is
**1024 pixels wide**, whatever the stored resolution is: for a 2048-pixel-wide
image they are twice the true pixel size, for a 512-pixel-wide one half of it
(verified on public SmartSEM files of several versions; several open-source
readers get this wrong).  Therefore:

1. ``Image Pixel Size`` is authoritative (as in Gwyddion's ``zeiss.c``,
   Bio-Formats and ImageJ's ``SetScaleFromTiffTag`` macro).
2. Otherwise ``Pixel Size`` x 1024 / image width is used.
3. Otherwise the preamble value x 1024 / image width (as in RosettaSciIO);
   this is the only source in old files.

The named values are printed with only three or four significant digits.  As
a refinement, the rescaled preamble value (seven digits) replaces the named
one when the two agree within the rounding of the printed text.

``FIB Pixel Size`` and ``Argon Pixel Size`` describe other beams and are never
used, and neither is the TIFF resolution tag (SmartSEM writes 1/1 there).
One pixel size is assumed for both axes, like in every reader surveyed.
"""

import re
from collections import namedtuple

import units

__all__ = ["TAG_CZ_SEM", "TAG_CZ_SEM_UTF16", "TAG_IMAGE_DESCRIPTION",
           "ZeissMetadata", "MetadataPixelSize", "PixelSizeOption", "READERS",
           "decode_tag", "read_text_tags", "zeiss_pixel_size", "pixel_size_from_metadata"]

TAG_CZ_SEM = 34118
TAG_CZ_SEM_UTF16 = 34119
TAG_IMAGE_DESCRIPTION = 270

#: TIFF tags whose text is collected when an image is loaded.
TEXT_TAGS = (TAG_CZ_SEM, TAG_CZ_SEM_UTF16, TAG_IMAGE_DESCRIPTION)

_KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]{2,}$")
_NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")

# Plausible SEM pixel sizes in nanometres (0.1 pm ... 1 cm); anything outside
# is treated as "not a pixel size" (e.g. the 0.0 fm written for unused beams).
_MIN_NM, _MAX_NM = 1e-4, 1e7

#: Frame width that SmartSEM's "Pixel Size" and the tag preamble refer to.
ZEISS_REFERENCE_WIDTH = 1024


# ---------------------------------------------------------------------------
# Raw text extraction
# ---------------------------------------------------------------------------
def decode_tag(value):
    """Turn a TIFF tag value (``str``, ``bytes`` or tuple of ints) into text.

    Handles the three encodings met in practice: Windows-1252/Latin-1 (the
    usual case, where the micro sign is byte 0xB5), UTF-8, and UTF-16-LE (tag
    34119).  NUL characters are removed.
    """
    if isinstance(value, tuple):
        if len(value) == 1 and isinstance(value[0], (str, bytes)):
            value = value[0]
        else:
            try:
                value = bytes(bytearray(value))
            except (TypeError, ValueError):
                return ""
    if isinstance(value, bytes):
        if b"\x00" in value[:64].rstrip(b"\x00"):
            text = value.decode("utf-16-le", "replace")
        else:
            try:
                text = value.decode("utf-8")
            except UnicodeDecodeError:
                text = value.decode("cp1252", "replace")
    elif isinstance(value, str):
        text = value
        # Pillow decodes ASCII tags as Latin-1.  If the bytes were really
        # UTF-8, undo the damage ("Âµm" -> "µm"); genuine Latin-1 text fails
        # the round trip and is kept as it is.
        if any(ord(char) > 127 for char in text):
            try:
                text = text.encode("latin-1").decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                pass
    else:
        return ""
    return text.replace("\x00", "")


def read_text_tags(pil_image):
    """Collect the metadata text blocks of an open Pillow image.

    Returns
    -------
    dict
        ``{tag_number: text}`` for every tag of :data:`TEXT_TAGS` present.
        Empty for non-TIFF files.
    """
    texts = {}
    tags = getattr(pil_image, "tag_v2", None)
    if tags is None:
        return texts
    for tag in TEXT_TAGS:
        try:
            value = tags.get(tag)
        except Exception:  # corrupt tag data must never prevent loading the pixels
            value = None
        if value is None:
            continue
        text = decode_tag(value)
        if text.strip():
            texts[tag] = text
    return texts


# ---------------------------------------------------------------------------
# Zeiss
# ---------------------------------------------------------------------------
class ZeissMetadata(object):
    """Parsed content of the SmartSEM text block.

    Attributes
    ----------
    header : list of float
        The numeric preamble.  ``header[3]`` is the pixel size in metres.
    entries : dict
        ``{KEY: (name, value_text)}``, e.g.
        ``{"AP_IMAGE_PIXEL_SIZE": ("Image Pixel Size", "1.861 nm")}``.
    """

    def __init__(self, header, entries):
        self.header = header
        self.entries = entries
        self._by_name = {}
        for key, (name, value) in entries.items():
            self._by_name.setdefault(name.lower(), value)

    @classmethod
    def parse(cls, text):
        """Parse the raw tag text.  Never raises; unknown lines are skipped."""
        lines = [line.strip() for line in re.split(r"\r\n|\r|\n", text)]
        header = []
        position = 0
        while position < len(lines) and _NUMBER_RE.match(lines[position]):
            header.append(float(lines[position]))
            position += 1
        entries = {}
        key = None
        for line in lines[position:]:
            if _KEY_RE.match(line):
                key = line
                continue
            if key is None or not line:
                continue
            name, separator, value = line.partition("=")
            if not separator:
                name, separator, value = line.partition(":")
            if separator:
                entries.setdefault(key, (name.strip(), value.strip()))
            key = None
        return cls(header, entries)

    def __bool__(self):
        return bool(self.header or self.entries)

    __nonzero__ = __bool__

    def value(self, key=None, name=None):
        """Look a value up by its key (``"AP_MAG"``) or, failing that, by its
        display name (``"Mag"``, case-insensitive).  Returns text or ``None``."""
        if key is not None and key in self.entries:
            return self.entries[key][1]
        if name is not None:
            return self._by_name.get(name.lower())
        return None

    def header_pixel_size_nm(self):
        """Pixel size from the numeric preamble in nm, or ``None``."""
        if len(self.header) < 4:
            return None
        value = self.header[3] * 1e9
        return value if _MIN_NM <= value <= _MAX_NM else None

    def store_resolution(self):
        """``(width, height)`` from ``Store resolution = 1024 * 768`` or ``None``."""
        text = self.value("DP_IMAGE_STORE", "Store resolution")
        match = re.search(r"(\d+)\s*[*x×]\s*(\d+)", text or "")
        return (int(match.group(1)), int(match.group(2))) if match else None


#: A pixel size the metadata states (see ``MetadataPixelSize.options``):
#: *kind* ``"precise"`` (at full precision, e.g. Zeiss's tag preamble) or
#: ``"text"`` (as printed); *name* of the field it comes from (e.g.
#: ``"Image Pixel Size"``); the value; and the provenance as shown to the user.
#: A pixel size the metadata states; *detail* as :attr:`MetadataPixelSize.detail`,
#: *ascii_detail* the same in plain ASCII.
PixelSizeOption = namedtuple("PixelSizeOption", "kind name nm_per_pixel detail ascii_detail")


class MetadataPixelSize(object):
    """Outcome of a metadata reader.

    Attributes
    ----------
    nm_per_pixel : float
    detail : str
        Human-readable provenance, shown to the user.
    notes : list of str
        Warnings, e.g. a mismatch between metadata and image dimensions.
    ascii_detail, ascii_notes
        The same in plain ASCII, for the console (by default *detail* and
        *notes* themselves).
    options : list of PixelSizeOption
        Every pixel size the metadata states, the one chosen
        (*nm_per_pixel*) first.
    """

    def __init__(self, nm_per_pixel, detail, notes=None, options=None, ascii_detail=None,
                 ascii_notes=None):
        self.nm_per_pixel = float(nm_per_pixel)
        self.detail = detail
        self.notes = list(notes or [])
        self.ascii_detail = detail if ascii_detail is None else ascii_detail
        self.ascii_notes = list(self.notes if ascii_notes is None else ascii_notes)
        self.options = list(options or [PixelSizeOption("text", u"metadata", self.nm_per_pixel,
                                                        detail, self.ascii_detail)])

    def __repr__(self):
        return "MetadataPixelSize(%.7g nm/px, %r)" % (self.nm_per_pixel, self.detail)


def _ascii_unit(unit_text):
    """A unit as the file writes it, in plain ASCII as :data:`units.UNIT_TO_NM`
    spells it (``"um"``; ``"A"`` for angstroms); as it is if it is no known
    unit of length."""
    try:
        key = units.normalize_unit(unit_text)
    except ValueError:
        return unit_text
    return u"A" if key == "a" else key


def _printed_step_nm(number_text, unit_text):
    """Size in nm of one unit in the last printed digit of ``number_text``."""
    mantissa = re.split(r"[eE]", number_text.replace(",", "."))[0]
    decimals = len(mantissa.partition(".")[2])
    exponent = 0
    match = re.search(r"[eE]([+-]?\d+)", number_text)
    if match:
        exponent = int(match.group(1))
    return 10.0 ** (exponent - decimals) * units.UNIT_TO_NM[units.normalize_unit(unit_text)]


def _named_length(meta, raw_text, key, name):
    """Look up a named length; return ``(nm, number_text, unit_text)`` or ``None``."""
    text = meta.value(key, name)
    if text is None:
        # Structure not recognised: fall back to a line search.  Anchoring at
        # the line start keeps "FIB Pixel Size" out of a search for "Pixel Size".
        match = re.search(r"(?im)^[ \t]*" + re.escape(name) + r"[ \t]*[:=][ \t]*(.+)$", raw_text)
        text = match.group(1) if match else None
    if text is None:
        return None
    found = units.find_length(text)
    if found is None or not _MIN_NM <= found[0] <= _MAX_NM:
        return None
    return found


def zeiss_pixel_size(texts, shape=None):
    """Read the pixel size of a Zeiss SmartSEM image.

    Parameters
    ----------
    texts : dict
        ``{tag: text}`` as returned by :func:`read_text_tags`.
    shape : (int, int), optional
        ``(height, width)`` of the stored image.  Needed to convert the values
        that refer to a 1024-pixel-wide frame, and for consistency checks.

    Returns
    -------
    MetadataPixelSize or None
    """
    for tag in (TAG_CZ_SEM, TAG_CZ_SEM_UTF16, TAG_IMAGE_DESCRIPTION):
        raw = texts.get(tag)
        if not raw:
            continue
        meta = ZeissMetadata.parse(raw)
        image = _named_length(meta, raw, "AP_IMAGE_PIXEL_SIZE", "Image Pixel Size")
        frame = _named_length(meta, raw, "AP_PIXEL_SIZE", "Pixel Size")
        # The preamble only means something inside the SmartSEM tags.
        header_nm = meta.header_pixel_size_nm() if tag != TAG_IMAGE_DESCRIPTION else None
        if image is None and frame is None and header_nm is None:
            continue

        notes = []                          # (text, the same in ASCII)
        # Conversion from the 1024-pixel reference frame to the stored bitmap.
        if shape is not None:
            rescale = ZEISS_REFERENCE_WIDTH / float(shape[1])
        else:
            rescale = 1.0
            if image is None:
                note = (u"The image width is unknown, so the metadata value could not be "
                        u"converted from SmartSEM's 1024-pixel reference frame.")
                notes.append((note, note))
        if rescale == 1.0:
            suffix = ascii_suffix = u""
        else:
            suffix = u"\u00d7%d/%d" % (ZEISS_REFERENCE_WIDTH, shape[1])
            ascii_suffix = u" x %d/%d" % (ZEISS_REFERENCE_WIDTH, shape[1])

        if image is not None:
            value, number_text, unit_text = image
            step = _printed_step_nm(number_text, unit_text)
            name = u"Image Pixel Size"
            detail = u'Zeiss metadata, "%s": %s %s' % (name, number_text, unit_text)
            ascii_detail = u'Zeiss metadata, "%s": %s %s' % (name, number_text,
                                                             _ascii_unit(unit_text))
        elif frame is not None:
            value, number_text, unit_text = frame
            step = _printed_step_nm(number_text, unit_text) * rescale
            value *= rescale
            name = u"Pixel Size"
            detail = u'Zeiss metadata, "%s": %s%s %s' % (name, number_text, suffix, unit_text)
            ascii_detail = u'Zeiss metadata, "%s": %s%s %s' % (name, number_text, ascii_suffix,
                                                               _ascii_unit(unit_text))
        else:
            value, step = None, None
        options = [PixelSizeOption("text", name, value, detail, ascii_detail)] \
            if value is not None else []

        if header_nm is not None:
            precise = header_nm * rescale
            number = units.format_number(header_nm, 7)
            common_text = u"tag preamble %s%s nm" % (number, suffix)
            ascii_common_text = u"tag preamble %s%s nm" % (number, ascii_suffix)
            preamble = PixelSizeOption("precise", u"tag preamble", precise,
                                       u"Zeiss metadata, " + common_text,
                                       u"Zeiss metadata, " + ascii_common_text)
            if value is None:
                value, detail, ascii_detail = precise, preamble.detail, preamble.ascii_detail
                options.insert(0, preamble)
            elif abs(precise - value) <= step * (1 + 1e-9):
                value = precise
                detail += u"; " + common_text
                ascii_detail += u"; " + ascii_common_text
                options.insert(0, preamble)
            else:
                note = (u"The tag preamble implies %s nm/px, which disagrees with the "
                        u"named value; the named value is used." % units.format_number(precise, 7))
                notes.append((note, note))
                options.append(preamble)

        notes.extend(_consistency_notes(meta, value, shape))
        return MetadataPixelSize(value, detail, [note for note, plain in notes], options,
                                 ascii_detail, [plain for note, plain in notes])
    return None


def _angle(text):
    """Leading number of a value such as ``"30.0 °"``, or ``None``."""
    match = re.match(r"\s*([+-]?\d+(?:[.,]\d*)?)", text or "")
    return float(match.group(1).replace(",", ".")) if match else None


def _consistency_notes(meta, nm_per_pixel, shape):
    """Compare the pixel size with other metadata fields; return warnings,
    each as (text, the same in plain ASCII)."""
    notes = []
    tilt = _angle(meta.value("AP_STAGE_AT_T", "Stage at T"))
    correction = (meta.value("DP_TILT_CORRECTION", "Tilt Corrn.") or "").strip().lower()
    if tilt is not None and abs(tilt) >= 1.0 and correction != "on":
        angle = units.format_number(tilt, 3)
        notes.append((u"The stage was tilted by %s° without tilt correction: distances "
                      u"across the tilt axis appear shortened in the image, which the pixel "
                      u"size does not account for." % angle,
                      u"The stage was tilted by %s deg without tilt correction: distances "
                      u"across the tilt axis appear shortened in the image, which the pixel "
                      u"size does not account for." % angle))
    if shape is None:
        return notes
    height, width = shape
    stored = meta.store_resolution()
    if stored is not None and stored != (width, height):
        sizes = (stored[0], stored[1], width, height)
        notes.append((u"Metadata describes a %d\u00d7%d px image but the file is %d\u00d7%d px; "
                      u"the image may have been resized or cropped, so the pixel size "
                      u"may not apply." % sizes,
                      u"Metadata describes a %d x %d px image but the file is %d x %d px; "
                      u"the image may have been resized or cropped, so the pixel size "
                      u"may not apply." % sizes))
    field = units.parse_length(meta.value("AP_WIDTH", "Width") or "")
    if field is not None and stored in (None, (width, height)):
        implied = field / float(width)
        if abs(implied - nm_per_pixel) > 0.02 * nm_per_pixel:
            note = u"Field width %s over %d px implies %s nm/px, which differs from " \
                u"the stated pixel size."
            notes.append((note % (units.format_length(field), width, units.format_number(implied)),
                          note % (units.format_length(field, ascii=True), width,
                                  units.format_number(implied))))
    return notes


#: Metadata readers, tried in order.  Each is ``reader(texts, shape)``.
READERS = [zeiss_pixel_size]


def pixel_size_from_metadata(texts, shape=None):
    """Try every registered reader; return the first result or ``None``."""
    for reader in READERS:
        result = reader(texts, shape)
        if result is not None:
            return result
    return None
