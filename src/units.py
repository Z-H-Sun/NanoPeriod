# -*- coding: utf-8 -*-
"""Length units: parsing text such as ``"1.861 nm"`` and formatting values.

All physical lengths inside NanoPeriod are stored in **nanometres** (plain
floats).  This module converts to and from that convention.

The micro prefix appears in the wild as the micro sign (U+00B5), the Greek
letter mu (U+03BC) or a plain ``u``; all three are accepted.
"""

import math
import re

__all__ = ["UNIT_TO_NM", "normalize_unit", "parse_length", "find_length",
           "pick_unit", "format_length", "format_number", "format_significant",
           "format_compact", "SCALEBAR_UNITS", "SCALEBAR_DIGITS", "scalebar_length"]

#: Multiplication factor that converts one unit into nanometres.
UNIT_TO_NM = {
    "m": 1e9,
    "cm": 1e7,
    "mm": 1e6,
    "um": 1e3,
    "nm": 1.0,
    "a": 0.1,       # angstrom
    "pm": 1e-3,
    "fm": 1e-6,
}

#: Units offered when a value is formatted for display, smallest first, as
#: (label, plain ASCII label as in :data:`UNIT_TO_NM`, nanometres per unit).
#: Anything below 1 nm stays in nm, anything above 1000 mm in mm.
_DISPLAY_UNITS = (("nm", "nm", 1.0), (u"µm", "um", 1e3), ("mm", "mm", 1e6))

#: Units a scalebar may be given in (:func:`scalebar_length`): all of
#: :data:`UNIT_TO_NM`, as (label, nanometres per unit), smallest first.
SCALEBAR_UNITS = tuple(sorted(((({"um": u"µm", "a": u"Å"}).get(key, key), size)
                               for key, size in UNIT_TO_NM.items()), key=lambda unit: unit[1]))
#: The most characters the number of a scalebar is written with plainly
#: ("0.001", "10000"); a longer one is written as "1E-4" or "1E+5".
SCALEBAR_DIGITS = 5

_MICRO = u"µμ"

# A decimal number: "12", "1.5", "1,5", ".5", "1.86e-09" (decimal comma allowed
# because localized SmartSEM installations write "1,861 nm").
_NUMBER = r"[+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?"
# A bare "A" is deliberately not accepted as angstrom: SEM metadata is full of
# currents in amperes ("Fil I Target = 2.280 A").
_UNIT = u"(?:mm|cm|nm|pm|fm|[u" + _MICRO + u"]m|m|Å|Å)"
_LENGTH_RE = re.compile(u"(" + _NUMBER + u")\\s*(" + _UNIT + u")(?![A-Za-z" + _MICRO + u"])")


def normalize_unit(unit):
    """Return the canonical key of :data:`UNIT_TO_NM` for a unit string.

    >>> normalize_unit(u"µm")
    'um'
    >>> normalize_unit("NM")
    'nm'
    """
    text = unit.strip()
    if text in (u"Å", u"Å"):
        return "a"
    text = text.lower()
    for char in _MICRO:
        text = text.replace(char, "u")
    if text not in UNIT_TO_NM:
        raise ValueError("Unknown length unit: %r" % (unit,))
    return text


def _to_float(number):
    return float(number.replace(",", "."))


def find_length(text):
    """Find the first ``<number> <unit>`` pair in *text*.

    Returns
    -------
    tuple or None
        ``(value_in_nm, number_text, unit_text)`` or ``None`` when *text*
        contains no recognisable length.
    """
    match = _LENGTH_RE.search(text)
    if match is None:
        return None
    try:
        value = _to_float(match.group(1)) * UNIT_TO_NM[normalize_unit(match.group(2))]
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return value, match.group(1), match.group(2)


def parse_length(text):
    """Convert text such as ``"200 nm"`` or ``"4.26 µm"`` to nanometres.

    Returns ``None`` if no positive, finite length can be read.
    """
    found = find_length(text)
    if found is None or found[0] <= 0:
        return None
    return found[0]


def pick_unit(value_nm, ascii=False):
    """Choose a display unit (nm, µm or mm) so that the number lies in
    ``[1, 1000)`` if possible.

    Returns
    -------
    (str, float)
        Unit label and the number of nanometres per unit.  With *ascii*
        the label is plain ASCII, the key of :data:`UNIT_TO_NM` (``"um"``
        instead of ``"µm"``), e.g. for files.
    """
    magnitude = abs(value_nm)
    chosen = _DISPLAY_UNITS[0]
    if magnitude and math.isfinite(magnitude):
        for unit in _DISPLAY_UNITS:
            if magnitude >= unit[2]:
                chosen = unit
    return chosen[1 if ascii else 0], chosen[2]


def format_number(value, digits=4):
    """Format *value* with *digits* significant digits, without exponent
    notation for everyday magnitudes (``1.861``, ``28.4``, ``0.0352``)."""
    if value == 0 or not math.isfinite(value):
        return "%g" % value
    exponent = int(math.floor(math.log10(abs(value))))
    if -5 <= exponent < digits + 3:
        decimals = max(0, digits - 1 - exponent)
        text = "%.*f" % (decimals, value)
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text
    return "%.*e" % (digits - 1, value)


def format_significant(value, digits=3):
    """Format a number for a compact read-out: *digits* significant digits
    (``1.86``, ``30.1``, ``953``, ``0.818``), and a plain integer from 1000
    on (``1235``), where more digits would only add noise."""
    value = float(value)
    if value == 0 or not math.isfinite(value):
        return "%g" % value
    if abs(value) >= 1000:
        return "%d" % int(round(value))
    exponent = int(math.floor(math.log10(abs(value))))
    return "%.*f" % (min(max(0, digits - 1 - exponent), 9), value)


def format_compact(values_nm, digits=3):
    """Format lengths that share one unit, for compact read-outs.

    The unit is chosen for the largest value (see :func:`pick_unit`): a number
    of 1000 or more moves to the next larger unit, one below 1 to the next
    smaller, between nm and mm.  The numbers are written by
    :func:`format_significant`.

    Parameters
    ----------
    values_nm : sequence of float
    digits : int
        Significant digits.

    Returns
    -------
    (list of str, str)
        The numbers as text, and the unit label.

    >>> format_compact([952.74, 714.56])
    (['953', '715'], 'nm')
    """
    values = [float(value) for value in values_nm]
    label, factor = pick_unit(max(abs(value) for value in values) if values else 0.0)
    return [format_significant(value / factor, digits) for value in values], label


def scalebar_length(longest, units=SCALEBAR_UNITS):
    """The longest scalebar up to *longest*: a number whose first digit is
    1, 2, 3, 4 or 5 and whose other digits are zeros (..., 0.5, 1, 2, ...,
    5, 10, 20, ...), in the largest of the *units* in which it is at least 1
    (1 µm, not 1000 nm), else in the smallest.  Written plainly up to
    :data:`SCALEBAR_DIGITS` characters, else as ``"1E-5"`` or ``"1E+6"``.

    Parameters
    ----------
    longest : float
        In the measure of the units (nanometres for :data:`SCALEBAR_UNITS`).
    units : sequence of (str, float)
        Label and size of each unit, smallest first, every size a power of
        ten; ``(("px", 1.0),)`` for a scalebar in pixels.

    Returns
    -------
    (str, float) or None
        The text (number and unit) and the length; None if *longest* is
        not a positive number.
    """
    if not 0.0 < longest < float("inf"):
        return None
    # The first digit and the power of ten of the length: from one power above
    # what log10 says (which may come out a little high or low) down.  Each
    # is the float nearest to it, as "3E-5" is read (3 * 10.0**-5 is more).
    top = int(math.floor(math.log10(longest))) + 1
    digit = exponent = None
    for power in range(top, top - 3, -1):
        for first in (5, 4, 3, 2, 1):
            if float(u"%dE%d" % (first, power)) <= longest:
                digit, exponent = first, power
                break
        if digit is not None:
            break
    # The unit by its power of ten.
    label, size = units[0]
    for unit in units:
        if exponent >= int(round(math.log10(unit[1]))):
            label, size = unit
    power = exponent - int(round(math.log10(size)))     # in that unit
    if power >= 0:
        number = str(digit) + u"0" * power
    else:
        number = u"0." + u"0" * (-power - 1) + str(digit)
    if len(number) > SCALEBAR_DIGITS:
        number = u"%dE%+d" % (digit, power)
    return u"%s %s" % (number, label), float(u"%dE%d" % (digit, exponent))


def format_length(value_nm, digits=4, unit=None, ascii=False):
    """Format a length given in nanometres, e.g. ``"28.39 nm"`` or ``"1.905 µm"``.

    Parameters
    ----------
    value_nm : float
    digits : int
        Significant digits.
    unit : str, optional
        Force a unit instead of choosing one automatically.
    ascii : bool
        Label a chosen unit in plain ASCII (``"um"``), see :func:`pick_unit`.
    """
    if unit is None:
        label, factor = pick_unit(value_nm, ascii)
    else:
        label, factor = unit, UNIT_TO_NM[normalize_unit(unit)]
    return u"%s %s" % (format_number(value_nm / factor, digits), label)
