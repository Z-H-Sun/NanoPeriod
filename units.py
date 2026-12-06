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
           "format_compact"]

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


def format_length(value_nm, digits=4, unit=None):
    """Format a length given in nanometres, e.g. ``"28.39 nm"`` or ``"1.905 µm"``.

    Parameters
    ----------
    value_nm : float
    digits : int
        Significant digits.
    unit : str, optional
        Force a unit instead of choosing one automatically.
    """
    if unit is None:
        label, factor = pick_unit(value_nm)
    else:
        label, factor = unit, UNIT_TO_NM[normalize_unit(unit)]
    return u"%s %s" % (format_number(value_nm / factor, digits), label)
