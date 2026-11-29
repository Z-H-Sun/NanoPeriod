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
           "pick_unit", "format_length", "format_number"]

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

#: Units offered when a value is formatted for display, smallest first.
_DISPLAY_UNITS = (("pm", 1e-3), ("nm", 1.0), (u"µm", 1e3), ("mm", 1e6), ("m", 1e9))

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


def pick_unit(value_nm):
    """Choose a display unit so that the number lies in ``[1, 1000)``.

    Returns
    -------
    (str, float)
        Unit label and the number of nanometres per unit.
    """
    magnitude = abs(value_nm)
    chosen = _DISPLAY_UNITS[0]
    for label, factor in _DISPLAY_UNITS:
        if magnitude >= factor:
            chosen = (label, factor)
    if not magnitude or not math.isfinite(magnitude):
        chosen = ("nm", 1.0)
    return chosen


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
