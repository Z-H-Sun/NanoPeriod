# -*- coding: utf-8 -*-
"""Brightness and contrast for *viewing* a micrograph.

Two ways of mapping grey levels to the screen are offered:

``native_limits``
    Black is level 0 and white is the nominal maximum of the file (255 for
    8-bit data).  The image looks exactly as it was saved.

``auto_contrast_limits``
    Automatic brightness/contrast: a *linear* stretch between two percentiles
    of the histogram.  A small fraction of the pixels (0.35 % by default, the
    same default as ImageJ's "Enhance Contrast") is allowed to saturate, half
    of it at the dark end and half at the bright end, so that a few hot or
    dead pixels cannot compress the scale.  Brightness (the centre of the
    window) and contrast (its width) follow from the two limits.

The stretch is linear on purpose: unlike histogram equalisation or a gamma
curve it does not change the relative intensities, so what is displayed
remains a faithful picture of the signal.

The limits only affect the display.  The Fourier analysis always uses the
original, unclipped grey levels: clipping would distort the signal and add
spurious harmonics.
"""

import numpy as np

__all__ = ["DEFAULT_SATURATED_PERCENT", "native_limits", "auto_contrast_limits", "apply_limits",
           "to_uint8"]

#: Total percentage of pixels allowed to saturate (both ends together).
DEFAULT_SATURATED_PERCENT = 0.35

# Percentiles of a large image are estimated from at most this many pixels.
_MAX_SAMPLES = 1000000
#: :func:`to_uint8` maps the range between these percentiles to 0 ... 255.
#: Data centered on zero with long tails (a flat-fielded region) would spend
#: most of the 256 levels on a few extreme pixels if the whole range were
#: mapped.
UINT8_PERCENTILES = (0.01, 99.99)


def native_limits(max_level=255.0):
    """Display limits that reproduce the file as saved: ``(0, max_level)``."""
    return 0.0, float(max_level)


def auto_contrast_limits(gray, saturated_percent=DEFAULT_SATURATED_PERCENT):
    """Limits of an automatic linear contrast stretch.

    Parameters
    ----------
    gray : ndarray
        Grey levels of the region to display (the cropped micrograph).
    saturated_percent : float
        Total percentage of pixels that may be clipped, split equally between
        the dark and the bright end.

    Returns
    -------
    (low, high) : (float, float)
        Grey levels mapped to black and to white, with ``high > low``.

    Notes
    -----
    For large images a regular sub-grid of about a million pixels is used,
    which leaves the percentiles unchanged for all practical purposes.
    """
    gray = np.asarray(gray)
    if gray.size == 0:
        return 0.0, 1.0
    step = max(1, int(np.ceil(np.sqrt(gray.size / float(_MAX_SAMPLES)))))
    sample = gray[::step, ::step] if gray.ndim == 2 else gray.ravel()[::step]
    tail = 0.5 * float(saturated_percent)
    low, high = np.percentile(sample, [tail, 100.0 - tail])
    low, high = float(low), float(high)
    if not high > low:
        # Nearly constant image: fall back to the full range of the data.
        low, high = float(sample.min()), float(sample.max())
    if not high > low:
        high = low + 1.0
    return low, high


def to_uint8(data):
    """An array of any range as 8 bits, for display: the levels between the
    percentiles :data:`UINT8_PERCENTILES` mapped linearly to 0 ... 255, the
    few beyond them clipped (see :func:`apply_limits`)."""
    data = np.asarray(data)
    step = max(1, int(np.ceil(np.sqrt(data.size / float(_MAX_SAMPLES)))))
    low, high = (float(value) for value in np.percentile(data[::step, ::step], UINT8_PERCENTILES))
    if not high > low:
        low, high = float(data.min()), float(data.max())
    if not high > low:
        high = low + 1.0
    return apply_limits(data, low, high)


def apply_limits(gray, low, high):
    """Render grey levels to 8-bit using display limits.

    Mainly useful for exporting or testing; on screen the same mapping is
    done by the plotting library.

    Returns
    -------
    ndarray of uint8
        ``0`` for levels ``<= low``, ``255`` for levels ``>= high``, linear in
        between.
    """
    scaled = (np.asarray(gray, dtype=np.float64) - low) * (255.0 / (high - low))
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)
