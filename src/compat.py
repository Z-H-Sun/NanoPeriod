# -*- coding: utf-8 -*-
"""Version shims, gathered in one place.

NanoPeriod supports Python 3.6+ together with the package versions that were
current for it (NumPy 1.13+, SciPy 1.1+, Matplotlib 3.1+, Pillow 5+).  Whenever
an API differs between old and new releases, the difference is resolved *here*
so that the rest of the code base can stay free of version checks.

Nothing in this module may import a GUI toolkit.
"""

from functools import partial

from numpy import fft as _numpy_fft
from PIL import Image

__all__ = ["fft", "rfft2", "irfft2", "rfftfreq", "dct2", "slow_fft_warnings", "RESAMPLE_BOX", "constrained_figure", "pause_layout",
           "run_layout_once", "layout_at_next_draw", "keep_drawn_layout", "prepare_clear",
           "pixel_ratio", "legend_handles", "registered_colormaps", "get_colormap",
           "set_canvas_cursor", "drop_pending_draw", "font_key", "picture_size",
           "toolbar_label", "set_toolbar_label"]


# ---------------------------------------------------------------------------
# FFT
# ---------------------------------------------------------------------------
def _pick_fft_module():
    """Return the module for ``fftfreq``, ``next_fast_len`` and the cosine
    transforms (and, if it is ``scipy.fft``, the Fourier transforms).

    ``scipy.fft`` (SciPy >= 1.4) is preferred.  On older SciPy the name
    ``scipy.fft`` is a legacy *function*, so it lacks ``fft2`` and we fall back
    to ``scipy.fftpack``.
    """
    from scipy import fft as module
    if hasattr(module, "fft2") and hasattr(module, "fftfreq"):
        return module
    import scipy.fftpack as module
    return module


fft = _pick_fft_module()
#: Whether ``fft`` is ``scipy.fft``: pocketfft (fast for any size), single
#: precision kept, and its transforms can use all processor cores (its
#: ``workers``, -1: as many as there are).  The transforms give the same
#: numbers on one core or many.
SCIPY_FFT = hasattr(fft, "rfft2")
_ALL_CORES = {"workers": -1} if SCIPY_FFT else {}
# The transform of real data (half the spectrum): from scipy.fft, or else from
# NumPy (scipy.fftpack has no rfft2, and its rfftfreq means something else),
# which works in double precision and on one core.
if SCIPY_FFT:
    rfft2 = partial(fft.rfft2, **_ALL_CORES)
    irfft2 = partial(fft.irfft2, **_ALL_CORES)
else:
    rfft2 = _numpy_fft.rfft2
    irfft2 = _numpy_fft.irfft2
rfftfreq = _numpy_fft.rfftfreq
#: Whether NumPy's transforms are pocketfft (NumPy 1.17 and later: its module
#: ``numpy.fft.pocketfft`` in 1.17, ``_pocketfft`` from then on).  Before,
#: they were FFTPACK's (``fftpack_lite``), which take the time of a plain
#: Fourier sum for a large prime factor of the size: seconds where pocketfft
#: takes a fraction of one.  (``rfft2`` and ``irfft2`` themselves are in every
#: NumPy, ``rfftfreq`` from 1.8.)
NUMPY_POCKETFFT = hasattr(_numpy_fft, "_pocketfft") or hasattr(_numpy_fft, "pocketfft")


def slow_fft_warnings(scipy_fft=None, numpy_pocketfft=None):
    """Why the Fourier transforms of the analysis are slower than they could
    be with newer packages, a sentence each; none if they are not.  (The
    arguments, for testing, stand for SCIPY_FFT and NUMPY_POCKETFFT.)

    Before SciPy 1.4, rfft2 and irfft2 are NumPy's (before NumPy 1.17
    FFTPACK's, see NUMPY_POCKETFFT), and the cosine transforms (dct2) are
    SciPy's FFTPACK, which is just as slow for a large prime factor.  The
    high-pass filter (``spectrum.flat_field``) mostly gives them a fast size
    (``fft.next_fast_len``), but not for a region at most about 10 spacings
    across: there it doubles the region, which keeps its prime factors."""
    scipy_fft = SCIPY_FFT if scipy_fft is None else scipy_fft
    numpy_pocketfft = NUMPY_POCKETFFT if numpy_pocketfft is None else numpy_pocketfft
    if scipy_fft:
        return []
    warnings = ["SciPy is older than 1.4 (no scipy.fft): the Fourier transforms run on "
                "one processor core and in double precision, and the high-pass filter "
                "of a region at most about 10 spacings across whose width or height has "
                "a large prime factor (for example 2762 = 2 x 1381) can take many seconds. "
                "SciPy 1.4 or later makes the analysis faster."]
    if not numpy_pocketfft:
        warnings.append("NumPy is older than 1.17: a region whose width or height has a "
                        "large prime factor (for example 2762 = 2 x 1381) takes far longer "
                        "to transform. NumPy 1.17 or later does not have this problem.")
    return warnings


def dct2(data, inverse=False):
    """The orthonormal 2-D discrete cosine transform of type II of *data*
    (with *inverse*, its inverse).  Single precision stays single.

    ``dctn`` and ``idctn`` exist only in ``scipy.fft`` (SciPy >= 1.4); the
    1-D transforms, which ``scipy.fftpack`` has too, do the same one axis
    after the other.
    """
    if hasattr(fft, "dctn"):
        return (fft.idctn if inverse else fft.dctn)(data, type=2, norm="ortho", **_ALL_CORES)
    transform = fft.idct if inverse else fft.dct
    return transform(transform(data, type=2, axis=0, norm="ortho"), type=2, axis=1,
                     norm="ortho")


# ---------------------------------------------------------------------------
# Pillow
# ---------------------------------------------------------------------------
# Pillow 9.1 moved the resampling constants into ``Image.Resampling`` and
# Pillow 10 removed some of the old aliases.
_RESAMPLING = getattr(Image, "Resampling", Image)
RESAMPLE_BOX = _RESAMPLING.BOX


# ---------------------------------------------------------------------------
# Matplotlib
# ---------------------------------------------------------------------------
def constrained_figure(pads=None, **kwargs):
    """Create a :class:`matplotlib.figure.Figure` using constrained layout,
    with the spacing *pads* (a dict of ``w_pad``, ``h_pad``, ``wspace`` and
    ``hspace``) instead of Matplotlib's settings, if given.

    ``Figure(constrained_layout=True)`` (or a dict of the spacing) is
    understood by every Matplotlib release since 2.2; the newer
    ``layout="constrained"`` spelling (3.5+) is deliberately avoided.
    Matplotlib is imported lazily so that the numerical core can be used
    without it.
    """
    from matplotlib.figure import Figure
    figure = Figure(constrained_layout=dict(pads) if pads else True, **kwargs)
    figure.compat_layout_pads = dict(pads) if pads else None
    return figure


def _constrained_flag_on(figure):
    """Switch the constrained layout of a figure made by
    :func:`constrained_figure` on again, with its spacing (before Matplotlib
    3.6, where the layout is a flag: switched on with ``True`` it would take
    Matplotlib's settings again)."""
    pads = getattr(figure, "compat_layout_pads", None)
    figure.set_constrained_layout(dict(pads) if pads else True)


def pause_layout(figure):
    """Switch the automatic layout of a figure off, keeping the positions the
    axes have now; returns a function that switches it on again.

    Matplotlib 3.6 introduced layout engines; before, constrained layout was
    a flag of the figure.
    """
    if hasattr(figure, "get_layout_engine"):
        engine = figure.get_layout_engine()
        if engine is None:
            return lambda: None
        # "none" leaves a placeholder that remembers how color bars were made,
        # so that the engine can be put back.
        figure.set_layout_engine("none")
        return lambda: figure.set_layout_engine(engine)
    if figure.get_constrained_layout():
        figure.set_constrained_layout(False)
        return lambda: _constrained_flag_on(figure)
    return lambda: None


def _layout_engine(figure):
    """The constrained layout of a figure: its layout engine (Matplotlib 3.6
    and later) or ``True`` (before, where it is a flag), or ``None`` if the
    figure has none.  It is remembered on the figure the first time
    (``compat_layout_engine``), since switching the layout off forgets it."""
    remembered = getattr(figure, "compat_layout_engine", None)
    if remembered is not None:
        return remembered
    if hasattr(figure, "get_layout_engine"):
        engine = figure.get_layout_engine()
        if engine is None or not type(engine).__name__.startswith("Constrained"):
            return None
    elif figure.get_constrained_layout():
        engine = True
    else:
        return None
    figure.compat_layout_engine = engine
    return engine


def run_layout_once(figure):
    """Lay a figure out once by its constrained layout and switch the layout
    off, so that the axes keep these positions in the following drawings.
    Returns False (and does nothing) for a figure without one."""
    engine = _layout_engine(figure)
    if engine is None:
        return False
    if engine is True:
        _constrained_flag_on(figure)
        figure.execute_constrained_layout()
        figure.set_constrained_layout(False)
    else:
        engine.execute(figure)
        figure.set_layout_engine("none")
    return True


def layout_at_next_draw(figure):
    """Switch a figure's constrained layout on again, so that the next drawing
    lays it out (then :func:`keep_drawn_layout`).  Returns False (and does nothing)
    for a figure without one."""
    engine = _layout_engine(figure)
    if engine is None:
        return False
    if engine is True:
        _constrained_flag_on(figure)
    else:
        figure.set_layout_engine(engine)
    return True


def keep_drawn_layout(figure):
    """Switch a figure's automatic layout off, keeping the positions the axes
    have now."""
    if hasattr(figure, "get_layout_engine"):
        figure.set_layout_engine("none")
    else:
        figure.set_constrained_layout(False)


def prepare_clear(figure):
    """Call before clearing a figure whose layout :func:`run_layout_once`
    switched off and drawing it anew.  Before Matplotlib 3.4, plots take part
    in constrained layout only if they were made while it was on, and
    clearing the figure frees their places in it only while it is on; so
    there (where the layout is a flag) it is switched on again."""
    if getattr(figure, "compat_layout_engine", None) is True:
        _constrained_flag_on(figure)


def picture_size(canvas):
    """``(width, height)`` of the picture Matplotlib makes for the figure on
    *canvas*: the figure's size in pixels, truncated (Agg allocates no
    fraction of a pixel).  Since Matplotlib 3.5, ``get_width_height`` gives
    that size divided by the display scaling unless ``physical=True``; before,
    it has no argument and gives the size as it is, in any backend."""
    try:
        return tuple(canvas.get_width_height(physical=True))
    except TypeError:
        return tuple(canvas.get_width_height())


def pixel_ratio(canvas):
    """Physical pixels per logical pixel of a Matplotlib canvas, e.g. 1.25 at
    a display scaling of 125 % (``device_pixel_ratio`` since Matplotlib 3.5,
    ``_dpi_ratio`` of the Qt canvas before; 1.0 where neither exists)."""
    return float(getattr(canvas, "device_pixel_ratio", None)
                 or getattr(canvas, "_dpi_ratio", None) or 1.0)


def set_canvas_cursor(canvas, cursor):
    """Show one of Matplotlib's cursors (``backend_tools.cursors``) over a
    canvas (``canvas.set_cursor`` since Matplotlib 3.5; its toolbar's before,
    and nothing without a toolbar)."""
    if hasattr(canvas, "set_cursor"):
        canvas.set_cursor(cursor)
    elif getattr(canvas, "toolbar", None) is not None:
        canvas.toolbar.set_cursor(cursor)


def drop_pending_draw(canvas):
    """Forget that a Matplotlib canvas has a drawing pending from
    ``draw_idle``: the queued call then does nothing.  (``_draw_pending`` is
    a private flag that some of Matplotlib's canvases keep; nothing happens
    for a canvas or a Matplotlib release without it.)"""
    if hasattr(canvas, "_draw_pending"):
        canvas._draw_pending = False


def toolbar_label(toolbar):
    """The label in which Matplotlib's Qt toolbar writes its messages (the
    coordinates of the pointer), or ``None``: a toolbar made without
    coordinates, or a Matplotlib release that keeps it elsewhere.
    (``locLabel`` is not documented, but the same from Matplotlib 2 on.)"""
    return getattr(toolbar, "locLabel", None)


def set_toolbar_label(toolbar, label):
    """Have Matplotlib's Qt toolbar write its messages into *label* from now
    on, in place of the label of :func:`toolbar_label` (its ``set_message``
    writes into ``locLabel``)."""
    toolbar.locLabel = label


def font_key(font):
    """A string that tells Matplotlib font properties apart, for caching
    measurements (their fontconfig pattern; ``repr`` where there is none)."""
    if hasattr(font, "get_fontconfig_pattern"):
        return font.get_fontconfig_pattern()
    return repr(font)


def legend_handles(legend):
    """The handles (keys) of a Matplotlib legend, in the order of its texts
    (``legend_handles`` since Matplotlib 3.7, ``legendHandles`` before)."""
    handles = getattr(legend, "legend_handles", None)
    return list(handles if handles is not None else getattr(legend, "legendHandles", []))


def registered_colormaps():
    """Names of all color maps registered with Matplotlib, reversed variants
    (``..._r``) included, in no particular order: the registry
    ``matplotlib.colormaps`` since 3.5; before, the dictionary behind it,
    ``cm._cmap_registry`` (3.3 and 3.4, private: what ``pyplot.colormaps``
    reads; its public wrapper ``cm.cmap_d`` warns of its deprecation on
    every access), or ``cm.cmap_d`` itself (before 3.3, when it was a plain
    dictionary).  (``pyplot.colormaps`` is not used: the program does
    without pyplot.)"""
    import matplotlib
    registry = getattr(matplotlib, "colormaps", None)
    if registry is not None:
        return list(registry)
    from matplotlib import cm
    registry = getattr(cm, "_cmap_registry", None)
    if registry is None:
        registry = getattr(cm, "cmap_d", {})
    return list(registry)


def get_colormap(name):
    """The Matplotlib color map registered as *name*.

    Raises
    ------
    ValueError
        If there is none of that name (also where Matplotlib itself raises a
        KeyError or TypeError).
    """
    import matplotlib
    registry = getattr(matplotlib, "colormaps", None)
    try:
        if registry is not None:
            return registry[name]
        from matplotlib import cm
        return cm.get_cmap(name)
    except (KeyError, TypeError) as error:
        raise ValueError("Unknown color map: %r (%s)" % (name, error))
