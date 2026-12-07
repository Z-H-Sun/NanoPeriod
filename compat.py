# -*- coding: utf-8 -*-
"""Version shims, gathered in one place.

NanoPeriod supports Python 3.6+ together with the package versions that were
current for it (NumPy 1.13+, SciPy 1.1+, Matplotlib 3.1+, Pillow 5+).  Whenever
an API differs between old and new releases, the difference is resolved *here*
so that the rest of the code base can stay free of version checks.

Nothing in this module may import a GUI toolkit.
"""

from numpy import fft as _numpy_fft
from PIL import Image

__all__ = ["fft", "rfft2", "rfftfreq", "RESAMPLE_BOX", "constrained_figure",
           "enable_constrained_layout", "freeze_layout", "pixel_ratio", "legend_handles", "registered_colormaps",
           "get_colormap"]


# ---------------------------------------------------------------------------
# FFT
# ---------------------------------------------------------------------------
def _pick_fft_module():
    """Return a module providing ``fft2``, ``fftfreq`` and ``fftshift``.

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
# The transform of real data (half the spectrum): from scipy.fft, where single
# precision stays single, or else from NumPy (scipy.fftpack has no rfft2, and
# its rfftfreq means something else).
rfft2 = getattr(fft, "rfft2", None) or _numpy_fft.rfft2
rfftfreq = _numpy_fft.rfftfreq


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


def enable_constrained_layout(figure):
    """Switch the constrained layout of a figure made by
    :func:`constrained_figure` on again, with its spacing (before Matplotlib
    3.6, where the layout is a flag: switched on with ``True`` it would take
    Matplotlib's settings again)."""
    pads = getattr(figure, "compat_layout_pads", None)
    figure.set_constrained_layout(dict(pads) if pads else True)


def freeze_layout(figure):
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
        return lambda: enable_constrained_layout(figure)
    return lambda: None


def pixel_ratio(canvas):
    """Physical pixels per logical pixel of a Matplotlib canvas, e.g. 1.25 at
    a display scaling of 125 % (``device_pixel_ratio`` since Matplotlib 3.5,
    ``_dpi_ratio`` of the Qt canvas before; 1.0 where neither exists)."""
    return float(getattr(canvas, "device_pixel_ratio", None)
                 or getattr(canvas, "_dpi_ratio", None) or 1.0)


def legend_handles(legend):
    """The handles (keys) of a Matplotlib legend, in the order of its texts
    (``legend_handles`` since Matplotlib 3.7, ``legendHandles`` before)."""
    handles = getattr(legend, "legend_handles", None)
    return list(handles if handles is not None else getattr(legend, "legendHandles", []))


def registered_colormaps():
    """Names of all color maps registered with Matplotlib, reversed variants
    (``..._r``) included, in no particular order (the registry
    ``matplotlib.colormaps`` since 3.5, ``cm.cmap_d`` before)."""
    import matplotlib
    registry = getattr(matplotlib, "colormaps", None)
    if registry is not None:
        return list(registry)
    from matplotlib import cm
    return list(getattr(cm, "cmap_d", {}))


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
