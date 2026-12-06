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

__all__ = ["fft", "rfft2", "rfftfreq", "RESAMPLE_BOX", "constrained_figure"]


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
def constrained_figure(**kwargs):
    """Create a :class:`matplotlib.figure.Figure` using constrained layout.

    ``Figure(constrained_layout=True)`` is understood by every Matplotlib
    release since 2.2; the newer ``layout="constrained"`` spelling (3.5+) is
    deliberately avoided.  Matplotlib is imported lazily so that the numerical
    core can be used without it.
    """
    from matplotlib.figure import Figure
    return Figure(constrained_layout=True, **kwargs)
