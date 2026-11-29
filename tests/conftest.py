# -*- coding: utf-8 -*-
"""Shared test configuration.

* The repository root (where the flat modules live) and this directory are
  put on the import path.
* Qt is told to render off-screen unless the caller chose a platform, so the
  suite runs on machines without a display and never pops up windows.
* ``samples`` gives access to the real micrographs in ``artifacts/`` when they
  are present; tests that need them are skipped otherwise, because that
  folder is deliberately not part of the repository.
"""

import glob
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for path in (ROOT, HERE):
    if path not in sys.path:
        sys.path.insert(0, path)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.environ["QT_QPA_PLATFORM"] == "offscreen" and "QT_QPA_FONTDIR" not in os.environ:
    # The off-screen platform has no fonts of its own; without this, snapshots
    # show boxes instead of text.
    fonts = os.path.join(os.environ.get("WINDIR", ""), "Fonts")
    if os.path.isdir(fonts):
        os.environ["QT_QPA_FONTDIR"] = fonts

# pytest-qt and NanoPeriod must use the same Qt binding (two bindings cannot
# share a process).  Unless told otherwise, pick the first installed one in
# NanoPeriod's own order of preference.  Set PYTEST_QT_API to test another.
if "PYTEST_QT_API" not in os.environ:
    from importlib.util import find_spec
    for binding in ("PyQt6", "PySide6", "PyQt5", "PySide2"):
        if find_spec(binding) is not None:
            os.environ["PYTEST_QT_API"] = binding.lower()
            break

SAMPLE_DIR = os.path.join(ROOT, "artifacts")

#: file name -> (pixel size in nm/px from the metadata, scale-bar label,
#: bar length in px, first row of the annotation panel)
KNOWN_SAMPLES = {
    "IrPS-40-1001.tif": (1.860833, "100 nm", 54.0, 702),
    "Pt100PS25-1-75-c40o30-2.tif": (4.164574, "200 nm", 48.0, 698),
    "Pt100PS25-1-75-c40o30-1.tif": (11.53677, u"1 µm", 87.0, 698),
    "69oldthin-5.tif": (0.8175283, "300 nm", 368.0, 2762),
    # A cross-section with a measurement label drawn onto the micrograph,
    # which must not be mistaken for an annotation panel.
    "R140-3-60-xs-c8o32-0.tif": (2.314497, "100 nm", 43.0, 691),
}


def sample_paths():
    return sorted(path for path in glob.glob(os.path.join(SAMPLE_DIR, "*.tif"))
                  if os.path.basename(path) in KNOWN_SAMPLES)


@pytest.fixture(params=sorted(KNOWN_SAMPLES))
def sample(request):
    """Path and known facts of one real sample image (skipped if absent)."""
    path = os.path.join(SAMPLE_DIR, request.param)
    if not os.path.exists(path):
        pytest.skip("sample image %s is not available" % request.param)
    return (path,) + KNOWN_SAMPLES[request.param]
