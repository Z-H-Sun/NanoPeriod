# -*- coding: utf-8 -*-
"""Shared test configuration.

* The repository root (where the flat modules live) and this directory are
  put on the import path.
* Qt is told to render off-screen unless the caller chose a platform, so the
  suite runs on machines without a display and never pops up windows.
* ``sample`` and ``lossy_sample`` give access to the real micrographs in
  ``artifacts/`` when they are present, with what is known about them
  (``artifacts/samples.json``); tests that need them are skipped otherwise,
  because that folder is deliberately not part of the repository.
"""

import io
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")
for path in (SRC, HERE):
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

#: The real micrographs in ``artifacts/`` and what is known about them, read
#: from ``artifacts/samples.json``, which is not part of the repository either
#: (empty without it: the tests that need them are skipped).  It holds
#: ``{"known": {file name: entry}, "lossy": {file name: entry}}``, each entry
#: with the scale-bar label (``"label"``), the bar length in px
#: (``"bar_pixels"``) and the first row of the annotation panel
#: (``"panel_row"``); a known sample also has the pixel size in nm/px from its
#: metadata (``"nm_per_pixel"``) and may have its reference spacing and SD in
#: nm (``"spacing"``, ``"spacing_sd"``).  ``"note"`` says what makes a sample
#: special.
SAMPLE_LIST = os.path.join(SAMPLE_DIR, "samples.json")


def _load_samples():
    try:
        with io.open(SAMPLE_LIST, encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, ValueError):
        return {}, {}
    return data.get("known", {}), data.get("lossy", {})


_KNOWN, _LOSSY = _load_samples()

#: file name -> (pixel size in nm/px from the metadata, scale-bar label,
#: bar length in px, first row of the annotation panel)
KNOWN_SAMPLES = dict((name, (entry["nm_per_pixel"], entry["label"], entry["bar_pixels"],
                             entry["panel_row"])) for name, entry in _KNOWN.items())

#: file name -> (spacing, its SD) in nm, the reference values of the analysis
#: of the whole micrograph, for the known samples that have them.
SAMPLE_SPACINGS = dict((name, (entry["spacing"], entry["spacing_sd"]))
                       for name, entry in _KNOWN.items() if "spacing" in entry)

#: Samples that went through JPEG on the way (8 x 8 block artefacts, panel
#: background 250..255 instead of 255), mostly without metadata.
#: file name -> (scale-bar label, bar length in px, first row of the panel)
LOSSY_SAMPLES = dict((name, (entry["label"], entry["bar_pixels"], entry["panel_row"]))
                     for name, entry in _LOSSY.items())


def _sample_path(name):
    """The path of the sample image *name*, or a skip if there is none."""
    if name is None:
        pytest.skip("no list of sample images (artifacts/samples.json)")
    path = os.path.join(SAMPLE_DIR, name)
    if not os.path.exists(path):
        pytest.skip("sample image %s is not available" % name)
    return path


@pytest.fixture(params=sorted(KNOWN_SAMPLES) or [None])
def sample(request):
    """Path and known facts of one real sample image (skipped if absent)."""
    return (_sample_path(request.param),) + KNOWN_SAMPLES[request.param]


@pytest.fixture(params=sorted(LOSSY_SAMPLES) or [None])
def lossy_sample(request):
    """Path and known facts of one lossily compressed sample (skipped if absent)."""
    return (_sample_path(request.param),) + LOSSY_SAMPLES[request.param]


@pytest.fixture(autouse=True)
def _no_dialog_on_loading(monkeypatch):
    """The program opens the calibration dialog by itself for an image it
    cannot crop or calibrate; a modal dialog that nobody answers would hang
    the run.  Tests of that switch it on again and answer the dialog."""
    import gui_controller
    monkeypatch.setattr(gui_controller.Controller, "ask_when_undetected", False)
    yield
