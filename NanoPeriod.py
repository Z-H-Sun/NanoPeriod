#!/usr/bin/env python3
"""Measure the repeat distance of SEM line patterns from a radial power spectrum.

Install: python -m pip install numpy scipy matplotlib pillow
GUI:     PyQt (6/5/4; preferred) or tkinter (fallback).
Run:     python sem_spacing.py [--gui auto|qt|tk] [micrograph.tif]
Optional: install Tesseract on PATH
to read scalebar labels automatically. All physical lengths in the interface are nm.
The first image plane is used; pixel pitch is assumed equal along x and y.

Open the image, check the cropped boundary, drag an ROI, then click Analysis.
The full cropped frame is the initial ROI. Switch off Square when drawing for
a rectangle. Band-pass limits are real-space periods in nm. The Fourier map
is masked outside this annulus. The CSV keeps the original full radial profile
and marks in-band bins by their mean radius. Background subtraction estimates
a broad lower envelope of the radial power profile before fitting.

The default peak is the most prominent one, or a detectable lower-frequency
fundamental when the dominant peak matches its second to fourth harmonic.
Select another candidate in the peak menu, or constrain the spacing range and
rerun Analysis. The cyan circle on the spectrum marks the fitted frequency.
The PNG exports this spectrum alone. CSV coordinates use an upper-left origin,
including the left/top ROI edges and excluding the right/bottom edges.

Analysis uses mean removal, a separable Hann taper, FFT power, and the mean
power per Fourier pixel in each circular annulus. Frequencies are in cycles
per unit length. A Gaussian plus a local linear floor is fitted to linear
power. The apparent period spread is sigma_f/f0**2 (first-order propagation);
it includes windowing, disorder, and other contributions to ring width.
"""
#from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import io
from pathlib import Path
import re
import shutil
import subprocess
import sys
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage, optimize, signal, fft
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle, Circle
if not hasattr(fft, "fft2"): # older SciPy compatibility
    import scipy.fftpack as fft

SCALEBAR_ZOOM_FOR_OCR = 2.0

UNIT_NM = {"m": 1e9, "mm": 1e6, "um": 1e3, "µm": 1e3, "μm": 1e3,
           "nm": 1., "pm": 1e-3, "fm": 1e-6, "å": .1}
LENGTH = (r"([+]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:e[+-]?\d+)?)\s*"
          r"(mm|[uµμ]m|nm|pm|fm|m|å)\b")


def nm_value(match):
    value = float(match[1].replace(",", ".")) * UNIT_NM[match[2].lower()]
    return value if np.isfinite(value) and value > 0 else None


def read_image(path):
    """Use the calibrated Zeiss field, avoiding beam/FIB and print-DPI tags."""
    with Image.open(path) as im:
        tags = getattr(im, "tag_v2", {})
        texts = []
        for key in (34118, 34119, 270):
            value = tags.get(key, "")
            if isinstance(value, bytes):
                value = value.decode("utf-16-le" if b"\x00" in value[:20]
                                     else "latin-1", errors="replace")
            texts.append(str(value).replace("\x00", ""))
        meta = re.search(r"(?im)^\s*Image Pixel Size\s*[:=]\s*" + LENGTH,
                         "\n".join(texts))
        if im.mode == "P" or len(im.getbands()) > 1:
            im = im.convert("RGB").convert("F")
        a = np.asarray(im, dtype=np.float32).copy()
    if a.ndim != 2 or min(a.shape) < 32 or not np.isfinite(a).all():
        raise ValueError("Use a finite grayscale or RGB image at least 32 × 32 pixels.")
    return a, nm_value(meta) if meta else None


def detect_footer(a):
    """Locate a contiguous, nearly uniform light/dark bottom annotation panel."""
    h, w = a.shape
    start = h // 2
    v = a[start:, ::max(1, w // 1000)]
    low, high = np.percentile(a[::max(1, h // 300)], [0.5, 99.5])
    if high <= low:
        low, high = a.min(), a.max()
    if high <= low:
        return h
    tol = .035 * (high - low)
    for mask in (v >= high - tol, v <= low + tol):
        solid = mask.mean(axis=1) >= .64
        # Bridge short gaps made by lettering, including dark logo rows.
        joined = ndimage.binary_closing(np.pad(solid, (0, 5), mode="edge"),
                                        structure=np.ones(5))[:len(solid)]
        # Closing erodes the last rows at the border; inspect the actual tail.
        runs = np.flatnonzero(np.diff(np.r_[False, joined, False])).reshape(-1, 2)
        for lo, hi in runs[::-1]:
            if hi >= len(solid)-3 and hi-lo >= 8 and lo > 0:
                return start + int(lo)
    return h


#@dataclass
class Bar:
    """
    x0: float
    x1: float
    y: int
    label_nm: float | None
    """
    def __init__(self, x0, x1, y, label_nm):
        self.x0 = x0
        self.x1 = x1
        self.y = y
        self.label_nm = label_nm

    @property
    def pixels(self):
        return self.x1 - self.x0


def segments(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def bar_label(a, cut, left, right, top, bottom):
    exe = shutil.which("tesseract")
    if not exe:
        return None
    pad = max(14, int(.35*(right-left)))
    x0, x1 = max(0, left-pad), min(a.shape[1], right+pad+1)
    # Try nearby text above and below the bar independently.
    for y0, y1 in [(max(cut, top-55), top), (bottom, min(len(a), bottom+55))]:
        region = a[y0:y1, x0:x1]
        if region.size < 20 or np.ptp(region) == 0:
            continue
        u8 = np.uint8((region-region.min())/np.ptp(region)*255)
        img = Image.fromarray(u8)
        if np.median(u8) < 128:
            img = ImageOps.invert(img)
        img = ImageOps.expand(img, 3, fill=255)
        img = img.resize((int(img.width*SCALEBAR_ZOOM_FOR_OCR), int(img.height*SCALEBAR_ZOOM_FOR_OCR)), Image.LANCZOS) # `Image.Resampling.LANCZOS` is the preferred expression for the latest PIL version, but `Image.LANCZOS` is still supported for backward compatibility. An overly safe alternative would be `getattr(Image, "Resampling", Image).LANCZOS)`
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        try:
            run = subprocess.run([exe, "stdin", "stdout", "--psm", "7"],
                                 input=buf.getvalue(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=4)
            m = re.fullmatch(r"\s*" + LENGTH + r"[.\s]*",
                             run.stdout.decode(errors="replace"), re.I)
            if m:
                return nm_value(m)
        except (OSError, subprocess.TimeoutExpired):
            break
    return None


def detect_bar(a, cut):
    """Find isolated horizontal bars. End caps are measured center to center."""
    panel = a[cut:]
    if len(panel) < 4:
        return None
    bg = np.median(panel)
    contrast = np.abs(panel-bg)
    peak = np.percentile(contrast, 99.5)
    if peak <= 0:
        return None
    ink = contrast > .50*peak
    h, w = ink.shape
    candidates = {}
    for y, row in enumerate(ink):
        for l, r in segments(row):
            width = r-l
            if not max(12, w//100) <= width <= .7*w:
                continue
            # Measure the columns continuing past the line on adjacent rows.
            above = y
            while above > 0 and ink[above-1,l:r].mean() > .9:
                above -= 1
            below = y+1
            while below < h and ink[below,l:r].mean() > .9:
                below += 1
            if below-above > max(8, width//6):
                continue
            key = (above, int(l), int(r))
            if key in candidates:
                continue
            adj = [ink[j,l:r] for j in (above-2, below+1) if 0 <= j < h]
            if not adj:
                continue
            ends = segments(np.logical_or.reduce(adj))
            capped = (len(ends) == 2 and ends[0,0] == 0 and ends[-1,1] == width
                      and max(ends[:,1]-ends[:,0]) < .2*width)
            if not capped and any(row.mean() > .15 for row in adj):
                continue
            xl, xr = float(l), float(r)
            if capped:
                xl = l + (ends[0].sum()-1)/2
                xr = l + (ends[-1].sum()-1)/2
            top, bottom = above, below
            if capped:
                ix = [int(round(xl)), int(round(xr))]
                while top and ink[top-1,ix].all():
                    top -= 1
                while bottom < h and ink[bottom,ix].all():
                    bottom += 1
            candidates[key] = (capped, width, xl, xr, cut+y, cut+top, cut+bottom)
    if candidates:
        capped, width, xl, xr, y, top, bottom = max(candidates.values())
        label = bar_label(a, cut, int(xl), int(xr), top, bottom)
        return Bar(xl, xr, y, label)
    return None


#@dataclass
class Result:
    """
    power: np.ndarray
    freq: np.ndarray
    raw: np.ndarray
    background: np.ndarray
    counts: np.ndarray
    in_band: np.ndarray
    fitted: np.ndarray
    f0: float
    sigma: float
    pitch: float
    band: tuple | None
    candidates: np.ndarray
    notes: list
    """
    def __init__(self, power, freq, raw, background, counts, in_band, fitted, f0, sigma, pitch, band, candidates, notes):
        self.power = power
        self.freq = freq
        self.raw = raw
        self.background = background
        self.counts = counts
        self.in_band = in_band
        self.fitted = fitted
        self.f0 = f0
        self.sigma = sigma
        self.pitch = pitch
        self.band = band
        self.candidates = candidates
        self.notes = notes

    @property
    def spacing(self):
        return 1/self.f0

    @property
    def spread(self):
        return self.sigma/self.f0**2


def analyze(roi, pitch, band=None, subtract=False, target_nm=None):
    """band=(shortest, longest period in nm). Internal frequencies: cycles/px."""
    h, w = roi.shape
    if min(h, w) < 32:
        raise ValueError("Select at least 32 pixels along each ROI dimension.")
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("Pixel size must be positive and finite.")
    if band and not (np.isfinite(band).all() and 0 < band[0] < band[1]):
        raise ValueError("Enter a positive minimum spacing smaller than the maximum.")
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    centered = (roi - np.sum(roi*win, dtype=float)/win.sum(dtype=float))*win
    power = np.abs(fft.fft2(centered))**2 / np.sum(win**2, dtype=float)
    rad = np.hypot(fft.fftfreq(h)[:,None], fft.fftfreq(w))
    df = 1/min(h, w)
    # Bin at the coarser frequency resolution, using each pixel's actual radius.
    idx = np.rint(rad/df).astype(np.int32)
    disk = rad <= .5
    bins = idx[disk]
    counts = np.bincount(bins)
    good = counts > 0
    f = np.bincount(bins, weights=rad[disk])[good]/counts[good]
    raw = np.bincount(bins, weights=power[disk])[good]/counts[good]
    counts = counts[good]
    low, high = (pitch/band[1], pitch/band[0]) if band else (0, .5)
    in_band = (f >= low) & (f <= high)
    search = np.flatnonzero(in_band & (f >= 2.5*df))
    if len(search) < 7:
        raise ValueError("Fewer than seven resolvable frequency bins. Widen the band or enlarge the ROI.")
    smooth_raw = ndimage.gaussian_filter1d(raw, .85)
    background = np.zeros_like(raw)
    if subtract:
        # A broad grayscale opening estimates the slowly varying lower envelope.
        size = max(11, 2*(len(f)//12)+1)
        background = ndimage.grey_opening(smooth_raw, size=size, mode="nearest")
    profile = raw-background
    smooth = ndimage.gaussian_filter1d(profile, .85)
    peaks, props = signal.find_peaks(smooth[search], prominence=0)
    if not len(peaks):
        raise ValueError("No interior peak. Widen the band or select a different ROI.")
    prominences = props["prominences"]
    residual = (profile-smooth)[search]
    noise = 1.4826*np.median(np.abs(residual-np.median(residual)))
    strength = max(prominences)
    # Include a weaker fundamental when its second/third/fourth harmonic dominates.
    keep = (prominences >= max(.075*strength, 4*noise)) & (prominences > 0)
    # Sparse inner annuli fluctuate more than the well-populated outer ones.
    # Estimate a local noise floor with a conservative effective sample count
    # for conjugate symmetry and correlations introduced by the Hann taper.
    floor = np.maximum(0, smooth_raw[search[peaks]]-prominences)
    keep &= prominences > 4*floor/np.sqrt(np.maximum(1, counts[search[peaks]]/4))
    if not np.any(keep):
        raise ValueError("No peak stands above the profile fluctuations in the selected range.")
    peaks, prominences = search[peaks[keep]], prominences[keep]
    # Small ripples on one broad ring must not become separate candidate orders.
    widths = signal.peak_widths(smooth, peaks, rel_height=.5)[0]
    distinct = []
    for j in np.argsort(-prominences):
        if all(abs(peaks[j]-peaks[k]) > .5*widths[k] for k in distinct):
            distinct.append(j)
    distinct.sort()
    peaks, prominences = peaks[distinct], prominences[distinct]
    strongest = peaks[np.argmax(prominences)]
    chosen = strongest
    if target_nm is not None:
        chosen = peaks[np.argmin(np.abs(f[peaks]-pitch/target_nm))]
    else:
        for p in peaks[peaks < strongest]:
            ratio = f[strongest]/f[p]
            if 2 <= round(ratio) <= 4 and abs(f[strongest]-round(ratio)*f[p]) < max(1.5*df, .025*f[strongest]):
                chosen = p
                break
    width = signal.peak_widths(smooth, [chosen], rel_height=.5)[0][0]
    half = max(4, int(np.ceil(1.25*width)))
    left, right = max(search[0], chosen-half), min(search[-1], chosen+half)
    # Separate resolved neighbors at the valley, without splitting small ripples.
    for neighbor in peaks:
        if neighbor < chosen and chosen-neighbor > .8*width and neighbor >= left:
            left = neighbor + np.argmin(smooth[neighbor:chosen+1])
        if neighbor > chosen and neighbor-chosen > .8*width and neighbor <= right:
            right = min(right, chosen + np.argmin(smooth[chosen:neighbor+1]))
    if right-left < 6 or min(chosen-left, right-chosen) < 2:
        raise ValueError("Too little peak flank to fit. Widen the band or enlarge the ROI.")
    ix = slice(left, right+1)
    # Fit in bin units and normalized intensity to condition the optimization.
    x = (f[ix]-f[chosen])/df
    y = profile[ix]
    scale = np.ptp(y)
    if scale <= 0:
        raise ValueError("The selected peak has zero contrast.")
    y = y/scale
    def model(x, amplitude, center, sigma, floor, slope):
        return floor + slope*x + amplitude*np.exp(-.5*((x-center)/sigma)**2)
    bounds = ([0, x[0]/2, .18, -np.inf, -np.inf],
              [np.inf, x[-1]/2, np.ptp(x)/2, np.inf, np.inf])
    p0 = [1., 0., np.clip(width/2.355, .4, .45*np.ptp(x)), min(y), 0.]
    try:
        params, _ = optimize.curve_fit(model, x, y, p0=p0, bounds=bounds, maxfev=12000)
    except (RuntimeError, ValueError) as exc:
        raise ValueError("Gaussian fit failed. Adjust the band or ROI.") from exc
    f0, sigma = f[chosen]+params[1]*df, params[2]*df
    fitted = np.full_like(f, np.nan)
    fitted[ix] = scale*model(x, *params)
    notes = []
    if sigma < df:
        notes.append("Width near Fourier resolution")
    if sigma/f0 > .2:
        notes.append("Broad peak: spacing SD is approximate")
    if min(f0-f[left], f[right]-f0) < 1.5*sigma:
        notes.append("Fit window clips a peak flank")
    if len(peaks) > 1:
        notes.append(f"{len(peaks)} candidates; inspect peak choice")
    if band:
        power[(rad < low) | (rad > high)] = 0
    return Result(fft.fftshift(power), f, raw, background, counts, in_band, fitted,
                  float(f0), float(sigma), pitch, band, pitch/f[peaks], notes)


def spectrum_axes(ax, r):
    h, w = r.power.shape
    fx = fft.fftshift(fft.fftfreq(w, r.pitch))
    fy = fft.fftshift(fft.fftfreq(h, r.pitch))
    dx, dy = 1/(w*r.pitch), 1/(h*r.pitch)
    pos = r.power[r.power > 0]
    if not len(pos):
        raise ValueError("No power inside the selected band.")
    lo, hi = np.percentile(np.log10(pos), [2, 99.8])
    ax.imshow(np.log10(np.maximum(r.power, 10**lo)), origin="lower",
              cmap="magma", vmin=lo, vmax=max(hi, lo+1e-6),
              extent=(fx[0]-dx/2, fx[-1]+dx/2, fy[0]-dy/2, fy[-1]+dy/2))
    ax.add_patch(Circle((0,0), r.f0/r.pitch, fill=False, color="cyan", lw=.9, ls="--"))
    ax.set(xlabel="Horizontal frequency (cycles/nm)", ylabel="Vertical frequency (cycles/nm)",
           title="FFT power · log₁₀ display")


def result_figure(r):
    fig = Figure(figsize=(10, 4.6), constrained_layout=True)
    ax, profile_ax = fig.subplots(1, 2)
    spectrum_axes(ax, r)
    f = r.freq/r.pitch
    valid = r.in_band & (r.freq > 0)
    profile_ax.plot(f[valid], (r.raw-r.background)[valid], color="#355d8b", lw=1,
                    label="Radial mean" if not np.any(r.background) else "Background-subtracted mean")
    fitted = np.isfinite(r.fitted)
    profile_ax.plot(f[fitted], r.fitted[fitted], color="#cc512c", lw=2,
                    label="Gaussian + local baseline")
    profile_ax.axvline(r.f0/r.pitch, color="#cc512c", ls=":", lw=.9)
    profile_ax.set(xlabel="Radial frequency (cycles/nm)", ylabel="Mean power (a.u.)",
                   title="Azimuthal profile · linear power")
    # Show the fitted ring at a readable scale; toolbar Home restores this view.
    margin = max(3.3*r.sigma, .45*r.f0)
    profile_ax.set_xlim(max(f[valid][0], (r.f0-margin)/r.pitch),
                        min(f[valid][-1], (r.f0+margin)/r.pitch))
    visible = valid & (f >= profile_ax.get_xlim()[0]) & (f <= profile_ax.get_xlim()[1])
    vals = np.r_[(r.raw-r.background)[visible], r.fitted[fitted]]
    span = max(np.ptp(vals), .01*max(abs(vals)))
    profile_ax.set_ylim(min(vals)-.08*span, max(vals)+.12*span)
    profile_ax.legend(fontsize=8)
    return fig


def save_profile(path, r, source, bounds, cut, calibration, subtract):
    columns = ("frequency_cycles_px", "frequency_cycles_nm", "fourier_pixels",
               "raw_mean_power", "background", "processed_mean_power", "in_passband",
               "fit_power_local", "center_cycles_px", "sigma_cycles_px", "center_cycles_nm",
               "sigma_cycles_nm", "period_px", "apparent_sd_px", "period_nm",
               "apparent_sd_nm", "nm_per_pixel", "calibration", "image",
               "x0", "y0", "x1_exclusive", "y1_exclusive", "image_rows_used",
               "band_min_nm", "band_max_nm", "subtract_background", "fit_notes")
    common = [r.f0, r.sigma, r.f0/r.pitch, r.sigma/r.pitch, r.spacing, r.spread,
              r.spacing*r.pitch, r.spread*r.pitch, r.pitch, calibration, source, *bounds,
              cut, *(r.band or ("", "")), int(subtract), " / ".join(r.notes)]
    with open(path, "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(columns)
        for i, f in enumerate(r.freq):
            writer.writerow([f, f/r.pitch, r.counts[i], r.raw[i], r.background[i],
                             r.raw[i]-r.background[i], int(r.in_band[i]),
                             r.fitted[i] if np.isfinite(r.fitted[i]) else "", *common])

# Load GUI packages only when selecting a desktop toolkit.
def load_tk():
    global tk, ttk, filedialog, messagebox, FigureCanvasTkAgg, NavigationToolbar2Tk
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk


def load_qt():
    from importlib import import_module
    from importlib.util import find_spec
    global QtCore, QtWidgets, QtCanvas, QtToolbar, QT_MAJOR, QT_DIALOG_ACCEPTED, QT_SAVE_MODE, QT_WINDOW_FLAG
    """ # For Qt5, simply the following. Compatibility for other Qt versions requires more to be considered
    from PyQt5 import QtCore, QtWidgets
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as QtCanvas
    from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as QtToolbar
    return
    """

    # First available binding wins
    QT_MAJOR = ""
    candidates = [
        ("PyQt6", 6, "QtWidgets", ("backend_qtagg",)),
        ("PyQt5", 5, "QtWidgets", ("backend_qtagg", "backend_qt5agg")),
        ("PyQt4", 4, "QtGui",     ("backend_qt4agg",)),
    ]

    loaded = [c for c in candidates if c[0] + ".QtCore" in sys.modules]
    if len(loaded) > 1: raise ImportError("Multiple PyQt bindings are already loaded.")

    errors = []
    for package, major, widgets_name, backend_names in loaded or candidates:
        if find_spec(package) is None: continue
        backend = None
        for name in backend_names:
            module_name = "matplotlib.backends." + name
            if find_spec(module_name) is not None:
                backend = module_name
                break
        if backend is None:
            errors.append(f"{package}: no compatible Matplotlib backend")
            continue

        try:
            core = import_module(package + ".QtCore")
            widgets = import_module(package + "." + widgets_name)
            plotting = import_module(backend)
        except (ImportError, OSError) as exc:
            errors.append(f"{package}: {exc}")
            # Once QtCore is loaded, switching Qt major versions in the
            # same process can mix incompatible widgets and canvases.
            if package + ".QtCore" in sys.modules:
                break
            continue

        QtCore = core
        QtWidgets = widgets
        QtCanvas = plotting.FigureCanvas
        QtToolbar = plotting.NavigationToolbar2QT
        QT_MAJOR = major
        if major == 6:
            QT_DIALOG_ACCEPTED = widgets.QDialog.DialogCode.Accepted.value
            QT_SAVE_MODE = widgets.QFileDialog.AcceptMode.AcceptSave
            QT_WINDOW_FLAG = core.Qt.WindowType.Window
        else:
            QT_DIALOG_ACCEPTED = widgets.QDialog.Accepted
            QT_SAVE_MODE = widgets.QFileDialog.AcceptSave
            QT_WINDOW_FLAG = core.Qt.Window
        return

    detail = "; ".join(errors) or "PyQt6, PyQt5, and PyQt4 were not found"
    raise ImportError(detail)
def qt_exec(obj): # Used by both QApplication and QDialog.
    return obj.exec() if QT_MAJOR == 6 else obj.exec_()
def available_screen(widget):
    return QtWidgets.QApplication.primaryScreen().availableGeometry() if QT_MAJOR != 4 else QtWidgets.QApplication.desktop().availableGeometry(widget)


def display_limits(a):
    lo, hi = np.percentile(a[::max(1, a.shape[0]//500)], [.7, 99.3])
    return (lo, hi) if hi > lo else (float(a.min()), float(a.max()))


def calibration_dialog(root, a, cut, meta, bar, current=None):
    """Confirm OCR, enter a pitch, or measure a bar on the original image."""
    dlg = tk.Toplevel(root)
    dlg.title("Pixel calibration")
    dlg.transient(root)
    result = []
    hint = ("Click the two ends of the scale bar, then enter its printed length in nm. "
            "You can also enter nm per pixel directly.")
    ttk.Label(dlg, text=hint, wraplength=660).pack(padx=10, pady=6)
    fig = Figure(figsize=(7, 3), constrained_layout=True)
    ax = fig.subplots()
    ax.imshow(a, cmap="gray", interpolation="nearest")
    if cut < len(a):
        ax.set_ylim(len(a)-.5, max(0, cut-5)-.5)
        if bar:
            pad = max(35, bar.pixels)
            ax.set_xlim(max(-.5, bar.x0-pad), min(a.shape[1]-.5, bar.x1+pad))
    ax.set_aspect("equal")
    ax.set_xlabel("Image x (pixels)")
    canvas = FigureCanvasTkAgg(fig, master=dlg)
    canvas.get_tk_widget().pack(fill="both", expand=True)
    toolbar = NavigationToolbar2Tk(canvas, dlg)
    pts = [(bar.x0, bar.y), (bar.x1, bar.y)] if bar else []
    marks, = ax.plot([], [], "+--", color="deepskyblue", ms=10, lw=.9)
    info = tk.StringVar()
    def redraw():
        marks.set_data([p[0] for p in pts], [p[1] for p in pts])
        msg = f"Bar span {np.linalg.norm(np.subtract(*pts)):.3g} px" if len(pts)==2 else "Select two endpoints"
        if meta is not None:
            msg += f"    ·    Image Pixel Size {meta:g} nm/px"
        info.set(msg)
        canvas.draw_idle()
    def click(event):
        if event.inaxes is ax and event.button == 1 and not toolbar.mode:
            if len(pts) == 2:
                pts.clear()
            pts.append((event.xdata, event.ydata))
            redraw()
    canvas.mpl_connect("button_press_event", click)
    redraw()
    ttk.Label(dlg, textvariable=info).pack()
    inputs = ttk.Frame(dlg, padding=8)
    inputs.pack()
    def entry(row, label, value):
        ttk.Label(inputs, text=label).grid(row=row, column=0, sticky="w", padx=4)
        var = tk.StringVar(value="" if value is None else f"{value:g}")
        ttk.Entry(inputs, textvariable=var, width=12).grid(row=row, column=1, padx=5)
        return var
    length = entry(0, "Printed scale-bar length (nm)", bar.label_nm if bar else None)
    direct = entry(1, "Pixel size (nm/px)", current or meta)
    def accept(mode):
        try:
            if mode == "bar":
                if len(pts) != 2:
                    raise ValueError("Select both endpoints of the scale bar.")
                span = np.linalg.norm(np.subtract(*pts))
                if span < 1:
                    raise ValueError("The endpoints must be at least one pixel apart.")
                pitch = float(length.get())/span
                source = f"Scale bar ({length.get()} nm / {span:.4g} px)"
            else:
                pitch = float(direct.get())
                source = "Image Pixel Size" if pitch == meta else "User entry"
            if not np.isfinite(pitch) or pitch <= 0:
                raise ValueError("Enter a positive finite value.")
        except ValueError as exc:
            messagebox.showerror("Calibration", str(exc), parent=dlg)
            return
        result.append((pitch, source))
        dlg.destroy()
    ttk.Button(inputs, text="Use scale bar", command=lambda: accept("bar")).grid(row=0, column=2)
    ttk.Button(inputs, text="Use pixel size", command=lambda: accept("direct")).grid(row=1, column=2)
    dlg.grab_set()
    root.wait_window(dlg)
    return result[0] if result else None


class TkApp:
    ask_calibration = staticmethod(calibration_dialog)

    def __init__(self, root):
        load_tk()
        self.root = root
        root.title("SEM line spacing")
        root.geometry(f"{min(1040, root.winfo_screenwidth()-35)}x{min(840, root.winfo_screenheight()-80)}")
        self.a = self.result = self.window = self.anchor = None
        self.band = None
        self.square, self.subtract = tk.BooleanVar(value=True), tk.BooleanVar(value=False)
        self.cal_text, self.roi_text = tk.StringVar(), tk.StringVar()
        self.settings = tk.StringVar(value="All spacings")
        self.peak = tk.StringVar(value="Automatic")
        self.status = tk.StringVar(value="Open a micrograph to begin.")
        top = ttk.Frame(root, padding=(8,6))
        top.pack(fill="x")
        ttk.Button(top, text="Open image…", command=self.open).pack(side="left")
        for label, command in [("Crop footer…", self.crop), ("Calibration…", self.calibrate),
                               ("Full image ROI", self.full)]:
            ttk.Button(top, text=label, command=command).pack(side="left", padx=3)
        ttk.Checkbutton(top, text="Square when drawing", variable=self.square).pack(side="left", padx=8)
        ttk.Label(root, textvariable=self.cal_text, wraplength=920).pack(anchor="w", padx=12)
        self.fig = Figure(figsize=(8, 5), constrained_layout=True)
        self.ax = self.fig.subplots()
        self.ax.set_axis_off()
        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        # Pack controls first so they remain visible when the window is resized.
        controls = ttk.Frame(root, padding=(8,4))
        controls.pack(side="bottom", fill="x")
        ttk.Label(controls, textvariable=self.roi_text).grid(row=0,column=0,columnspan=6,sticky="w")
        ttk.Button(controls, text="Band-pass…", command=self.set_band).grid(row=1,column=0,pady=4)
        ttk.Label(controls, textvariable=self.settings).grid(row=1,column=1,padx=6)
        ttk.Checkbutton(controls, text="Subtract radial background", variable=self.subtract,
                        command=self.changed_settings).grid(row=1,column=2,padx=5)
        self.combo = ttk.Combobox(controls, state="readonly", width=18, values=["Automatic"],
                                  textvariable=self.peak)
        self.combo.grid(row=1,column=3,padx=5)
        self.combo.bind("<<ComboboxSelected>>", lambda _: self.invalidate())
        ttk.Button(controls, text="Analysis", command=self.run).grid(row=1,column=4,padx=5)
        ttk.Label(controls, textvariable=self.status, wraplength=920, justify="left").grid(
            row=2,column=0,columnspan=6,sticky="w",pady=3)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.set_title = root.title
        self.set_status = self.status.set
        self.set_calibration_text = self.cal_text.set
        self.set_roi_text = self.roi_text.set
        self.set_band_text = self.settings.set
        self.square_enabled = self.square.get
        self.background_enabled = self.subtract.get
        self.selected_peak = self.peak.get
        self.connect_roi_events()

    def connect_roi_events(self):
        for event, handler in [("button_press_event",self.press), ("motion_notify_event",self.move),
                               ("button_release_event",self.release)]:
            self.canvas.mpl_connect(event, handler)
        self.target_map = {}

    def choose_image(self):
        return filedialog.askopenfilename(parent=self.root, title="Open SEM image",
            filetypes=[("Micrographs","*.tif *.tiff *.png *.jpg *.jpeg *.bmp"),("All files","*")])

    def choose_output(self, stem, ext):
        return filedialog.asksaveasfilename(parent=self.window, defaultextension="."+ext,
            initialfile=stem+("_spectrum.png" if ext=="png" else "_profile.csv"),
            filetypes=[(ext.upper(),"*."+ext)])

    def show_error(self, title, error, parent):
        messagebox.showerror(title, str(error), parent=parent)

    def open(self, path=None):
        if not path:
            path = self.choose_image()
        if not path:
            return
        try:
            a, meta = read_image(path)
            cut = detect_footer(a)
            bar = detect_bar(a, cut)
            calibration = ((meta, "Image Pixel Size") if meta else
                           self.ask_calibration(self.root, a, cut, meta, bar))
            if not calibration:
                return
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            self.show_error("Open image", exc, self.root)
            return
        self.path, self.a, self.meta, self.cut, self.bar = Path(path), a, meta, cut, bar
        self.pitch, self.source = calibration
        self.set_title(f"{self.path.name} · SEM line spacing")
        self.band = None
        self.set_band_text("All spacings")
        self.show_image()

    def show_image(self):
        self.ax.clear()
        self.ax.set_axis_off()
        cropped = self.a[:self.cut]
        lo, hi = display_limits(cropped)
        self.ax.imshow(cropped, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest",
                       extent=(0,cropped.shape[1],self.cut,0))
        self.patch = Rectangle((0,0), 0, 0, fill=False, ec="#00e4ff", lw=1.4)
        self.ax.add_patch(self.patch)
        self.anchor = None
        self.update_cal_text()
        self.full()

    def update_cal_text(self):
        label = f"{self.pitch:.6g} nm/px ({self.source})"
        if self.bar:
            b = self.bar
            if b.label_nm:
                bar_pitch = b.label_nm/b.pixels
                label += (f"   ·   Bar: {b.label_nm:g} nm / {b.pixels:g} px = {bar_pitch:.5g} nm/px"
                          f" ({100*(bar_pitch/self.pitch-1):+.1f}% vs active)")
            else:
                label += f"   ·   Bar: {b.pixels:g} px ≈ {b.pixels*self.pitch:.4g} nm at active calibration"
        self.set_calibration_text(label)

    def calibrate(self):
        if self.a is None:
            return
        choice = self.ask_calibration(self.root, self.a, self.cut, self.meta, self.bar, self.pitch)
        if choice:
            self.pitch, self.source = choice
            self.update_cal_text()
            self.changed_settings()

    def crop(self):
        if self.a is None:
            return
        dlg = tk.Toplevel(self.root)
        dlg.title("Set image / footer boundary")
        dlg.transient(self.root)
        ttk.Label(dlg, text="Click the first footer row, or enter the number of image rows to retain.").pack(padx=10,pady=5)
        fig = Figure(figsize=(6,4), constrained_layout=True)
        ax = fig.subplots()
        ax.imshow(self.a, cmap="gray", interpolation="nearest", extent=(0,self.a.shape[1],len(self.a),0))
        line = ax.axhline(self.cut, color="#00cde3")
        cv = FigureCanvasTkAgg(fig, master=dlg)
        cv.get_tk_widget().pack(fill="both", expand=True)
        row = tk.StringVar(value=str(self.cut))
        def click(e):
            if e.inaxes is ax:
                row.set(str(int(np.clip(round(e.ydata),32,len(self.a)))))
        def preview(*_):
            try:
                line.set_ydata([int(row.get())]*2)
                cv.draw_idle()
            except ValueError:
                pass
        row.trace_add("write", preview)
        cv.mpl_connect("button_press_event",click)
        cv.draw()
        buttons = ttk.Frame(dlg, padding=5)
        buttons.pack()
        ttk.Entry(buttons,textvariable=row,width=8).pack(side="left")
        def apply():
            try:
                cut = int(row.get())
                if not 32 <= cut <= len(self.a):
                    raise ValueError
            except ValueError:
                messagebox.showerror("Footer", f"Enter 32 to {len(self.a)} rows.", parent=dlg)
                return
            self.cut = cut
            self.bar = detect_bar(self.a, cut)
            dlg.destroy()
            self.show_image()
        ttk.Button(buttons,text="Use full height",command=lambda:row.set(str(len(self.a)))).pack(side="left")
        ttk.Button(buttons,text="Apply crop",command=apply).pack(side="left")
        dlg.grab_set()
        self.root.wait_window(dlg)

    def invalidate(self):
        self.result = None
        self.set_status("Click Analysis to measure this ROI.")
        if self.window is not None:
            self.mark_previous_result()

    def mark_previous_result(self):
        self.window.title("Previous analysis · update from the image window")
        for btn in self.export_buttons:
            btn.state(["disabled"])

    def set_peak_options(self, options, selected):
        self.combo.configure(values=options)
        if selected is not None: self.peak.set(options[selected])

    def changed_settings(self):
        self.set_peak_options(["Automatic"], 0)
        self.target_map = {}
        self.invalidate()

    def full(self):
        if self.a is not None:
            self.set_roi((0,0,self.a.shape[1],self.cut))

    def set_roi(self, bounds):
        self.bounds = bounds
        x0,y0,x1,y1 = bounds
        self.patch.set_bounds(x0,y0,x1-x0,y1-y0)
        self.set_roi_text(f"ROI  {x1-x0} × {y1-y0} px   ·   x [{x0}, {x1})   y [{y0}, {y1})"
                          f"   ·   Keeping {self.cut} of {len(self.a)} rows")
        self.changed_settings()
        self.canvas.draw_idle()

    def press(self, e):
        if self.a is not None and e.inaxes is self.ax and e.button == 1:
            self.anchor = (int(round(e.xdata)),int(round(e.ydata)))
            self.start_bounds = self.bounds

    def move(self, e):
        if self.anchor is None or e.x is None or e.y is None:
            return
        w, h = self.a.shape[1], self.cut
        x0,y0 = self.anchor
        x,y = self.ax.transData.inverted().transform((e.x,e.y))
        dx,dy = int(np.clip(round(x),0,w))-x0, int(np.clip(round(y),0,h))-y0
        if self.square_enabled():
            side = min(max(abs(dx),abs(dy)), w-x0 if dx>=0 else x0, h-y0 if dy>=0 else y0)
            dx,dy = (side if dx>=0 else -side), (side if dy>=0 else -side)
        self.set_roi((min(x0,x0+dx),min(y0,y0+dy),max(x0,x0+dx),max(y0,y0+dy)))

    def release(self, e):
        if self.anchor is None:
            return
        self.move(e)
        self.anchor = None
        x0,y0,x1,y1 = self.bounds
        if x1-x0 < 2 or y1-y0 < 2:
            self.set_roi(self.start_bounds)

    def set_band(self):
        if self.a is None:
            return
        dlg = tk.Toplevel(self.root)
        dlg.title("Band-pass by real-space spacing")
        dlg.transient(self.root)
        box = ttk.Frame(dlg,padding=12)
        box.pack()
        entries = []
        for i,label in enumerate(("Minimum spacing (nm)", "Maximum spacing (nm)")):
            ttk.Label(box,text=label).grid(row=i,column=0,sticky="w")
            var = tk.StringVar(value=str(self.band[i]) if self.band else "")
            ttk.Entry(box,textvariable=var,width=12).grid(row=i,column=1)
            entries.append(var)
        def apply(clear=False):
            if clear:
                self.band = None
            else:
                try:
                    lo,hi = [float(v.get()) for v in entries]
                    if not (0 < lo < hi and np.isfinite(hi)):
                        raise ValueError
                except ValueError:
                    messagebox.showerror("Band-pass", "Enter positive limits with minimum < maximum.",parent=dlg)
                    return
                self.band = (lo,hi)
            self.set_band_text(f"{self.band[0]:g}–{self.band[1]:g} nm" if self.band else "All spacings")
            self.changed_settings()
            dlg.destroy()
        ttk.Button(box,text="Clear filter",command=lambda:apply(True)).grid(row=2,column=0,pady=6)
        ttk.Button(box,text="Apply limits",command=apply).grid(row=2,column=1,pady=6)
        dlg.grab_set()
        self.root.wait_window(dlg)

    def run(self):
        if self.a is None:
            self.open()
            if self.a is None:
                return
        x0,y0,x1,y1 = self.bounds
        target = self.target_map.get(self.selected_peak())
        try:
            r = analyze(self.a[y0:y1,x0:x1], self.pitch, self.band, self.background_enabled(), target)
        except ValueError as exc:
            self.invalidate()
            self.set_status(str(exc))
            return
        self.result = r
        self.target_map = {f"Peak {i}: {v:.4g} nm":v for i,v in enumerate(r.candidates,1)}
        self.set_peak_options(["Automatic", *self.target_map], None)
        self.set_status(f"Spacing {r.spacing*r.pitch:.4g} nm   ·   apparent SD {r.spread*r.pitch:.3g} nm"
                        f"   ({r.spacing:.4g} px, SD {r.spread:.3g} px)\n"
                        f"Peak {r.f0/r.pitch:.5g} cycles/nm   ·   σ {r.sigma/r.pitch:.4g} cycles/nm"
                        + ("   ·   " + " / ".join(r.notes) if r.notes else ""))
        self.show_result(r)

    def show_result(self,r):
        if self.window is None:
            self.window = tk.Toplevel(self.root)
            def close():
                self.window.destroy()
                self.window = None
            self.window.protocol("WM_DELETE_WINDOW",close)
        else:
            for child in self.window.winfo_children():
                child.destroy()
        self.window.title(f"{self.path.name} · {r.spacing*r.pitch:.4g} nm spacing")
        self.rfig = result_figure(r)
        canvas = FigureCanvasTkAgg(self.rfig, master=self.window)
        canvas.get_tk_widget().pack(fill="both",expand=True)
        toolbar = NavigationToolbar2Tk(canvas,self.window)
        toolbar.update()
        controls = ttk.Frame(self.window,padding=4)
        controls.pack(fill="x")
        self.export_buttons = []
        for label,ext in [("Save spectrum PNG…","png"),("Save profile CSV…","csv")]:
            btn = ttk.Button(controls,text=label,command=lambda e=ext:self.export(e))
            btn.pack(side="left",padx=3)
            self.export_buttons.append(btn)
        def full_profile():
            ax = self.rfig.axes[1]
            ax.autoscale(enable=True,axis="both")
            canvas.draw_idle()
        ttk.Button(controls,text="Full profile range",command=full_profile).pack(side="left")
        ttk.Button(controls,text="Edit ROI",command=self.root.lift).pack(side="right")
        canvas.draw()
        self.window.lift()

    def export(self,ext):
        r = self.result
        if r is None:
            return
        x,y,x1,y1 = self.bounds
        stem = f"{self.path.stem}_x{x}_y{y}_{x1-x}x{y1-y}"
        path = self.choose_output(stem, ext)
        if not path:
            return
        try:
            if ext == "png":
                fig = Figure(figsize=(6,5.5), constrained_layout=True)
                spectrum_axes(fig.subplots(),r)
                fig.savefig(path,dpi=200,metadata={"Description":
                    f"{self.path.name}; ROI {self.bounds}; {self.pitch} nm/px; band {self.band}; "
                    f"peak {r.f0/r.pitch:.8g} cycles/nm; cyan circle = fitted center"})
            else:
                save_profile(path,r,self.path.name,self.bounds,self.cut,self.source,self.background_enabled())
        except (OSError,ValueError) as exc:
            self.show_error("Export", exc, self.window)


def qt_button(layout, text, callback):
    button = QtWidgets.QPushButton(text)
    # QPushButton.clicked supplies a checked flag, even for ordinary buttons.
    button.clicked.connect(lambda checked=False: callback())
    layout.addWidget(button)
    return button


def qt_calibration_dialog(root, a, cut, meta, bar, current=None):
    dlg = QtWidgets.QDialog(root)
    dlg.setWindowTitle("Pixel calibration")
    layout = QtWidgets.QVBoxLayout(dlg)
    hint = QtWidgets.QLabel("Click both ends of the scale bar and enter its printed length in nm, "
                            "or enter nm per pixel directly.")
    hint.setWordWrap(True)
    layout.addWidget(hint)

    fig = Figure(figsize=(7, 3), constrained_layout=True)
    ax = fig.subplots()
    ax.imshow(a, cmap="gray", interpolation="nearest")
    if cut < len(a):
        ax.set_ylim(len(a)-.5, max(0, cut-5)-.5)
        if bar:
            pad = max(35, bar.pixels)
            ax.set_xlim(max(-.5, bar.x0-pad), min(a.shape[1]-.5, bar.x1+pad))
    ax.set_xlabel("Image x (pixels)")
    canvas = QtCanvas(fig)
    layout.addWidget(canvas)
    toolbar = QtToolbar(canvas, dlg)
    layout.addWidget(toolbar)
    pts = [(bar.x0, bar.y), (bar.x1, bar.y)] if bar else []
    marks, = ax.plot([], [], "+--", color="deepskyblue", ms=10, lw=.9)
    info = QtWidgets.QLabel()
    layout.addWidget(info)

    def redraw():
        marks.set_data([p[0] for p in pts], [p[1] for p in pts])
        msg = "Select two endpoints"
        if len(pts) == 2:
            msg = f"Bar span {np.linalg.norm(np.subtract(*pts)):.3g} px"
        if meta is not None:
            msg += f"    ·    Image Pixel Size {meta:g} nm/px"
        info.setText(msg)
        canvas.draw_idle()

    def click(event):
        if event.inaxes is ax and event.button == 1 and not toolbar.mode:
            if len(pts) == 2:
                pts.clear()
            pts.append((event.xdata, event.ydata))
            redraw()

    canvas.mpl_connect("button_press_event", click)
    redraw()
    form = QtWidgets.QFormLayout()
    layout.addLayout(form)
    length = QtWidgets.QLineEdit()
    if bar and bar.label_nm is not None:
        length.setText(f"{bar.label_nm:g}")
    direct = QtWidgets.QLineEdit()
    if current or meta:
        direct.setText(str(current or meta))
    form.addRow("Printed scale-bar length (nm)", length)
    form.addRow("Pixel size (nm/px)", direct)
    calibration = []

    def accept(from_bar):
        try:
            if from_bar:
                if len(pts) != 2:
                    raise ValueError("Select both endpoints of the scale bar.")
                span = np.linalg.norm(np.subtract(*pts))
                if span < 1:
                    raise ValueError("The endpoints must be at least one pixel apart.")
                pitch = float(length.text())/span
                source = f"Scale bar ({length.text()} nm / {span:.4g} px)"
            else:
                pitch = float(direct.text())
                source = "Image Pixel Size" if pitch == meta else "User entry"
            if not np.isfinite(pitch) or pitch <= 0:
                raise ValueError("Enter a positive finite value.")
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(dlg, "Calibration", str(exc))
            return
        calibration.append((pitch, source))
        dlg.accept()

    buttons = QtWidgets.QHBoxLayout()
    layout.addLayout(buttons)
    qt_button(buttons, "Use scale bar", lambda: accept(True))
    qt_button(buttons, "Use pixel size", lambda: accept(False))
    qt_button(buttons, "Cancel", dlg.reject)
    return calibration[0] if qt_exec(dlg) == QT_DIALOG_ACCEPTED else None


class QtApp(TkApp): # Qt widgets for the shared image, ROI, analysis, and export handlers.
    ask_calibration = staticmethod(qt_calibration_dialog)

    def __init__(self, root):
        self.root = root
        self.a = self.result = self.window = self.anchor = None
        self.band = None
        root.setWindowTitle("SEM line spacing")
        screen = available_screen(root)
        root.resize(min(1040, screen.width()-35), min(840, screen.height()-80))
        layout = QtWidgets.QVBoxLayout(root)
        top = QtWidgets.QHBoxLayout()
        layout.addLayout(top)
        for label, callback in [("Open image…", self.open), ("Crop footer…", self.crop),
                                ("Calibration…", self.calibrate), ("Full image ROI", self.full)]:
            qt_button(top, label, callback)
        square = QtWidgets.QCheckBox("Square when drawing")
        square.setChecked(True)
        top.addWidget(square)
        top.addStretch(1)

        cal_text = QtWidgets.QLabel()
        cal_text.setWordWrap(True)
        layout.addWidget(cal_text)
        self.fig = Figure(figsize=(8, 5), constrained_layout=True)
        self.ax = self.fig.subplots()
        self.ax.set_axis_off()
        self.canvas = QtCanvas(self.fig)
        layout.addWidget(self.canvas, 1)
        roi_text = QtWidgets.QLabel()
        layout.addWidget(roi_text)
        controls = QtWidgets.QHBoxLayout()
        layout.addLayout(controls)
        qt_button(controls, "Band-pass…", self.set_band)
        settings = QtWidgets.QLabel("All spacings")
        controls.addWidget(settings)
        subtract = QtWidgets.QCheckBox("Subtract radial background")
        controls.addWidget(subtract)
        subtract.toggled.connect(lambda checked: self.changed_settings())
        self.combo = QtWidgets.QComboBox()
        self.combo.addItem("Automatic")
        controls.addWidget(self.combo)
        # Only user selections invalidate the fit. Updating the menu after a fit
        # emits currentIndexChanged, but does not emit activated.
        self.combo.activated[int].connect(lambda index: self.invalidate())
        qt_button(controls, "Analysis", self.run)
        controls.addStretch(1)
        status = QtWidgets.QLabel("Open a micrograph to begin.")
        status.setWordWrap(True)
        layout.addWidget(status)

        self.set_title = root.setWindowTitle
        self.set_status = status.setText
        self.set_roi_text = roi_text.setText
        self.set_calibration_text = cal_text.setText
        self.set_band_text = settings.setText
        self.background_enabled = subtract.isChecked
        self.square_enabled = square.isChecked
        self.selected_peak = self.combo.currentText
        self.connect_roi_events()

    def choose_image(self):
        result = QtWidgets.QFileDialog.getOpenFileName(
            self.root, "Open SEM image", "",
            "Micrographs (*.tif *.tiff *.png *.jpg *.jpeg *.bmp);;All files (*)")
        return result[0] if isinstance(result, tuple) else result # it may be a tuple for PyQt>=5 with the second element being the selected filter

    def choose_output(self, stem, ext):
        suffix = "_spectrum.png" if ext == "png" else "_profile.csv"
        dlg = QtWidgets.QFileDialog(self.window, "Save results")
        dlg.setAcceptMode(QT_SAVE_MODE)
        dlg.setNameFilter(f"{ext.upper()} (*.{ext})")
        dlg.setDefaultSuffix(ext)
        dlg.selectFile(stem + suffix)
        return dlg.selectedFiles()[0] if qt_exec(dlg) else ""

    def show_error(self, title, error, parent):
        QtWidgets.QMessageBox.warning(parent, title, str(error))

    def set_peak_options(self, options, selected):
        if [self.combo.itemText(i) for i in range(self.combo.count())] != options:
            self.combo.clear()
            self.combo.addItems(options)
        if selected is not None: self.combo.setCurrentIndex(selected)

    def mark_previous_result(self):
        self.window.setWindowTitle("Previous analysis · update from the image window")
        for button in self.export_buttons:
            button.setEnabled(False)

    def crop(self):
        if self.a is None:
            return
        dlg = QtWidgets.QDialog(self.root)
        dlg.setWindowTitle("Set image / footer boundary")
        layout = QtWidgets.QVBoxLayout(dlg)
        layout.addWidget(QtWidgets.QLabel("Click the first footer row or enter the number of image rows to retain."))
        fig = Figure(figsize=(6, 4), constrained_layout=True)
        ax = fig.subplots()
        ax.imshow(self.a, cmap="gray", interpolation="nearest",
                  extent=(0, self.a.shape[1], len(self.a), 0))
        line = ax.axhline(self.cut, color="#00cde3")
        canvas = QtCanvas(fig)
        layout.addWidget(canvas)
        controls = QtWidgets.QHBoxLayout()
        layout.addLayout(controls)
        row = QtWidgets.QSpinBox()
        row.setRange(32, len(self.a))
        row.setValue(self.cut)
        controls.addWidget(row)

        def preview(value):
            line.set_ydata([value, value])
            canvas.draw_idle()

        def click(event):
            if event.inaxes is ax and event.button == 1:
                row.setValue(int(round(event.ydata)))

        row.valueChanged.connect(preview)
        canvas.mpl_connect("button_press_event", click)
        qt_button(controls, "Use full height", lambda: row.setValue(len(self.a)))
        qt_button(controls, "Apply crop", dlg.accept)
        qt_button(controls, "Cancel", dlg.reject)
        if qt_exec(dlg) == QT_DIALOG_ACCEPTED:
            self.cut = row.value()
            self.bar = detect_bar(self.a, self.cut)
            self.show_image()

    def set_band(self):
        if self.a is None:
            return
        dlg = QtWidgets.QDialog(self.root)
        dlg.setWindowTitle("Band-pass by real-space spacing")
        layout = QtWidgets.QVBoxLayout(dlg)
        form = QtWidgets.QFormLayout()
        layout.addLayout(form)
        entries = []
        for i, label in enumerate(("Minimum spacing (nm)", "Maximum spacing (nm)")):
            field = QtWidgets.QLineEdit()
            if self.band:
                field.setText(str(self.band[i]))
            form.addRow(label, field)
            entries.append(field)

        def apply(clear):
            if clear:
                band = None
            else:
                try:
                    lo, hi = [float(field.text()) for field in entries]
                    if not (0 < lo < hi and np.isfinite(hi)):
                        raise ValueError
                except ValueError:
                    self.show_error("Band-pass", "Enter positive limits with minimum < maximum.", dlg)
                    return
                band = (lo, hi)
            self.band = band
            self.set_band_text(f"{band[0]:g}–{band[1]:g} nm" if band else "All spacings")
            self.changed_settings()
            dlg.accept()

        buttons = QtWidgets.QHBoxLayout()
        layout.addLayout(buttons)
        qt_button(buttons, "Clear filter", lambda: apply(True))
        qt_button(buttons, "Apply limits", lambda: apply(False))
        qt_button(buttons, "Cancel", dlg.reject)
        qt_exec(dlg)

    def show_result(self, r):
        if self.window is None:
            # The window hides on close, so a later analysis can show it again.
            self.window = QtWidgets.QMainWindow(self.root, QT_WINDOW_FLAG)
            screen = available_screen(self.root)
            self.window.resize(min(screen.width()-35, 1040), min(screen.height()-80, 570))
        self.window.setWindowTitle(f"{self.path.name} · {r.spacing*r.pitch:.4g} nm spacing")
        content = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(content)
        self.rfig = result_figure(r)
        canvas = QtCanvas(self.rfig)
        layout.addWidget(canvas, 1)
        layout.addWidget(QtToolbar(canvas, content))
        controls = QtWidgets.QHBoxLayout()
        layout.addLayout(controls)
        self.export_buttons = [
            qt_button(controls, "Save spectrum PNG…", lambda: self.export("png")),
            qt_button(controls, "Save profile CSV…", lambda: self.export("csv")),
        ]

        def full_profile():
            self.rfig.axes[1].autoscale(enable=True, axis="both")
            canvas.draw_idle()

        def edit_roi():
            self.root.raise_()
            self.root.activateWindow()

        qt_button(controls, "Full profile range", full_profile)
        controls.addStretch(1)
        qt_button(controls, "Edit ROI", edit_roi)
        # Qt takes ownership of the replacement and releases the old widgets.
        self.window.setCentralWidget(content)
        canvas.draw_idle()
        self.window.show()
        self.window.raise_()
        self.window.activateWindow()

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", nargs="?", help="Optional TIFF or other micrograph")
    parser.add_argument("--gui", choices=["auto", "qt", "tk"], default="auto",
                        help="Desktop toolkit (default: try PyQt (6/5/4), then Tk)")
    args = parser.parse_args()
    errors = []
    if args.gui in ("auto", "qt"):
        try:
            load_qt()
            qt_app = QtWidgets.QApplication([sys.argv[0]])
        except (ImportError, OSError, RuntimeError) as exc:
            errors.append(f"PyQt{QT_MAJOR}: {exc}")
        else:
            root = QtWidgets.QWidget()
            app = QtApp(root)
            root.show()
            QtCore.QTimer.singleShot(0, lambda: app.open(args.image))
            return qt_exec(qt_app)

    if args.gui in ("auto", "tk"):
        try:
            load_tk()
        except (ImportError, OSError) as exc:
            errors.append(f"Tk: {exc}")
        else:
            try:
                root = tk.Tk()
            except tk.TclError as exc:
                errors.append(f"Tk: {exc}")
            else:
                app = TkApp(root)
                root.after(0, app.open, args.image)
                root.mainloop()
                return 0

    parser.exit(1, "Could not start the requested desktop GUI.\n" + "\n".join(errors) + "\n")

if __name__ == "__main__":
    sys.exit(main())
