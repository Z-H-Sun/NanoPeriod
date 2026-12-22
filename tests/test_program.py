# -*- coding: utf-8 -*-
"""The command line, and the promise to stay compatible with Python 3.6."""

import ast
import glob
import os
import sys

import pytest

import synthetic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")


def _sources():
    return sorted(glob.glob(os.path.join(SRC, "*.py")) + glob.glob(os.path.join(ROOT, "tools", "*.py"))
                  + glob.glob(os.path.join(ROOT, "tests", "*.py")))


@pytest.mark.skipif(sys.version_info < (3, 8), reason="ast.parse needs feature_version")
@pytest.mark.parametrize("path", _sources(), ids=lambda p: os.path.relpath(p, ROOT))
def test_syntax_is_valid_python_3_6(path):
    """No walrus operator, positional-only parameters, ``match`` and the like.

    This checks the grammar only; library calls newer than the supported
    versions are not detected.
    """
    with open(path, "rb") as handle:
        ast.parse(handle.read(), filename=path, feature_version=(3, 6))


@pytest.mark.parametrize("path", [p for p in _sources() if os.path.dirname(p) == SRC],
                         ids=lambda p: os.path.basename(p))
def test_no_modern_only_constructs(path):
    """Things the 3.6 grammar accepts but that are not available at run time."""
    with open(path, "rb") as handle:
        source = handle.read().decode("utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not (node.module == "__future__" and
                        any(alias.name == "annotations" for alias in node.names)), path
            assert node.module != "dataclasses", path
            assert node.level == 0, "relative import in a flat layout: %s" % path
        if isinstance(node, ast.Import):
            assert all(alias.name != "dataclasses" for alias in node.names), path


def test_numerical_core_does_not_import_a_gui():
    """Importing the analysis modules must not pull in Qt or Tk."""
    import subprocess
    code = ("import sys; sys.path.insert(0, %r); "
            "import sem_image, metadata, databar, scalebar, glyphs, calibration, display, roi, "
            "spectrum, plotting; "
            "bad = [m for m in sys.modules if m.split('.')[0] in "
            "('PyQt6', 'PySide6', 'PyQt5', 'PySide2', 'PyQt4', 'tkinter', 'gui_qt')]; "
            "print(bad); sys.exit(1 if bad else 0)" % SRC)
    done = subprocess.run([sys.executable, "-c", code], stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE)
    assert done.returncode == 0, done.stdout.decode() + done.stderr.decode()


@pytest.fixture
def frame(tmp_path):
    micro = synthetic.to_uint8(synthetic.ring_texture((300, 420), 0.08, 0.008, seed=21))
    panel = synthetic.render_panel(420, 70, label=u"100 nm", bar_pixels=50)
    path = str(tmp_path / "frame.tif")
    synthetic.save_tiff(path, synthetic.compose(micro, panel))        # no metadata
    return path


def test_batch_mode(frame, tmp_path, capsys):
    import NanoPeriod
    figure = str(tmp_path / "result.png")
    assert NanoPeriod.build_parser().parse_args([]).weighting == 1     # kI(k) by default
    assert NanoPeriod.main(["--no-gui", frame, "--weighting", "0", "--figure", figure]) == 0
    out = capsys.readouterr().out
    assert "frame.tif: Spacing 25." in out and " nm" in out        # 100 nm / 50 px / 0.08
    assert "scalebar, 100 nm over 50 px" in out and "removed bottom panel" in out
    assert os.path.getsize(figure) > 10000

    assert NanoPeriod.main(["--no-gui", frame, "--weighting", "0", "--pixel-size", "4 nm"]) == 0
    assert "Spacing 50." in capsys.readouterr().out                 # the user's value wins

    # The choices of the result window's menus, from the command line.
    import spectrum
    from sem_image import SEMImage
    weighted = spectrum.analyze(SEMImage.load(frame).gray[:300], 2.0, weighting=2,
                                filtered=False)          # (the default of the command line)
    for logscale, colormap in (("xy", "grayscale"), ("none", "plasma"), ("y", "default"),
                               ("y", "Viridis")):
        assert NanoPeriod.main(["--no-gui", frame, "--weighting", "2", "--logscale", logscale,
                                "--colormap", colormap, "--figure", figure]) == 0
        captured = capsys.readouterr()
        assert "frame.tif: %s" % weighted.summary() in captured.out and not captured.err
        assert os.path.getsize(figure) > 10000
    # --pixel: the same result in pixels (2 nm per pixel here).
    assert NanoPeriod.main(["--no-gui", frame, "--pixel", "--figure", figure]) == 0
    out = capsys.readouterr().out
    assert "frame.tif: Spacing 12." in out and " px" in out.splitlines()[2]   # (below the fit line)
    # --no-grid, --no-legend, --font: as in the menu Graph.
    import matplotlib
    import plotting
    try:
        assert NanoPeriod.main(["--no-gui", frame, "--no-grid", "--no-legend", "--font",
                                "dejavu serif", "--figure", figure]) == 0
        captured = capsys.readouterr()
        assert not captured.err and os.path.getsize(figure) > 10000
        assert plotting.current_font() == "DejaVu Serif"      # found whatever the case
        assert NanoPeriod._font("No Such Font") is None
        assert "using the default" in capsys.readouterr().err
        assert NanoPeriod._font(None) is None and NanoPeriod._font("DEJAVU SANS") == "DejaVu Sans"
    finally:
        plotting.use_font(None)
    assert matplotlib.rcParams["mathtext.fontset"] != "custom"
    options = NanoPeriod.build_parser().parse_args([frame])
    assert (options.no_grid, options.no_legend, options.font) == (False, False, None)
    # An unknown colour map is not an error: the default is used, with a remark.
    assert NanoPeriod.main(["--no-gui", frame, "--colormap", "no such map", "--figure", figure]) == 0
    assert "using Default" in capsys.readouterr().err
    assert NanoPeriod._colormap("magma_r") == "magma_r" and NanoPeriod._colormap("?") == "Default"
    # Upper and lower case matter: "Viridis" is the preset, "VIRIDIS" nothing.
    assert NanoPeriod._colormap("Viridis") == "Viridis"
    assert NanoPeriod._colormap("VIRIDIS") == "Default"
    capsys.readouterr()
    # --plot-mode: light or dark; by default none (the system's, light with --no-gui).
    assert options.plot_mode is None and options.colormap == "Default"
    assert options.ui_mode is None and NanoPeriod.build_parser().parse_args(
        [frame, "--ui-mode", "dark"]).ui_mode == "dark"
    assert NanoPeriod.main(["--no-gui", frame, "--plot-mode", "dark", "--figure", figure]) == 0
    assert not capsys.readouterr().err and os.path.getsize(figure) > 10000
    assert NanoPeriod.LOGSCALES == {"xy": "log-log", "y": "log-linear", "none": "linear-linear"}
    for bad in (["--weighting", "4"], ["--logscale", "x"], ["--plot-mode", "Dark"],
                ["--ui-mode", "auto"]):
        with pytest.raises(SystemExit):
            NanoPeriod.main(["--no-gui", frame] + bad)
    capsys.readouterr()

    missing = str(tmp_path / "missing.tif")
    assert NanoPeriod.main(["--no-gui", missing, frame]) == 1      # reported, the rest still runs
    captured = capsys.readouterr()
    assert "missing.tif: FAILED" in captured.out and "frame.tif: Spacing" in captured.out
    # named once more on standard error, which is seen with stdout redirected
    assert captured.err == ("1 of 2 images failed (missing.tif); "
                            "see the messages in the standard output.\n")
    assert NanoPeriod.main(["--no-gui", frame]) == 0
    assert not capsys.readouterr().err

    # several images, a file that cannot be saved counts too, each image once
    names = ["m%d.tif" % i for i in range(6)]
    blocked = str(tmp_path / "no_such_folder" / "%s.csv")
    assert NanoPeriod.main(["--no-gui"] + [str(tmp_path / n) for n in names] +
                           [frame, "--save-1d", blocked]) == 1
    captured = capsys.readouterr()
    assert "    Profile: FAILED: " in captured.out
    assert captured.err == ("7 of 7 images failed (m0.tif, m1.tif, m2.tif, m3.tif, m4.tif, ...); "
                            "see the messages in the standard output.\n")


def test_batch_mode_without_a_peak(tmp_path, capsys):
    """No peak: a failure (exit code 1), but --figure still saves the
    spectrum and the profile."""
    import NanoPeriod
    path = str(tmp_path / "noise.tif")
    figure = str(tmp_path / "noise.png")
    synthetic.save_tiff(path, synthetic.noise((300, 400), seed=4))
    assert NanoPeriod.main(["--no-gui", path, "--figure", figure]) == 1
    out = capsys.readouterr().out
    assert "noise.tif: FAILED: " in out and "Figure: %s" % figure in out
    assert os.path.getsize(figure) > 10000


def test_command_line_errors():
    import NanoPeriod
    for arguments in (["--no-gui"], ["--no-gui", "a.tif", "b.tif", "--figure", "x.png"],
                      ["a.tif", "b.tif"], ["--pixel-size", "fast"], ["--pixel-size", "-1 nm"]):
        with pytest.raises(SystemExit):
            NanoPeriod.main(arguments)
    assert NanoPeriod._pixel_size("1.86 nm") == pytest.approx(1.86)
    assert NanoPeriod._pixel_size(u"0.5 µm") == pytest.approx(500.0)
    assert NanoPeriod._pixel_size("2.5") == pytest.approx(2.5)      # plain numbers are nm


def test_gui_start_with_snapshot_and_timed_quit(frame, tmp_path):
    """The program can be started, snapshotted and stopped unattended (here
    with an option of the Processing menu off before the result window
    exists)."""
    import subprocess
    target = str(tmp_path / "shot.png")
    environment = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    done = subprocess.run([sys.executable, os.path.join(SRC, "NanoPeriod.py"), frame,
                           "--analyze", "--snapshot", target, "--quit-after", "30",
                           "--no-processed", "--pixel", "--paracrystal", "--no-overview"],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120,
                          env=environment)
    assert done.returncode == 0, done.stderr.decode(errors="replace")
    assert os.path.getsize(target) > 2000
    assert os.path.getsize(str(tmp_path / "shot_result.png")) > 2000


def test_batch_output_is_ascii_and_never_fails_to_print(frame, tmp_path, capsys):
    """--no-gui prints plain ASCII; a file name the console's encoding cannot
    write comes out as escapes (as with the output redirected on a system
    whose code page lacks a character), not as a failure."""
    import io
    import shutil
    import NanoPeriod
    assert NanoPeriod.main(["--no-gui", frame, "--filter"]) == 0
    out = capsys.readouterr().out
    assert all(ord(c) < 128 for c in out) and u"sigma = " in out
    named = str(tmp_path / u"sample_\u0151.tif")
    shutil.copy(frame, named)
    stream = io.TextIOWrapper(io.BytesIO(), encoding="gbk", newline="\n")
    NanoPeriod.say(u"%s: done" % os.path.basename(named), stream)
    stream.flush()
    assert stream.buffer.getvalue() == b"sample_\\u0151.tif: done\n"


def test_batch_mode_choices_and_files(frame, tmp_path, capsys):
    """The line of the fit above the blocks; --crop, --no-crop, --scalebar,
    --roi and --peak; the files, named after each image with %s."""
    import shutil
    from PIL import Image
    import NanoPeriod
    assert NanoPeriod.main(["--no-gui", frame]) == 0
    out = capsys.readouterr().out
    assert out.startswith(u"Fit: Gaussian to kI(k) for the primary peak; high-pass "
                          u"filter off; spectral subtraction on\n\nframe.tif: Spacing")
    detected = [line for line in out.splitlines() if "Pixel size" in line]
    # The panel given (70 rows at the bottom) instead of detected: the same.
    assert NanoPeriod.main(["--no-gui", frame, "--crop", "bottom:70"]) == 0
    out = capsys.readouterr().out
    assert "removed bottom panel (rows 300-369)" in out
    assert [line for line in out.splitlines() if "Pixel size" in line] == detected
    # The whole frame: no panel, so no scalebar either ...
    assert NanoPeriod.main(["--no-gui", frame, "--no-crop"]) == 0
    out = capsys.readouterr().out
    assert "(420 x 370 px retained)\n" in out and "uncalibrated" in out
    # ... unless told where it is.
    assert NanoPeriod.main(["--no-gui", frame, "--no-crop", "--scalebar", "0,300,420,70"]) == 0
    assert "scalebar, 100 nm over 50 px" in capsys.readouterr().out
    # A region of the file, upright or turned.
    assert NanoPeriod.main(["--no-gui", frame, "--roi", "50,40,200,150"]) == 0
    assert "    Region: 200 x 150 px at (50,40) of the file\n" in capsys.readouterr().out
    assert NanoPeriod.main(["--no-gui", frame, "--roi", "100,60,160,120,30"]) == 0
    assert "of the file, turned by +30.0 deg\n" in capsys.readouterr().out
    assert NanoPeriod.main(["--no-gui", frame, "--roi", "300,200,200,150"]) == 1
    assert "FAILED: The region given with --roi reaches outside" in capsys.readouterr().out
    # A peak that is not there: the primary one, saying so.
    assert NanoPeriod.main(["--no-gui", frame, "--peak", "9"]) == 0
    out = capsys.readouterr().out
    assert "for peak #9;" in out and "Note: Peak #9 was asked for, but only " in out
    # Files for two images, named after each.
    second = str(tmp_path / "second.tif")
    shutil.copy(frame, second)
    target = str(tmp_path / "out_%s")
    assert NanoPeriod.main(["--no-gui", frame, second, "--roi", "50,40,200,150",
                            "--save-1d", target + ".csv", "--save-2d", target + ".npz",
                            "--save-region", target + "_region.png",
                            "--figure", target + ".svg", "--svg-outlines"]) == 0
    out = capsys.readouterr().out
    for name in ("frame", "second"):
        for suffix in (".csv", ".npz", "_region.png", ".svg"):
            assert os.path.getsize(str(tmp_path / ("out_" + name + suffix))) > 1000, suffix
        picture = Image.open(str(tmp_path / ("out_" + name + "_region.png")))
        assert picture.mode == "L" and picture.size == (200, 150)
    assert out.count("    Region picture: ") == 2 and "(processed: spectral subtraction)" in out
    assert "<text" not in open(str(tmp_path / "out_frame.svg"), encoding="utf-8").read()
    # Pictures of the plots, at a resolution of their own.
    assert NanoPeriod.main(["--no-gui", frame, "--save-1d", str(tmp_path / "plot.png"),
                            "--dpi", "50", "--full-range", "--fit-color", "tab:green"]) == 0
    small = Image.open(str(tmp_path / "plot.png")).size
    assert NanoPeriod.main(["--no-gui", frame, "--save-1d", str(tmp_path / "plot.png")]) == 0
    assert Image.open(str(tmp_path / "plot.png")).size[0] > 5 * small[0]
    # %% is a percent sign.
    assert NanoPeriod.main(["--no-gui", frame, second, "--save-1d",
                            str(tmp_path / "at 100%%_%s.csv")]) == 0
    assert os.path.exists(str(tmp_path / "at 100%_second.csv"))
    capsys.readouterr()
    # Refused at once: several images without %s, a wrong file type, no --no-gui.
    for arguments in (["--no-gui", frame, second, "--save-1d", str(tmp_path / "one.csv")],
                      ["--no-gui", frame, "--save-2d", str(tmp_path / "x.csv")],
                      ["--no-gui", frame, "--save-region", str(tmp_path / "x.jpg")],
                      [frame, "--figure", str(tmp_path / "x.png")],
                      ["--no-gui", frame, "--crop", "middle:5"],
                      ["--no-gui", frame, "--roi", "1,2,3"],
                      ["--no-gui", frame, "--peak", "-1"],
                      ["--no-gui", frame, "--save-1d", str(tmp_path / "x%d.csv")],
                      ["--no-gui", frame, second, "--save-1d", str(tmp_path / "x%%s.csv")],
                      ["--no-gui", frame, "--crop", "top:5", "--no-crop"]):
        with pytest.raises(SystemExit):
            NanoPeriod.main(arguments)
    assert "%s" in capsys.readouterr().err


def test_batch_mode_corrections(frame, capsys):
    """--filter switches the high-pass filter on, --no-subtraction the
    spectral subtraction off; the lines below the result say so."""
    import NanoPeriod
    assert NanoPeriod.main(["--no-gui", frame]) == 0
    out = capsys.readouterr().out
    assert "    Field: Gaussian high-pass filter off\n" in out and "    Noise: spectral subtraction, by" in out
    assert NanoPeriod.main(["--no-gui", frame, "--filter", "--no-subtraction"]) == 0
    out = capsys.readouterr().out
    assert "    Field: Gaussian high-pass filter" in out and "    Noise: spectral subtraction off\n" in out
    # The paracrystal model, without any note.
    assert NanoPeriod.main(["--no-gui", frame, "--paracrystal"]) == 0
    captured = capsys.readouterr()
    assert "frame.tif: Spacing" in captured.out and not captured.err
