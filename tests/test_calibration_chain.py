# -*- coding: utf-8 -*-
"""Units, image loading, metadata, annotation panel, scale bar and calibration."""

import numpy as np
import pytest
from PIL import Image

import calibration
import databar
import display
import glyphs
import metadata
import scalebar
import synthetic
import units
from geometry import Rect, largest_free_rect
from sem_image import ImageLoadError, SEMImage

MICRO = synthetic.MICRO


# ---------------------------------------------------------------------------
# units
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text, expected", [
    ("1.861 nm", 1.861), ("4.26 " + MICRO + "m", 4260.0), (u"4.26 μm", 4260.0),
    ("2um", 2000.0), ("817.5 pm", 0.8175), ("1,861 nm", 1.861), ("1.860833e-09 m", 1.860833),
    ("3 mm", 3e6), ("Image Pixel Size = 22.33 nm", 22.33),
])
def test_parse_length(text, expected):
    assert units.parse_length(text) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("text", ["", "Mag = 60.00 K X", "2.280 A", "10 mA", "0.0 fm", "5 min"])
def test_parse_length_rejects(text):
    assert units.parse_length(text) is None


def test_pick_unit_can_be_plain_ascii():
    assert units.pick_unit(1905.0) == (MICRO + "m", 1e3)
    assert units.pick_unit(1905.0, ascii=True) == ("um", 1e3)
    for value in (0.0, 28.0, 2.5e9, float("nan")):
        label, factor = units.pick_unit(value)
        assert units.pick_unit(value, ascii=True) == (label, factor)     # the same in ASCII
        assert label in units.UNIT_TO_NM and units.UNIT_TO_NM[label] == factor


def test_format_length_picks_a_handy_unit():
    assert units.format_length(28.39) == "28.39 nm"
    assert units.format_length(1905.0) == u"1.905 " + MICRO + "m"
    assert units.format_length(0.8175283, 7) == "0.8175283 nm"       # nm is the smallest unit
    assert units.format_length(2.5e9, 3) == "2500 mm"                # and mm the largest
    assert units.format_number(5.0, 3) == "5"
    assert units.format_number(0.017275, 4) == "0.01728" or units.format_number(0.017275, 4) == "0.01727"


def test_console_texts_are_plain_ascii():
    """Each text the console shows has a plain ASCII form: micrometers as
    um, the en dash of a range as a hyphen, the multiplication sign as x."""
    assert units.format_length(1905.0, ascii=True) == "1.905 um"
    tag = synthetic.zeiss_tag(5.824988e-9, None, "5.825 nm", store=(1024, 768))
    found = metadata.pixel_size_from_metadata({metadata.TAG_CZ_SEM: tag}, (384, 512))
    # (The stored resolution differs from the file: a note with the sizes.)
    assert any(u"1024\u00d7768 px" in note for note in found.notes)
    assert any(u"1024 x 768 px" in note for note in found.ascii_notes)
    assert len(found.notes) == len(found.ascii_notes)
    scale = calibration.Calibration(1905.0, calibration.SOURCE_METADATA, found.detail,
                                    [(calibration.NOTE, note) for note in found.notes], None,
                                    found.ascii_detail,
                                    [(calibration.NOTE, note) for note in found.ascii_notes])
    assert scale.describe().startswith(u"1.905 \u00b5m/px") and u"\u00d7" in scale.describe()
    plain = scale.describe(ascii=True) + u"".join(note for title, note in scale.ascii_notes)
    assert plain.startswith(u"1.905 um/px") and all(ord(c) < 128 for c in plain)
    # Without other forms, the ASCII ones are the texts themselves.
    simple = calibration.Calibration(2.0, calibration.SOURCE_USER, u"entered by the user")
    assert simple.describe(ascii=True) == simple.describe() == u"2 nm/px (entered by the user)"


def test_scalebar_length_is_a_round_number_that_fits():
    """1 to 5 times a power of ten, as long as fits, in the largest unit in
    which it is at least 1 (else the smallest); long numbers as 1E-5."""
    px = (("px", 1.0),)
    assert units.scalebar_length(999.9) == (u"500 nm", 500.0)
    assert units.scalebar_length(1000.0) == (u"1 " + MICRO + "m", 1000.0)
    assert units.scalebar_length(1999.0) == (u"1 " + MICRO + "m", 1000.0)
    assert units.scalebar_length(64000.0) == (u"50 " + MICRO + "m", 50000.0)
    assert units.scalebar_length(0.75) == (u"5 \u00c5", 0.5)
    assert units.scalebar_length(0.1) == (u"1 \u00c5", 0.1)
    assert units.scalebar_length(1e-3) == (u"1 pm", 1e-3)
    assert units.scalebar_length(3.4e18) == (u"3E+9 m", 3e18)
    assert units.scalebar_length(4.5e-7) == (u"0.4 fm", 4e-7)      # below the smallest unit
    assert units.scalebar_length(57.0, px) == (u"50 px", 50.0)
    assert units.scalebar_length(0.07, px) == (u"0.05 px", 0.05)
    # Plain up to SCALEBAR_DIGITS characters.
    assert units.SCALEBAR_DIGITS == 5
    assert units.scalebar_length(0.001, px) == (u"0.001 px", 0.001)
    assert units.scalebar_length(1e-4, px) == (u"1E-4 px", 1e-4)
    assert units.scalebar_length(3e-5, px) == (u"3E-5 px", 3e-5)    # (3 * 10.0**-5 > 3e-5)
    assert units.scalebar_length(10000.0, px) == (u"10000 px", 1e4)
    assert units.scalebar_length(1.2e5, px) == (u"1E+5 px", 1e5)
    for longest in (0.0, -1.0, float("inf"), float("nan")):
        assert units.scalebar_length(longest, px) is None
    # Every unit of UNIT_TO_NM, smallest first.
    assert sorted(size for label, size in units.SCALEBAR_UNITS) == \
        [size for label, size in units.SCALEBAR_UNITS] == sorted(units.UNIT_TO_NM.values())


# ---------------------------------------------------------------------------
# metadata
# ---------------------------------------------------------------------------
def test_zeiss_named_value_refined_by_preamble():
    texts = {metadata.TAG_CZ_SEM: synthetic.zeiss_tag(1.860833e-9, "1.861 nm", "1.861 nm",
                                                       u"1.905 " + MICRO + "m")}
    found = metadata.pixel_size_from_metadata(texts, (768, 1024))
    assert found.nm_per_pixel == pytest.approx(1.860833, rel=1e-9)
    assert "Image Pixel Size" in found.detail and found.notes == []


@pytest.mark.parametrize("width, image_text, expected", [
    (512, "22.33 nm", 22.33), (2048, "5.582 nm", 5.5825), (4096, "2.791 nm", 2.79125),
])
def test_zeiss_preamble_refers_to_a_1024_pixel_frame(width, image_text, expected):
    """``Pixel Size`` and the preamble describe a 1024-px-wide frame; only
    ``Image Pixel Size`` describes the stored bitmap."""
    height = width * 3 // 4
    tag = synthetic.zeiss_tag(1.1165e-8, image_text, "11.16 nm", store=(width, height))
    found = metadata.pixel_size_from_metadata({metadata.TAG_CZ_SEM: tag}, (height, width))
    assert found.nm_per_pixel == pytest.approx(expected, rel=1e-6)
    assert found.notes == []


def test_zeiss_without_image_pixel_size_rescales_pixel_size():
    """Old SmartSEM versions lack ``Image Pixel Size`` (and ``Store resolution``)."""
    tag = synthetic.zeiss_tag(5.824988e-9, None, "5.825 nm", store=None)
    found = metadata.pixel_size_from_metadata({metadata.TAG_CZ_SEM: tag}, (384, 512))
    assert found.nm_per_pixel == pytest.approx(11.649976, rel=1e-6)
    assert u"5.825×1024/512 nm" in found.detail
    assert u"5.825 x 1024/512 nm" in found.ascii_detail               # (for the console)
    assert [option.ascii_detail for option in found.options] == [
        u'Zeiss metadata, tag preamble 5.824988 x 1024/512 nm',
        u'Zeiss metadata, "Pixel Size": 5.825 x 1024/512 nm']


def test_zeiss_preamble_only_and_no_preamble():
    old = synthetic.zeiss_tag(2.0e-9, None, None, store=None)
    assert metadata.pixel_size_from_metadata({34118: old}, (768, 2048)).nm_per_pixel \
        == pytest.approx(1.0)
    named = synthetic.zeiss_tag(None, "4.16 nm")
    assert metadata.pixel_size_from_metadata({34118: named}, (768, 1024)).nm_per_pixel \
        == pytest.approx(4.16)


def test_zeiss_ignores_other_beams_and_reports_inconsistencies():
    tag = synthetic.zeiss_tag(None, None, None)              # only "FIB Pixel Size = 0.0 fm"
    assert metadata.pixel_size_from_metadata({34118: tag}, (768, 1024)) is None
    resized = synthetic.zeiss_tag(1.86e-9, "1.860 nm", "1.860 nm", store=(1024, 768))
    notes = metadata.pixel_size_from_metadata({34118: resized}, (384, 512)).notes
    assert any("resized or cropped" in note for note in notes)
    tilted = synthetic.zeiss_tag(1.86e-9, "1.860 nm", extra=[
        ("AP_STAGE_AT_T", u"Stage at T =  30.0 °"), ("DP_TILT_CORRECTION", "Tilt Corrn. = Off")])
    assert any("tilted" in note for note in metadata.pixel_size_from_metadata(
        {34118: tilted}, (768, 1024)).notes)


def test_tag_decoding():
    assert metadata.decode_tag(u"1.9 µm".encode("cp1252")) == u"1.9 µm"
    assert metadata.decode_tag(u"1.9 µm".encode("utf-8")) == u"1.9 µm"
    assert metadata.decode_tag(u"1.9 µm".encode("utf-16-le")) == u"1.9 µm"
    # Pillow hands UTF-8 bytes over decoded as Latin-1; UTF-16 as text with NULs.
    assert metadata.decode_tag(u"1.9 µm".encode("utf-8").decode("latin-1")) == u"1.9 µm"
    assert metadata.decode_tag(u"1.9 µm".encode("utf-16-le").decode("latin-1")) == u"1.9 µm"
    parsed = metadata.ZeissMetadata.parse(synthetic.zeiss_tag(1e-9, "1.000 nm"))
    assert parsed.header[3] == pytest.approx(1e-9)
    assert parsed.value("AP_MAG") == "60.00 K X" and parsed.value(name="mag") == "60.00 K X"
    assert parsed.store_resolution() == (1024, 768)


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def test_palette_tiff_becomes_grey_levels(tmp_path):
    micro = synthetic.noise((200, 320), seed=1)
    frame = synthetic.compose(micro, synthetic.render_panel(320))
    path = str(tmp_path / "frame.tif")
    synthetic.save_tiff(path, frame, synthetic.zeiss_tag(2e-9, "2.000 nm", store=(320, 270)))
    assert Image.open(path).mode == "P"
    image = SEMImage.load(path)
    assert image.shape == frame.shape[:2] and image.mode == "P"
    assert np.array_equal(image.rgb(), frame)                # colours survive the palette
    assert np.array_equal(image.gray[:200], micro)           # grey levels, not palette indices
    assert image.colored is not None and image.colored[200:].any() and not image.colored[:200].any()
    assert 34118 in image.texts


def test_other_pixel_formats():
    grey16 = (np.arange(64 * 64, dtype=np.uint16).reshape(64, 64) * 13) % 4000
    image = SEMImage.from_array(grey16)
    assert image.max_level == 4095.0 and not image.codes_are_rgb
    assert np.array_equal(image.gray, grey16.astype(np.float32))
    rgb = np.zeros((40, 50, 3), dtype=np.uint8)
    rgb[..., 1] = 200
    image = SEMImage.from_array(rgb)
    assert image.colored.all() and image.gray[0, 0] == pytest.approx(0.587 * 200, abs=1e-3)
    with pytest.raises(ImageLoadError):
        SEMImage.from_array(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ImageLoadError):
        SEMImage.load("no such file.tif")


# ---------------------------------------------------------------------------
# annotation panel
# ---------------------------------------------------------------------------
def test_run_lengths():
    assert databar.run_lengths(np.array([[7, 7, 7, 2, 2, 9], [1, 1, 1, 1, 1, 1]])).tolist() \
        == [[3, 3, 3, 2, 2, 1], [6, 6, 6, 6, 6, 6]]


@pytest.mark.parametrize("position", ["bottom", "top", "left", "right"])
@pytest.mark.parametrize("background, ink", [((255, 255, 255), (0, 0, 0)),
                                             ((0, 0, 0), (255, 255, 255)),
                                             ((40, 60, 110), (240, 240, 200))])
def test_panel_found_anywhere_in_any_colour(position, background, ink):
    micro = synthetic.noise((240, 400), seed=2)
    side = 400 if position in ("bottom", "top") else 240
    panel = synthetic.render_panel(side, 60, background=background, ink=ink, bar_color=ink)
    image = SEMImage.from_array(synthetic.compose(micro, panel, position))
    layout = databar.analyze_layout(image.codes)
    assert len(layout.panels) == 1
    expected = {"bottom": Rect(0, 0, 400, 240), "top": Rect(0, 60, 400, 300),
                "left": Rect(60, 0, 460, 240), "right": Rect(0, 0, 400, 240)}[position]
    assert layout.content == expected
    assert np.array_equal(image.gray[layout.content.slices], micro)


def test_panel_that_does_not_reach_the_border():
    """Like the Zeiss data zone: one column and one row of micrograph remain
    beside and below the panel."""
    micro = synthetic.noise((300, 400), seed=3)
    frame = np.repeat(micro[..., None], 3, axis=2)
    frame[230:299, 0:399] = synthetic.render_panel(399, 69)
    layout = databar.analyze_layout(SEMImage.from_array(frame).codes)
    assert [p.rect for p in layout.panels] == [Rect(0, 230, 399, 299)]
    assert layout.content == Rect(0, 0, 400, 230)


def test_cropped_layout_cuts_one_side():
    """--crop SIDE:N: that many rows or columns as the panel; 0 (--no-crop)
    keeps the whole frame."""
    micro = synthetic.noise((300, 400), seed=3)
    codes = SEMImage.from_array(synthetic.compose(micro, synthetic.render_panel(400, 60))).codes
    expected = {"bottom": (Rect(0, 300, 400, 360), Rect(0, 0, 400, 300)),
                "top": (Rect(0, 0, 400, 60), Rect(0, 60, 400, 360)),
                "left": (Rect(0, 0, 60, 360), Rect(60, 0, 400, 360)),
                "right": (Rect(340, 0, 400, 360), Rect(0, 0, 340, 360))}
    for side, (panel, content) in expected.items():
        layout = databar.cropped_layout(codes, side, 60)
        assert [p.rect for p in layout.panels] == [panel] and layout.content == content, side
    whole = databar.cropped_layout(codes, "bottom", 0)
    assert whole.panels == [] and whole.content == Rect(0, 0, 400, 360)
    with pytest.raises(ValueError):
        databar.cropped_layout(codes, "bottom", 360)
    with pytest.raises(ValueError):
        databar.cropped_layout(codes, "middle", 10)


def test_annotation_box_on_the_micrograph_is_not_a_panel():
    """The label of a distance measurement is a flat box with sharp edges,
    but it is small; only the footer may be cropped."""
    micro = synthetic.noise((300, 400), seed=13)
    frame = synthetic.compose(micro, synthetic.render_panel(400, 60))
    frame[140:159, 190:273] = 0                              # black label box, 83 x 19 px
    frame[145:154, 196:266:7] = (0, 255, 0)                  # some green "text"
    layout = databar.analyze_layout(SEMImage.from_array(frame).codes)
    assert [p.rect for p in layout.panels] == [Rect(0, 300, 400, 360)]
    assert layout.content == Rect(0, 0, 400, 300)


def test_no_false_panels():
    micro = synthetic.noise((300, 400), seed=4)
    assert databar.analyze_layout(SEMImage.from_array(micro).codes).panels == []
    # A saturated (clipped) blob is flat but has no straight edges.
    y, x = np.mgrid[0:300, 0:400]
    blob = micro.copy()
    blob[(x - 200) ** 2 + (y - 150) ** 2 < 70 ** 2] = 255
    assert databar.analyze_layout(SEMImage.from_array(blob).codes).panels == []
    # A completely flat picture is not "all panel".
    flat = np.full((100, 120), 7, dtype=np.uint8)
    layout = databar.analyze_layout(SEMImage.from_array(flat).codes)
    assert layout.panels == [] and layout.content == Rect(0, 0, 120, 100)


def _jpeg(frame, quality):
    """*frame* (RGB) after a round trip through JPEG at *quality*."""
    import io
    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, "JPEG", quality=quality)
    return np.asarray(Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")).copy()


def test_window_spans_several_compression_blocks():
    """The near-flat window scales with the image like the run length, but
    never drops below three 8 x 8 compression blocks."""
    assert databar.default_window((768, 1024)) == 24
    assert databar.default_window((240, 400)) == 24
    assert databar.default_window((3072, 4096)) == 48
    assert databar.default_frame_lines((768, 1024)) == 2
    assert databar.default_frame_lines((3072, 4096)) == 6
    levels = np.full((30, 40), 200, dtype=np.int16)
    # A slope of one level per pixel in both directions: no window of 9 is flat.
    levels[:, 20:] += np.add.outer(np.arange(30), np.arange(20)).astype(np.int16)
    flat = databar.near_flat_mask(levels, 9, 3)
    assert flat[:, :20].all() and not flat[:, 30:].any()


@pytest.mark.parametrize("quality", [90, 50, 25])
def test_panel_and_bar_survive_jpeg(quality):
    """After lossy compression the panel background is no longer exactly one
    colour; it is found all the same, frame included, and so is the bar."""
    micro = synthetic.noise((240, 400), seed=21)
    panel = synthetic.render_panel(400, 60, label=u"200 nm", bar_pixels=48, bar_color=(0, 0, 0))
    image = SEMImage.from_array(_jpeg(synthetic.compose(micro, panel), quality))
    layout = databar.analyze_layout(image.codes)
    # Its frame (1 px, black) belongs to it; only under very heavy compression,
    # when the frame is smeared into the rows beside it, may it stay behind.
    expected = (240, 241) if quality < 50 else (240,)
    assert len(layout.panels) == 1 and layout.panels[0].rect.y0 in expected
    assert layout.content == Rect(0, 0, 400, layout.panels[0].rect.y0)
    assert layout.panels[0].tolerance > 0
    bar = scalebar.find_scalebar(image, layout)
    assert bar is not None and bar.length_px == pytest.approx(48.0)


#: Bar colours on the white panel for the second pass (see
#: scalebar.find_soft_bar_candidates): dark, coloured and pale ones.
SOFT_COLOURS = {"black": (0, 0, 0), "green": (0, 160, 0), "light green": (144, 238, 144),
                "yellow": (240, 230, 0), "grey": (150, 150, 150), "light grey": (200, 200, 200)}


def _soft_frame(colour, factor, quality):
    """A frame with a 48-pixel capped bar of *colour* labelled 200 nm,
    enlarged by *factor* with smoothing (as when a picture of a micrograph
    is resized) and saved as JPEG at *quality*."""
    micro = synthetic.noise((240, 400), seed=25)
    panel = synthetic.render_panel(400, 60, label=u"200 nm", bar_pixels=48,
                                   bar_color=SOFT_COLOURS[colour])
    frame = Image.fromarray(synthetic.compose(micro, panel))
    if factor != 1.0:
        size = (int(round(frame.width * factor)), int(round(frame.height * factor)))
        frame = frame.resize(size, Image.BILINEAR)
    return SEMImage.from_array(_jpeg(np.asarray(frame), quality))


@pytest.mark.parametrize("quality", [95, 75, 50])
@pytest.mark.parametrize("factor", [1.0, 2.0, 3.3])
@pytest.mark.parametrize("colour", sorted(SOFT_COLOURS))
def test_soft_bar_of_any_colour(colour, factor, quality):
    """Pale, blurred and compressed bars: found, read with confidence and
    measured within a pixel and a half (the first pass or the second)."""
    image = _soft_frame(colour, factor, quality)
    layout = databar.analyze_layout(image.codes, image.gray, image.max_level)
    assert len(layout.panels) == 1
    bar = scalebar.find_scalebar(image, layout)
    assert bar is not None and bar.label is not None and bar.label.confident, bar
    assert bar.label.text == u"200 nm"
    assert bar.length_px == pytest.approx(48 * factor, abs=1.5)


def test_soft_bar_needs_the_second_pass(monkeypatch):
    """The second pass is what finds a pale, blurred bar: the sharp tests
    alone (ink at half the panel's contrast, exact shape, one colour) read
    no bar there with confidence."""
    image = _soft_frame("light grey", 3.3, 95)
    layout = databar.analyze_layout(image.codes, image.gray, image.max_level)
    bar = scalebar.find_scalebar(image, layout)
    assert bar is not None and bar.label.confident
    nothing = lambda rgb, background: ([], np.zeros(rgb.shape[:2], dtype=int), [])  # noqa: E731
    monkeypatch.setattr(scalebar, "find_soft_bar_candidates", nothing)
    sharp = scalebar.find_scalebar(image, layout)
    assert sharp is None or sharp.label is None or not sharp.label.confident


def test_soft_line_alone_is_not_a_shorter_bar():
    """A grey bar after heavy compression: should its ticks fall below the
    ink threshold, the line between them must not pass for a solid bar."""
    for quality in (50, 30):
        image = _soft_frame("grey", 1.0, quality)
        layout = databar.analyze_layout(image.codes, image.gray, image.max_level)
        bar = scalebar.find_scalebar(image, layout)
        assert bar is None or bar.length_px == pytest.approx(48, abs=1.5), (quality, bar)


#: Scale bars drawn over the micrograph: ink, mean level and texture contrast
#: of the micrograph.
OVERLAYS = {"white on dark": ((255, 255, 255), 110, 25),
            "white on bright": ((255, 255, 255), 160, 25),
            "black on light": ((0, 0, 0), 180, 30),
            "yellow on grey": ((255, 230, 0), 120, 25)}


@pytest.mark.parametrize("quality", [None, 90])
@pytest.mark.parametrize("factor", [1.0, 1.7])
@pytest.mark.parametrize("name", sorted(OVERLAYS))
def test_overlaid_bar_is_found_by_auto(name, factor, quality):
    """A bar and label drawn over the micrograph, of any colour, light or
    dark, as in publications: no panel is detected, but Auto (a region
    around them) finds the bar, measures it within a pixel and a half and
    reads its label; the passes for a panel alone do not."""
    ink, mean, contrast = OVERLAYS[name]
    picture = synthetic.render_overlay(ink, mean, contrast, factor)
    if quality is not None:
        picture = _jpeg(picture, quality)
    image = SEMImage.from_array(picture)
    layout = databar.analyze_layout(image.codes, image.gray, image.max_level)
    assert not layout.panels and scalebar.find_scalebar(image, layout) is None
    rect = Rect(*[int(round(v * factor)) for v in (20, 210, 170, 272)])
    bar = scalebar.find_scalebar_in(image, rect)
    assert bar is not None and bar.label is not None and bar.label.confident, bar
    assert bar.label.text == u"500 nm" and bar.length_px == pytest.approx(120 * factor, abs=1.5)
    alone = scalebar.find_scalebar_in(image, rect, overlay=False)
    assert alone is None or alone.label is None or not alone.label.confident


def test_overlay_sample():
    """overlay_test.png (skipped if absent): a white bar and label drawn over
    the micrograph; Auto reads them in a tight region and in a loose one,
    also after another round of JPEG; loading finds nothing."""
    import os
    from conftest import SAMPLE_DIR
    path = os.path.join(SAMPLE_DIR, "overlay_test.png")
    if not os.path.exists(path):
        pytest.skip("sample image overlay_test.png is not available")
    loaded = SEMImage.load(path)
    layout = databar.analyze_layout(loaded.codes, loaded.gray, loaded.max_level)
    assert not layout.panels and scalebar.find_scalebar(loaded, layout) is None
    picture = np.asarray(Image.open(path).convert("RGB"))
    for image in (loaded, SEMImage.from_array(_jpeg(picture, 50))):
        for rect in (Rect(30, 400, 215, 485), Rect(0, 300, 400, 498)):
            bar = scalebar.find_scalebar_in(image, rect)
            assert bar is not None and bar.label is not None and bar.label.confident
            assert bar.label.text == u"200 nm" and bar.length_px == pytest.approx(137.5, abs=1.5)


@pytest.mark.parametrize("name, length", [("overlay_test2.png", 36.5), ("overlay_test3.png", 42.0)])
def test_black_overlay_on_light_and_dark(name, length):
    """overlay_test2/3.png (skipped if absent): a short black bar (solid;
    capped with thick ticks, measured between their centres) on a light
    part of the micrograph, its label "50 nm" much wider than the bar and
    partly on a dark part.  As the dialog asks for it (the label anywhere
    below the border line): read whole, whether the region holds the bar
    alone or the bar and its label, wherever the border line is."""
    import os
    from conftest import SAMPLE_DIR
    path = os.path.join(SAMPLE_DIR, name)
    if not os.path.exists(path):
        pytest.skip("sample image %s is not available" % name)
    image = SEMImage.load(path)
    height, width = image.shape[:2]
    for border in (265, 240):
        area = Rect(0, border, width, height)
        for rect in (Rect(450, 304, 512, height), Rect(390, 270, width, height)):
            bar = scalebar.find_scalebar_in(image, rect, area=area)
            assert bar is not None and bar.label is not None and bar.label.confident, (border, rect)
            assert bar.label.text == u"50 nm" and bar.length_px == pytest.approx(length, abs=1)
            assert bar.label_rect.x0 <= 401                # the whole label, "5" included


def test_label_wider_than_its_search_zone():
    """A label much wider than its short bar and not centred on it (the bar
    under its right end) reaches out of the zone searched above the bar
    (the bar's width and 40 pixels either way): it is followed along its
    line and read whole."""
    from PIL import ImageDraw, ImageFont
    micro = synthetic.to_uint8(synthetic.noise((120, 400), mean=120.0, sigma=4.0, seed=3))
    frame = Image.fromarray(micro).convert("RGB")
    draw = ImageDraw.Draw(frame)
    draw.text((230, 30), u"500 nm", fill=(255, 255, 255),
              font=ImageFont.truetype(synthetic.FONT, 30))
    draw.rectangle((320, 80, 355, 88), fill=(255, 255, 255))       # 36 px, under "nm"
    image = SEMImage.from_array(np.asarray(frame))
    bar = scalebar.find_scalebar_in(image, Rect(312, 74, 362, 94), area=Rect(0, 0, 400, 120))
    assert bar is not None and bar.label is not None and bar.label.confident
    assert bar.label.text == u"500 nm" and bar.label_rect.x0 <= 235


@pytest.mark.parametrize("name, length", [("zoom_test_s.jpg", 33.0), ("zoom_test_l.jpg", 109.0)])
def test_resized_jpeg_samples(name, length):
    """Two pictures of one micrograph at different sizes, saved as JPEG
    (skipped if absent): their pale, soft bars are found by the second pass,
    also after another round of JPEG at quality 50."""
    import os
    from conftest import SAMPLE_DIR
    path = os.path.join(SAMPLE_DIR, name)
    if not os.path.exists(path):
        pytest.skip("sample image %s is not available" % name)
    picture = np.asarray(Image.open(path).convert("RGB"))
    for image in (SEMImage.load(path), SEMImage.from_array(_jpeg(picture, 50))):
        layout = databar.analyze_layout(image.codes, image.gray, image.max_level)
        bar = scalebar.find_scalebar(image, layout)
        assert bar is not None and bar.label is not None and bar.label.confident
        assert bar.label.text == u"200 nm" and bar.length_px == pytest.approx(length, abs=1)


def test_panel_beside_a_quiet_micrograph_after_jpeg():
    """A quiet micrograph comes out smooth over whole compression blocks; it
    must neither merge with the panel nor pass as one itself."""
    micro = synthetic.noise((240, 400), mean=200.0, sigma=2.0, seed=22)
    panel = synthetic.render_panel(400, 60)
    image = SEMImage.from_array(_jpeg(synthetic.compose(micro, panel), 50))
    layout = databar.analyze_layout(image.codes)
    assert [p.rect for p in layout.panels] == [Rect(0, 240, 400, 300)]


def test_smooth_area_without_text_is_not_a_panel():
    """The vacuum above a cross-section is uniform and has a straight edge,
    but nothing is written on it (the scale bar and the texts are on the
    panel): it stays, as stored and after JPEG."""
    micro = synthetic.noise((300, 400), seed=23)
    rng = np.random.RandomState(23)
    micro[:110] = np.clip(253 + rng.normal(0, 1.0, (110, 400)), 0, 255).astype(np.uint8)
    frame = synthetic.compose(micro, synthetic.render_panel(400, 60))
    for picture in (frame, _jpeg(frame, 50)):
        layout = databar.analyze_layout(SEMImage.from_array(picture).codes)
        assert [p.rect for p in layout.panels] == [Rect(0, 300, 400, 360)]
        assert layout.content == Rect(0, 0, 400, 300)


def test_thick_frame_belongs_to_the_panel():
    """Larger images have frames several pixels thick around the panel (up
    to ``default_frame_lines``: 2 px here, 4 px in a 4096 x 3072 Zeiss
    image); a thicker uniform stretch is not a frame."""
    micro = synthetic.noise((800, 1200), seed=24)
    panel = synthetic.render_panel(1200, 120, frame=False)
    panel[:2] = 0                                            # a 2 px frame on top ...
    panel[-2:] = 0                                           # ... and at the bottom
    image = SEMImage.from_array(synthetic.compose(micro, panel))
    layout = databar.analyze_layout(image.codes)
    assert [p.rect for p in layout.panels] == [Rect(0, 800, 1200, 920)]
    assert layout.panels[0].tolerance == 0                   # stored without loss
    panel[:6] = 0                                            # 6 px: too thick for a frame
    layout = databar.analyze_layout(SEMImage.from_array(synthetic.compose(micro, panel)).codes)
    assert [p.rect.y0 for p in layout.panels] == [806]


def test_deep_image_uses_its_grey_levels():
    """A 16-bit frame: the codes are raw values, the grey levels are passed."""
    micro = synthetic.noise((240, 400), seed=25)
    frame = synthetic.compose(micro, synthetic.render_panel(400, 60))[..., 0].astype(np.uint16) * 257
    image = SEMImage.from_array(frame)
    layout = databar.analyze_layout(image.codes, image.gray, image.max_level)
    assert layout.content == Rect(0, 0, 400, 240)


def test_bar_line_colour_tolerance():
    """Exactly one colour for a panel as stored; within the noise, or a
    quarter of the line's contrast, after lossy compression."""
    line = np.array([[0, 0, 0], [2, 2, 2], [1, 1, 1]], dtype=np.uint8)
    codes = (line[:, 0].astype(np.int32) << 16) | (line[:, 1].astype(np.int32) << 8) | line[:, 2]
    assert not scalebar._one_colour(codes, line, 0)
    assert scalebar._one_colour(codes, line, 1)
    rung = np.array([[0, 0, 0], [40, 40, 40]], dtype=np.uint8)
    assert scalebar._one_colour(codes[:2], rung, 3, background=(255, 255, 255))
    assert not scalebar._one_colour(codes[:2], rung, 3, background=(60, 60, 60))


def test_largest_free_rect():
    assert largest_free_rect((100, 200), []) == Rect(0, 0, 200, 100)
    assert largest_free_rect((100, 200), [Rect(0, 80, 199, 99)]) == Rect(0, 0, 200, 80)
    assert largest_free_rect((100, 200), [Rect(0, 0, 200, 10), Rect(0, 90, 200, 100)]) \
        == Rect(0, 10, 200, 90)
    assert largest_free_rect((100, 200), [Rect(150, 0, 200, 100)]) == Rect(0, 0, 150, 100)


# ---------------------------------------------------------------------------
# scale bar and label
# ---------------------------------------------------------------------------
def _frame(label=u"200 nm", bar_pixels=48, **options):
    micro = synthetic.noise((220, 420), seed=5)
    image = SEMImage.from_array(synthetic.compose(micro, synthetic.render_panel(
        420, label=label, bar_pixels=bar_pixels, **options)))
    return image, databar.analyze_layout(image.codes)


@pytest.mark.parametrize("label, value", [
    (u"200 nm", 200.0), (u"100 nm", 100.0), (u"300 nm", 300.0), (u"20 nm", 20.0),
    (u"1 " + MICRO + u"m", 1000.0), (u"10 " + MICRO + u"m", 1e4), (u"2 mm", 2e6),
    (u"500 nm", 500.0), (u"2 um", 2000.0),
])
@pytest.mark.parametrize("font_pixels", [13, 16, 22])
def test_label_is_read(label, value, font_pixels):
    image, layout = _frame(label, font_pixels=font_pixels)
    bar = scalebar.find_scalebar(image, layout)
    assert bar is not None and bar.label is not None
    assert bar.label.value_nm == pytest.approx(value)
    assert bar.label.confident
    assert bar.length_px == pytest.approx(48.0)
    assert bar.nm_per_pixel == pytest.approx(value / 48.0)


@pytest.mark.parametrize("options, length", [
    (dict(capped=True, tick_width=2), 61.0),
    (dict(capped=True, tick_width=6, line_width=6, rounded=True), 61.0),
    (dict(capped=False, line_width=4), 61.0),
    (dict(capped=True, label_below=True), 61.0),
])
def test_bar_geometry(options, length):
    """Capped bars are measured between tick centres, plain bars over all."""
    image, layout = _frame(bar_pixels=61, **options)
    bar = scalebar.find_scalebar(image, layout)
    assert bar is not None and bar.capped == options["capped"]
    assert bar.length_px == pytest.approx(length)
    assert bar.label is not None and bar.label.text == "200 nm"


@pytest.mark.parametrize("turns", [1, 2, 3])
def test_scalebar_of_a_turned_image(turns):
    """An image turned by 90, 180 or 270 degrees: the panel is on another
    side and its text sideways or upside down; it is read all the same, the
    bar is as long as upright, and where it lies is told in the frame."""
    micro = synthetic.noise((220, 420), seed=5)
    frame = synthetic.compose(micro, synthetic.render_panel(420, label=u"200 nm", bar_pixels=48))
    upright = SEMImage.from_array(frame)
    first = scalebar.find_scalebar(upright, databar.analyze_layout(upright.codes))
    assert first.quarter_turns == 0
    image = SEMImage.from_array(np.ascontiguousarray(np.rot90(frame, turns)))
    bar = scalebar.find_scalebar(image, databar.analyze_layout(image.codes))
    assert bar is not None and bar.label is not None and bar.label.confident
    assert bar.label.text == u"200 nm" and bar.length_px == pytest.approx(48.0)
    assert bar.quarter_turns == turns % 2                    # turned so that the bar is across
    # Its box in the frame: the upright box, turned along with the image.
    for rect, upright_rect in ((bar.rect, first.rect), (bar.label_rect, first.label_rect)):
        mask = np.zeros(frame.shape[:2], dtype=bool)
        mask[upright_rect.slices] = True
        rows, cols = np.nonzero(np.rot90(mask, turns))
        assert rect == Rect(cols.min(), rows.min(), cols.max() + 1, rows.max() + 1)


def test_turned_sample():
    """``rot_test1.tif``: a Zeiss image turned by 180 degrees (skipped if absent)."""
    import os
    from conftest import SAMPLE_DIR
    path = os.path.join(SAMPLE_DIR, "rot_test1.tif")
    if not os.path.exists(path):
        pytest.skip("sample image rot_test1.tif is not available")
    image = SEMImage.load(path)
    layout = databar.analyze_layout(image.codes, image.gray, image.max_level)
    assert layout.content == Rect(0, 66, 1024, 768)          # the panel is at the top
    bar = scalebar.find_scalebar(image, layout)
    assert bar.label.text == u"50 nm" and bar.label.confident and bar.length_px == 67.0
    assert bar.quarter_turns == 0                            # the label is read upside down


def _tall_panel(turned_label):
    """A micrograph with its panel on the right, its other text running down,
    but its bar drawn upright; the label upright too, or turned like the
    other text (*turned_label*)."""
    from PIL import ImageDraw, ImageFont
    font = ImageFont.truetype(synthetic.FONT, 16)
    panel = Image.new("RGB", (80, 420), (255, 255, 255))
    draw = ImageDraw.Draw(panel)
    draw.fontmode = "1"
    draw.line([(0, 0), (0, 419)], fill=(0, 0, 0))            # frame line on the micrograph's side
    for x in (11, 59):                                          # ticks 48 px apart (centres)
        draw.rectangle([x, 82, x + 1, 98], fill=(0, 160, 0))
    draw.rectangle([11, 89, 60, 90], fill=(0, 160, 0))
    text = Image.new("RGB", (220, 20), (255, 255, 255))
    words = ImageDraw.Draw(text)
    words.fontmode = "1"
    words.text((0, 0), u"EHT =  3.00 kV", fill=(0, 0, 0), font=font)
    panel.paste(text.rotate(-90, expand=True), (40, 160))
    if turned_label:
        label = Image.new("RGB", (60, 20), (255, 255, 255))
        writing = ImageDraw.Draw(label)
        writing.fontmode = "1"
        writing.text((0, 0), u"200 nm", fill=(0, 0, 0), font=font)
        panel.paste(label.rotate(-90, expand=True), (30, 10))
    else:
        draw.text((14, 60), u"200 nm", fill=(0, 0, 0), font=font)
    micro = np.repeat(synthetic.noise((420, 400), seed=6).astype(np.uint8)[..., None], 3, axis=2)
    image = SEMImage.from_array(np.hstack([micro, np.asarray(panel)]))
    return image, databar.analyze_layout(image.codes)


@pytest.mark.parametrize("turned_label", [False, True])
def test_scalebar_across_a_tall_panel(turned_label):
    """A bar drawn upright in a panel on the side of the image is found as
    well, with its label upright or turned like the panel's other text."""
    image, layout = _tall_panel(turned_label)
    assert layout.panels and layout.panels[0].rect.height > layout.panels[0].rect.width
    bar = scalebar.find_scalebar(image, layout)
    assert bar is not None and bar.label is not None and bar.label.confident
    assert bar.label.text == u"200 nm" and bar.length_px == pytest.approx(48.0)
    assert bar.quarter_turns == 0 and bar.rect.width > bar.rect.height


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_scalebar_of_a_mirrored_image(turns, mirror):
    """A mirror image, turned or not: the label is read mirrored back.
    Read as it is, "nm" mirrored upside down would pass for "µm", which
    must not win."""
    micro = synthetic.noise((220, 420), seed=5)
    frame = synthetic.compose(micro, synthetic.render_panel(420, label=u"200 nm", bar_pixels=48))
    frame = np.rot90(frame[:, ::-1] if mirror else frame, turns)
    image = SEMImage.from_array(np.ascontiguousarray(frame))
    bar = scalebar.find_scalebar(image, databar.analyze_layout(image.codes))
    assert bar is not None and bar.label is not None and bar.label.confident
    assert bar.label.text == u"200 nm" and bar.length_px == pytest.approx(48.0)


@pytest.mark.parametrize("index", [1, 2, 3])
def test_turned_samples_on_the_side(index):
    """``rot_test90-1/2/3.png``: the panel on the right; the bar and its label
    turned with it, both upright (the label mirrored), or the bar upright and
    the label turned.  Also turned further and mirrored (skipped if absent)."""
    import os
    from conftest import SAMPLE_DIR
    path = os.path.join(SAMPLE_DIR, "rot_test90-%d.png" % index)
    if not os.path.exists(path):
        pytest.skip("sample image %s is not available" % os.path.basename(path))
    image = SEMImage.load(path)
    layout = databar.analyze_layout(image.codes, image.gray, image.max_level)
    bar = scalebar.find_scalebar(image, layout)
    assert bar.label.text == u"100 nm" and bar.label.confident and bar.length_px == 57.0
    assert bar.quarter_turns == (1 if index == 1 else 0)
    rgb = image.rgb()
    for mirror in (False, True):
        for turns in range(4):
            variant = SEMImage.from_array(np.ascontiguousarray(
                np.rot90(rgb[:, ::-1] if mirror else rgb, turns)))
            bar = scalebar.find_scalebar(variant, databar.analyze_layout(
                variant.codes, variant.gray, variant.max_level))
            assert (bar.label.text, bar.label.confident, bar.length_px) == (u"100 nm", True, 57.0), \
                (mirror, turns)


def test_label_reader_refuses_what_is_not_a_label():
    assert glyphs.read_label(np.zeros((10, 30), dtype=bool)) is None
    image, layout = _frame(u"EHT kV")                        # letters only
    bar = scalebar.find_scalebar(image, layout)
    assert bar is not None and bar.label is None             # a bar, but no readable label


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------
def test_calibration_order_of_preference():
    image, layout = _frame(u"200 nm", bar_pixels=48)
    bar_only = calibration.calibrate(image, layout)
    assert bar_only.source == calibration.SOURCE_SCALEBAR
    assert bar_only.nm_per_pixel == pytest.approx(200.0 / 48.0)

    image.texts[34118] = synthetic.zeiss_tag(4.164574e-9, "4.16 nm", store=(420, 290))
    with_metadata = calibration.calibrate(image, layout)
    assert with_metadata.source == calibration.SOURCE_METADATA
    assert with_metadata.nm_per_pixel == pytest.approx(4.164574 * 1024 / 420, rel=1e-6) \
        or "Image Pixel Size" in with_metadata.detail
    assert with_metadata.scalebar is not None

    user = calibration.calibrate(image, layout, user_nm_per_pixel=3.0)
    assert user.source == calibration.SOURCE_USER and user.nm_per_pixel == 3.0
    assert any(title == calibration.WARNING for title, _ in user.notes)  # bar: 4.17 nm/px
    with pytest.raises(ValueError):
        calibration.calibrate(image, layout, user_nm_per_pixel=0.0)


def test_uncalibrated_image():
    image = SEMImage.from_array(synthetic.noise((200, 300), seed=6))
    result = calibration.calibrate(image, databar.analyze_layout(image.codes))
    assert result.source == calibration.SOURCE_NONE and not result.is_calibrated
    assert "pixels" in result.describe()


def test_scalebar_disagreeing_with_metadata_is_flagged():
    image, layout = _frame(u"200 nm", bar_pixels=48)
    image.texts[34118] = synthetic.zeiss_tag(None, "8.00 nm", store=(420, 290))
    result = calibration.calibrate(image, layout)
    assert result.nm_per_pixel == pytest.approx(8.0)
    assert any(title == calibration.WARNING for title, _ in result.notes)


# ---------------------------------------------------------------------------
# display
# ---------------------------------------------------------------------------
def test_auto_contrast():
    rng = np.random.RandomState(0)
    gray = rng.normal(100.0, 10.0, (300, 300))
    gray[0, 0], gray[0, 1] = 255.0, 0.0                      # hot and dead pixel
    low, high = display.auto_contrast_limits(gray)
    assert 70 < low < 80 and 120 < high < 130                # about 2.9 sigma each side
    assert display.native_limits(255) == (0.0, 255.0)
    assert display.auto_contrast_limits(np.full((50, 50), 7.0)) == (7.0, 8.0)
    out = display.apply_limits(np.array([[low - 5, low, 0.5 * (low + high), high, high + 5]]),
                               low, high)
    assert out.dtype == np.uint8 and out.tolist() == [[0, 0, 128, 255, 255]]


# ---------------------------------------------------------------------------
# the real samples (skipped when the folder is absent)
# ---------------------------------------------------------------------------
def test_real_sample(sample):
    path, nm_per_pixel, label, bar_pixels, panel_row = sample
    image = SEMImage.load(path)
    layout = databar.analyze_layout(image.codes)
    assert layout.content == Rect(0, 0, image.width, panel_row)
    result = calibration.calibrate(image, layout)
    assert result.source == calibration.SOURCE_METADATA
    assert result.nm_per_pixel == pytest.approx(nm_per_pixel, rel=1e-6)
    bar = result.scalebar
    assert bar.label.text == label and bar.label.confident
    assert bar.length_px == pytest.approx(bar_pixels)
    assert bar.nm_per_pixel == pytest.approx(nm_per_pixel, rel=0.01)
    assert not any(title == calibration.WARNING for title, _ in result.notes)
    # Without metadata, the scale bar alone gives the same answer within 1 %.
    image.texts.clear()
    fallback = calibration.calibrate(image, layout)
    assert fallback.source == calibration.SOURCE_SCALEBAR
    assert fallback.nm_per_pixel == pytest.approx(nm_per_pixel, rel=0.01)


def test_lossy_sample(lossy_sample):
    """Images that went through JPEG: the whole panel is removed (no white
    rows left above it, nothing else taken for a panel), and the scale bar
    is measured and read."""
    path, label, bar_pixels, panel_row = lossy_sample
    image = SEMImage.load(path)
    layout = databar.analyze_layout(image.codes, image.gray, image.max_level)
    assert layout.content == Rect(0, 0, image.width, panel_row)
    assert len(layout.panels) == 1 and layout.panels[0].rect.y0 == panel_row
    bar = scalebar.find_scalebar(image, layout)
    assert bar is not None and bar.label is not None and bar.label.confident
    assert bar.label.text == label and bar.length_px == pytest.approx(bar_pixels)
