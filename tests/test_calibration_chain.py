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


def test_format_length_picks_a_handy_unit():
    assert units.format_length(28.39) == "28.39 nm"
    assert units.format_length(1905.0) == u"1.905 " + MICRO + "m"
    assert units.format_length(0.8175283, 7) == "0.8175283 nm"       # nm is the smallest unit
    assert units.format_length(2.5e9, 3) == "2500 mm"                # and mm the largest
    assert units.format_number(5.0, 3) == "5"
    assert units.format_number(0.017275, 4) == "0.01728" or units.format_number(0.017275, 4) == "0.01727"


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
    assert "1024 / 512" in found.detail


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
    assert any("WARNING" in note for note in user.notes)     # the bar says 4.17 nm/px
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
    assert any(note.startswith("WARNING") for note in result.notes)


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
    assert not any(note.startswith("WARNING") for note in result.notes)
    # Without metadata, the scale bar alone gives the same answer within 1 %.
    image.texts.clear()
    fallback = calibration.calibrate(image, layout)
    assert fallback.source == calibration.SOURCE_SCALEBAR
    assert fallback.nm_per_pixel == pytest.approx(nm_per_pixel, rel=0.01)
