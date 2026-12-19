# -*- coding: utf-8 -*-
"""Synthetic micrographs with known properties, for the tests.

Nothing here depends on the sample files (which are not part of the
repository) or on fonts of the operating system: text is rendered with the
DejaVu Sans font that ships with Matplotlib.
"""

import os

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont, TiffImagePlugin

FONT = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")
MICRO = u"µ"


def noise(shape, mean=120.0, sigma=8.0, seed=0):
    """Detector-like noise as ``uint8``: no long runs of identical values."""
    rng = np.random.RandomState(seed)
    return np.clip(rng.normal(mean, sigma, shape), 0, 255).astype(np.uint8)


def ring_texture(shape, q0, sigma, seed=0, mean=120.0, contrast=25.0, noise_sigma=3.0,
                 slow=0.0):
    """An isotropic, fingerprint-like texture with a known Fourier ring.

    The power spectrum of the texture is a ring whose radial profile is a
    Gaussian centred at *q0* with standard deviation *sigma* (both in cycles
    per pixel), i.e. exactly the model the analysis assumes.

    Parameters
    ----------
    shape : (int, int)
    q0, sigma : float
    contrast : float
        Standard deviation of the texture in grey levels.
    noise_sigma : float
        White noise added on top.
    slow : float
        Amplitude of a slowly varying brightness (grey levels), which adds the
        steep rise at low frequency seen in real micrographs.

    Returns
    -------
    ndarray of float64
    """
    rng = np.random.RandomState(seed)
    height, width = shape
    fy = np.fft.fftfreq(height)[:, None]
    fx = np.fft.fftfreq(width)[None, :]
    radius = np.hypot(fy, fx)
    amplitude = np.exp(-0.25 * ((radius - q0) / sigma) ** 2)       # power = amplitude ** 2
    field = np.fft.ifft2(amplitude * np.fft.fft2(rng.normal(size=shape))).real
    image = mean + contrast * field / field.std()
    if slow:
        y, x = np.mgrid[0:height, 0:width]
        image = image + slow * (np.sin(2 * np.pi * x / (1.7 * width))
                                + np.cos(2 * np.pi * y / (1.3 * height)))
    return image + rng.normal(0.0, noise_sigma, shape)


def paracrystal_lines(shape, spacing, spread, band=None, seed=0, mean=120.0, contrast=40.0,
                      noise_sigma=3.0):
    """Straight vertical lines at independent spacings: Hosemann's
    paracrystal, the model of ``spectrum.fit_paracrystal``.

    Each spacing is drawn from a Gaussian distribution of mean *spacing* and
    standard deviation *spread* (pixels); each line is a Gaussian ridge a
    quarter of *spacing* wide (standard deviation), *contrast* grey levels
    high, on *mean*, with white noise of *noise_sigma* on top.  With *band*,
    every *band* rows hold lines of their own, drawn anew: one stack of
    lines alone gives a spectrum as random as its few spacings, a stack of
    bands an average over them, as a real pattern does.

    Returns
    -------
    (image, spacings) : ndarray of float64, ndarray
        The image and the spacings drawn between the lines in it.
    """
    rng = np.random.RandomState(seed)
    height, width = shape
    band = band or height
    x = np.arange(width, dtype=float)
    image = np.empty(shape)
    spacings = []
    for top in range(0, height, band):
        count = int(2 * width / spacing) + 10
        positions = -2.0 * spacing + np.cumsum(rng.normal(spacing, spread, count))
        positions = positions[positions < width + 2.0 * spacing]
        row = np.zeros(width)
        for position in positions:
            row += np.exp(-0.5 * ((x - position) / (0.25 * spacing)) ** 2)
        image[top:top + band] = contrast * row
        spacings.append(np.diff(positions[(positions >= 0) & (positions < width)]))
    image += mean - image.mean() + rng.normal(0.0, noise_sigma, shape)
    return image, np.concatenate(spacings)


def to_uint8(image):
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def render_panel(width, height=70, label=u"200 nm", bar_pixels=48, font_pixels=16,
                 background=(255, 255, 255), ink=(0, 0, 0), bar_color=(0, 160, 0),
                 capped=True, tick_width=2, line_width=2, frame=True, other_text=True,
                 label_below=False, rounded=False):
    """Draw an annotation panel like the Zeiss data zone.

    Parameters
    ----------
    width, height : int
        Size of the panel in pixels.
    label : str
        Text of the scale-bar label.
    bar_pixels : int
        Length of the bar measured between the tick centres (capped) or over
        its full extent (plain bar).
    capped : bool
        Draw end ticks.
    frame : bool
        Draw a one-pixel frame at the top, left and bottom.
    other_text : bool
        Add further annotations on the same lines, as real panels have.
    label_below : bool
        Put the label under the bar instead of above it.
    rounded : bool
        Round off the tips of the ticks (as in high-resolution Zeiss images).

    Returns
    -------
    ndarray of uint8, shape (height, width, 3)
    """
    picture = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(picture)
    draw.fontmode = "1"                                      # bilevel text, like SmartSEM
    font = ImageFont.truetype(FONT, font_pixels)
    if frame:
        draw.line([(0, 0), (width - 1, 0)], fill=ink)
        draw.line([(0, height - 1), (width - 1, height - 1)], fill=ink)
        draw.line([(0, 0), (0, height - 1)], fill=ink)

    left = 18
    bar_y = int(height * (0.32 if label_below else 0.68))
    half = max(4, int(0.18 * height))
    if capped:
        first = left - tick_width // 2                       # the tick centres are bar_pixels apart,
        last = first + bar_pixels + tick_width - 1           # so the outer extent is bar + one tick
        draw.rectangle([first, bar_y - line_width // 2, last, bar_y - line_width // 2 + line_width - 1],
                       fill=bar_color)
        for start in (first, last - tick_width + 1):
            draw.rectangle([start, bar_y - half, start + tick_width - 1, bar_y + half],
                           fill=bar_color)
            if rounded and tick_width >= 4:
                for row in (bar_y - half, bar_y + half):
                    picture.putpixel((start, row), background)
                    picture.putpixel((start + tick_width - 1, row), background)
    else:
        draw.rectangle([left, bar_y - line_width // 2, left + bar_pixels - 1,
                        bar_y - line_width // 2 + line_width - 1], fill=bar_color)
    text_y = bar_y + half + 3 if label_below else bar_y - half - font_pixels - 5
    draw.text((left + 2, max(2, text_y)), label, fill=ink, font=font)
    if other_text:
        draw.text((left + bar_pixels + 150, max(2, text_y)), u"EHT =  3.00 kV", fill=ink, font=font)
        draw.text((left + bar_pixels + 150, bar_y - font_pixels // 2), u"WD = 4.1 mm",
                  fill=ink, font=font)
    return np.asarray(picture).copy()


def render_overlay(ink, mean=110.0, contrast=25.0, factor=1.0, seed=7):
    """A micrograph (400 x 300 px, ring texture) with a solid scale bar of
    120 px and its label "500 nm" drawn over it in the colour *ink*, as in
    figures of publications: no panel, no end ticks.  The bar spans x 30 to
    150 and y 255 to 263, the label stands above it from y 220.  With
    *factor*, the picture is enlarged with smoothing.

    Returns
    -------
    ndarray of uint8, shape (h, w, 3)
    """
    micro = ring_texture((300, 400), 0.08, 0.008, seed=seed, mean=mean, contrast=contrast)
    picture = Image.fromarray(to_uint8(micro)).convert("RGB")
    draw = ImageDraw.Draw(picture)
    draw.text((30, 220), u"500 nm", fill=tuple(ink), font=ImageFont.truetype(FONT, 22))
    draw.rectangle((30, 255, 149, 262), fill=tuple(ink))
    if factor != 1.0:
        picture = picture.resize((int(400 * factor), int(300 * factor)), Image.BILINEAR)
    return np.asarray(picture)


def compose(micrograph, panel, position="bottom"):
    """Stack a grey micrograph and a panel into one RGB frame.

    *position* is ``"bottom"``, ``"top"``, ``"left"`` or ``"right"``; for the
    last two the panel is turned by 90 degrees.
    """
    rgb = np.repeat(np.asarray(micrograph, dtype=np.uint8)[..., None], 3, axis=2)
    if position == "bottom":
        return np.vstack([rgb, panel])
    if position == "top":
        return np.vstack([panel, rgb])
    turned = np.rot90(panel)
    if position == "left":
        return np.hstack([turned, rgb])
    if position == "right":
        return np.hstack([rgb, turned])
    raise ValueError(position)


def zeiss_tag(pixel_size_m, image_pixel_size=None, pixel_size=None, width_text=None,
              store=(1024, 768), extra=()):
    """Text of a SmartSEM tag 34118.

    Parameters
    ----------
    pixel_size_m : float or None
        Value written into the numeric preamble (None: no preamble).
    image_pixel_size, pixel_size, width_text : str or None
        Values of ``Image Pixel Size``, ``Pixel Size`` and ``Width``.
    store : (int, int) or None
        ``Store resolution``.
    extra : sequence of (key, line)
        Further entries.
    """
    lines = []
    if pixel_size_m is not None:
        lines += ["0", "0"]
        for zone in range(4):
            lines += [str(zone), "%.6e" % pixel_size_m, "6.000000e+04", "6", "5.000000e+03",
                      "2.280000e+00", "1.000000e-10", "5.827201e-03"]
    entries = [("DP_OPTIMODE", "OptiBeam Mode = Resolution"),
               ("AP_FIB_PIXEL_SIZE", "FIB Pixel Size = 0.0 fm"),
               ("AP_MAG", "Mag =   60.00 K X")]
    if store is not None:
        entries.append(("DP_IMAGE_STORE", "Store resolution = %d * %d" % store))
    if pixel_size is not None:
        entries.append(("AP_PIXEL_SIZE", "Pixel Size = %s" % pixel_size))
    if image_pixel_size is not None:
        entries.append(("AP_IMAGE_PIXEL_SIZE", "Image Pixel Size = %s" % image_pixel_size))
    if width_text is not None:
        entries.append(("AP_WIDTH", "Width = %s" % width_text))
    entries += list(extra)
    lines.append(str(len(entries)))
    for key, line in entries:
        lines += [key, line]
    return u"\r\n".join(lines) + u"\r\n"


def save_tiff(path, frame, tag_text=None, palette_colors=()):
    """Save an RGB or grey frame as a TIFF, optionally as a palette image
    carrying a SmartSEM tag.

    If *palette_colors* is given (or the frame is RGB), an 8-bit palette image
    is written the way SmartSEM does: a grey ramp in which a few entries are
    replaced by annotation colours.
    """
    frame = np.asarray(frame)
    info = TiffImagePlugin.ImageFileDirectory_v2()
    if tag_text is not None:
        info[34118] = tag_text
        info.tagtype[34118] = 2                              # ASCII
    if frame.ndim == 2 and not palette_colors:
        Image.fromarray(frame).save(path, tiffinfo=info)
        return
    if frame.ndim == 2:
        frame = np.repeat(frame[..., None], 3, axis=2)
    palette = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    colors = sorted(set(map(tuple, frame[(frame[..., 0] != frame[..., 1])
                                         | (frame[..., 1] != frame[..., 2])].tolist()))
                    | set(map(tuple, palette_colors)))
    reserved = {}
    for number, color in enumerate(colors):
        slot = 9 * (number + 1)                              # SmartSEM uses every ninth entry
        palette[slot] = color
        reserved[color] = slot
    index = frame[..., 0].copy()
    # Grey pixels must avoid the reserved entries, as in real files.
    for slot in reserved.values():
        index[(index == slot) & (frame[..., 0] == frame[..., 1])] = slot + 1
    for color, slot in reserved.items():
        index[np.all(frame == np.array(color, dtype=np.uint8), axis=2)] = slot
    picture = Image.fromarray(index, mode="P")
    picture.putpalette(palette.ravel().tolist())
    picture.save(path, tiffinfo=info)
