#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the application icon images ``src/data/app_<size>.png``.

This is a developer tool; NanoPeriod itself never runs it.

The icon is an atom being measured: a nucleus with three orbits, and a
dimension line with the unit sign "nm".

* The orbits are drawn as tilted rings: thick where they pass in front of
  the nucleus and thin behind it, in three shades of blue.  They do not cut
  through each other; where two cross, the one behind is interrupted.
* The nucleus is dark red with a plain white highlight.
* From 32 px on, each orbit carries an electron, and the dimension line sits
  below the atom, as wide as the atom, interrupted by the unit sign.  The
  larger the icon, the more of it the atom takes and the finer the line.
* At 16 and 24 px there is no room for that: the nucleus is drawn larger,
  and an unbroken, sturdier line is laid over the lower part of the atom,
  which is erased around it so that the line stays clear.

Everything is drawn several times larger and reduced, for smooth edges; line
widths never drop below one pixel of the final image.  The background is
transparent.  The unit sign is the single glyph U+339A where a font on this
machine has it, and the letters "nm" in DejaVu Sans Bold (shipped with
Matplotlib) otherwise.

Usage::

    python tools/build_icons.py                 # write src/data/app_<size>.png
    python tools/build_icons.py --preview DIR   # write the icons and a contact
                                                # sheet into DIR instead
"""

from __future__ import print_function

import argparse
import math
import os

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
SIZES = (16, 24, 32, 48, 64, 256)
BOX = getattr(Image, "Resampling", Image).BOX
NEAREST = getattr(Image, "Resampling", Image).NEAREST

NUCLEUS = (150, 24, 30)             # dark red
HIGHLIGHT = (255, 255, 255)
LINE = (160, 176, 192)              # #a0b0c0: reads on light and on dark backgrounds
#: Orbit colours in drawing order (the first orbit is the rearmost).
ORBIT_COLORS = ((132, 185, 243), (51, 140, 237), (27, 100, 190))
#: Tilt of the three orbits, degrees clockwise from horizontal.
ORBIT_ANGLES = (90, 150, 210)
#: Short axis / long axis of an orbit.
FLATNESS = 0.40
#: Thickest / thinnest width of an orbit line.
TAPER = 2.4
#: Width / height of the atom for these angles (the upright orbit sets the
#: height, the two slanted ones the width: cos 30 degrees).
ATOM_ASPECT = math.cos(math.radians(30))
#: Smallest icon that shows electrons and puts the dimension line below the atom.
ROOMY = 32
#: Where each electron sits on its orbit (parameter of :func:`orbit_point`)
#: and its radius as a fraction of the atom's height.
ELECTRONS = ((0.12 * math.pi, 0.062), (0.90 * math.pi, 0.052), (1.88 * math.pi, 0.044))


class Canvas(object):
    """An oversampled drawing surface with paint and erase by mask."""

    def __init__(self, big):
        self.big = big
        self.rgb = Image.new("RGB", (big, big), (255, 255, 255))
        self.alpha = Image.new("L", (big, big), 0)

    def mask(self):
        return Image.new("L", (self.big, self.big), 0)

    def erase(self, mask, grow=0, protect=None):
        """Make everything under *mask* (widened by *grow* pixels)
        transparent, except what lies under *protect*."""
        if grow >= 1:
            # Widen the mask: blur it, then count everything the blur reached
            # appreciably.  (A maximum filter of this size would take minutes.)
            mask = mask.filter(ImageFilter.GaussianBlur(grow / 1.6))
            mask = mask.point(lambda level: 255 if level > 24 else 0)
        if protect is not None:
            mask = ImageChops.multiply(mask, ImageChops.invert(protect))
        self.alpha = ImageChops.multiply(self.alpha, ImageChops.invert(mask))

    def paint(self, mask, color, clearance=0, protect=None):
        """Paint *color* through *mask*.

        With *clearance*, a margin of that many pixels around the shape is
        erased first, so that it reads as lying on top of what is already
        there.  *protect* is exempt from that (the rest of the same line,
        which must not be cut off from the piece being painted).
        """
        if clearance:
            self.erase(mask, clearance, protect)
        self.rgb.paste(color, (0, 0), mask)
        self.alpha = ImageChops.lighter(self.alpha, mask)

    def image(self, size):
        """The drawing reduced to ``size`` x ``size`` pixels (RGBA)."""
        picture = self.rgb.copy()
        picture.putalpha(self.alpha)
        # Reduce with premultiplied alpha, or transparent areas bleed colour.
        # Plain averaging over each block of pixels (a box filter) is used on
        # purpose: it keeps shapes that are aligned to the final pixel grid
        # perfectly crisp, where a Lanczos filter would smear and ring.
        return picture.convert("RGBa").resize((size, size), BOX).convert("RGBA")


def orbit_point(centre, half_long, half_short, angle, t):
    """Point of a tilted ellipse.  With the tilt at zero, *t* runs clockwise
    on screen from the right end of the long axis, and 0..pi is the half
    nearer to the viewer."""
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    x, y = half_long * math.cos(t), half_short * math.sin(t)
    return centre[0] + x * cos - y * sin, centre[1] + x * sin + y * cos


def orbit_band(canvas, centre, half_long, half_short, angle, t0, t1, thin, thick):
    """Mask of a stretch of an orbit, thick in front and thin at the back."""
    inner, outer = [], []
    steps = 96
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    for step in range(steps + 1):
        t = t0 + (t1 - t0) * step / float(steps)
        width = thin + (thick - thin) * (0.5 + 0.5 * math.sin(t))
        x, y = orbit_point(centre, half_long, half_short, angle, t)
        # Normal of the ellipse (from its gradient), turned like the ellipse.
        nx, ny = math.cos(t) / half_long, math.sin(t) / half_short
        norm = math.hypot(nx, ny)
        nx, ny = (nx * cos - ny * sin) / norm, (nx * sin + ny * cos) / norm
        outer.append((x + 0.5 * width * nx, y + 0.5 * width * ny))
        inner.append((x - 0.5 * width * nx, y - 0.5 * width * ny))
    mask = canvas.mask()
    ImageDraw.Draw(mask).polygon(outer + inner[::-1], fill=255)
    return mask


def disc(canvas, centre, radius):
    mask = canvas.mask()
    ImageDraw.Draw(mask).ellipse([centre[0] - radius, centre[1] - radius,
                                  centre[0] + radius, centre[1] + radius], fill=255)
    return mask


def unit_font(pixels):
    """``(font, text)`` for the unit sign at about *pixels* height."""
    windir = os.environ.get("WINDIR", "")
    for name in ("malgunbd.ttf", "malgun.ttf", "msyhbd.ttc", "msyh.ttc"):
        path = os.path.join(windir, "Fonts", name)
        if os.path.exists(path):
            return ImageFont.truetype(path, pixels), u"㎚"
    import matplotlib
    path = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Bold.ttf")
    return ImageFont.truetype(path, pixels), u"nm"


#: "nm" drawn by hand on a grid, for icons too small for a font.  Its strokes
#: are two cells wide; a cell is one pixel at 48 px and three quarters of a
#: pixel at 32 px, which gives strokes of 2 and 1.5 pixels.
PIXEL_UNIT_BOLD = ("####..#######.",
                   "##.##.##.##.##",
                   "##.##.##.##.##",
                   "##.##.##.##.##",
                   "##.##.##.##.##",
                   "##.##.##.##.##",
                   "##.##.##.##.##",
                   "##.##.##.##.##")


def unit_sign(size, height, over):
    """The unit sign as a mask (mode "L") at the oversampled resolution
    (*over* times the final one).

    Up to 48 px it is the hand-made bitmap, because a font only produces
    grey smudges there.  From 64 px on it is the font glyph, *height* times
    the icon size high.
    """
    if size < 64:
        rows = PIXEL_UNIT_BOLD
        mask = Image.new("L", (len(rows[0]), len(rows)), 0)
        for y, row in enumerate(rows):
            for x, cell in enumerate(row):
                if cell == "#":
                    mask.putpixel((x, y), 255)
        cell = int(round((1.0 if size >= 48 else 0.75) * over))
        return mask.resize((mask.width * cell, mask.height * cell), NEAREST)
    big = size * over
    font, text = unit_font(int(round(height * big)))
    scratch = Image.new("L", (big, big), 0)
    ImageDraw.Draw(scratch).text((big // 4, big // 4), text, fill=255, font=font)
    return scratch.crop(scratch.getbbox())


def layout(size):
    """Proportions for an icon of *size* pixels, as fractions of the size:
    atom height, atom centre (y), line position (y), half tick length, line
    width, unit sign height."""
    # The atom's height is that of the orbit centre lines; the line width and
    # the electrons need a little room beyond it.
    if size < ROOMY:                        # line laid over the atom
        return dict(atom=0.88, centre=0.48, line=0.76, tick=0.13, stroke=0.08, unit=0.0) if \
               size > 16 else dict(atom=0.88, centre=0.48, line=0.84, tick=0.13, stroke=0.08, unit=0.0)
    if size < 64:
        return dict(atom=0.68, centre=0.385, line=0.87, tick=0.085, stroke=0.045, unit=0.30)
    if size < 128:
        return dict(atom=0.72, centre=0.40, line=0.885, tick=0.07, stroke=0.035, unit=0.25)
    return dict(atom=0.76, centre=0.415, line=0.905, tick=0.055, stroke=0.024, unit=0.19)


def draw_icon(size):
    """Return the icon as an RGBA image of ``size`` x ``size`` pixels."""
    over = 8 if size <= 64 else 4
    big = size * over
    roomy = size >= ROOMY
    parts = layout(size)
    canvas = Canvas(big)

    # -- atom ----------------------------------------------------------------
    centre, diameter = (0.5 * big, parts["centre"] * big), parts["atom"] * big
    half_long, half_short = 0.5 * diameter, 0.5 * diameter * FLATNESS
    thin = max(1.0, 0.026 * size) * over
    thick = max(thin, min(TAPER * thin, 0.062 * size * over))
    # Space left around a line that passes in front of another one.
    clearance = max(0.5, 0.028 * size) * over

    def half(angle, front):
        t0, t1 = (0.0, math.pi) if front else (math.pi, 2.0 * math.pi)
        return orbit_band(canvas, centre, half_long, half_short, angle, t0, t1, thin, thick)

    back = [half(angle, False) for angle in ORBIT_ANGLES]
    front = [half(angle, True) for angle in ORBIT_ANGLES]
    for mask, color in zip(back, ORBIT_COLORS):             # far halves, behind the nucleus
        canvas.paint(mask, color, clearance)
    # The small icons get a larger nucleus, or it would be a single pixel.
    radius = (0.095 if roomy else 0.135) * diameter
    canvas.paint(disc(canvas, centre, radius), NUCLEUS, clearance)
    if size >= 24:
        canvas.paint(disc(canvas, (centre[0] - 0.34 * radius, centre[1] - 0.34 * radius),
                          0.30 * radius), HIGHLIGHT)
    for mask, own_back, color in zip(front, back, ORBIT_COLORS):    # near halves, in front
        # The margin must not bite into the far half of the same orbit,
        # where the two halves join.
        canvas.paint(mask, color, clearance, protect=own_back)

    if roomy:
        # One electron per orbit, with a generous gap in the line around it.
        for angle, color, (t, scale) in zip(ORBIT_ANGLES, ORBIT_COLORS, ELECTRONS):
            spot = orbit_point(centre, half_long, half_short, angle, t)
            canvas.paint(disc(canvas, spot, max(1.5 * over, scale * diameter)), color,
                         2.2 * clearance)

    # -- dimension line, as wide as the atom ---------------------------------
    # The line and its ticks are aligned to the pixel grid of the final image,
    # so that reducing the drawing does not blur them.  The line width is
    # rounded to half a pixel at every size: 1.5 px (one full and one
    # half-tone pixel) looks better than a 1 px line, which is too thin.
    # Positions below the atom are half a pixel fine too; on the small icons,
    # where the line lies over the atom, they stay on whole pixels.
    def snap(value):
        return round(2.0 * value) / 2.0 if roomy else float(int(round(value)))

    stroke = max(1.0, round(2.0 * parts["stroke"] * size) / 2.0)    # to half a pixel
    top = float(int(round(parts["line"] * size - 0.5 * stroke)))
    half_width = 0.6 * ATOM_ASPECT * diameter / over
    left = float(int(round(0.5 * size - half_width)))
    right = float(int(round(0.5 * size + half_width)))
    tick = float(max(1, int(round(parts["tick"] * size))))
    boxes = [(left, top - tick, left + stroke, top + stroke + tick),          # ticks
             (right - stroke, top - tick, right, top + stroke + tick)]
    unit = unit_sign(size, parts["unit"], over) if roomy else None
    if unit is None:
        boxes.append((left, top, right, top + stroke))
    else:
        width = unit.width / float(over)
        gap = max(1.0, snap(0.04 * size))
        x = snap(0.5 * (size - width))
        boxes.append((left, top, x - gap, top + stroke))
        boxes.append((x + width + gap, top, right, top + stroke))

    def rectangles(grow):
        mask = canvas.mask()
        pen = ImageDraw.Draw(mask)
        for x0, y0, x1, y1 in boxes:
            if x1 > x0:
                pen.rectangle([int(round((x0 - grow) * over)), int(round((y0 - grow) * over)),
                               int(round((x1 + grow) * over)) - 1,
                               int(round((y1 + grow) * over)) - 1], fill=255)
        return mask

    line = rectangles(0)
    if unit is not None:
        y = snap(top + 0.5 * stroke - 0.5 * unit.height / float(over))
        line.paste(unit, (int(round(x * over)), int(round(y * over))))
    if not roomy:
        # The line crosses the atom: clear a margin of whole pixels around it.
        canvas.erase(rectangles(2 if size > 16 else 1.5))
    canvas.paint(line, LINE)
    return canvas.image(size)


def contact_sheet():
    """All sizes on a light and on a dark background: enlarged four times on
    top (256 px as it is), and at their true size below."""
    sheet = Image.new("RGBA", (1560, 720), (255, 255, 255, 255))
    for row, background in enumerate(((240, 240, 240, 255), (32, 32, 32, 255))):
        sheet.paste(background, (0, 360 * row, 1560, 360 * (row + 1)))
        x = 16
        for size in SIZES:
            icon = draw_icon(size)
            factor = 4 if size <= 64 else 1
            sheet.alpha_composite(icon.resize((size * factor, size * factor), NEAREST),
                                  (x, 360 * row + 12))
            if size <= 64:
                sheet.alpha_composite(icon, (x, 360 * row + 290))
            x += size * factor + 24
    return sheet.convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--preview", metavar="DIR",
                        help="write the icons and a contact sheet (sheet.png) into DIR "
                             "instead of updating src/data/")
    arguments = parser.parse_args()
    folder = arguments.preview or os.path.join(SRC, "data")
    if not os.path.isdir(folder):
        os.makedirs(folder)
    for size in SIZES:
        path = os.path.join(folder, "app_%d.png" % size)
        draw_icon(size).save(path)
        print("wrote %s" % path)
    if arguments.preview:
        path = os.path.join(folder, "sheet.png")
        contact_sheet().save(path)
        print("wrote %s" % path)


if __name__ == "__main__":
    main()
