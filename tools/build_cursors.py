#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the rotation cursor images in ``src/data/``.

This is a developer tool; NanoPeriod itself never runs it.  GUI toolkits have
no standard cursor for "rotate", so one is drawn here (a circular arrow,
black with a white halo so that it shows on any background) and saved as
PNG files with a transparent background, named after their size in pixels
(like the icons), one per display scaling:

    src/data/rotate_24.png   100 %      src/data/rotate_42.png   175 %
    src/data/rotate_30.png   125 %      src/data/rotate_48.png   200 %
    src/data/rotate_36.png   150 %

The hot spot is the centre of the image.  Qt loads the PNG directly
(``gui_qt.py``).  Tk cannot use PNG cursors: a future Tk backend needs a
``.cur`` file on Windows and an XBM pair on X11, to be generated here too.

Usage::

    python tools/build_cursors.py
"""

from __future__ import print_function

import os

from PIL import Image, ImageDraw, ImageFilter, ImageOps

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
#: Size in pixels at 100 % scaling, and the scalings to generate (percent).
BASE_SIZE = 24
SCALES = (100, 125, 150, 175, 200)
#: The shape is drawn this many times larger and reduced, for smooth edges.
OVERSAMPLING = 8
LANCZOS = getattr(Image, "Resampling", Image).LANCZOS


def draw_cursor(size):
    """Return the cursor as an RGBA image of ``size`` x ``size`` pixels."""
    unit = OVERSAMPLING * size / float(BASE_SIZE)        # drawing units are 1/24 of the size
    big = OVERSAMPLING * size
    shape = Image.new("L", (big, big), 0)
    pen = ImageDraw.Draw(shape)
    # Three quarters of a circle with an arrow head at its end.  (Pillow
    # measures angles clockwise from 3 o'clock.)
    pen.arc([5 * unit, 5 * unit, 19 * unit, 19 * unit], 60, 330, fill=255,
            width=int(round(2 * unit)))
    pen.polygon([(13 * unit, 14.5 * unit), (20 * unit, 15.5 * unit), (15.5 * unit, 21 * unit)],
                fill=255)
    # Final orientation: a quarter turn counter-clockwise, then mirrored.
    shape = ImageOps.mirror(shape.rotate(90))
    halo = shape.filter(ImageFilter.MaxFilter(2 * int(round(1.25 * unit)) + 1))
    shape = shape.resize((size, size), LANCZOS)
    halo = halo.resize((size, size), LANCZOS)
    cursor = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    cursor.putalpha(halo)                                # white halo ...
    black = Image.new("RGBA", (size, size), (0, 0, 0, 255))
    cursor.paste(black, (0, 0), shape)                   # ... under the black arrow
    return cursor


def main():
    folder = os.path.join(SRC, "data")
    if not os.path.isdir(folder):
        os.makedirs(folder)
    for scale in SCALES:
        size = int(round(BASE_SIZE * scale / 100.0))
        path = os.path.join(folder, "rotate_%d.png" % size)
        draw_cursor(size).save(path)
        print("wrote %s (%d x %d)" % (path, size, size))


if __name__ == "__main__":
    main()
