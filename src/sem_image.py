# -*- coding: utf-8 -*-
"""Loading a micrograph from disk.

:class:`SEMImage` holds the *whole* frame exactly as stored, including any
burnt-in annotation panel (the "data zone" / footer).  Three views of the same
pixels are kept because different stages need different things:

``codes``
    One integer per pixel that identifies its exact colour.  Two pixels have
    the same code if and only if they are drawn in exactly the same colour.
    The data-zone detector relies on this to find rendered graphics, which
    (unlike detector signal) consist of large areas of identical colour.

``gray``
    The luminance of every pixel as ``float32`` in native grey levels.  This
    is the SEM signal used for display and for the Fourier analysis.

``colored``
    A boolean mask of pixels that are not neutral grey (or ``None`` if there
    are none).  SEM signal is always grey, so coloured pixels can only be
    annotations, e.g. a green scale bar in an index-coloured Zeiss TIFF.

Zeiss SmartSEM writes 8-bit *palette* TIFFs.  The palette is a grey ramp in
which a few entries are replaced by annotation colours, so the stored index is
*not* always the grey level.  Indices are therefore always translated through
the palette.
"""

import os

import numpy as np
from PIL import Image

import metadata

__all__ = ["SEMImage", "ImageLoadError", "MIN_SIDE"]

#: Smallest accepted image side in pixels.
MIN_SIDE = 32

# Rec. 601 luma weights, used only for the (rare) coloured annotation pixels.
_LUMA = (0.299, 0.587, 0.114)


# Pillow < 5 has no DecompressionBombError; fall back to a harmless duplicate.
_READ_ERRORS = (OSError, ValueError, SyntaxError,
                getattr(Image, "DecompressionBombError", OSError))


class ImageLoadError(ValueError):
    """The file could not be interpreted as a usable micrograph.

    The message may come with the same in plain ASCII as a second argument
    (:attr:`plain`, for the console).
    """

    def __str__(self):
        return u"%s" % self.args[0] if self.args else u""

    @property
    def plain(self):
        """The message in plain ASCII (the message itself if it has no other)."""
        return self.args[1] if len(self.args) > 1 else str(self)


class SEMImage(object):
    """A micrograph as stored on disk.

    Parameters
    ----------
    codes : ndarray of int32, shape (H, W)
        Exact colour identity of each pixel.
    gray : ndarray of float32, shape (H, W)
        Luminance in native grey levels.
    colored : ndarray of bool, shape (H, W), or None
        Pixels that are not neutral grey.
    max_level : float
        Nominal white level of the source (255 for 8-bit data).
    path : str, optional
        Source file.
    mode : str, optional
        Pillow mode of the source (``"P"``, ``"L"``, ``"I;16"``, ...).
    texts : dict, optional
        Raw metadata text blocks by TIFF tag number.
    codes_are_rgb : bool, optional
        True (default) if *codes* are packed 8-bit colours ``0xRRGGBB``; False
        if they are raw sample values of a deeper grey-scale image.

    Notes
    -----
    Use :meth:`load` to read a file, or :meth:`from_array` to wrap a NumPy
    array (handy for tests and for scripting).
    """

    def __init__(self, codes, gray, colored=None, max_level=255.0, path=None,
                 mode=None, texts=None, codes_are_rgb=True):
        self.codes = codes
        self.gray = gray
        self.colored = colored
        self.max_level = float(max_level)
        self.codes_are_rgb = bool(codes_are_rgb)
        self.path = path
        self.mode = mode
        self.texts = dict(texts or {})

    # -- basic properties --------------------------------------------------
    @property
    def shape(self):
        """``(height, width)`` in pixels."""
        return self.gray.shape

    @property
    def height(self):
        return self.gray.shape[0]

    @property
    def width(self):
        return self.gray.shape[1]

    @property
    def name(self):
        """File name without directory, or ``"<array>"``."""
        return os.path.basename(self.path) if self.path else "<array>"

    def __repr__(self):
        return "SEMImage(%r, %d x %d, mode=%r)" % (self.name, self.width, self.height, self.mode)

    # -- colour helpers ----------------------------------------------------
    def rgb(self, region=None):
        """Return display colours as ``uint8`` array ``(h, w, 3)``.

        Parameters
        ----------
        region : tuple of slices, optional
            ``(row_slice, column_slice)`` to decode only part of the frame.

        Notes
        -----
        For 8-bit sources this is the exact colour of every pixel.  For deeper
        grey-scale sources the grey level is rescaled to 0..255.
        """
        region = region if region is not None else (slice(None), slice(None))
        if self.codes_are_rgb:
            codes = self.codes[region]
            out = np.empty(codes.shape + (3,), dtype=np.uint8)
            out[..., 0] = (codes >> 16) & 0xFF
            out[..., 1] = (codes >> 8) & 0xFF
            out[..., 2] = codes & 0xFF
            return out
        level = np.clip(self.gray[region] * (255.0 / max(self.max_level, 1.0)), 0, 255)
        return np.repeat(level.astype(np.uint8)[..., None], 3, axis=2)

    # -- constructors ------------------------------------------------------
    @classmethod
    def from_array(cls, array, path=None, texts=None):
        """Wrap a NumPy array.

        Parameters
        ----------
        array : ndarray
            ``(H, W)`` grey levels (any real dtype) or ``(H, W, 3)`` /
            ``(H, W, 4)`` ``uint8`` RGB(A).
        """
        array = np.asarray(array)
        if array.ndim == 3 and array.shape[2] in (3, 4):
            return cls._from_rgb(np.ascontiguousarray(array[..., :3]).astype(np.uint8),
                                 path=path, mode="RGB", texts=texts)
        if array.ndim != 2:
            raise ImageLoadError("Expected a 2-D gray-scale or an RGB image, got shape %r."
                                 % (array.shape,))
        return cls._from_gray(array, path=path, mode=str(array.dtype), texts=texts)

    @classmethod
    def load(cls, path):
        """Read an image file with Pillow.

        Only the first frame of a multi-page file is used.

        Raises
        ------
        ImageLoadError
            If the file cannot be read or is unusable (too small, not finite).
        """
        try:
            with Image.open(path) as im:
                texts = metadata.read_text_tags(im)
                mode = im.mode
                if mode == "P":
                    image = cls._from_palette(im, path, texts)
                elif mode in ("L", "1"):
                    image = cls._from_gray(np.asarray(im.convert("L")), path, mode, texts)
                elif mode.startswith("I") or mode == "F":
                    image = cls._from_gray(np.asarray(im), path, mode, texts)
                elif mode == "LA":
                    image = cls._from_gray(np.asarray(im.convert("L")), path, mode, texts)
                else:
                    # RGB, RGBA, CMYK, YCbCr, ...: everything else goes through RGB.
                    image = cls._from_rgb(np.asarray(im.convert("RGB")), path, mode, texts)
        except ImageLoadError:
            raise
        except _READ_ERRORS as exc:
            raise ImageLoadError("Cannot read %r: %s" % (os.path.basename(str(path)), exc))
        return image

    # -- internal builders -------------------------------------------------
    @classmethod
    def _from_palette(cls, im, path, texts):
        index = np.asarray(im)
        palette = np.zeros((256, 3), dtype=np.uint8)
        raw = im.getpalette() or []
        # Pillow returns a flat RGB list (possibly shorter than 256 entries).
        entries = np.asarray(raw[:768], dtype=np.uint8).reshape(-1, 3)
        palette[:len(entries)] = entries
        return cls._from_rgb(palette[index], path, "P", texts)

    @classmethod
    def _from_rgb(cls, rgb, path, mode, texts):
        red = rgb[..., 0].astype(np.int32)
        green = rgb[..., 1].astype(np.int32)
        blue = rgb[..., 2].astype(np.int32)
        codes = (red << 16) | (green << 8) | blue
        colored = (red != green) | (green != blue)
        gray = red.astype(np.float32)
        if colored.any():
            luma = (_LUMA[0] * red + _LUMA[1] * green + _LUMA[2] * blue).astype(np.float32)
            # Neutral pixels keep their exact level; only annotations use luma.
            gray = np.where(colored, luma, gray).astype(np.float32)
        else:
            colored = None
        return cls._checked(codes, gray, colored, 255.0, path, mode, texts)

    @classmethod
    def _from_gray(cls, array, path, mode, texts):
        array = np.asarray(array)
        if array.dtype == np.bool_:
            array = array.astype(np.uint8) * 255
        gray = array.astype(np.float32)
        codes_are_rgb = False
        if np.issubdtype(array.dtype, np.integer):
            info = np.iinfo(array.dtype)
            if info.bits <= 8:
                max_level = 255.0
                level = array.astype(np.int32)
                # Same encoding as RGB sources, so that rgb() can decode it.
                codes = (level << 16) | (level << 8) | level
                codes_are_rgb = True
            else:
                # Use the nominal range of the container unless the data
                # clearly lives in a smaller one (12/14-bit cameras).
                peak = float(array.max()) if array.size else 0.0
                max_level = float(info.max) if info.bits <= 16 else max(peak, 1.0)
                if info.bits <= 16 and 255 < peak <= 4095:
                    max_level = 4095.0
                elif info.bits <= 16 and 4095 < peak <= 16383:
                    max_level = 16383.0
                codes = array.astype(np.int64).astype(np.int32)
        else:
            if not np.isfinite(gray).all():
                raise ImageLoadError("The image contains NaN or infinite values.")
            max_level = max(float(gray.max()) if gray.size else 1.0, 1.0)
            # Bit pattern of the float32 value: equal codes <=> equal values.
            codes = np.ascontiguousarray(gray).view(np.int32).copy()
        return cls._checked(codes, gray, None, max_level, path, mode, texts, codes_are_rgb)

    @classmethod
    def _checked(cls, codes, gray, colored, max_level, path, mode, texts, codes_are_rgb=True):
        if gray.ndim != 2 or min(gray.shape) < MIN_SIDE:
            sizes = [str(n) for n in gray.shape[::-1]]
            raise ImageLoadError(u"The image must be at least %d\u00d7%d pixels (got %s)."
                                 % (MIN_SIDE, MIN_SIDE, u"\u00d7".join(sizes)),
                                 u"The image must be at least %d x %d pixels (got %s)."
                                 % (MIN_SIDE, MIN_SIDE, u" x ".join(sizes)))
        return cls(np.ascontiguousarray(codes), np.ascontiguousarray(gray), colored,
                   max_level, path, mode, texts, codes_are_rgb)
