# -*- coding: utf-8 -*-
"""The result figure on screen: hiding and showing what the fit drew.

Like :mod:`gui_image_panel`, this class is pure Matplotlib and therefore
shared by all GUI toolkits.  It owns the result figure, has it redrawn by
:func:`plotting.draw_result`, and lets the user switch the parts that show
the fit off and on with the mouse, to look at the bare data underneath:

==============================  =============================================
pointer near the dashed circle  the cursor becomes a hand; a click (left or
(spectrum), the fitted peak, its right button) hides that part
background or the dotted line at
the fitted k0 (profile)
pointer on the legend entry of  the cursor becomes a hand; a click hides the
one of these parts              part, or shows it again if it is hidden
pointer on the marker of a      the cursor becomes a hand; a click (left or
peak that is not fitted         right button) fits that peak instead
(profile)                       (:attr:`ResultPanel.peak_chosen`)
mouse wheel over the spectrum   narrow (away from the user) or widen the color
or its color bar                range by :data:`RANGE_ZOOM` per notch
Shift+wheel there, or a         move the color range up (away from the user)
sideways scroll                 or down by :data:`RANGE_SHIFT` of its width
==============================  =============================================

What a click or the wheel would do is also written in the line of the
toolbar that otherwise shows the coordinates of the pointer
(:meth:`gui_base.View.set_result_hint`): over a part or a legend entry
:data:`HIDE_HINTS` or :data:`SHOW_HINTS`, over the marker of a peak
:data:`PEAK_HINT`, over the color bar :data:`COLOR_BAR_HINT`.  Over the
spectrum itself the coordinates stay, and the second line, which tells the
value under the pointer, ends with a hint at the wheel (:data:`SPECTRUM_VALUE`).

The dotted line at the fitted k0 and the shaded band of one standard
deviation around it are one part: they disappear and return together.  The
legends stay complete, so that the entry of a hidden part stays where it can
be clicked; it is only written fainter.  (If the legends are switched off
altogether, a hidden part can only be brought back after they have been
switched on again.)  (The legend entry of the measured profile is not a
switch: the data are always shown.)

What is hidden stays hidden when the figure is redrawn (another choice in a
menu, another analysis), because the parts are known by name
(:data:`plotting.FIT_PARTS`), not by the artists of one particular drawing.

While a tool of Matplotlib's toolbar (zoom, pan) is active, a press and
a drag belong to that tool.  The hand still shows where a click would hide
or show a part, and a click (press and release less than
:data:`CLICK_PIXELS` apart) still does, once the button is released: a
zoom ignores so small a rectangle, and a pan moves the plot by at most
that little.  The wheel works as without a tool.

The color range
---------------
The range first drawn (see :func:`plotting.draw_spectrum`) is the widest:
the wheel narrows it to :data:`RANGE_NARROWEST` of that at most and widens
it back to it, and Shift+wheel moves it only within it.  So nothing is
needed to go back: turning the wheel towards the user far enough always
ends in the range first drawn.  The wheel narrows and widens around the
middle of the current range; where that would cross an end of the widest
range, the range is moved inside instead (the middle then moves too).
Notches are counted as in the main window (:class:`gui_image_panel.ImagePanel`):
fractions of a notch from touch pads add up, and turning the other way,
switching between the two actions, or the pointer leaving the canvas
starts the sum afresh.  A sideways scroll (a tilted wheel, a touch pad,
Shift+wheel on macOS) moves the range like Shift+wheel, with or without
Shift; the toolkit passes it on as an upright scroll event with the
attribute ``sideways`` set (Matplotlib itself ignores sideways scrolls).
The range stays when the same spectrum is redrawn (another choice in a
menu, another weighting); a new spectrum starts with its own widest range.
The labels of the color bar keep their number of decimals throughout: as
many as the narrowest range needs (see :func:`plotting.steady_colorbar_ticks`).
"""

import math

import numpy as np
from matplotlib.backend_tools import cursors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox

import gui_base
import plotting
from compat import legend_handles, pixel_ratio, set_canvas_cursor
from gui_base import shift_from_event

__all__ = ["ResultPanel", "PICK_PIXELS", "CLICK_PIXELS", "RANGE_ZOOM", "RANGE_NARROWEST",
           "RANGE_SHIFT", "HIDE_HINTS", "SHOW_HINTS", "PEAK_HINT", "COLOR_BAR_HINT",
           "SPECTRUM_VALUE"]

#: How close (in screen pixels) the pointer must be to a line to grab it.
PICK_PIXELS = 6

#: How far (in display pixels, in each direction) the pointer may move
#: between press and release for a click while a toolbar tool is active.
#: Matplotlib's zoom ignores rectangles smaller than this.
CLICK_PIXELS = 5

#: One notch of the mouse wheel narrows or widens the color range of the
#: spectrum by this factor.
RANGE_ZOOM = 1.1

#: The narrowest color range, as a fraction of the one first drawn.
RANGE_NARROWEST = 0.25

#: One notch of Shift+wheel moves the color range by this fraction of its width.
RANGE_SHIFT = 0.1

#: What a click does, shown instead of the coordinates while the pointer is
#: over a part of the fit (:data:`plotting.FIT_PARTS`) or its legend entry.
HIDE_HINTS = {
    "circle": u"Click to hide the circle at k\u2080",
    "fit": u"Click to hide the fitted peak",
    "center": u"Click to hide the line at k\u2080 and its SD band",
    "background": u"Click to hide the fit background",
}
#: The same for the legend entry of a part that is hidden.
SHOW_HINTS = {
    "circle": u"Click to show the circle at k\u2080",
    "fit": u"Click to show the fitted peak",
    "center": u"Click to show the line at k\u2080 and its SD band",
    "background": u"Click to show the fit background",
}
#: Shown over the marker of a peak that is not fitted.
PEAK_HINT = u"Click to fit this peak instead"
#: Shown over the color bar of the spectrum.
COLOR_BAR_HINT = u"Scroll to narrow or widen the color range, Shift+scroll to move the range"
#: The second line of the coordinates over the spectrum: the value under the
#: pointer (log10 power, as on the color bar; signed, with three significant
#: digits as the coordinates, see :func:`plotting.draw_spectrum`) and what the
#: wheel does there.
SPECTRUM_VALUE = u"log₁₀ power = %+#.3g   Scroll to change the color range"


def _segments(line):
    """The segments of a line artist in display pixels, prepared for
    :func:`_distance_to`: ``(start, step, length2)``, or ``None`` for a line
    without points.  (A single point is a segment of length zero.)"""
    points = line.get_transform().transform(line.get_xydata())
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) == 0:
        return None
    if len(points) == 1:
        points = np.vstack([points, points])
    start, step = points[:-1], points[1:] - points[:-1]
    length2 = (step ** 2).sum(axis=1)
    return start, step, np.where(length2 > 0, length2, 1.0)


def _distance_to(segments, x, y):
    """Distance in display pixels from the point ``(x, y)`` to prepared
    *segments* (see :func:`_segments`)."""
    if segments is None:
        return np.inf
    start, step, length2 = segments
    dx, dy = x - start[:, 0], y - start[:, 1]
    # Position of the nearest point on each segment, as a fraction of it.
    along = np.clip((dx * step[:, 0] + dy * step[:, 1]) / length2, 0.0, 1.0)
    return float(np.hypot(dx - along * step[:, 0], dy - along * step[:, 1]).min())


def _spectrum_value(value):
    """The second line of the coordinates over the spectrum, for the
    *value* (log10 power) under the pointer: see :data:`SPECTRUM_VALUE`."""
    return SPECTRUM_VALUE % value


def _distance(line, x, y):
    """Distance in display pixels from the point ``(x, y)`` to a line artist."""
    return _distance_to(_segments(line), x, y)


class ResultPanel(object):
    """Draws results into one figure and toggles the parts of the fit.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Preferably from :func:`plotting.new_figure`.
    view : gui_base.View, optional
        Asked whether Shift is held (:meth:`gui_base.View.shift_pressed`);
        without it, Matplotlib's events tell.

    Attributes
    ----------
    figure : matplotlib.figure.Figure
    canvas : the toolkit's Matplotlib canvas, or ``None`` before :meth:`attach`
    hidden : set of str
        Names (:data:`plotting.FIT_PARTS`) of the parts that are hidden.
    peak_chosen : callable or None
        Called with the index of a peak (into the result's ``peaks``) when
        its marker is clicked (see :func:`plotting.peak_markers`); without
        it the markers are not clickable.
    """

    def __init__(self, figure, view=None):
        self.figure = figure
        self.view = view
        self.canvas = None
        self.hidden = set()
        self.peak_chosen = None
        self._hand = False
        self._click = None                  # a press on a part while a tool is active
        self._redrawing = False             # drawing again from _on_draw
        self._targets = None                # what the pointer can hit, until the next drawing
        self._background = None             # the figure without the color bar: (picture, size)
        self._bar_box = None                # where the color bar was last drawn (display)
        self._wheel = 0.0                   # fraction of a wheel notch not yet used
        self._wheel_move = False            # whether that fraction moves the range
        self._widest = None                 # the color range first drawn: (low, high)
        self._spectrum = None               # the spectrum (array) it belongs to
        self._hint = None                   # what set_result_hint was last told

    def attach(self, canvas):
        """Listen to the mouse on *canvas*, which shows the figure."""
        self.canvas = canvas
        for name, handler in (("motion_notify_event", self._on_motion),
                              ("button_press_event", self._on_press),
                              ("button_release_event", self._on_release),
                              ("figure_leave_event", self._on_leave),
                              ("scroll_event", self._on_scroll),
                              ("resize_event", self._on_resize),
                              ("draw_event", self._on_draw)):
            canvas.mpl_connect(name, handler)

    def _on_resize(self, event):
        """The figure has a new size: adapt the widths of the two plots and
        the legend of the profile (the title of the spectrum follows when
        the figure has been drawn, see _on_draw).  The layout itself is left
        to the drawing that follows (see plotting.defer_layout): while the
        window is still being resized, that drawing may never come."""
        self._targets = None
        plotting.adapt_layout(self.figure, settle=False)

    def _on_draw(self, event):
        """The figure has been drawn on the screen: if the title of the
        spectrum and its legend have run into each other (or have room side
        by side again), move the title and draw once more, at once, so that
        the screen never shows the wrong state (see
        :func:`plotting.fit_spectrum_title`).  Pictures being saved are drawn
        with renderers of their own and are left alone: the screen has
        already been put right.

        Then remember the picture, which lacks the color bar and the frame of
        the spectrum (they are animated, see :meth:`_animate_spectrum`), and
        draw these on top: a new color range only needs the spectrum and its
        color bar drawn again over that picture (:meth:`_redraw_spectrum`).
        """
        self._targets = None                # positions may have changed
        self._background = None
        renderer = getattr(event, "renderer", None)
        get_renderer = getattr(self.canvas, "get_renderer", None)
        if renderer is None or get_renderer is None or renderer is not get_renderer() \
                or self.canvas.is_saving():
            return
        plotting.keep_layout(self.figure)       # the layout this drawing made
        if not self._redrawing and plotting.fit_spectrum_title(self.figure, renderer):
            plotting.settle_layout(self.figure)     # room for the title on its new line
            self._redrawing = True
            try:
                self.canvas.draw()          # which comes back here for the rest
            finally:
                self._redrawing = False
            return
        if getattr(self.figure, "nanoperiod_spectrum", None) is None:
            return
        box = self.figure.bbox
        self._background = (self.canvas.copy_from_bbox(box), (box.width, box.height))
        self._draw_animated(renderer)

    def _animate_spectrum(self):
        """Leave the color bar and the frame of the spectrum out of ordinary
        drawings; :meth:`_on_draw` adds them.  (Pictures that are saved get
        them as usual: Matplotlib draws animated artists when saving.)"""
        image, bar = self.figure.nanoperiod_spectrum
        for spine in image.axes.spines.values():
            spine.set_animated(True)
        bar.ax.set_animated(True)

    def _draw_animated(self, renderer):
        """Draw the frame of the spectrum and the color bar (with its ticks
        and label) into the picture, and remember where the color bar went."""
        image, bar = self.figure.nanoperiod_spectrum
        for spine in image.axes.spines.values():
            image.axes.draw_artist(spine)
        self.figure.draw_artist(bar.ax)
        self._bar_box = bar.ax.get_tightbbox(renderer)

    def _redraw_spectrum(self):
        """Show a new color range: put back the picture remembered after the
        last drawing, draw the spectrum (with what lies on it), its frame and
        its color bar again, and hand only that part to the screen.  A full
        drawing of the figure takes some 0.15 s, too slow for the wheel.
        Without a remembered picture of the right size, draw everything."""
        background = self._background
        box = self.figure.bbox
        if background is None or background[1] != (box.width, box.height) \
                or not getattr(self.canvas, "supports_blit", True):
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(background[0])
        image, bar = self.figure.nanoperiod_spectrum
        ax = image.axes
        ax.draw_artist(image)
        # What lies on the spectrum (the circle), in drawing order.
        spines = set(ax.spines.values())
        above = [artist for artist in ax.get_children()
                 if artist is not image and artist is not ax.patch and artist not in spines
                 and isinstance(artist, (Line2D, Patch)) and artist.get_visible()]
        for artist in sorted(above, key=lambda artist: artist.get_zorder()):
            ax.draw_artist(artist)
        before = self._bar_box
        self._draw_animated(self.canvas.get_renderer())
        parts = [ax.bbox, self._bar_box] + ([before] if before is not None else [])
        gui_base.blit(self.canvas, Bbox.union(parts))

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def draw(self, result, title=None, scale=plotting.DEFAULT_SCALE,
             colormap=plotting.DEFAULT_COLORMAP, fit_color=plotting.SERIES_FIT,
             grid=True, legend=True, full_range=False, scheme=plotting.DEFAULT_SCHEME):
        """Redraw the figure for *result* (see :func:`plotting.draw_result`);
        parts that were hidden stay hidden, and so does the color range if
        the spectrum is the same."""
        kept = None
        if self._spectrum is not None and self._spectrum is getattr(result, "view", None):
            kept = self._range_fractions()
        plotting.draw_result(self.figure, result, title, scale, colormap, fit_color, grid,
                             legend, full_range, scheme)
        self._targets = None
        self._spectrum = getattr(result, "view", None)
        image = self._image()
        self._widest = tuple(float(value) for value in image.get_clim()) \
            if image is not None else None
        if image is not None:
            # (Matplotlib's toolbar writes this below the coordinates.)
            image.format_cursor_data = _spectrum_value
        if self._widest is not None:
            low, high = self._widest
            plotting.steady_colorbar_ticks(self.figure.nanoperiod_spectrum[1],
                                           RANGE_NARROWEST * (high - low))
            self._animate_spectrum()
        if kept is not None and self._widest is not None:
            low, high = self._widest
            self._set_range(low + kept[0] * (high - low), (kept[1] - kept[0]) * (high - low))
        self._apply()

    def clear(self):
        """Take everything off the figure (its background stays, in its
        scheme), e.g. while the next result is being computed; :meth:`draw`
        fills it again.  Drawn at once."""
        plotting.prepare_clear(self.figure)
        self.figure.clear()
        for key in [key for key in vars(self.figure)
                    if key.startswith("nanoperiod_") and key != "nanoperiod_scheme"]:
            delattr(self.figure, key)
        self._targets = self._background = self._bar_box = None
        self._spectrum = self._widest = None
        self._show_hint(None)               # nothing to click any more
        if self.canvas is not None:
            self.canvas.draw()

    def set_visible(self, name, visible):
        """Show or hide a part of the fit (one of :data:`plotting.FIT_PARTS`)."""
        if name not in plotting.FIT_PARTS:
            raise ValueError("Unknown part of the fit: %r" % (name,))
        if visible:
            self.hidden.discard(name)
        else:
            self.hidden.add(name)
        self._targets = None
        self._apply()
        if self.canvas is not None:
            self.canvas.draw_idle()

    def _apply(self):
        for name, _, artists in plotting.fit_artists(self.figure):
            for artist in artists:
                artist.set_visible(name not in self.hidden)
        plotting.style_legends(self.figure)     # fainter entries for hidden parts

    # ------------------------------------------------------------------
    # The color range of the spectrum
    # ------------------------------------------------------------------
    def _image(self):
        """The spectrum's image artist, or ``None`` before the first drawing."""
        return getattr(self.figure, "nanoperiod_spectrum", (None, None))[0]

    @property
    def color_range(self):
        """The color range of the spectrum, ``(low, high)`` in log10 power,
        or ``None`` before the first drawing."""
        image = self._image()
        return tuple(float(value) for value in image.get_clim()) if image is not None else None

    def _range_fractions(self):
        """The current color range as fractions of the widest one."""
        low, high = self.color_range
        widest_low, widest_high = self._widest
        width = widest_high - widest_low
        return (low - widest_low) / width, (high - widest_low) / width

    def _set_range(self, low, width):
        """Show the color range from *low* over *width*, moved inside the
        widest range where it would cross one of its ends.  Returns whether
        the range has changed."""
        widest_low, widest_high = self._widest
        widest = widest_high - widest_low
        width = min(max(width, RANGE_NARROWEST * widest), widest)
        if width >= widest * (1.0 - 1e-9):
            low, high = widest_low, widest_high     # exactly, not rounded off
        else:
            low = min(max(low, widest_low), widest_high - width)
            high = low + width
        if (low, high) == self.color_range:
            return False
        self._image().set_clim(low, high)
        return True

    def zoom_range(self, notches):
        """Narrow the color range by :data:`RANGE_ZOOM` per notch (negative:
        widen it) around its middle; returns whether it has changed."""
        if self._widest is None:
            return False
        low, high = self.color_range
        widest = self._widest[1] - self._widest[0]
        width = min(max((high - low) / RANGE_ZOOM ** notches, RANGE_NARROWEST * widest), widest)
        return self._set_range(0.5 * (low + high) - 0.5 * width, width)

    def shift_range(self, notches):
        """Move the color range up by :data:`RANGE_SHIFT` of its width per
        notch (negative: down); returns whether it has changed."""
        if self._widest is None:
            return False
        low, high = self.color_range
        return self._set_range(low + notches * RANGE_SHIFT * (high - low), high - low)

    def _over_spectrum(self, x, y):
        """Whether the display point ``(x, y)`` is on the spectrum or its color bar."""
        image, bar = getattr(self.figure, "nanoperiod_spectrum", (None, None))
        if image is None:
            return False
        # (The color bar lies outside the spectrum's axes it belongs to, and
        # Matplotlib does not report it as the axes under the pointer.)
        return image.axes.bbox.contains(x, y) or bar.ax.bbox.contains(x, y)

    # ------------------------------------------------------------------
    # What is under the pointer
    # ------------------------------------------------------------------
    def _pick_radius(self):
        # Matplotlib works in physical pixels; on a high-DPI screen one
        # logical pixel is several of them.
        return PICK_PIXELS * pixel_ratio(self.canvas)

    @staticmethod
    def _legend_box(ax, label):
        """Display box of the legend entry (key and text) with the given
        text, or ``None``.  The legend is looked up anew every time, since
        Matplotlib's "Customize" dialog may have replaced it."""
        legend = ax.get_legend()
        if legend is None or not legend.get_visible():
            return None
        handles = legend_handles(legend)
        for index, text in enumerate(legend.get_texts()):
            if text.get_text() != label:
                continue
            # Older Matplotlib versions want the renderer handed over (for a
            # line it is a required argument there); every Agg canvas has one.
            get_renderer = getattr(ax.figure.canvas, "get_renderer", None)
            try:
                renderer = get_renderer() if get_renderer is not None else None
                boxes = [text.get_window_extent(renderer)]
                if index < len(handles) and renderer is not None:
                    boxes.append(handles[index].get_window_extent(renderer))
            except (RuntimeError, TypeError, AttributeError):   # not drawn yet, or no renderer
                return None
            return Bbox.union(boxes)
        return None

    def target_at(self, x, y):
        """What a click at the display position ``(x, y)`` would toggle or
        choose.

        Returns
        -------
        str, int or None
            The index of the peak whose marker is at the point (if markers
            can be clicked, see :attr:`peak_chosen`), else the name of the
            part whose legend entry is at the point, else of the visible part
            whose line is nearest to it (within the pick radius).
        """
        radius, targets, markers = self._hit_targets()
        for index, plot, (mx, my), reach in markers:
            if plot.contains(x, y) and math.hypot(x - mx, y - my) <= reach:
                return index
        best, best_distance = None, radius
        for name, plot, segments, box in targets:
            if box is not None and box.contains(x, y):
                return name
            if name not in self.hidden and plot.contains(x, y):
                distance = _distance_to(segments, x, y)
                if distance <= best_distance:
                    best, best_distance = name, distance
        return best

    def _hit_targets(self):
        """The pick radius and, for every part of the fit, ``(name, box of
        its plot, its line's segments, box of its legend entry padded by half
        the radius or None)``, all in display pixels.

        Measuring the legend texts and transforming the lines is most of the
        work of :meth:`target_at`, and the pointer moves far more often than
        the figure changes; so this is worked out once and kept until the
        figure is drawn again (:meth:`_on_draw`), or a part is shown or
        hidden, or the figure is redrawn for another result.

        Then, if they can be clicked, the markers of the peaks: ``(index of
        the peak, box of its plot, its center, how far from it a click
        reaches)``.
        """
        if self._targets is None:
            radius = self._pick_radius()
            targets = []
            for name, ax, artists in plotting.fit_artists(self.figure):
                line = artists[0]
                box = self._legend_box(ax, line.get_label())
                targets.append((name, ax.bbox.frozen(), _segments(line),
                                box.padded(0.5 * radius) if box is not None else None))
            markers = []
            if self.peak_chosen is not None:
                for index, marker in plotting.peak_markers(self.figure):
                    center = marker.get_transform().transform(marker.get_xydata())[0]
                    if not np.isfinite(center).all() or not marker.get_visible():
                        continue
                    # Half the marker (its size is in points) and half the radius.
                    reach = 0.5 * marker.get_markersize() * self.figure.dpi / 72.0 + 0.5 * radius
                    markers.append((index, marker.axes.bbox.frozen(), tuple(center), reach))
            self._targets = (radius, targets, markers)
        return self._targets

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------
    def _busy(self):
        """True while a toolbar tool (zoom, pan) owns the mouse."""
        return self.canvas is None or self.canvas.widgetlock.locked()

    def _tool_cursor(self, event):
        """The cursor the active toolbar tool shows at *event*, as Matplotlib's
        toolbar chooses it: its own over a plot, else the plain pointer."""
        mode = str(getattr(getattr(self.canvas, "toolbar", None), "mode", "") or "")
        if event.inaxes is not None and event.inaxes.get_navigate():
            if mode == "pan/zoom":
                return cursors.MOVE
            if mode == "zoom rect":
                return cursors.SELECT_REGION
        return cursors.POINTER

    def _set_hand(self, hand, force=False, otherwise=cursors.POINTER):
        """Show the hand, or else the cursor *otherwise*.

        Normally the cursor is only touched when it changes.  *force* sets it
        regardless: Matplotlib shows a "busy" cursor while it redraws a
        figure and afterwards puts back the cursor its toolbar remembers,
        which silently replaces the hand.
        """
        if hand == self._hand and not force:
            return
        self._hand = hand
        set_canvas_cursor(self.canvas, cursors.HAND if hand else otherwise)

    def hint_at(self, x, y, target=None):
        """What the line of the toolbar should say instead of the coordinates
        with the pointer at the display position ``(x, y)``, or ``None`` for
        the coordinates (see the module docstring).  *target* is
        :meth:`target_at` there, if already known."""
        if target is None:
            target = self.target_at(x, y)
        if target is None:
            image, bar = getattr(self.figure, "nanoperiod_spectrum", (None, None))
            if bar is not None and bar.ax.bbox.contains(x, y):
                return COLOR_BAR_HINT
            return None
        if isinstance(target, str):
            return SHOW_HINTS[target] if target in self.hidden else HIDE_HINTS[target]
        return PEAK_HINT

    def _show_hint(self, text):
        """Hand *text* (``None``: the coordinates again) to the view, if it
        is new."""
        if text == self._hint:
            return
        self._hint = text
        show = getattr(self.view, "set_result_hint", None)
        if show is not None:
            show(text)

    def _on_motion(self, event):
        if self.canvas is None:
            return
        if self._busy():
            if self._click is not None or getattr(event, "button", None) is not None:
                self._show_hint(None)           # the tool is dragging: its cursor
                return
            # The toolbar only sets its cursor when it thinks it has changed,
            # so after the hand it has to be put back here.
            target = self.target_at(event.x, event.y)
            hand = target is not None
            self._set_hand(hand, force=hand, otherwise=self._tool_cursor(event))
            self._show_hint(self.hint_at(event.x, event.y, target))
            return
        target = self.target_at(event.x, event.y)
        hand = target is not None
        # Re-assert the hand on every move: a redraw may have taken it away.
        self._set_hand(hand, force=hand)
        self._show_hint(self.hint_at(event.x, event.y, target))

    def _on_press(self, event):
        if self.canvas is None or event.button not in (1, 3):
            return
        name = self.target_at(event.x, event.y)
        if name is None:
            return
        if self._busy():
            # The tool (pan, zoom) has the press too; toggle only if this
            # turns out to be a click rather than a drag (see _on_release).
            self._click = (event.x, event.y, name)
            return
        self._toggle(name, event)

    def _on_release(self, event):
        click, self._click = self._click, None
        if click is None or self.canvas is None:
            return
        x, y, name = click
        # Matplotlib's zoom ignores a rectangle less than 5 pixels wide or
        # high, so a press and release this close together never zooms; a
        # pan moves the plot by at most that little.
        if abs(event.x - x) < CLICK_PIXELS and abs(event.y - y) < CLICK_PIXELS:
            self._toggle(name, event)

    def _toggle(self, name, event):
        """Hide the part *name*, or show it again, after a click at *event*;
        or, for the index of a peak, have that peak fitted (see
        :attr:`peak_chosen`)."""
        if isinstance(name, str):
            self.set_visible(name, name in self.hidden)
        else:
            self.peak_chosen(name)
        # Redraw at once rather than when idle: the redraw resets the cursor
        # (see _set_hand), and it has to be put right after that, not before.
        self.canvas.draw()
        # A line that has just been hidden can no longer be clicked here; a
        # legend entry still can.
        otherwise = self._tool_cursor(event) if self._busy() else cursors.POINTER
        target = self.target_at(event.x, event.y)
        self._set_hand(target is not None, force=True, otherwise=otherwise)
        self._show_hint(self.hint_at(event.x, event.y, target))

    def _on_scroll(self, event):
        """The mouse wheel: change the color range by whole notches (see the
        module docstring)."""
        step = float(getattr(event, "step", 0.0) or 0.0)
        if step == 0.0 or self.canvas is None or not self._over_spectrum(event.x, event.y):
            return
        move = bool(getattr(event, "sideways", False) or
                    (self.view.shift_pressed(event) if self.view is not None
                     else shift_from_event(event)))
        if self._wheel * step < 0 or move != self._wheel_move:
            self._wheel = 0.0               # the other way, or the other action
        self._wheel_move = move
        self._wheel += step
        # Whole notches, towards zero (as in the main window).
        notches = int(self._wheel + math.copysign(1e-6, self._wheel))
        if notches == 0:
            return
        self._wheel -= notches
        if (self.shift_range if move else self.zoom_range)(notches):
            self._redraw_spectrum()

    def _on_leave(self, event):
        self._wheel = 0.0
        self._show_hint(None)
        if self.canvas is not None and not self._busy():
            self._set_hand(False)
