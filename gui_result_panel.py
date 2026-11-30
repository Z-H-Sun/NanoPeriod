# -*- coding: utf-8 -*-
"""The result figure on screen: hiding and showing what the fit drew.

Like :mod:`gui_image_panel`, this class is pure Matplotlib and therefore
shared by all GUI toolkits.  It owns the result figure, has it redrawn by
:func:`plotting.draw_result`, and lets the user switch the parts that show
the fit off and on with the mouse, to look at the bare data underneath:

==============================  =============================================
pointer near the dashed circle  the cursor becomes a hand; a click (left or
(spectrum), the Gaussian, the   right button) hides that part
baseline or the dotted line at
the peak position (profile)
pointer on the legend entry of  the cursor becomes a hand; a click hides the
one of these parts              part, or shows it again if it is hidden
==============================  =============================================

The dotted line at the peak position and the shaded band of one standard
deviation around it are one part: they disappear and return together.  The
legends stay complete, so that the entry of a hidden part stays where it can
be clicked; it is only written fainter.  (If the legends are switched off
altogether, a hidden part can only be brought back after they have been
switched on again.)  (The legend entry of the measured profile is not a
switch: the data are always shown.)

What is hidden stays hidden when the figure is redrawn (another choice in a
menu, another analysis), because the parts are known by name
(:data:`plotting.FIT_PARTS`), not by the artists of one particular drawing.

Nothing happens while a tool of Matplotlib's toolbar (zoom, pan) is active:
the mouse then belongs to that tool.
"""

import numpy as np
from matplotlib.backend_tools import cursors
from matplotlib.transforms import Bbox

import plotting

__all__ = ["ResultPanel", "PICK_PIXELS"]

#: How close (in screen pixels) the pointer must be to a line to grab it.
PICK_PIXELS = 6


def _distance(line, x, y):
    """Distance in display pixels from the point ``(x, y)`` to a line artist."""
    points = line.get_transform().transform(line.get_xydata())
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) == 0:
        return np.inf
    if len(points) == 1:
        return float(np.hypot(points[0, 0] - x, points[0, 1] - y))
    start, step = points[:-1], points[1:] - points[:-1]
    length2 = (step ** 2).sum(axis=1)
    # Position of the nearest point on each segment, as a fraction of it.
    along = ((x - start[:, 0]) * step[:, 0] + (y - start[:, 1]) * step[:, 1]) \
        / np.where(length2 > 0, length2, 1.0)
    along = np.clip(along, 0.0, 1.0)
    nearest = start + along[:, None] * step
    return float(np.hypot(nearest[:, 0] - x, nearest[:, 1] - y).min())


class ResultPanel(object):
    """Draws results into one figure and toggles the parts of the fit.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Preferably from :func:`plotting.new_figure`.

    Attributes
    ----------
    figure : matplotlib.figure.Figure
    canvas : the toolkit's Matplotlib canvas, or ``None`` before :meth:`attach`
    hidden : set of str
        Names (:data:`plotting.FIT_PARTS`) of the parts that are hidden.
    """

    def __init__(self, figure):
        self.figure = figure
        self.canvas = None
        self.hidden = set()
        self._hand = False

    def attach(self, canvas):
        """Listen to the mouse on *canvas*, which shows the figure."""
        self.canvas = canvas
        for name, handler in (("motion_notify_event", self._on_motion),
                              ("button_press_event", self._on_press),
                              ("figure_leave_event", self._on_leave),
                              ("resize_event", self._on_resize)):
            canvas.mpl_connect(name, handler)

    def _on_resize(self, event):
        """The figure has a new size: adapt the widths of the two plots, the
        place of the spectrum's title and the legend of the profile."""
        plotting.adapt_layout(self.figure)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def draw(self, result, title=None, scale=plotting.DEFAULT_SCALE,
             colormap=plotting.DEFAULT_COLORMAP, fit_color=plotting.SERIES_FIT,
             grid=True, legend=True, full_range=False):
        """Redraw the figure for *result* (see :func:`plotting.draw_result`);
        parts that were hidden stay hidden."""
        plotting.draw_result(self.figure, result, title, scale, colormap, fit_color, grid,
                             legend, full_range)
        self._apply()

    def set_visible(self, name, visible):
        """Show or hide a part of the fit (one of :data:`plotting.FIT_PARTS`)."""
        if name not in plotting.FIT_PARTS:
            raise ValueError("Unknown part of the fit: %r" % (name,))
        if visible:
            self.hidden.discard(name)
        else:
            self.hidden.add(name)
        self._apply()
        if self.canvas is not None:
            self.canvas.draw_idle()

    def _apply(self):
        for name, _, artists in plotting.fit_artists(self.figure):
            for artist in artists:
                artist.set_visible(name not in self.hidden)
        plotting.style_legends(self.figure)     # fainter entries for hidden parts

    # ------------------------------------------------------------------
    # What is under the pointer
    # ------------------------------------------------------------------
    def _pick_radius(self):
        # Matplotlib works in physical pixels; on a high-DPI screen one
        # logical pixel is several of them.
        ratio = getattr(self.canvas, "device_pixel_ratio", None) or \
            getattr(self.canvas, "_dpi_ratio", None) or 1.0
        return PICK_PIXELS * float(ratio)

    @staticmethod
    def _legend_box(ax, label):
        """Display box of the legend entry (key and text) with the given
        text, or ``None``.  The legend is looked up anew every time, since
        Matplotlib's "Customize" dialog may have replaced it."""
        legend = ax.get_legend()
        if legend is None or not legend.get_visible():
            return None
        handles = getattr(legend, "legend_handles", None)
        if handles is None:
            handles = getattr(legend, "legendHandles", [])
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
        """What a click at the display position ``(x, y)`` would toggle.

        Returns
        -------
        str or None
            The name of the part whose legend entry is at the point, else of
            the visible part whose line is nearest to it (within the pick
            radius).
        """
        radius = self._pick_radius()
        best, best_distance = None, radius
        for name, ax, artists in plotting.fit_artists(self.figure):
            line = artists[0]
            box = self._legend_box(ax, line.get_label())
            if box is not None and box.padded(0.5 * radius).contains(x, y):
                return name
            if name not in self.hidden and ax.bbox.contains(x, y):
                distance = _distance(line, x, y)
                if distance <= best_distance:
                    best, best_distance = name, distance
        return best

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------
    def _busy(self):
        """True while a toolbar tool (zoom, pan) owns the mouse."""
        return self.canvas is None or self.canvas.widgetlock.locked()

    def _set_hand(self, hand, force=False):
        """Show the hand or the normal pointer.

        Normally the cursor is only touched when it changes.  *force* sets it
        regardless: Matplotlib shows a "busy" cursor while it redraws a
        figure and afterwards puts back the cursor its toolbar remembers,
        the plain pointer, which silently replaces the hand.
        """
        if hand == self._hand and not force:
            return
        self._hand = hand
        cursor = cursors.HAND if hand else cursors.POINTER
        if hasattr(self.canvas, "set_cursor"):                  # Matplotlib 3.5 and later
            self.canvas.set_cursor(cursor)
        elif getattr(self.canvas, "toolbar", None) is not None:
            self.canvas.toolbar.set_cursor(cursor)

    def _on_motion(self, event):
        if self._busy():
            self._hand = False                  # the tool chose its own cursor
            return
        hand = self.target_at(event.x, event.y) is not None
        # Re-assert the hand on every move: a redraw may have taken it away.
        self._set_hand(hand, force=hand)

    def _on_press(self, event):
        if self._busy() or event.button not in (1, 3):
            return
        name = self.target_at(event.x, event.y)
        if name is None:
            return
        self.set_visible(name, name in self.hidden)
        # Redraw at once rather than when idle: the redraw resets the cursor
        # (see _set_hand), and it has to be put right after that, not before.
        self.canvas.draw()
        # A line that has just been hidden can no longer be clicked here; a
        # legend entry still can.
        self._set_hand(self.target_at(event.x, event.y) is not None, force=True)

    def _on_leave(self, event):
        if not self._busy():
            self._set_hand(False)
