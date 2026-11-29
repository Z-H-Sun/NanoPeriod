# -*- coding: utf-8 -*-
"""The image area: the micrograph with its region of interest on top.

This class is pure Matplotlib and therefore shared by all GUI toolkits.  It
owns a figure whose single axes fills the canvas, shows the cropped
micrograph in it, and translates Matplotlib mouse and key events into calls
of :class:`roi.RoiInteraction`, which holds the actual behaviour.

Only two things are asked of the toolkit, through the view: the cursor shape
(:meth:`gui_base.View.set_cursor`) and the state of the Shift key
(:meth:`gui_base.View.shift_pressed`).

Drawing
-------
The micrograph is expensive to render, the outline of the region is not.
The outline artists are therefore *animated*: Matplotlib leaves them out of
normal redraws, a copy of the finished image is kept, and while the mouse
moves only that copy is restored and the outline drawn on top (blitting).

Coordinates
-----------
The image is shown with ``extent=(0, width, height, 0)``, so that data
coordinates are exactly the continuous image coordinates of
:mod:`geometry`.  The view limits include a small margin around the image,
which keeps the handles of a full-frame region visible and easy to grab.
"""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

from roi import CORNERS, SIDES, RoiInteraction, resize_direction

__all__ = ["ImagePanel"]

#: Pick radius around corners and sides of the region, in screen pixels.
HANDLE_PIXELS = 9
#: Colours of the canvas surround and of the region outline.
BACKGROUND = "#2e2e2e"
ROI_COLOR = "#ffb000"
ROI_SHADOW = "#101010"
HINT_COLOR = "#b8b8b8"
#: Free space around the image, as a fraction of its larger side.
MARGIN = 0.02

EMPTY_HINT = u"Open a micrograph to begin"


class ImagePanel(object):
    """Shows the micrograph and lets the user edit the region of interest.

    Parameters
    ----------
    view : gui_base.View
        Provides the canvas widget, the cursor and the Shift state.
    on_roi_changed : callable, optional
        ``on_roi_changed(rect, final)`` is called with the current
        :class:`roi.RotatedRect` while a gesture is in progress
        (``final=False``) and when the region has been committed
        (``final=True``).

    Attributes
    ----------
    figure : matplotlib.figure.Figure
    canvas : the toolkit's Matplotlib canvas
    interaction : roi.RoiInteraction or None
        ``None`` until an image is shown.
    """

    def __init__(self, view, on_roi_changed=None):
        self.view = view
        self.on_roi_changed = on_roi_changed
        self.figure = Figure(facecolor=BACKGROUND)
        self.ax = self.figure.add_axes([0.0, 0.0, 1.0, 1.0])
        self.canvas = view.make_image_canvas(self.figure)
        self.interaction = None
        self._image = None
        self._overlay = []
        self._background = None
        self._pointer = None                # last mouse position in display pixels
        self._shift = False
        self._cursor = None
        self._show_hint()
        for name, handler in (("draw_event", self._on_draw),
                              ("button_press_event", self._on_press),
                              ("motion_notify_event", self._on_motion),
                              ("button_release_event", self._on_release),
                              ("key_press_event", self._on_key),
                              ("key_release_event", self._on_key),
                              ("figure_leave_event", self._on_leave)):
            self.canvas.mpl_connect(name, handler)

    # ------------------------------------------------------------------
    # Public interface (used by the controller)
    # ------------------------------------------------------------------
    @property
    def roi(self):
        """The committed region, or ``None`` if no image is shown."""
        return self.interaction.roi if self.interaction is not None else None

    def show_image(self, gray, limits):
        """Display a micrograph and select the whole of it.

        Parameters
        ----------
        gray : ndarray, shape (H, W)
            Grey levels of the cropped micrograph.
        limits : (float, float)
            Grey levels shown as black and as white.
        """
        height, width = gray.shape
        self.ax.clear()
        self.ax.set_axis_off()
        self._image = self.ax.imshow(gray, cmap="gray", vmin=limits[0], vmax=limits[1],
                                     extent=(0, width, height, 0), zorder=0)
        margin = MARGIN * max(width, height)
        self.ax.set_xlim(-margin, width + margin)
        self.ax.set_ylim(height + margin, -margin)
        # Equal scale in x and y; the limits (not the axes) adapt to the
        # canvas shape, so the axes keep filling the whole canvas.
        self.ax.set_aspect("equal", adjustable="datalim")

        shadow = Polygon(np.zeros((4, 2)), closed=True, fill=False, edgecolor=ROI_SHADOW,
                         linewidth=3.5, animated=True, zorder=5)
        outline = Polygon(np.zeros((4, 2)), closed=True, fill=False, edgecolor=ROI_COLOR,
                          linewidth=1.5, animated=True, zorder=6)
        handles = Line2D([], [], linestyle="none", marker="s", markersize=7,
                         markerfacecolor=ROI_COLOR, markeredgecolor=ROI_SHADOW,
                         markeredgewidth=1.0, animated=True, zorder=7)
        self.ax.add_patch(shadow)
        self.ax.add_patch(outline)
        self.ax.add_line(handles)
        self._overlay = [shadow, outline, handles]
        self.interaction = RoiInteraction(gray.shape)
        self._place_overlay(self.interaction.roi)
        self.canvas.draw_idle()

    def set_limits(self, low, high):
        """Change the grey levels shown as black and white."""
        if self._image is not None:
            self._image.set_clim(low, high)
            self.canvas.draw_idle()

    def reset_roi(self):
        """Select the whole image again."""
        if self.interaction is None:
            return None
        rect = self.interaction.reset()
        self._refresh()
        return rect

    def set_roi(self, rect):
        """Select a given region (made to fit the image)."""
        if self.interaction is None:
            return None
        rect = self.interaction.set_roi(rect)
        self._refresh()
        return rect

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def _show_hint(self):
        self.ax.clear()
        self.ax.set_axis_off()
        self.ax.text(0.5, 0.5, EMPTY_HINT, transform=self.ax.transAxes, ha="center",
                     va="center", color=HINT_COLOR, fontsize=13)

    def _place_overlay(self, rect):
        """Move the outline artists onto *rect*."""
        shadow, outline, handles = self._overlay
        corners = rect.corners()
        shadow.set_xy(corners)
        outline.set_xy(corners)
        points = np.array([rect.handle_point(name) for name in CORNERS + SIDES])
        handles.set_data(points[:, 0], points[:, 1])

    def _on_draw(self, event):
        """After every full redraw: remember the picture, then add the outline."""
        if not self._overlay:
            return
        self._background = self.canvas.copy_from_bbox(self.figure.bbox)
        for artist in self._overlay:
            self.ax.draw_artist(artist)

    def _refresh(self):
        """Redraw only the outline, on top of the remembered picture."""
        if self.interaction is None:
            return
        self._place_overlay(self.interaction.current)
        if self._background is None:
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self._background)
        for artist in self._overlay:
            self.ax.draw_artist(artist)
        self.canvas.blit(self.figure.bbox)

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------
    def _image_point(self, event):
        """Image coordinates of a mouse event (also outside the axes)."""
        x, y = self.ax.transData.inverted().transform((event.x, event.y))
        return float(x), float(y)

    def _tolerance(self):
        """The pick radius converted from screen pixels to image pixels."""
        origin, unit = self.ax.transData.transform([(0.0, 0.0), (1.0, 0.0)])
        scale = abs(unit[0] - origin[0])
        # Matplotlib works in physical pixels; on a high-DPI screen one
        # logical pixel is several of them.
        ratio = getattr(self.canvas, "device_pixel_ratio", None) or \
            getattr(self.canvas, "_dpi_ratio", None) or 1.0
        radius = HANDLE_PIXELS * float(ratio)
        return radius / scale if scale > 0 else radius

    def _set_cursor(self, shape):
        if shape != self._cursor:
            self._cursor = shape
            self.view.set_cursor(shape)

    def restore_cursor(self):
        """Show the cursor that fits the pointer position again, after
        somebody else (e.g. a "busy" cursor) changed it."""
        self._cursor = None
        self._update_cursor()

    def _update_cursor(self):
        """Choose the cursor for the current pointer position and Shift state."""
        if self.interaction is None or self._pointer is None:
            self._set_cursor("arrow")
            return
        if self.interaction.active:
            return                          # keep the cursor of the running gesture
        x, y = self.ax.transData.inverted().transform(self._pointer)
        action, handle = self.interaction.action_at(x, y, self._shift, self._tolerance())
        if action == "create":
            self._set_cursor("cross")
        elif action == "rotate":
            self._set_cursor("rotate")
        else:
            self._set_cursor("resize_" + resize_direction(self.interaction.roi, handle))

    def _notify(self, final):
        if self.on_roi_changed is not None and self.interaction is not None:
            self.on_roi_changed(self.interaction.current, final)

    def _on_press(self, event):
        if self.interaction is None or event.button != 1 or self.interaction.active:
            return
        self._pointer = (event.x, event.y)
        self._shift = self.view.shift_pressed(event)
        self._update_cursor()               # the cursor shows what this press starts
        x, y = self._image_point(event)
        self.interaction.press(x, y, self._shift, self._tolerance())

    def _on_motion(self, event):
        if self.interaction is None:
            return
        self._pointer = (event.x, event.y)
        self._shift = self.view.shift_pressed(event)
        if self.interaction.active:
            x, y = self._image_point(event)
            self.interaction.drag(x, y, self._shift)
            self._refresh()
            self._notify(final=False)
        else:
            self._update_cursor()

    def _on_release(self, event):
        if self.interaction is None or event.button != 1 or not self.interaction.active:
            return
        self._pointer = (event.x, event.y)
        self._shift = self.view.shift_pressed(event)
        x, y = self._image_point(event)
        self.interaction.release(x, y, self._shift)
        self._refresh()
        self._update_cursor()
        self._notify(final=True)

    def _on_key(self, event):
        """Shift changes what a click on a side would do, and squares a
        region that is being drawn or resized by a corner; Esc cancels."""
        if self.interaction is None:
            return
        key = event.key or ""
        if key == "escape" and self.interaction.active:
            self.interaction.cancel()
            self._refresh()
            self._update_cursor()
            self._notify(final=True)
            return
        if "shift" not in key.split("+"):
            return
        self._shift = event.name == "key_press_event"
        if self.interaction.active and self.interaction.mode in ("create", "resize") \
                and self._pointer is not None:
            # Shift constrains a region to a square while it is held: show the
            # effect at once, without waiting for the mouse to move.
            x, y = self.ax.transData.inverted().transform(self._pointer)
            self.interaction.drag(float(x), float(y), self._shift)
            self._refresh()
            self._notify(final=False)
        else:
            self._update_cursor()

    def _on_leave(self, event):
        if self.interaction is not None and not self.interaction.active:
            self._pointer = None
            self._set_cursor("arrow")
