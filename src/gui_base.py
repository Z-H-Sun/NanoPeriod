# -*- coding: utf-8 -*-
"""The contract between the application logic and a GUI toolkit.

Architecture
------------
The user interface is split in three layers so that toolkits can be exchanged
the way Matplotlib exchanges its backends::

    gui_controller.Controller      what the program does      (toolkit-neutral)
    gui_image_panel.ImagePanel     image display and ROI      (toolkit-neutral,
                                                               pure Matplotlib)
    gui_result_panel.ResultPanel   result figure, fit on/off  (toolkit-neutral,
                                                               pure Matplotlib)
    gui_qt.QtBackend / QtView      windows, buttons, dialogs  (toolkit-specific)

Everything that is drawn (the micrograph with its region of interest, and
the result figure) is a Matplotlib figure, and all mouse handling goes
through Matplotlib's own event system.  A toolkit therefore only has to
provide the *chrome*: a window with a few buttons and text fields, a file
dialog, an error box, and a Matplotlib canvas widget.  That contract is the
two abstract classes below; ``gui_qt.py`` implements them for Qt.  Adding Tk
means writing a ``gui_tk.py`` with a ``TkBackend`` and registering it in
:data:`BACKENDS`; nothing else needs to change.

The view is *passive*: it never decides anything.  It forwards user actions
to the controller (``controller.open_dialog()``, ``controller.analyze()``,
...) and displays what the controller tells it to.
"""

from importlib import import_module

from compat import pixel_ratio

__all__ = ["CURSORS", "SHORTCUTS", "WEIGHTING_CHOICES", "WEIGHTING_SHORTCUTS", "MODEL_CHOICES",
           "MODEL_HINTS", "SCALE_CHOICES", "SCHEME_CHOICES", "COLORMAP_CHOICES",
           "LABELS", "MENU_HINTS", "WEIGHTING_HINTS", "SCALE_HINTS", "SCHEME_HINTS",
           "COLORMAP_HINTS", "COLORMAP_HINT_NOTE", "View",
           "Backend", "BackendUnavailable", "BACKENDS", "load_backend", "shift_from_event"]

#: Cursor shapes a view must be able to show (see :meth:`View.set_cursor`).
CURSORS = ("arrow", "cross", "resize_ew", "resize_ns", "resize_nwse", "resize_nesw",
           "rotate", "move", "wait")


#: Texts of buttons, options and menus, by name.  ``&`` marks the letter that
#: is underlined and works together with Alt (a view for a toolkit without
#: such mnemonics removes the ``&``).  An entry that opens a dialog ends with
#: three full stops: plain ASCII, as Windows and Qt themselves write it.
LABELS = {
    "open": u"...",
    "full": u"&Full viewport",
    "copy": u"Copy &region",
    "calibrate": u"Ca&librate...",
    "contrast": u"Auto &contrast",
    "physical": u"&Physical unit",
    "analyze": u"&Analyze",
    "menu_processing": u"&Processing",
    "high_pass_filter": u"&High-pass filter",
    "spectral_subtraction": u"&Spectral subtraction",
    "show_processed": u"Show &processed",
    "menu_fitting": u"&Fitting",
    "menu_scale": u"&Scale",
    "menu_theme": u"&Theme",
    "other_colormap": u"&Other...",
    "fit_color": u"&Fitted line...",
    "menu_graph": u"&Graph",
    "show_grid": u"Show &grid",
    "show_legend": u"Show &legend",
    "full_range": u"Full &range",
    "font": u"&Font...",
    "save_spectrum": u"Save &2D...",
    "save_profile": u"Save &1D...",
    "ok": u"&OK",
    "cancel": u"&Cancel",
    "auto": u"&Auto",
    "crop": u"C&rop",
    "bar_px": u"Scalebar length (&px)",
    "bar_nm": u"Scalebar length (&nm)",
    "pixel_size": u"Pixel &size (nm/px)",
    "metadata": u"&Metadata (nm/px)",
    "use_source": u"&Use pixel size from:",
}

#: Keyboard shortcuts of buttons, options and menu entries, by name as in
#: :data:`LABELS`, in addition to their access keys, and the three keys that
#: step through a single-choice menu of the result window: those of the main
#: window, the calibration dialog and the result window each work while their
#: window is active.  "Ctrl" is the Control key on macOS too (the Qt
#: interface turns off Qt's swapping it for Command there).
SHORTCUTS = {
    "open": "Ctrl+O", "full": "Ctrl+A", "copy": "Ctrl+C", "calibrate": "Ctrl+L",
    "contrast": "Ctrl+B", "physical": "Ctrl+U", "analyze": "Ctrl+Return",    # main window
    "auto": "F5", "crop": "Ctrl+X",                           # calibration dialog
    "high_pass_filter": "Ctrl+B", "spectral_subtraction": "Ctrl+R",    # result window
    "show_processed": "F2", "fit_color": "Ctrl+I", "show_grid": "F3", "show_legend": "F4",
    "full_range": "Ctrl+A", "font": "Ctrl+F", "save_spectrum": "Ctrl+D", "save_profile": "Ctrl+S",
    "next_model": "Ctrl+G", "next_scale": "Ctrl+L", "next_scheme": "Ctrl+T",
    "next_colormap": "Ctrl+M",
}

#: The single-choice menus of the result window, as ``(value, label)`` in the
#: order shown.  The values are what the controller methods take.
#: "Fitting": the weighting, the curve the peak is fitted to, ``k**n I(k)``
#: (``Controller.set_weighting``), by name; the hints give the curves.
WEIGHTING_CHOICES = ((0, u"&Averaged"), (1, u"2D &Lorentz"), (2, u"&Kratky"), (3, u"2D &Porod"))
#: Keyboard shortcuts of the "Fitting" entries, by value: the exponent n, which
#: the menu shows next to the names.
WEIGHTING_SHORTCUTS = {0: "Ctrl+0", 1: "Ctrl+1", 2: "Ctrl+2", 3: "Ctrl+3"}
#: "Fitting", below a separator: the model fitted to the peak
#: (``Controller.set_fit_model``).
MODEL_CHOICES = (("gaussian", u"&Gaussian fit"), ("paracrystal", u"Para&crystal model"))
#: "Scale": power axis - frequency axis of the profile
#: (``Controller.set_profile_scale``).
SCALE_CHOICES = (("log-log", u"Log-lo&g"), ("log-linear", u"&Log-linear"),
                 ("linear-linear", u"L&inear-linear"))
#: "Theme", first: the color scheme of the result figure, light or dark
#: (``Controller.set_result_scheme``), followed by a separator.  It concerns
#: that figure only, not the windows; it starts as the program's own dark
#: mode (``Backend.dark_mode``).
SCHEME_CHOICES = (("light", u"&Light"), ("dark", u"D&ark"))
#: "Theme", then: colours of the 2-D spectrum (``Controller.set_colormap``).  These
#: are followed by "Other...", which calls ``Controller.choose_colormap()``
#: and is the marked entry whenever another colour map is in use, and, below
#: a separator, by "Fitted Line...", which calls
#: ``Controller.choose_fit_color()``.
#: The values are the presets of ``plotting.PRESET_COLORMAPS``, whose colors
#: follow the scheme of the figure.
COLORMAP_CHOICES = (("Default", u"&Default"), ("Grayscale", u"&Grayscale"),
                    ("Viridis", u"&Viridis"), ("Inferno", u"&Inferno"))

#: What the entries of the result window's menus do, shown in the line of its
#: toolbar that otherwise shows the coordinates of the pointer, while the
#: pointer is on an entry (as the hints over the plots, see
#: ``gui_result_panel``): by name in :data:`LABELS`.  An option that can be
#: switched on and off says what it does when it is on.
MENU_HINTS = {
    "high_pass_filter": u"Flat-field the image by removing slow variations of the background "
                        u"brightness with a Gaussian high-pass filter",
    "spectral_subtraction": u"Suppress high-frequency noise by subtracting the noise floor "
                            u"from the spectrum",
    "show_processed": u"Show the processed image within the analyzed region in the main "
                      u"window",
    "physical": u"Display lengths in physical units (e.g., nanometers) instead of pixels",
    "other_colormap": u"Choose any other colormap for the spectrum",
    "fit_color": u"Choose the color of the fitted lines",
    "show_grid": u"Show grid lines in the profile",
    "show_legend": u"Show the legends in the plots",
    "full_range": u"Show all frequencies up to the Nyquist limit instead of the "
                  u"neighborhood of the peak",
    "font": u"Choose the font of the plots",
    "save_spectrum": u"Save the power spectrum as binary data (NPZ) or a picture (PNG or SVG)",
    "save_profile": u"Save the azimuthal profile as a table (CSV or TSV) or a picture (PNG or SVG)",
}
#: The same for the single-choice menus, by value (as in the choices above).
WEIGHTING_HINTS = {
    0: u"Fit the peak to I(k) and plot the I(k) profile vs k\n"
       u"Mean power for each |k| as measured; low frequencies weigh most and thus may cause "
       u"overestimation of L\u2080",
    1: u"Fit the peak to kI(k) and plot the kI(k) profile vs k\n"
       u"Lorentz-corrected power spectrum of 2D data; default for line- or dot-like patterns",
    2: u"Fit the peak to k\u00b2I(k) and plot the k\u00b2I(k) profile vs k\n"
       u"Kratky plot, the Lorentz correction of 3D; no geometric justification for 2D",
    3: u"Fit the peak to k\u00b3I(k) and plot the k\u00b3I(k) profile vs k\n"
       u"Porod plot of 2D data: levels off at high frequencies for sharp domain boundaries",
}
MODEL_HINTS = {
    "gaussian": u"Fit a Gaussian on a straight background to the peak\n"
                u"The SD will likely underestimate the real spread of spacings",
    "paracrystal": u"Fit Hosemann's model, with randomly varying spacings between neighbors\n"
                   u"The results will be inaccurate if the pattern is short-range-ordered",
}
SCALE_HINTS = {
    "log-log": u"Plot the profile in logarithmic power and frequency scales",
    "log-linear": u"Plot the profile in a logarithmic power scale and a linear frequency scale",
    "linear-linear": u"Plot the profile in linear power and frequency scales",
}
SCHEME_HINTS = {
    "light": u"Use a light theme for the plots",
    "dark": u"Use a dark theme for the plots\nThis may not be a good option for saving a "
            u"publication-style figure on a white background",
}
#: The colors of the light theme, from weak power to strong (see
#: ``plotting.PRESET_COLORMAPS``); each is followed by :data:`COLORMAP_HINT_NOTE`.
COLORMAP_HINTS = {
    "Default": u"Color the spectrum in shades of blue",
    "Grayscale": u"Color the spectrum in shades of gray",
    "Viridis": u"Color the spectrum from yellow through teal to dark purple",
    "Inferno": u"Color the spectrum from yellow through red to black",
}
#: The second line of each hint of :data:`COLORMAP_HINTS`: the dark theme
#: reverses the colors (weak power dark, like its background).
COLORMAP_HINT_NOTE = u"\nIn the dark theme the colors run the other way"


class BackendUnavailable(RuntimeError):
    """The requested GUI toolkit cannot be used on this system."""


def shift_from_event(event):
    """Whether Shift was held during a Matplotlib event, toolkit-independently.

    Newer Matplotlib versions report the modifiers of mouse events directly;
    older ones only know the last key pressed while the canvas had the
    keyboard focus.  A view may override :meth:`View.shift_pressed` with a
    more reliable, toolkit-specific test.
    """
    return _modifier_from_event(event, "shift")


def alt_from_event(event):
    """Whether Alt was held during a Matplotlib event; like
    :func:`shift_from_event`."""
    return _modifier_from_event(event, "alt")


def ctrl_from_event(event):
    """Whether Ctrl was held during a Matplotlib event; like
    :func:`shift_from_event` (Matplotlib calls it "ctrl", or "control" as a
    key of its own)."""
    return _modifier_from_event(event, "ctrl", "control")


def _modifier_from_event(event, *names):
    """Whether the modifier key of one of *names* ("shift", "alt", ...) was
    held during a Matplotlib event (see :func:`shift_from_event`)."""
    modifiers = getattr(event, "modifiers", None)
    if modifiers is not None:
        return any(name in modifiers for name in names)
    keys = (getattr(event, "key", None) or "").split("+")
    return any(name in keys for name in names)


def blit(canvas, box):
    """Hand the part *box* (display pixels) of a Matplotlib canvas to the
    screen, or all of it where that part cannot be shown exactly.

    A toolkit repaints a rectangle of *logical* pixels, and Matplotlib copies
    the matching part of its picture in *physical* pixels.  At a scaling such
    as 125 % a logical rectangle 10 pixels wide is 12.5 physical pixels, the
    copied picture comes out a fraction of a pixel too small, and the edge of
    the rectangle that the toolkit cleared stays visible as a light line.
    So the rectangle is widened to a grid of logical pixels that are whole
    physical pixels as well (4 logical = 5 physical pixels at 125 %, 2 = 3
    at 150 %); at a scaling with no such grid of at most 8 pixels, all of
    the canvas is repainted.
    """
    figure = canvas.figure
    ratio = pixel_ratio(canvas)
    grid = next((n for n in range(1, 9) if abs(n * ratio - round(n * ratio)) < 1e-6), None)
    whole = figure.bbox
    if box is None or grid is None:
        canvas.blit(whole)
        return
    # In logical pixels, from the top left, as the toolkit counts.
    width, height = round(whole.width / ratio), round(whole.height / ratio)
    left = max(0, int(box.x0 / ratio) // grid * grid)
    top = max(0, int(height - box.y1 / ratio) // grid * grid)
    right = min(width, -(-int(box.x1 / ratio + 1) // grid) * grid)
    bottom = min(height, -(-int(height - box.y0 / ratio + 1) // grid) * grid)
    if right <= left or bottom <= top:
        return
    # Back to display pixels for Matplotlib, which turns them into logical
    # pixels by truncating: a hundredth of a pixel more keeps them whole.
    from matplotlib.transforms import Bbox
    canvas.blit(Bbox.from_bounds(left * ratio + 0.01, (height - bottom) * ratio + 0.01,
                                 (right - left) * ratio + 0.01, (bottom - top) * ratio + 0.01))


class View(object):
    """Abstract main window.  One instance per application.

    A view is created by :meth:`Backend.create_view` and receives the
    controller, whose public methods it calls in response to user actions:

    ==========================  ===========================================
    user action                 controller method
    ==========================  ===========================================
    "..." button, Ctrl+O        ``open_dialog()`` (the button is at the right
                                end of the path of the image)
    file dropped on the window  ``open_image(path)``
    "Auto contrast", Ctrl+B     ``set_auto_contrast(bool)``
    "Physical unit", Ctrl+U     ``set_physical_unit(bool)``
    "Full viewport", Ctrl+A     ``reset_roi()`` (the image panel calls it for a
                                middle click on the image as well)
    "Copy region", Ctrl+C       ``copy_region()`` (enabled while an image is
                                shown)
    "Calibrate...", Ctrl+L      ``calibrate_dialog()`` (enabled while an image
                                is shown)
    double click on the image   handled by the image panel (zoom in and out)
    "Analyze" button            ``analyze()``
    result menu "Fitting"       ``set_weighting(int)`` (also Ctrl+0 ... Ctrl+3);
                                below a separator ``set_fit_model(str)``
    result menu "Scale"         ``set_profile_scale(str)``; its last entry,
                                the option "Physical unit", calls
                                ``set_result_physical_unit(bool)``
    result menu "Theme"         ``set_result_scheme(str)`` for "Dark" and
                                "Light"; ``set_colormap(str)``;
                                ``choose_colormap()``
                                for "Other..."; ``choose_fit_color()`` for
                                "Fitted line..."
    result menu "Processing"    the options "High-pass filter", "Spectral
                                subtraction" and "Show processed":
                                ``set_flat_field(bool)``,
                                ``set_spectral_subtraction(bool)``,
                                ``set_show_processed(bool)``
    result menu "Graph"         the options "Show grid", "Show legend" and
                                "Full range": ``set_show_grid(bool)``,
                                ``set_show_legend(bool)``,
                                ``set_full_range(bool)``; "Font...":
                                ``choose_font()``; "Save 2D..." and
                                "Save 1D...": ``save_plot("spectrum")``
                                and ``save_plot("profile")``
    ==========================  ===========================================

    The entries of the three menus are :data:`WEIGHTING_CHOICES`,
    :data:`SCALE_CHOICES`, :data:`SCHEME_CHOICES` and
    :data:`COLORMAP_CHOICES`; all other texts are
    in :data:`LABELS`.
    """

    # -- window ------------------------------------------------------------
    def show(self):
        """Make the main window visible."""
        raise NotImplementedError

    def close(self):
        """Close all windows of the application."""
        raise NotImplementedError

    def set_title(self, text):
        """Set the title of the main window."""
        raise NotImplementedError

    def set_path(self, path):
        """Show the full path of the image file in the read-only field at the
        beginning of the row of controls (``""``: no image)."""
        raise NotImplementedError

    # -- canvases ----------------------------------------------------------
    def make_image_canvas(self, figure):
        """Embed *figure* (a :class:`matplotlib.figure.Figure`) as the image
        area of the main window and return its canvas.

        The canvas must accept keyboard focus, so that Matplotlib delivers key
        events while the mouse is over it.
        """
        raise NotImplementedError

    def set_cursor(self, shape):
        """Show one of the :data:`CURSORS` over the image canvas."""
        raise NotImplementedError

    def interface_font(self):
        """Family name of the font the toolkit uses for its widgets (e.g.
        ``"Segoe UI"`` on Windows), or ``None`` if unknown.  Texts drawn on
        the image canvas use it, so that they match the rest of the window
        rather than Matplotlib's default (DejaVu Sans)."""
        return None

    def set_busy(self, busy):
        """Show the wait cursor over all windows of the program (*busy*
        True), or their own cursors again (False).  Used while a slow image
        loads, and while a result is computed anew or its figure is built
        (the drawing itself shows the wait cursor too, see
        :meth:`make_result_canvas`)."""
        raise NotImplementedError

    def shift_pressed(self, event):
        """Whether Shift was held during the Matplotlib *event*."""
        return shift_from_event(event)

    def alt_pressed(self, event):
        """Whether Alt was held during the Matplotlib *event* (Alt + left
        drag draws a measuring line, for touchpads without an easy right
        drag)."""
        return alt_from_event(event)

    def ctrl_pressed(self, event):
        """Whether Ctrl was held during the Matplotlib *event* (on releasing
        the button: a new or resized region takes a good size)."""
        return ctrl_from_event(event)

    # -- text --------------------------------------------------------------
    def set_info(self, scale, scalebar, viewport, original):
        """Show four short texts above the image, each after its name in bold,
        in two lines of two halves::

            Scale     pixel size in use and its source | Scalebar  the bar found, and how it compares
            Viewport  size of what is displayed        | Original  size of the file, and its panels
        """
        raise NotImplementedError

    def set_roi_text(self, text):
        """Show size and angle of the region of interest, after a bold
        "Region", in the left half of the read-out line below the image."""
        raise NotImplementedError

    def set_line_text(self, text):
        """Show length and angle of the measuring line, after a bold "Line",
        in the right half of the read-out line."""
        raise NotImplementedError

    def scalebar_room(self):
        """How long the scalebar may be, in logical pixels."""
        raise NotImplementedError

    def set_scalebar(self, text, length=0.0):
        """Show a scalebar *length* logical pixels long, with *text* (what
        it stands for) above it, at the right of the read-out line; none
        if *text* is None."""
        raise NotImplementedError

    def set_status(self, text):
        """Show a hint for what the mouse can do here, or the latest result."""
        raise NotImplementedError

    # -- state of the controls ---------------------------------------------
    def set_image_loaded(self, loaded):
        """Enable or disable the controls that need an image."""
        raise NotImplementedError

    def set_auto_contrast(self, enabled):
        """Reflect the state of the automatic contrast option (without
        notifying the controller)."""
        raise NotImplementedError

    def set_physical_unit(self, checked, available):
        """Reflect the state of the "Physical unit" option (without notifying
        the controller); *available* is False for an uncalibrated image, for
        which only pixels can be shown."""
        raise NotImplementedError

    # -- dialogs -----------------------------------------------------------
    def ask_open_path(self, directory):
        """Let the user choose an image file; return its path or ``""``."""
        raise NotImplementedError

    def show_message(self, title, message, on_result=False, warning=True):
        """Tell the user something in a modal box, which belongs to the
        result window if *on_result* (and that window exists), else to the
        main window: with *warning*, as a warning (a problem), else as
        information."""
        raise NotImplementedError

    def copy_picture(self, picture):
        """Put *picture*, a 2-D array of 8-bit gray levels (row 0 at the
        top), on the clipboard as an image."""
        raise NotImplementedError

    def ask_font(self, families, current):
        """Let the user choose a font family in a modal dialog: a combo box
        with the *families* (*current* selected) into which a name can also
        be typed to find it quickly, a sample of the selected one, and the
        buttons OK (default) and Cancel.  A text that is not one of the names
        is refused with a message.  Only the family is chosen, not size or
        style.  Returns the name, or ``None`` if cancelled."""
        raise NotImplementedError

    def ask_save_path(self, title, suggestion, formats):
        """Let the user choose a file to write.

        Parameters
        ----------
        title : str
            Title of the dialog.
        suggestion : str
            Proposed path (folder and file name).
        formats : list of (str, str)
            The file types on offer as ``(description, extension)``, e.g.
            ``("PNG image, 300 DPI", "png")``; the first is the default.
            Several types may share an extension.

        Returns
        -------
        (str, int)
            The chosen path and the index of the chosen type in *formats*.
            The path has the extension of that type (it is added if the user
            typed none; if the user typed the extension of another type,
            that type counts).  ``("", -1)`` if the dialog was cancelled.
        """
        raise NotImplementedError

    def ask_calibration(self, editor):
        """Show the calibration dialog for *editor* (a
        :class:`gui_calibration.CalibrationEditor`) and wait until it is
        closed.  True if it was accepted.

        The dialog has two Matplotlib canvases and hands them to the editor
        by ``editor.attach(frame_view, bar_view, fields)``: two objects that
        serve as the views of the two image panels (``make_image_canvas``,
        ``set_cursor``, ``shift_pressed``, ``alt_pressed``, ``ctrl_pressed``,
        ``interface_font``), and one with
        ``set_text(name, text)`` for the text boxes named in
        :data:`gui_calibration.FIELDS` and for ``"metadata"``, a read-only
        box below them (after a separator line); ``set_sources(entries,
        index)`` for a drop-down list of pixel sizes (its texts, and the one
        to show as chosen, -1 for none); ``set_info(items)`` for a few lines
        about the crop and the pixel size (``(title, text)`` pairs, one per
        line, the title in bold), ``set_message(text)`` for a line of
        feedback, and ``set_crop(checked)`` for a check box
        ``LABELS["crop"]`` beside the Auto button (whether OK crops the
        image; the user's clicks go to ``editor.crop_changed(checked)``).

        Text boxes take numbers only, with a decimal point; what the user
        types is passed on by ``editor.field_edited(name, text)``, an entry
        chosen from the list by ``editor.source_chosen(index)``.  Buttons:
        ``LABELS["auto"]`` (``editor.auto()``), ``LABELS["ok"]`` (the only
        default button; accepted only if ``editor.check()`` returns
        ``None``, else that text is shown) and ``LABELS["cancel"]`` (Esc; also
        closing the window: if ``editor.leave_question()`` returns ``(text,
        warning)``, that is asked first, Yes / No, and No stays; a warning
        with No as the default, else as information with Yes).  The two canvases must not take the keyboard
        focus (it stays in the text box it is in, and OK the default); Esc
        first ends a gesture in them (``editor.cancel_gesture()``).
        Labels: ``LABELS["bar_px"]``, ``LABELS["bar_nm"]``,
        ``LABELS["pixel_size"]``, ``LABELS["metadata"]`` and, for the list,
        ``LABELS["use_source"]``.
        """
        raise NotImplementedError

    def ask_colormap(self, names, current, colors):
        """Let the user choose a colour map in a modal dialog.

        The dialog has a list of *names* on the left (``None`` in the list is
        a separator, shown as ``---``; choosing it means the first name, the
        default) with *current* selected, a colour bar of the selected colour
        map on the right, and the buttons OK (the default button) and Cancel
        (also Esc).

        Parameters
        ----------
        names : list of (str or None)
        current : str
        colors : callable
            ``colors(name)`` returns the colours of a colour map from its low
            to its high end as an array of shape (n, 3), uint8.

        Returns
        -------
        str or None
            The chosen name; ``None`` if the dialog was cancelled.
        """
        raise NotImplementedError

    def ask_color(self, title, current, tip):
        """Let the user choose a colour (without transparency) in a modal
        dialog that also shows the text *tip*.

        Parameters
        ----------
        title : str
        current : str
            ``"#rrggbb"``.
        tip : str

        Returns
        -------
        str or None
            ``"#rrggbb"``; ``None`` if the dialog was cancelled.
        """
        raise NotImplementedError

    # -- result ------------------------------------------------------------
    def make_result_canvas(self, figure):
        """Create the result window (hidden) with *figure* embedded in it,
        Matplotlib's navigation toolbar, room for text, and the three
        menus "Fitting", "Scale" and "Theme"; return the canvas.

        The result window is a window of its own, not one that floats above
        the main window: the user goes back and forth between selecting a
        region and looking at the result.

        Drawing the result figure is slow.  The canvas should therefore not
        redraw it while the window is being resized, but show the last
        picture (scaled to fit, proportions kept) and redraw once the size has
        settled.  While it draws the figure, it shows the wait cursor over all
        windows of the program.

        Called once, before the first result is shown.  The controller redraws
        the same figure for every later analysis.
        """
        raise NotImplementedError

    def show_result(self, title, headline, lines, front=True):
        """Show (or bring to the front) the result window after its figure
        has been redrawn: *title* is the window's, *headline* a line of its
        own, and *lines* the lines below it, each a list of ``(title, text)``
        parts ("Region:", "Result:", "Note:"), shown with a wide gap between
        them and their titles in bold.  The window has a minimum size, below
        which the plots could not be read.  Not *front*: the window is
        updated where it is (a change made in the main window)."""
        raise NotImplementedError

    def show_result_window(self, title=None):
        """Show the result window (made by :meth:`make_result_canvas`) and
        bring it to the front, as it is: before a result has been drawn into
        it, while the next one is being computed, or with the result of the
        region it shows already.  It gets the focus, and a minimized window
        is restored (also by :meth:`show_result`).  *title* replaces the window's title if given."""
        raise NotImplementedError

    def set_result_note(self, title, text=None):
        """Show a note over the plots of the result window, in the middle,
        in the font of the figure: *title* in bold and below it *text* (or
        nothing) in a smaller size; a *title* of ``None`` removes it.  It
        stays through redraws until it is replaced.  (While the window is
        being resized and the plots wait to be redrawn, the canvas shows
        "Pending redraw..." instead, by itself.)  May be called before the
        result window exists, in which case nothing happens."""
        raise NotImplementedError

    def set_result_hint(self, text):
        """Show *text* (what a click or the wheel would do where the pointer
        is) instead of the coordinates of the pointer in the toolbar of the
        result window, until it is replaced; ``None`` brings the coordinates
        back.  A toolkit without such a line may leave this out."""

    def set_result_options(self, weighting, scale, colormap, physical_unit=True,
                           physical_available=True, scheme=None, model=None):
        """Mark the current choices in the menus of the result window (without
        notifying the controller).  A *colormap* that is not among
        :data:`COLORMAP_CHOICES` marks "Other...".  *scheme* is one of
        :data:`SCHEME_CHOICES` and *model* one of :data:`MODEL_CHOICES`
        (``None``: leave the mark as it is).  *physical_unit* is the
        state of the option "Physical unit" at the end of the "Scale" menu;
        it is disabled if not *physical_available* (uncalibrated image).
        May be called before the result window exists, in which case nothing
        happens."""
        raise NotImplementedError

    def set_processing_options(self, filtered, subtracted, processed_shown=True):
        """Check or uncheck the options "High-pass filter", "Spectral
        subtraction" and "Show processed" of the "Processing" menu of the
        result window (without notifying the controller).  "Show processed"
        is disabled and unchecked while neither correction is on (nothing
        is processed), like "Show legend" without a fit; enabled again, it
        is checked as *processed_shown* says.  May be called before the
        result window exists, in which case nothing happens."""
        raise NotImplementedError

    def set_graph_options(self, grid, legend, full_range=False, fit=True):
        """Mark the options "Show grid", "Show legend" and "Full range" of the "Graph" menu
        of the result window (without notifying the controller).  Without
        a *fit* (the result on display has none) the figure is always
        drawn whole and without legends, whatever the options say: "Full
        range" is then shown checked and "Show legend" unchecked, both
        disabled, and so is "Fitted line..." of the "Theme" menu.  May be
        called before the result window exists, in which case nothing
        happens."""
        raise NotImplementedError

    # -- testing hook ------------------------------------------------------
    def snapshot(self, path):
        """Save pictures of the windows for inspection without a screen.

        Writes the main window to *path* and, if a result is shown, the result
        window next to it with ``_result`` appended to the file name.  Returns
        the list of files written.
        """
        raise NotImplementedError


class Backend(object):
    """Abstract GUI toolkit: application object, event loop and timers."""

    #: Short name used on the command line (``--gui qt``).
    name = None

    def create_view(self, controller):
        """Build the main window (not yet shown) and return the :class:`View`."""
        raise NotImplementedError

    def run(self):
        """Enter the event loop; return the exit code when it ends."""
        raise NotImplementedError

    def call_later(self, milliseconds, function):
        """Call *function* once, from the event loop, after a delay."""
        raise NotImplementedError

    def process_events(self, user_input=True):
        """Handle pending events now (used before taking a snapshot).

        With *user_input* False, mouse and keyboard input stays queued and
        only the rest is handled (painting, timers): the windows are kept up
        to date while the program is busy, without the user starting
        anything in the meantime.
        """
        raise NotImplementedError

    def dark_mode(self):
        """Whether the program's windows are drawn dark (the toolkit's
        color scheme, which normally follows the system's, or the UI mode
        set with :meth:`set_ui_mode`).  False if the toolkit cannot tell."""
        return False

    def set_ui_mode(self, mode):
        """Draw the windows ``"light"`` or ``"dark"`` whatever the system
        uses; ``None`` leaves it to the toolkit (which follows the system).
        Called before the controller is created, with the mode the backend
        was created for (see :func:`load_backend`).

        Returns ``None`` if done (always for ``None``), else why not, a short
        phrase for a remark ("not possible with the windowsvista style").
        A toolkit that cannot does nothing."""
        return None if mode is None else "not supported with this toolkit"

    def double_click_interval(self):
        """Longest time between the two clicks of a double click, in
        milliseconds, as the system is set up (500 if the toolkit cannot
        tell)."""
        return 500

    def quit(self):
        """Leave the event loop."""
        raise NotImplementedError


#: Known backends: name -> (module, class).  The module is imported only when
#: the backend is requested, so an absent toolkit costs nothing.
BACKENDS = {
    "qt": ("gui_qt", "QtBackend"),
}

#: Order in which ``--gui auto`` tries the backends.
AUTO_ORDER = ("qt",)


def load_backend(name="auto", arguments=(), ui_mode=None):
    """Create a GUI backend.

    Parameters
    ----------
    name : str
        A key of :data:`BACKENDS`, or ``"auto"`` for the first one that works.
    arguments : sequence of str
        Command-line arguments handed to the toolkit.  WARNING: no
        ``-style`` or ``-platform`` for Qt: the program reads those choices
        from ``QT_STYLE_OVERRIDE`` and ``QT_QPA_PLATFORM`` only, and adds
        platform options of its own (see ``QtBinding.dark_mode_arguments``).
    ui_mode : str or None
        ``"light"``, ``"dark"`` or None (the system's): what some toolkits
        must know when they start; :meth:`Backend.set_ui_mode` applies it.

    Returns
    -------
    Backend

    Raises
    ------
    BackendUnavailable
        If the toolkit (or all of them, for ``"auto"``) cannot be loaded.
    """
    if name != "auto" and name not in BACKENDS:
        raise BackendUnavailable("Unknown GUI %r; choose one of: auto, %s."
                                 % (name, ", ".join(sorted(BACKENDS))))
    problems = []
    for candidate in (AUTO_ORDER if name == "auto" else (name,)):
        module_name, class_name = BACKENDS[candidate]
        try:
            backend_class = getattr(import_module(module_name), class_name)
            return backend_class(arguments, ui_mode)
        except (ImportError, BackendUnavailable) as error:
            problems.append("%s: %s" % (candidate, error))
    raise BackendUnavailable("Could not start a graphical interface.\n" + "\n".join(problems))
