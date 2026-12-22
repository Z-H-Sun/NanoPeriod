# NanoPeriod

Measures the characteristic spacing of periodic or quasi-periodic patterns in
SEM micrographs (Zeiss SmartSEM TIFFs in particular) from their Fourier
transform.

Open an image, optionally drag a region, click **Analyze**. The program

1. reads the **pixel size** from the Zeiss metadata, or else from the scale
   bar in the annotation panel, or else takes it from you (`--pixel-size`);
2. finds and **removes the annotation panel** and shows the micrograph in
   gray levels, optionally with automatic brightness and contrast;
3. lets you select a **region of interest**, which may be rotated;
4. Fourier-transforms the region, averages the power spectrum azimuthally,
   fits a **Gaussian or Hosemann's paracrystal model to the primary peak**
   and reports the spacing and its standard deviation, with the 2-D spectrum and the fitted 1-D profile side
   by side in physical units.

## Install and run

```
python -m pip install -r requirements.txt
python -m pip install PyQt6            # or PySide6 / PyQt5 / PySide2

python src/NanoPeriod.py                   # start the program
python src/NanoPeriod.py image.tif         # ... with an image
python src/NanoPeriod.py --no-gui a.tif b.tif          # no window: print the results
python src/NanoPeriod.py --no-gui a.tif --figure a.png # ... and save the figure
python src/NanoPeriod.py --no-gui *.tif --save-1d "out/%s.csv"   # a table for each image
python src/NanoPeriod.py --help
```

Python 3.6 or later; NumPy (1.13+), SciPy (1.1+), Matplotlib (3.1+) and Pillow.

<details>
<summary>Which SciPy version is more performant</summary>

The analysis spends most of its time in Fourier transforms, and how fast they
are depends on SciPy (with an old SciPy, also on NumPy):

* SciPy 1.18 or later is preferred: its transforms (from the ducc library)
  are about three times as fast as those of earlier versions on one processor
  core. They may not get faster with more cores, though: in a test on
  Windows, asking for several cores changed nothing (likely a bug in SciPy).
  Even so, they take about as long as those of an older SciPy on all cores,
  and use far less of the computer (one core instead of all).
* SciPy 1.4 to 1.17: the transforms use all processor cores, which makes them
  several times faster than on one. They use pocketfft, which is faster than
  the FFTPACK of earlier versions (much faster for a width or height with a
  large prime factor).
* Older SciPy: one core, in double precision, with the Fourier transforms
  taken from NumPy and the cosine transforms of the high-pass filter from
  SciPy's own FFTPACK. The program says so at its start. For a region at most
  about 10 spacings across whose width or height has a large prime factor,
  the high-pass filter can then take many seconds; so can every transform if
  NumPy is older than 1.17, which uses the equally slow fftpack_lite.

</details>

## Using the window

| Action | Effect |
|---|---|
| **...** at the right end of the path (Ctrl+O), or drop a file | load an image; the whole micrograph is selected |
| drag on the image | draw a new upright region |
| ... holding Shift | constrain it to a square |
| drag a corner handle | resize (the opposite corner stays put) |
| ... holding Shift | constrain it to a square |
| drag the handle in the middle of a side | move that side (the opposite side stays put) |
| Shift + drag the handle in the middle of a side | rotate about the center |
| drag the outline elsewhere | move the region (it stays within the view) |
| Ctrl held on releasing the button after drawing or resizing the region | snap it to a size that is quick to analyze (see below) |
| drag with the right button, or Alt + drag (easier on a touchpad) | draw a measuring line (replaces the old one); its length and angle appear below the image |
| ... holding Shift | keep the line horizontal or vertical |
| drag an end of the line (either button) | move that end |
| drag the line elsewhere (either button) | move the whole line (it stays within the view) |
| double-click the line (either button) | remove it |
| double-click the outline of the region (either button) | zoom in: show the region alone, upright, as large as the window allows |
| double-click anywhere else (either button) | show the whole micrograph again (the former view stays selected) |
| mouse wheel | zoom in or out by 10% per notch around the pointer, between the whole micrograph and 8 pixels; the view never leaves the micrograph, and the region is kept as far as it lies in the new view |
| Esc while dragging | cancel |
| **Full viewport** (Ctrl+A), or a middle click on the image | select everything that is displayed again |
| **Copy region** (Ctrl+C) | copy the region to the clipboard as an 8-bit gray image (see below) |
| **Calibrate...** (Ctrl+L) | check or change where the annotation panel is cut off and the pixel size (see below) |
| **Auto contrast** (Ctrl+B) | automatic brightness/contrast (display only); on by default |
| **Physical unit** (Ctrl+U) | show sizes in nm, µm or mm (whichever fits, three significant digits) instead of pixels; on at first, kept for the next images, and unchecked (disabled) while the image has no pixel size. Off, no image opens the calibration dialog by itself |
| **Analyze** (Ctrl+Enter) | analyze the region; the result window opens at once, empty, with "Pending analysis..." over it until the result is drawn, and the region gets a blue frame without handles until the region or the image changes, with the region as the analysis corrected it (flat field, spectral subtraction) in gray over the image inside it (Show processed in the Processing menu; not if neither correction is on); the status line names the model, the curve and the peak fitted and the corrections applied (e.g., "Gaussian fit to kI(k) at the primary peak, with spectral subtraction applied"). While the result no longer belongs to the selected region or the image, the status line says what changed instead, as the note over the result window does (and, when a correction is switched meanwhile with Show processed on, to analyze again to reapply the processing). A message of the status line stays 10 seconds whatever the pointer does; after that, moving the pointer over the image brings back the hint for what is under it. On the region analyzed last (and the same image and pixel size), nothing is computed again: the result window comes to the front, with the focus, restored if it was minimized |

The region and the line are drawn as thin dashed lines, alternately black and
white; they turn bold orange and show their handles when the pointer is close
enough to grab them (not while dragging). Below the image, the size and angle
of the region and the length and angle of the line are shown side by side,
and the line under them says what the mouse can do at its current position,
and while dragging what the keys do in that drag (Shift, Ctrl, Esc).
At the right, under Analyze, a scalebar for the image as shown: the longest
1, 2, 3, 4 or 5 times a power of ten that fits, in the largest unit in which
that is at least 1 (in pixels with Physical unit off or without a pixel
size, as the other sizes). The lines above and below the image never wrap: a line
too long for the window is cut short with "...", and its tooltip shows all
of it.

Both angles lie between -180° and 180° and refer to the white handle: the
angle of the region tells how far its top side (white handle in the middle)
has been turned, **clockwise** positive; the angle of the line is its
direction from the start (white handle) to the end, **counter-clockwise**
positive from "to the right", as usual for directions.

Above the image: the pixel size in use and where it comes from (**Scale**),
the scale bar that was found and how far it is from that pixel size
(**Scalebar**), the size of what is displayed (**Viewport**) and of the file
(**Original**). The viewport is the whole micrograph (marked "(full image)"),
or the region that was zoomed into; everything works the same in a zoomed
view, including zooming in further. While zoomed in, the top left of the
image shows where the view lies in the whole micrograph, as in ImageJ: the
micrograph as a translucent white rectangle, the view in it in orange (turned
if the view is).

Shift means "square" whenever a corner is dragged, and it is followed live:
pressing it during the drag snaps the region to a square under the pointer,
releasing it gives the free rectangle back. A click without movement never
changes the region.

With Ctrl held as the button goes up, a region just drawn or resized takes
the nearest width and height with no prime factor but 2, 3 and 5 (such as
648, 675, 2700 or 3750), the sizes the analysis transforms fast: about as
fast as a power of two for their size, while one with a large prime factor
(2762 = 2 × 1381) takes several times as long. Only the dragged sides move,
by at most 3.3% of the size above 1024 pixels (5.6% above 256, 6.2% below),
and the region stays inside the image. The drag itself follows the pointer
as always. (On macOS, press Ctrl only once the drag has begun: Ctrl with
the button going down is a right click there, which draws a measuring
line.)

The region always stays inside the image: resizing stops at the border, and a
region that is turned shrinks just enough to fit. A rotated region is
resampled into an upright image before the Fourier transform.

**Copy region** puts the region on the clipboard as an 8-bit gray image with
one pixel for each pixel of the micrograph, upright as the analysis sees it:
its top side (white handle) is the top row, also for a region turned by a
quarter turn, and a freely turned one is resampled as for the analysis. It is
the region as the analysis corrected it while that is shown over the image
(Show processed), else the region as it is, in the levels of the file (not
those of Auto contrast). A box then tells its size, the pixel size and which
of the two was copied; the pixel size is not part of the image itself.

### Calibration dialog

**Calibrate...** shows the whole image on the left and the scale bar region,
enlarged, on the right, with three boxes: the length of the scale bar in
pixels, what its label says in nm, and the pixel size that follows in nm/px.
It begins with what was detected (or what was set last). Without a panel
there is no region at first, and nothing is cut off.

| Where | Action | Effect |
|---|---|---|
| left, in the margin around the image | click or drag | put the **border line** between micrograph and panel there: a horizontal line from the left and right margins, a vertical one from the top and bottom margins. Two small triangles in the margin show where it is; a red mark along the margin shows the side that is cut off. A line moved into the scale bar region cuts the region down, to nothing if it goes past it (the enlarged view then asks for a new region). |
| left, on the image | drag, and drag the handles or the outline | the **scale bar region**, as in the main window, but upright only and without Shift for a square; it stays on the side of the border line where it was begun. That side is the panel; the other side is the micrograph. |
| right | drag with either button | **mark the scale bar** with a line, always horizontal or vertical, its ends on half pixels; its length goes into the first box. Its ends and the line itself can be dragged, a double click removes it. |
| either picture | mouse wheel; double click | zoom in or out, and show everything again. On the left the zoom is around the border line (at the pointer's place along it), on the right around the middle of the bar line (around the pointer while there is none). Zooming never changes the region or the lines: the border line, the whole region and the whole bar line stay in view, and zooming in stops where they would no longer fit. What is drawn, moved or resized while zoomed stays in view. |
| the boxes | type | numbers only, with a decimal point. A new length (pixels or nm) recomputes the pixel size of the bar; a pixel size typed directly empties the nm box, which no longer fits it. The pixel box shows the length of the marked bar line; a length typed into it removes the line, as they are no longer linked (marking the bar again links them again). |
| **Use pixel size from** | choose | which pixel size OK uses: the metadata's at full precision (Zeiss: the tag preamble), as printed in it ("Image Pixel Size"), or the pixel size box (the scale bar's, or "Entered" for a typed value); each with its difference from the preferred one, the first in the list. Only what the image offers is listed; with nothing listed the image stays uncalibrated. The list starts at the source in use. Typing a pixel size chooses it; marking the bar only updates its entry, for comparing before choosing it. |
| **Crop** (Ctrl+X) | tick or untick | whether OK crops the image in the main window at the border line (ticked at first). Unticked, the whole frame is used, the red marks of what is cut off disappear, and the border line only tells on which side the scale bar region is: for a scale bar drawn over the micrograph itself, as in figures of publications, put the border line beyond the bar (on the side of the bar and its label), untick Crop, select **the scale bar only** and click **Auto**. |
| **Auto** (F5) | | show both pictures whole again, put the border line where it was detected (if a panel was detected; else it stays where it is) and look for the scale bar inside the region; its label may be anywhere on the side that is cut off, also a part of a longer line of text ("4.2 mm" in "WD = 4.2 mm"), and the region becomes the box around the bar and its label. In a region the user selected, a bar drawn over the micrograph is found too, of any color, light or dark, with or without end ticks (see [How it works](#how-it-works)). **For a bar drawn over the micrograph, select the scale bar only, not its label:** the whole bar, end ticks included, with little around it. The label is found by itself near the bar on the side that is cut off; a region that also holds the label (and the micrograph between) gives the search more to go wrong on and is less accurate. In the enlarged region, Auto outlines what it read: the label in a red box, the bar in a blue one (each with a dark edge, a pixel outside what it encloses), until the mouse moves over it again. What Auto found, or not, shows in place of the tip under the enlarged region until the mouse moves over it again (also turned or mirrored, see [How it works](#how-it-works)) |
| **OK** (Enter), **Cancel** (Esc) | | use the crop and the pixel size, or leave everything as it was. Neither changes a pixel: the view, the selected region and the measuring line stay where they are on the frame (cut down to a new crop if they reach beyond it; a view that does not fit shows the whole micrograph), and the result of this image stays, in the new pixel size, without a new analysis; the result window says "Region changed" only if the selected region was cut down |

Below the boxes, **Metadata** shows the pixel size the file states (read-only),
and below the list the dialog says what the crop and the pixel size will be,
with the notes on them (the scale bar compared with the pixel size, and what
the metadata has to say).

A pixel size that is still the detected one, or one the metadata states,
keeps that source. In the pixel size box, one typed in counts as the user's;
one that follows from the marked bar (its label over the line's length, also
while the bar is being marked) as from the scale bar, again as soon as the
bar is marked anew or a label length typed with the line in place. One that
follows from a length typed into the pixel box (which removes the line), or
that is left after the line was removed, counts as the user's. A new crop keeps the view, the selected region and the
line where they are on the frame, as far as they lie in the new micrograph (see
**OK** above).

What OK left is remembered. **Calibrate...** opens the dialog again as it
was left for this image (border line, Crop, region and bar). When a later
image has no pixel size (no metadata, and no panel or no scale bar that can be
found), the dialog opens by itself as the image is loaded (not while **Physical
unit** of the main window is off; an image whose metadata gives the pixel size
does not need it, panel or not), beginning with the remembered border line and
Crop or the remembered scale bar and pixel size for what is missing. Cancel keeps what was detected; in a dialog
that opened by itself it asks first: with a warning when it began with what
was remembered (**Calibrate...** begins with what is in use, so that would be
lost for this image), else, if the image has no pixel size, whether to go on
in pixel units.

The later image may be of another size. The border line keeps its distance
from the nearer edge of the frame, the region its distances from the nearer
sides of the panel (the side that is cut off), and the bar line its distances
from the nearer sides of the region. All of these are scaled by the ratio of
the sizes across the border line (of the panels; of the frames for the line
itself). A region that no longer fits is cut to the panel (no region if less
than 4 pixels remain), and a bar line that no longer fits in the region is
dropped. The pixel length follows the line (empty if it was dropped), the nm
box is kept, the pixel size follows from the two, and the choice in **Use
pixel size from** stays.

The result window shows the 2-D power spectrum (left) and its azimuthal
average over the spatial frequency `k = 1/d` (right). The choices made in its
menus are kept for the following analyses. The keyboard shortcuts of a window
(Ctrl+... and F5) work while that window is active; Ctrl is the Control key on
macOS too, not Command. (Buttons, options and menu entries
have an underlined letter that works together with Alt; not on macOS, whose
menus have no such letters.)

| Menu | Choices | Effect |
|---|---|---|
| **Processing** | High-pass filter (Ctrl+B; an option, off by default) | flat-field the region before the FFT: subtract a Gaussian blur of twice the spacing that a first pass found, which removes the rise towards zero frequency; peaks below half the first pass's frequency, which the filter makes of that rise, are ignored, and the fit starts at a quarter of it at the lowest. It also removes real slow variations (film thickness, domain density) |
| | **Spectral subtraction** (Ctrl+R; an option, on by default) | subtract the noise floor (white detector noise, measured above 0.4 cycles/px) from the profile and the 2D spectrum; switched off, the floor is neither measured nor subtracted. The result says "off" for a correction switched off and "none" (with the reason) for one switched on that could not be applied, here when the spectrum does not level off |
| | **Show processed** (F2; an option, on by default, below a separator) | show the processed image within the analyzed region in the main window; disabled and unchecked while neither correction above is on, checked again as it was set when one is |
| **Fitting** | Averaged (Ctrl+0), **2D Lorentz** (Ctrl+1), Kratky (Ctrl+2), 2D Porod (Ctrl+3) | the weighting: the curve that is plotted on the right and fitted with the Gaussian, I(k), kI(k), k²I(k) or k³I(k); the fit is redone, so spacing and SD change (the peak that is measured and the fit window do not). Averaged is the mean power for each \|k\| as measured; low frequencies weigh most, which may make L₀ too large. 2D Lorentz weighs each ring by its circumference, which gives the power per unit of k; it suits line- and dot-like patterns. Kratky is the Lorentz correction of 3D scattering, with no geometric justification for 2D. 2D Porod is Porod's law in two dimensions: sharp domain boundaries make the power of a 2D image fall off as k⁻³, so k³I(k) levels off at high frequencies. |
| | **Gaussian fit**, Paracrystal model (below a separator; Ctrl+G: the other one, shown beside it) | the model fitted to the peak. The Gaussian on a straight background gives L₀ = 1/k₀ and SD = σ/k₀²; the SD will likely underestimate the real spread of spacings. Hosemann's paracrystal model has randomly varying spacings between neighbors, drawn independently from a Gaussian distribution of mean L₀ and standard deviation SD; it gives both directly (with k₀ = 1/L₀ and σ = SD/L₀² for the plots), but its results will be inaccurate if the pattern is short-range-ordered, as bends and grain boundaries broaden the peak as well. It is fitted in the same window as the Gaussian, to A·(kL₀)^−β·S(k) + b, whose background A·(kL₀)^−β + b (the dashed line) is the decay there would be without the peak: the power law stands for the profile of a single line and the blur, and its power β takes up the weighting, so that on a well-ordered pattern L₀ and SD change by about 1% between I(k) and k³I(k) (more on a broad peak) |
| **Scale** | Log-log, **Log-linear**, Linear-linear | axes of the right plot (power – frequency); display only. Ctrl+L switches to the next one (after Linear-linear: Log-log); the menu shows it beside that entry |
| | **Physical unit** (Ctrl+U; an option, on by default) | results in nm (or µm, mm) or in pixels, like the checkbox of the main window does for the sizes there |
| **Theme** | Light, Dark (Ctrl+T: the other one, shown beside it) | the color scheme of the plots only (background, texts, axes, grid, the measured profile, and the colors of the four presets below); the windows keep theirs. It starts as the program's own: dark when the system is in dark mode, else light |
| | **Default**, Grayscale, Viridis, Inferno, Other... (Ctrl+M: the next one, shown beside it; after Inferno it opens Other..., and after another color map comes Default) | colors of the left plot and its color bar; display only. The four presets follow the scheme: much power is dark in Light and bright in Dark, so that the weak background, most of the picture, stays close to the background of the plot (in Light they are the reversed color maps, e.g. `viridis_r`; in Dark the plain ones, e.g. `viridis`; Default is the blue ramp `default` in Light and `default_dark`, which rises from the dark background to light blue, in Dark). "Other..." opens a list of all color maps as they are, with a color bar of the selected one (the `---` line stands for Default): Matplotlib's (`viridis`, `gray_r`, ...) and the two blue ramps `default` and `default_dark`, which stay the same in both schemes |
| | Fitted line... (Ctrl+I) | the color of everything the fit drew (orange by default): the circle in the left plot; the fitted peak, its background, the line at k₀ and its band in the right plot |
| **Graph** | **Show grid** (F3), **Show legend** (F4) (options, on by default) | grid lines of the right plot; the legends of both plots. Without the legends a hidden line cannot be brought back (see below), which a message says when they are switched off |
| | Full range (Ctrl+A; an option, off by default) | show the whole 2D spectrum in the left plot, in the same colors, and the whole profile in the right plot (all frequencies up to the Nyquist limit, the whole range of the curve) instead of the neighborhood of the peak |
| | Font... (Ctrl+F) | choose the font family of all text in both plots (sizes and styles stay as they are). A sample above the box shows the named family, or the name under the mouse while a list is open; the lists always drop down, as far as the screen allows |
| | Save 2D... (Ctrl+D), Save 1D... (Ctrl+S) | save the numbers or a picture of the left or the right plot (see below) |

Both Save entries offer the numbers first, then the plot as a picture.
The numbers:

- **Save 2D...**: the whole 2D power spectrum, however much of it is shown,
  as an uncompressed NumPy archive (`.npz`, read back with `numpy.load`):

  | Key | Content |
  |---|---|
  | `power` | the spectrum as analyzed: linear power in float32 (arbitrary units) of the flat-fielded, Hann-windowed region, unweighted, less the noise floor (so that many pixels of noise are below zero), shape (h, w) for a region of h × w pixels, zero frequency at `[h // 2, w // 2]` |
  | `k_extent` | `(kx_min, kx_max, ky_min, ky_max)` of `power` in cycles per pixel: the outer edges of the outer cells, so that with `imshow(..., origin="lower", extent=...)` each value sits at its frequency (row 0 is the most negative k_y) |
  | `pixel_size`, `length_unit` | the pixel size in the unit the result is given in (`"nm"`, `"um"`, `"mm"`, ...), so that `k_extent / pixel_size` is in 1/`length_unit`; for an uncalibrated image `1.0` and `"px"` |
  | `k0`, `sigma` | the fitted k₀ and standard deviation σ, cycles per pixel: of the Gaussian, or 1/L₀ and SD/L₀² of the paracrystal model |
  | `is_primary` | whether the peak fitted is the primary one (False for a peak selected in place of it) |
  | `fit_model` | the model fitted: `"gaussian"` or `"paracrystal"` |
  | `fitted_to` | the curve of the fit: `"I(k)"`, `"kI(k)"`, `"k^2I(k)"` or `"k^3I(k)"` |
  | `flat_field_sigma` | standard deviation in pixels of the blur subtracted from the region before the FFT (NaN if none was) |
  | `noise_floor` | the noise floor subtracted from the profile, in the units of `power` (NaN if none was) |

  To plot it in 1/`length_unit` (`extent=d["k_extent"]` alone plots it in
  1/px):

  ```python
  import numpy as np
  import matplotlib.pyplot as plt

  d = np.load("image_spectrum.npz")
  plt.imshow(np.log(d["power"] + np.finfo(np.float32).eps), origin="lower",
             extent=d["k_extent"] / d["pixel_size"])
  plt.gca().invert_yaxis()            # k_y downward, as in NanoPeriod
  plt.show()
  ```

  (The small `eps` keeps the logarithm finite where the power is zero.
  Without the last but one line, k_y grows upward: the same spectrum,
  mirrored top to bottom.)
- **Save 1D...**: the azimuthal profile with the fit as a table,
  comma-separated (`.csv`) or tab-separated (`.tsv`): k, spacing 1/k, I(k)
  less the noise floor, the weighted curve if one was fitted, the number of pixels per ring, fit
  and its background inside the fit window, in the unit shown. Lines starting with
  `#` at the top describe the result (the image with its full path, the
  region, the flat field and the spectral subtraction, the fit: the model and
  its background as formulas, then the results and the parameters, in the
  same order for both models). They hold no commas (but in the path), so
  that a spreadsheet keeps each line in one cell.

The picture is the plot alone, as it is shown: a PNG image with a
transparent background at 300 or 96 DPI, or an SVG drawing with editable
text or with the text converted to outlines.

For a publication-style figure (a paper, a poster, slides on white), choose
Theme > Light before saving: the texts and axes are then dark and read on a
white page. In Dark they are light and would all but vanish there, since the
background is transparent either way. Use a preset (Default, Grayscale,
Viridis, Inferno) so that the spectrum is dark where the power is high, or
pick an exact color map with Other... if the journal asks for one. A figure
saved with `--no-gui --figure` is light unless `--plot-mode dark` is given.

If no peak stands out of the spectrum, or the Gaussian cannot be fitted to it,
the result window still opens, with the whole 2D spectrum and the whole
profile but nothing of a fit: no circle, no Gaussian, no legends. The heading
says "no peak found" or "peak not fitted", the text below it (and the status
line of the main window) says why, and peaks that were found are marked in the
profile and named in a note with their spacings. Meanwhile "Full range" is checked and "Show legend" unchecked, both
disabled, and so is Theme > Fitted line...; the next result with a fit has the
options as they were. The plots and the numbers can be saved as usual (the
columns of the fit stay empty). With `--no-gui` such an image counts as
failed, but `--figure` still saves its figure. Only a region too small to
analyze at all gives just a message in the status line.

What the fit drew can be switched off to see the bare data: the dashed
circle in the spectrum, and the fitted peak, its background and the dotted line at
the fitted k₀ (together with its shaded band of one standard deviation)
in the profile. Near one of them the cursor becomes a hand, and a click (left
or right) hides it; a click on its legend entry (written fainter while the part
is hidden) hides it or shows it again. This works with the toolbar's Pan or
Zoom tool switched on as well: a drag then pans or zooms, while a click
without moving hides or shows the part. These are
ordinary Matplotlib lines, so their color, style and width can also be
changed in the toolbar's "Customize" dialog (until the figure is next
redrawn). The circle has a half-transparent white outline, which keeps it
visible on any color map.

The fit is made to the primary peak. Other peaks the search found are marked
in the profile with small gray triangles. Over a triangle the cursor becomes a
hand, and a click fits that peak instead: the Gaussian, the circle, the
heading, the text below the plots and the status line of the main window are
then of that peak, and so is the table saved with Save 1D. The text, the
status line and the table say which peak was fitted, the primary or a
selected one. The primary peak then has a light blue triangle with a dark
outline; a click on it goes back. The plots keep the primary peak in view,
and triangles outside the view are there to be panned in. The choice stays
for the region through another weighting and the Processing menu; the next
analysis starts with the primary peak again.

The mouse wheel over the spectrum or its color bar changes the color range:
turning it away from you narrows the range by 1.1× per notch, around the
middle of the current range, to a quarter of the range first shown at most;
turning it towards you widens it again, at most back to that first range.
Shift+wheel, or scrolling sideways (a tilting wheel, a touchpad), moves the
range up or down by a tenth of its width per notch, only within the first range
(so near one of its ends, widening grows the range away from that end).
Turning the wheel towards you far enough therefore always brings back the
first range. The labels of the color bar keep the same number of decimals all
the while. The range stays while the same spectrum is redrawn (another menu
choice) and is shown as such in Save 2D...; a new analysis starts afresh.

The same choices can be made on the command line. They set the menus of the
result window to begin with, and apply to `--no-gui` with `--figure` as well:

| Option | Menu | Meaning |
|---|---|---|
| `--filter`, `--no-subtraction` | Processing | switch the high-pass filter on; switch the spectral subtraction off |
| `--no-processed` | Processing | do not show the processed image within the analyzed region in the main window ("Show processed" off); with `--no-gui`, `--save-region` saves the region unprocessed |
| `--no-overview` | N/A | do not show where a zoomed view lies in the whole micrograph at the top left of the image in the main window (no effect with `--no-gui`) |
| `--weighting N` | Fitting | fit the peak to k^N I(k), N = 0 to 3, 1 by default |
| `--paracrystal` | Fitting | fit Hosemann's paracrystal model instead of a Gaussian |
| `--peak N` | N/A | fit peak #N, as a click on its marker does: #0 is the primary peak (the default), #1, #2, ... the others in order of frequency; if there is no such peak, the primary one is fitted, and a note says so (with the window: with `--analyze`, in the status line) |
| `--logscale xy\|y\|none` | Scale | which axes of the profile are logarithmic: both, power only (default), none |
| `--pixel` | Scale | results and the sizes in the main window in pixels ("Physical unit" off in both); an image then never opens the calibration dialog by itself |
| `--ui-mode light\|dark` | N/A | light or dark windows, with the Qt 5 or Qt 6 interface only; by default as the system is set up, with Qt 6 also following a change while the program runs (see below) |
| `--plot-mode light\|dark` | Theme | color scheme of the plots; by default as the windows are drawn, following a change of their mode (light with `--no-gui`) |
| `--colormap NAME` | Theme | colors of the spectrum, case-sensitive (see below); default `Default` |
| `--fit-color COLOR` | Theme | color of what the fit draws ("Fitted line..."), anything Matplotlib takes: `#3366cc`, `tab:green`, ... |
| `--no-grid`, `--no-legend` | Graph | no grid lines in the profile; no legends |
| `--full-range` | Graph | the whole spectrum and profile instead of the neighborhood of the peak ("Full range" on) |
| `--font NAME` | Graph | font family of the plots, upper or lower case alike; an unknown name falls back to the default font |

For `--colormap`, a capitalized preset (`Default`, `Grayscale`, `Viridis`,
`Inferno`) follows the plot mode, while any other name is a color map as it
is: `default`, `default_dark` and their reverses `..._r` (the blue ramps of
Default in Light and in Dark), `grayscale` (that is,
`gray`), or any color map of Matplotlib (`viridis`, `plasma`, `inferno_r`,
...). Only the first letter of a preset tells the two apart: `--plot-mode
light --colormap Viridis` is `viridis_r`, while `--colormap viridis` is
`viridis` in either mode. An unknown name falls back to `Default`.

How an image is cut and which region is analyzed can be given too, for
`--no-gui` and the window alike (coordinates in pixels of the file, as an
image viewer such as ImageJ shows them):

| Option | Meaning |
|---|---|
| `--crop SIDE:N` | cut N rows or columns off one side (`top`, `bottom`, `left` or `right`) as the annotation panel, instead of looking for the panel (as the border line of the calibration dialog does) |
| `--no-crop` | keep the whole frame ("Crop" off in the calibration dialog) |
| `--scalebar X,Y,W,H` | look for the scalebar in this rectangle instead of in the panel, e.g. a bar drawn over the image |
| `--roi X,Y,W,H[,ANGLE]` | the region to analyze, turned by ANGLE degrees (clockwise, as the window shows angles) about its center; with the window, the region selected at the start (analyzed with `--analyze`) |

`--no-gui` prints, once, what is fitted and how (e.g. `Fit: Gaussian to kI(k)
for the primary peak; high-pass filter off; spectral subtraction
on`), and then a block for each image, separated by blank lines. All of it is
plain ASCII (`um`, `1/nm`, `sigma`), so it reads the same whatever the
console or a file it is redirected to expects; a character of a file name that
the console cannot show is written as an escape such as `\u00e9`. The table
of `--save-1d` is plain ASCII in the same way. An image that cannot be
analyzed, or a file that cannot be saved, is reported as `FAILED` in its
block; the other images are still analyzed. If anything failed, the exit code
is 1, and a last line on standard error names the images (e.g. `2 of 10 images
failed (a.tif, b.tif); see the messages in the standard output.`), so that it
is seen with the output redirected to a file. With `--no-gui` it can save:

| Option | Saves |
|---|---|
| `--figure FILE` | the whole result figure (`.png`, `.svg`, ...) |
| `--save-1d FILE` | the profile, as Save 1D... does: a table (`.csv`, `.tsv`) or a plot (`.png`, `.svg`) |
| `--save-2d FILE` | the spectrum, as Save 2D... does: all of it with its axes (`.npz`) or a plot (`.png`, `.svg`) |
| `--save-region FILE` | the region analyzed, as Copy region copies it: an 8-bit `.png`, upright, processed if a correction was applied (unless `--no-processed`) |
| `--dpi N` | the resolution of pictures, also of the spectrum inside an SVG file (default 300; 150 for `--figure`) |
| `--svg-outlines` | letters as shapes in SVG files |

With several images, each file name must contain `%s`, which stands for the
name of each image without its extension (`--save-1d "out/%s.csv"`);
otherwise every image would overwrite the file of the one before, and the
program stops at once. A percent sign in a file name is written `%%`.

The UI mode (`--ui-mode`) is a feature of the Qt interface, with Qt 5 or 6:

<details>
<summary>How the windows get their light or dark mode</summary>

* By default the windows follow the system's light or dark mode, as Qt 6
  does, also when the system's mode changes while the program runs. On a
  dark system a style that can only draw light (`windowsvista`, Qt's default on
  Windows 10) is replaced by `fusion`.
* Qt 5 learns the system's mode at the start (it is told to, with the
  platform option `darkmode=2`), and the mode then stays as it was: Qt 5 does
  not repaint everything when the system's mode changes (the buttons kept
  their dark faces). Dark is always `fusion` with the program's own colors
  there, since Qt 5's own leave the text of disabled buttons hard to read.
* `--ui-mode light` keeps everything light, also on a dark system
  (`darkmode=0`). `--ui-mode dark` asks Qt for the dark mode (Qt 6.8 and
  later, title bars included); where Qt cannot be asked, or the style does not
  follow, the windows take the `fusion` style with the program's own dark
  colors, and Windows is asked for dark title bars (Windows 10 1809 and
  later).
* A style chosen with `QT_STYLE_OVERRIDE` is kept. If it cannot draw the mode
  asked for, the option is ignored with a remark; the same if the toolkit has
  no UI modes. A platform chosen with `QT_QPA_PLATFORM` (for
  example `windows:darkmode=1`) is kept as well. (`-style` and `-platform`
  cannot be given on the command line.)
* **Warning:** with Qt 6, `QT_STYLE_OVERRIDE=windowsvista` means light
  windows, whatever the system's mode, `--ui-mode` or `QT_QPA_PLATFORM`
  (`darkmode`): Qt 6 keeps that style light, as it draws its controls with the
  light Windows theme. (Qt 5 does turn it dark with `darkmode=2`, with some
  controls staying light.) For dark windows, leave `QT_STYLE_OVERRIDE` unset,
  or set it to `fusion`.
* What Windows draws itself can stay as it is: when dark is forced on a light
  system, the file and color dialogs follow the Windows setting rather than
  the program.

</details>

## How it works

Each step is documented in detail at the top of its module.

| Step | Module | In short |
|---|---|---|
| Loading | `sem_image.py` | Palette indices are translated through the palette: SmartSEM replaces some entries of the gray ramp by annotation colors, so an index is not a gray level. |
| Pixel size from metadata | `metadata.py` | TIFF tag 34118. `Image Pixel Size` describes the saved picture. `Pixel Size` and the numeric preamble refer to a 1024-pixel-wide frame and are rescaled by 1024 / image width; the preamble then supplies seven significant digits. |
| Annotation panel | `databar.py` | A panel is a band of one gray level (exactly as saved by the instrument, within a few levels after JPEG compression, the noise being measured on the panel itself) with sharp straight edges and text on it, wherever it is and whatever its color. Uniformity is judged over windows of at least three 8 x 8 compression blocks, because compression smooths a quiet micrograph within single blocks; smooth parts of the micrograph are told apart by the edges and by the text, since the scale bar and the information texts always lie on the panel. The largest rectangle avoiding the panels is the micrograph. |
| Scale bar | `scalebar.py` | A line with two end ticks (or a solid bar), drawn in one color (allowing for compression noise), measured between the tick centers; the label is the nearest text cluster. Sharp bars come first; if none is read with confidence, a second pass looks for a soft one: pale (light green, light gray), or blurred by enlarging and damaged by JPEG. Its ink is what differs from the background, in R, G or B, by three times the background's own noise (measured away from the text and its ringing) and at least 20 levels, however dark the text is. Its shape may be ragged in a fifth of its rows, one-pixel holes are closed, most of its line between the ticks must be one color, and the tick centers are the contrast-weighted centers of their columns, so a blurred tick measures the same at any threshold. A solid bar must stand clear at its ends, so the line of a capped bar whose ticks faded is never taken for a shorter bar. On synthetic bars of six colors, enlarged up to 3.3 times and saved at JPEG quality 50, the length comes out within a pixel. **Auto** in the calibration dialog has a third pass, for a bar drawn over the micrograph in a region the user selected: with no background to measure against, it looks for the ink itself. Every pixel is compared with the micrograph around it (its median color within 51 pixels), so that a bar or label standing partly on a dark and partly on a bright part counts the same on both (black glyphs on dark gray are ink there, the dark gray is not). Ink colors are those far from what is around them (at least 40 levels in R, G or B, and four times the micrograph's typical difference, from the quieter quarter of the region, as a region around a bar alone may be mostly bar) and flat (like a neighbor, as a drawn shape is and a micrograph rarely is), up to three of them. The bar is a solid or capped shape of that color (parts a pixel apart taken together if need be, as an anti-aliased column between a tick and the line may fall short), weighed so that anti-aliased and blurred ends count in part; its label is read from glyphs of the same color (or of a paler one, as JPEG smears the color of thin colored strokes), and up to three lines of text near the bar are tried, as a speck of the micrograph may stand nearer than the label. A label is followed along its line however far it reaches beyond the bar (it may be much wider than a short bar, and not centered on it). It finds white, black and colored bars over dark and bright micrographs, also after JPEG; a white bar on a micrograph that itself reaches white all around it is not found. Images turned by 90, 180 or 270 degrees and mirror images are read too, as are bars drawn across a panel on the side of the image and labels turned against their bar: the panel is tried in all four quarter turns, and each label is read in every orientation it may have, mirrored ones included. The reading most similar to the reader's prototypes wins, because mirrored text can pass for other text: "nm" mirrored upside down looks like "µm", and is even read confidently that way, but it is always much less similar than the true reading. The pixels are only rearranged, so the length is measured as exactly as upright. |
| Label reading | `glyphs.py` | A small built-in reader for `<number> <unit>`: a softmax classifier decides, prototype matching verifies, a grammar and a mild round-number prior combine the glyphs. Doubtful readings are flagged, not trusted. |
| Calibration | `calibration.py` | user value > metadata > scale bar > none (pixels); metadata and scale bar are cross-checked. |
| Display | `display.py` | As saved, or a linear stretch between the 0.175% and 99.825% percentiles. |
| Region | `roi.py` | Geometry, hit-testing and the mouse logic, without any GUI code; cubic-spline resampling for rotated regions. |
| Measuring line | `ruler.py` | A line between two points of the micrograph, with its length and angle; mouse logic without any GUI code. |
| Analysis | `spectrum.py` | Optional flat field (a Gaussian blur of twice the spacing, from a first pass, subtracted), Hann window, FFT power, azimuthal average with optional spectral subtraction of the noise floor (median above 0.4 cycles/px; for a turned region allowing for the damping of noise by the resampling), peak search on a smoothed profile, Gaussian + linear background fit (spacing `1/k0`, SD `sigma/k0^2`) or Hosemann's paracrystal model (spacing L0 and SD fitted directly) in the same window. |
| Figure | `plotting.py` | Matplotlib figure, independent of the GUI toolkit. |

## Layout of the code

The program's modules live in `src/`, in one flat folder.

| File or folder | Purpose |
|---|---|
| `src/NanoPeriod.py` | entry point: command line, starts the GUI |
| `sem_image.py`, `metadata.py`, `databar.py`, `scalebar.py`, `glyphs.py`, `_glyph_data.py`, `calibration.py`, `display.py`, `roi.py`, `ruler.py`, `spectrum.py`, `plotting.py`, `geometry.py`, `units.py`, `compat.py` | numerical core, no GUI imports |
| `gui_base.py` | the contract between program logic and a GUI toolkit |
| `gui_controller.py` | what the program does (toolkit-neutral) |
| `gui_image_panel.py` | image display and region editing (pure Matplotlib) |
| `gui_calibration.py` | the calibration dialog: border line, scale bar region and bar line, and what the three boxes and the buttons do (pure Matplotlib) |
| `gui_result_panel.py` | result figure: hiding and showing what the fit drew, the color range under the wheel (pure Matplotlib) |
| `gui_qt.py` | the Qt backend |
| `gui_qt_compat.py` | differences between Qt bindings |
| `gui_win32_compat.py` | what only Windows needs: dark title bars where Qt does not ask for them; round marks for the single-choice menu entries of the windows11 style |
| `tools/build_glyph_data.py` | regenerates `src/_glyph_data.py` (developer tool) |
| `tools/build_cursors.py` | regenerates `src/data/rotate_*.png`, the rotation cursor |
| `tools/build_icons.py` | regenerates `src/data/app_*.png`, the program icon |
| `src/data/` | pre-rendered cursor and icon images |
| `tests/` | pytest suite |

Everything that is drawn is a Matplotlib figure and all mouse handling goes
through Matplotlib events, so a GUI toolkit only supplies the window, the
buttons and the dialogs. Adding Tk means writing a `gui_tk.py` that implements
`gui_base.View` and `gui_base.Backend` and registering it in
`gui_base.BACKENDS`.

`compat.py` and `gui_qt_compat.py` collect all version-dependent code (old
SciPy without `scipy.fft`, Pillow's renamed constants, Qt 4/5/6 differences).
The code avoids syntax newer than Python 3.6.

## Tests

```
python -m pip install pytest pytest-qt
python -m pytest
```

The suite uses synthetic micrographs with known properties and runs Qt
off-screen, so it needs neither sample files nor a display. If the sample
images are present in `artifacts/` (not part of the repository) they are
tested as well. `PYTEST_QT_API=pyside6` runs the GUI tests with another
binding. Two tests start a Python process of their own (`tests/repaint_check.py`)
at 125% and 150% screen scaling, which Qt only takes at its start, and
check that the windows' partial repaints leave no light lines behind.

On a machine without a display, check the interface with

```
set QT_QPA_PLATFORM=offscreen
set QT_QPA_FONTDIR=C:\Windows\Fonts
python src/NanoPeriod.py image.tif --analyze --snapshot shot.png --quit-after 30
```

which writes `shot.png` and `shot_result.png` and exits.

`tests/try_dark_mode.py` is a tool for checking by hand that the program
follows a change of the UI mode while it runs (pytest does not collect it).
It starts NanoPeriod (any of its arguments may follow) and switches between
light and dark with F12 in any window, without touching the Windows setting:
windows, read-only text boxes, the frames of the `fusion` style, the
toolbar's icons and the plots (unless their scheme was chosen) should all
follow.

```
python tests/try_dark_mode.py --style fusion image.tif --analyze
```

`--scheme dark|light|auto` is the mode to start in (`auto`: the system's),
`--style` the Qt style (`windows11`, `fusion`, `windowsvista`; the last draws
only light), and `--palette` switches with `fusion` and a palette of its own, as on Qt
before 6.8 (where Qt cannot be asked for a color scheme), instead of asking Qt.

## Limitations

* Metadata is read for Zeiss SmartSEM TIFFs only (other vendors fall back to
  the scale bar).
* The annotation panel may not be found, and the whole frame is then
  analyzed, for
  * panels whose background is not one gray level (a gradient or a texture);
  * annotations drawn directly onto the micrograph without a panel behind
    them;
  * very heavy compression (well below JPEG quality 50), which blurs the
    panel's edges and text; a one-pixel frame line around the panel may
    then be left with the micrograph, and a thin colored scale bar may lose
    its color (JPEG stores color at half resolution) and not be found.
* A smooth part of the micrograph with a straight edge and a few sharp,
  high-contrast specks on it could be taken for a panel.
* Tilted images, turned by an angle other than a multiple of 90 degrees
  (even by a degree or two): the panel is then no longer an upright band,
  so neither it nor the scale bar is found, and the whole frame is analyzed
  (with whatever filled the corners of the turned picture).  Turn such an
  image back first, or enter the pixel size (`--pixel-size`).
* Scale bars drawn as a ruler of dots, or split by their label, are not
  recognized.
* One pixel size is used for both axes; a tilted stage without tilt
  correction is only pointed out, not corrected.
