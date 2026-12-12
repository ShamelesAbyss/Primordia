# Lumen Veil | Phase-contrast optics

Press **O** in Darkfield to switch between the normal optical image and
Lumen Veil. **L** shows the underlying cell grid without either optical
effect. **0** resets the camera and returns to the standard view.

The microscope uses the slope of the existing optical density channel
to color edges by direction. A second, wider sample compares the center
to its surroundings and makes faint borders easier to see. The palette
still supplies the body color. The pale violet halo and iridescence are
illustrative optical effects, not simulated light, membranes, new
organisms, or additional simulation resolution.

The render pass samples one existing field texture, never writes to the
simulation, and works with CPU Lenia, Marrowlight and Tidal Lens.
Switching optics while paused preserves the tick; returning to the
default lens reproduces the identical pixels in the native smoke test.

| Normal lens | Lumen Veil |
|---|---|
| ![Standard Darkfield lens, seed 7](media/lumen-standard-seed7.webp) | ![Lumen Veil showing iridescent edges, same paused field](media/lumen-veil-seed7.webp) |

Real X11 window captures, seed 7, 132×72, paused at tick 10.
The center outline is the selected Atlas specimen, not part of the field.
The lossily encoded images are for documentation. The raw 1040×680
captures changed in 590,720 pixels between modes and returned with zero
pixel differences after switching back.
