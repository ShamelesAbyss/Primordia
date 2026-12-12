# Marrowlight | From simulation to light, on one GPU

`primordia --desktop --resident --seed 7 --size 132x72`

Darkfield's default remains the CPU simulation and WGPU renderer. Marrowlight
is an opt-in alternate backend for a fresh, fixed-size Lenia world. Its WGPU
simulation and native presentation share one adapter, device and queue.
Lenia's current ping-pong buffer is projected into one optical texel per
simulated site. The optical color is decoded to linear light and stored
in a typed RGBA16F texture before normal surface color conversion, with
the familiar palette, camera, paused single-step and cell selection.
Selection tells you the coordinates, not measurements from a stale CPU field.

## Transfer and comparison contract

- The initial field is uploaded once. Ordinary ticks and frame projection
  do not transfer the field. Uniforms for time, view and palette are small
  separate transfers, not counted as full-field transfers.
- At tick multiples of 2,400, the session reads the field, checks the existing
  seed condition and preserves the seeded RNG stream. A reseeded field is
  uploaded before advancing again. The explicit Rust snapshot API only reads
  once per tick if necessary. Short GPU batches apply submission backpressure
  without transferring the field.
- CPU and GPU computations may differ in floating-point rounding. Regression
  tests compare finite cell values to the CPU with a maximum absolute error
  below 0.0001 for the documented fixtures. This is not a promise of
  indefinitely identical trajectories.
- Tidal Lens, Atlas, CPU checkpoints and detailed-grid modes remain
  available on their existing paths, not in this GPU preview. If GPU setup
  fails, Darkfield can start in CPU mode from the untouched seed. A failure
  after GPU startup stops cleanly with a diagnostic; it does not silently
  restart the world from stale CPU data.

The native initialization path uses unmapped uniform buffers and reports
backend allocation errors before trying to draw. Hosted DX12 originally
lost its device during mixed sRGB/storage resource initialization; the
candidate instead uses a typed linear storage image, and CI tests fixed-seed
compute parity separately from surface rendering.

The native CI checks real window presentation through software Vulkan and
hosted Windows DX12. Those runs check functioning execution and transfer
behavior, not GPU performance. Physical GPU timing has not been measured.

## Captured window

![Marrowlight native window with turquoise Lenia clusters on a dark field](media/marrowlight-seed7.webp)

Actual Linux window capture (software Vulkan llvmpipe, seed 7, 132×72,
paused at tick 8 after one manual step). The pale central pixel marks the
selected cell. The title showed one field upload and no field readbacks
while the numerical field continued to change.
