# Darkfield: a native optical bench

This is a native Rust development candidate, not a published release.
The existing terminal and headless modes are available without the desktop
feature. The new window needs a display server and a WGPU render adapter.

```sh
cargo build --release --locked --features desktop
target/release/primordia --desktop --seed 7 --size 132x72
```

On Windows use `target\release\primordia.exe` with those same arguments.
On Linux this initial feature uses X11 (including XWayland where available)
and needs the X11 keyboard runtime (e.g. Debian/Ubuntu's `libxkbcommon-x11-0`).

| Input | Effect |
|---|---|
| Space | Pause or resume life; paused figures do not advance. |
| N | Pause and advance exactly one simulation tick. |
| Wheel or + / − | Zoom. |
| Arrow keys | Pan. |
| 0 | Reset zoom, center and interpolation. |
| L | Toggle optical smoothing and exact cell colors. |
| P | Cycle the original palette family. |
| Left click | Select an observed cell; inspect coordinates and its strongest channel in the title. |
| Escape | Close the native window. |

For the default Lenia model press **C** to switch on the
[Specimen Atlas](SPECIMEN-ATLAS.md). It traces sampled candidate outlines
without changing the field; **F** selects a tracked candidate and **E**
can save an opt-in JSON report.

The simulation is the existing seeded CPU engine. The native renderer maps
the current field into one color texel per simulation site, then renders via
WGPU through a real surface. No decorative entities are inserted. Cell mode
is point sampling of those colors, not a raw floating-point channel export;
smooth mode uses interpolation and shader lighting from local gradients.
The latter is not evidence of extra cells, sub-grid membranes or simulated
depth. The default field stays at the requested simulation dimensions even
as the window grows.

The viewer uses separate tick and draw deadlines. It drops tick debt rather
than catching up without bound when the host gets slow. This initial viewer
uses CPU-to-GPU uploads when the state or palette changes; it does not claim
GPU-resident rendering from the existing compute simulation. Zero-sized
windows do not present. WGPU surface loss is reconfigured; a fatal device
error exits instead of looping over replacement devices. Full checkpoint and
safe recovery are follow-up work.

## Verification paths

```sh
cargo test --locked --release --features desktop
cargo clippy --locked --features desktop --all-targets -- -D warnings
target/release/primordia --desktop --seed 7 --size 132x72 --frames 12
```

The finite-frame command exits successfully only after presenting the
requested number of frames and reports both presentation and simulation
tick counts. The X11 smoke script separately validates a genuine native
window, pause, one-tick step, cell mode, zoom, cell selection and close,
and captures the actual window. CI prepares an x64 Windows build artifact
and tests headless execution of that same executable; those checks do not
by themselves certify graphical startup on physical Windows or performance
on an RTX 4070. A release candidate must still get those appropriate
acceptance checks and owner approval.

## Local evidence

On the x86-64 Linux cloud host with Xvfb and Mesa llvmpipe Vulkan, the
finite smoke presented 12 frames and advanced the CPU engine five ticks.
A separate live session passed pause, one-tick advance, pixel/smooth mode,
zoom, cell inspection and clean exit. The 1040×680 image below is the
actual window content at seed 7, tick 10, with smooth display and the
selection marker. The renderer validated the shader on this adapter.

![Darkfield native X11 viewport at seed 7, tick 10](darkfield-smoke.png)

Screenshot SHA-256:
`cb82c0f008f739212c19331747381f8a00c3d86897f64d33fd64c8eb95031e23`.
This evidence is visual qualification on software Vulkan, not an estimate
of desktop FPS, VRAM consumption or physical GPU performance. A separate
seed (0xC0FFEE) produced an almost uniform field by tick 110; the renderer
does not add invented features to make such fields look more interesting.
Local release tests: 139 passed, including three compute parity tests,
with three existing opt-in tests ignored. Strict Clippy and formatting passed.
