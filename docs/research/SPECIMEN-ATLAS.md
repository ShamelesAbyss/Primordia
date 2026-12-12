# Specimen Atlas

A bounded, read-only microscope for Darkfield's default Lenia world. Enable
it with **C**. A click inside a sampled body follows its candidate ID; **F**
selects the tracker’s preferred candidate. The violet outline follows the
sampled labels. The title gives the **sampled** tick, site count, age,
centroid speed and compactness. The rendered world can be newer than that
sample. Candidate lobes and boundaries are threshold-derived, not membrane
physics or observations of living organisms.

```sh
primordia --desktop --seed 7 --size 132x72 --atlas-out atlas-run-7.json
```

The filename enables Atlas at startup. Press **E** to save the latest
observation with the selected track, threshold, sample ticks, inferred
event counts, morphology, channel composition and coordinates. The same
JSON schema labels the method and includes no fabricated lineage history.
An existing destination is not overwritten. Use a new path to collect a
second report. This follows the same hard-link filesystem requirements as
[Glass Archive](GLASS-ARCHIVE.md).

## How the measurements stay separate

- A worker receives a copied field, never a mutable world, and uses the
  existing toroidal Census. No observations are written back into physics.
- The native scheduler samples up to once every 12 live ticks and requests
  a fresh sample after a manual step while paused. There is at most one
  outstanding sample; if computation is still busy, the loop does not
  build a backlog. Results carry their input tick.
- The observer stops accepting work above 32,768 reported sites while the
  matching algorithm considers all candidate pairs. Idle and disabled
  Atlas does not poll continuously; shutdown closes the channel and joins
  its last bounded computation.
- This window workflow is for the legacy Lenia field only. The Tidal Lens
  experiment has a distinct density distribution; reusing the same candidate
  labels there would require a separately tested threshold and matching
  configuration. Headless reports remain optional and unchanged by default.
- A reported fission or fusion describes algorithmic changes between masks.
  At coarse sampling it cannot prove that a particular body split, merged,
  reproduced or survived continuously between observations.

## Qualification

The UI smoke test pauses a native world, advances a step, selects a
candidate, saves an observation, checks the schema and selected ID, and
verifies that pressing **E** again does not modify the file. Unit tests
compare the original field to the worker's input state and verify that
outline location and candidate lookup agree. No physical GPU performance
or biological claim is implied.

![Native window with the selected candidate's violet contour](specimen-atlas-native.png)

The Linux X11/software Vulkan smoke sampled seed 7 at tick 11. It measured
eight candidates and selected #4 with 99 cells; it then saved the
[actual observation](specimen-atlas-seed-7.json), and a second export left
the file's checksum unchanged. The bright contour is an overlay of the
sampled component's exposed lattice edges. It is not a simulated membrane.
