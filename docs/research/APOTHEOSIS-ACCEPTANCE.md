# Apotheosis | Hands-on Windows review

1. Verify the ZIP and standalone executable against `SHA256SUMS.txt`.
   In PowerShell use `Get-FileHash -Algorithm SHA256 <path>`, then run
   `.\primordia.exe --version`; the candidate should identify as 0.4.0.
2. Double-click `Open-Darkfield.cmd` in the portable folder. To repeat
   the seeded check, run `.\primordia.exe --desktop --seed 7 --size 132x72`.
   Pause with **Space**, advance exactly once with **N**, switch to the grid
   with **L** and to Lumen Veil with **O**. Try zoom, pan and cell selection.
3. Open a fresh desktop world with `--atlas-out observation.json`. Press **C**
   for Atlas, **F** to select a candidate and **E** to export. A second **E**
   must not overwrite the observation. Confirm the sampled tick and
   candidate measurements are present.
4. Add `--checkpoint-out fresh-world.json` to a clean CPU run. Close it and
   reopen with `--desktop --checkpoint-in fresh-world.json`. Verify the
   resumed seed and tick; only use unused output filenames.
5. Try `--desktop --resident --seed 7 --pace quiet`. Identify the real
   adapter in the console; ensure the title says GPU-resident. At the
   opening ticks it should show field ↑1 ↓0. This is not expected during
   the normal reseed observation at tick 2,400.
6. Minimize and restore the window, then change window size. Record any
   adapter reset, visual artifacts or incorrect tick changes. If testing
   the RTX 4070 Laptop, note power mode, display resolution, driver and GPU
   adapter for reproducible results. The console timing is UI service time,
   not GPU kernel timing.

A physical run on the owner's laptop is distinct from hosted Windows
software DX12 and Linux software Vulkan. No physical measurements are
implied by the automated tests.
