---
icon: lucide/flask-conical
---

# Benchmarks and Validation

The repository separates usage, speed and accuracy:

`examples/`
:   How to use the library: `quickstart.py` and the napari viewer.

`benchmarks/`
:   How fast it is, per method and for the full pipeline including clutter filtering.

`validation/`
:   How accurate it is, against ground truth and against an independent simulator (Field II).

`support/`
:   The RC15gV probe model, the synthetic scenes and the GPU monitor shared by the above.

Run everything from the repository root, through `just` or as a module with `uv run --no-sync python -m ...`. Every
command takes `--help`.

## Benchmarks

| Command | Measures |
|---|---|
| `just bench --output after.json` | Full pipeline (upload, SVD filter, beamforming) for every method. |
| `just bench --compare before.json after.json` | Per-method changes between two runs; needs no GPU. |
| `just bench-clutter` | GPU clutter filters against the SVD reference. |
| `just storage` | Storage and data rates of RCA, linear and matrix probes. |

The benchmarks use a synthetic RC15gV scene and need a GPU with several GiB free. On a 12 GiB card, close other GPU
programs first.

## Validation

| Command | Checks |
|---|---|
| `just validate-interpolation` | Fast-time interpolation error against the IQ sampling rate. |
| `just validate-ball score` | Every method on a Field II spinning ball, against its true shape and velocity. |
| `just compare-bti --output bti.json` | Cross-BTI and FMAS-BTI on simulated fiber phantoms, against the published RCA-BTI methods (about 30 min on a CPU). |

### Field II spinning ball

A ball of random scatterers spins about an axis parallel to the probe surface. [Field II](https://field-ii.dk)
simulates its RF in MATLAB, so the data do not come from rcabeam's own delay model. Each method is compared with the
true ball and its known velocity, with and without surrounding tissue, and in several acquisition modes, including the
Verasonics direct-sampling modes in which Q lags I.

Field II is not redistributed: download it and set `FIELD_II_DIR` to its folder. MATLAB must be on `PATH`, or set
`MATLAB_BIN`. The simulation takes hours; `validation/spinning_ball/README.md` lists every step and option.
