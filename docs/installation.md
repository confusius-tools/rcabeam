# Installation

rcabeam needs Python 3.11 or later and [uv](https://docs.astral.sh/uv/). It is not on PyPI; install it from a clone of
the repository.

## With a GPU

The CUDA extension is built at install time, so the CUDA toolkit (`nvcc`) must be on the path.

```bash
git clone https://github.com/sdiebolt/rcabeam
cd rcabeam
uv sync --locked --extra gpu --group dev
uv run --no-sync pytest -q
```

Optional extras:

`gpu`
:   CuPy, for `rcabeam.gpu`, `rcabeam.gpu_clutter` and `dmas_hybrid`.

`viewer`
:   napari, for the interactive viewer in `examples/visualize.py`.

`matrix`
:   CuPy and [mach-beamform](https://pypi.org/project/mach-beamform/), to compare against a fully sampled matrix
    probe in the viewer.

## Without a GPU

The NumPy references (per-angle compounding, DMAS-CCF-ACF, clutter filters, velocity and BTI) run without CUDA. Skip
building the project and put `src` on the path:

```bash
uv sync --locked --no-install-project --group dev
PYTHONPATH=src uv run --no-sync python -m pytest -q
```

Tests that need the extension are skipped. `ensemble_pd_from_channels`, `beamform_ensemble` and `beamform_apertures`
need the extension; `delay_rca_channels` and `delay_rca_channel_data` fall back to NumPy.

## Building the documentation

```bash
just docs        # Build into site/ and fail on warnings.
just serve-docs  # Serve with live reload.
```
