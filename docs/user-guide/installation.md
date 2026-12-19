---
icon: lucide/download
---

# Installation

## From PyPI

```bash
uv add rcabeam
```

Or with pip:

```bash
pip install rcabeam
```

Wheels are built for Linux x86_64 and Python 3.12 to 3.14. They contain the compiled CUDA
kernels, so no CUDA toolkit is needed, but they require:

- an NVIDIA GPU of compute capability 7.5 (Turing) or higher;
- an NVIDIA driver that supports CUDA 13 (R580 or newer).

Optional extras:

`gpu`
:   CuPy, for `rcabeam.gpu`, `rcabeam.gpu_clutter` and `dmas_hybrid`.

`viewer`
:   napari, for the interactive viewer in `examples/visualize.py`.

`matrix`
:   CuPy and [mach-beamform](https://pypi.org/project/mach-beamform/), to compare against a
    fully sampled matrix probe in the viewer.

For example, `uv add 'rcabeam[gpu]'`.

## From Source

Building from source compiles the CUDA kernels for the GPU of the build machine, so the
CUDA toolkit (`nvcc`) must be on the path. Set `CUDAARCHS` (e.g. `CUDAARCHS="86;89"`) to
build for other GPUs.

```bash
git clone https://github.com/confusius-tools/rcabeam
cd rcabeam
uv sync --locked --extra gpu --group dev
uv run --no-sync pytest
```

The `dev` group provides the build tools: the project is built without isolation, so that
recompiling after an edit is fast.

## Without a GPU

The NumPy references for per-angle compounding, DMAS-CCF-ACF, clutter filtering and
velocity estimation run without CUDA. From a clone, skip building the project and put
`src` on the path to run the tests.

```bash
uv sync --locked --no-install-project --group dev
PYTHONPATH=src uv run --no-sync pytest
```

Tests that need the extension are skipped. For `ensemble_pd_from_channels`, use
`use_cuda=False` with `method="dmas"` or `method="dmas_zhang"` to run a NumPy
reference. Other ensemble methods, `beamform_ensemble` and `beamform_apertures`
require the extension. The delay functions fall back to NumPy.
