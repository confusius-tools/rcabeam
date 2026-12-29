[![PyPI version](https://img.shields.io/pypi/v/rcabeam?style=flat-square&color=d93a54&label=PyPI)](https://pypi.org/project/rcabeam/)
[![Python versions](https://img.shields.io/pypi/pyversions/rcabeam?style=flat-square&color=0099e5&logo=python&logoColor=white)](https://pypi.org/project/rcabeam/)
[![License](https://img.shields.io/github/license/confusius-tools/rcabeam?style=flat-square&color=3ad9a4)](https://github.com/confusius-tools/rcabeam/blob/main/LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24571234-8b7ff7?style=flat-square)](https://doi.org/10.5281/zenodo.24571234)

# rcabeam

> [!WARNING]
> **Experimental** — rcabeam has been validated on simulated acquisitions only. Its
> performance and its sensitivity to weak flow on acquired data are open questions, and
> APIs may change.

rcabeam reconstructs 3-D ultrasound volumes from row-column arrays (RCA): CUDA kernels
with Python bindings, and NumPy references for each of them.

- **Beamformers**: OPW, XDoppler, RC-FMAS, St-SW and [DMAS-CCF-ACF](docs/api/dmas.md).
  DMAS options include the original `dmas`, its faster approximation `dmas_hybrid`
  and `dmas_zhang` for the mean squared response of [Zhang et al.](https://doi.org/10.1016/j.ultras.2026.108304).
- **Clutter filtering**: temporal SVD filters on the CPU and the GPU, for beamformed IQ
  or channel data.
- **Velocity**: axial velocity with the Kasai and XDoppler estimators.
- **Performance**: reusable GPU buffers, int16 and float16 input, and a C API.

## Installation

```bash
uv add rcabeam
```

Or with pip: `pip install rcabeam`. Wheels are built for Linux x86_64 and Python 3.12 to
3.14. They need an NVIDIA GPU of compute capability 7.5 or higher and a driver that
supports CUDA 13 (R580 or newer), but no CUDA toolkit.

Optional features are installed as extras: `gpu` for CuPy (GPU clutter filters, reusable
GPU buffers and the hybrid DMAS), `viewer` for the napari viewer, e.g.
`uv add 'rcabeam[gpu]'`. See the
[installation guide](https://confusius.tools/rcabeam/latest/user-guide/installation/) to
build from source or to use the NumPy references without a GPU.

## Quick Start

```python
from rcabeam import RCAGeometry, ensemble_pd_from_channels

geom = RCAGeometry(x_el=x_elements, y_el=y_elements, fs=20e6, f_demod=15e6)
power = ensemble_pd_from_channels(rc, cr, angles, t_start, (x, z, y), geom, method="opw")  # (nx, nz, ny)
```

`rc` and `cr` are complex64 arrays shaped `(samples, channels, angles, frames)`, the grid
is in meters and the angles in radians. `just quickstart` runs a complete example on a
simulated scatterer.

See the [documentation](https://confusius.tools/rcabeam/latest) for installation options and
the API reference.

## Citing rcabeam

rcabeam does not yet have its own publication. If you use it in your research, please
cite it through Zenodo:

> Le Meur-Diebolt, S., & Leroy, H. (2026). rcabeam. *Zenodo*.
> https://doi.org/10.5281/zenodo.24571234

## Development

```bash
uv sync --locked --extra gpu --group dev   # Install dependencies and build the extension (needs nvcc).
just test                                  # Run tests.
just pre-commit                            # Run linting, formatting, type and docstring checks.
just docs                                  # Build the documentation.
just bench                                 # Time every method; see the benchmarks guide.
```

## License

BSD-3-Clause. See `LICENSE`.
