[![PyPI version](https://img.shields.io/pypi/v/rcabeam?style=flat-square&color=d93a54&label=PyPI)](https://pypi.org/project/rcabeam/)
[![Python versions](https://img.shields.io/pypi/pyversions/rcabeam?style=flat-square&color=0099e5&logo=python&logoColor=white)](https://pypi.org/project/rcabeam/)
[![License](https://img.shields.io/github/license/sdiebolt/rcabeam?style=flat-square&color=3ad9a4)](https://github.com/sdiebolt/rcabeam/blob/main/LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24571234-8b7ff7?style=flat-square)](https://doi.org/10.5281/zenodo.24571234)

# rcabeam

> [!WARNING]
> **Experimental** — rcabeam has been validated on simulated acquisitions only. Its
> performance and its sensitivity to weak flow on acquired data are open questions, and
> APIs may change.

rcabeam reconstructs 3-D ultrasound volumes from row-column arrays (RCA): CUDA kernels
with Python bindings, and NumPy references for each of them.

- **Beamformers**: OPW, XDoppler, RC-FMAS, St-SW, DMAS-CCF-ACF and a faster approximate
  DMAS-CCF-ACF, from the RC and CR channel data.
- **Clutter filtering**: temporal SVD filters on the CPU and the GPU, for beamformed IQ
  or channel data.
- **Velocity**: axial velocity with the Kasai and XDoppler estimators.
- **Backscatter tensor imaging**: fiber orientation with Cross-BTI and FMAS-BTI.
- **Performance**: reusable GPU buffers, int16 and float16 input, and a C API.

## Installation

rcabeam is not on PyPI. It needs Python 3.12 to 3.14, [uv](https://docs.astral.sh/uv/),
and the CUDA toolkit, since the extension is built at install time:

```bash
git clone https://github.com/sdiebolt/rcabeam
cd rcabeam
uv sync --locked --extra gpu --group dev  # dev provides the build tools for the extension.
```

Add `--extra viewer` for the napari viewer. The NumPy references also run without CUDA;
see the [installation guide](https://samuel.diebolt.io/rcabeam/user-guide/installation/).

## Quick Start

```python
from rcabeam import RCAGeometry, ensemble_pd_from_channels

geom = RCAGeometry(x_el=x_elements, y_el=y_elements, fs=20e6, f_demod=15e6)
power = ensemble_pd_from_channels(rc, cr, angles, t_start, (x, z, y), geom, method="opw")  # (nx, nz, ny)
```

`rc` and `cr` are complex64 arrays shaped `(samples, channels, angles, frames)`, the grid
is in meters and the angles in radians. `just quickstart` runs a complete example on a
simulated scatterer.

See the [documentation](https://samuel.diebolt.io/rcabeam/) for installation options and
the API reference.

## Citing rcabeam

rcabeam does not yet have its own publication. If you use it in your research, please
cite the archived version you used:

> Le Meur-Diebolt, S., & Leroy, H. (2026). rcabeam (v0.1.0). *Zenodo*.
> https://doi.org/10.5281/zenodo.24571234

## Development

```bash
uv sync --locked --extra gpu --group dev   # Install dependencies and build the extension.
just test                                  # Run tests.
just pre-commit                            # Run linting, formatting, type and docstring checks.
just docs                                  # Build the documentation.
just bench                                 # Time every method; see the benchmarks guide.
```

## License

BSD-3-Clause. See `LICENSE`.
