---
hide:
    - navigation
    - toc
---

<!-- Suppress the auto-injected page-title h1 from Zensical's content template.
     Visually hidden (not display:none) so screen readers still see the h1. -->
<h1 class="sr-only">rcabeam</h1>

<div class="hero-banner" markdown>

<p class="hero-title">rca<span class="hero-accent">beam</span></p>

<p class="hero-tagline">Experimental row-column-array ultrasound beamforming in CUDA, with Python bindings and NumPy references.</p>

<div class="hero-badges" markdown="span">
[![PyPI version](https://img.shields.io/pypi/v/rcabeam?style=flat-square&color=d93a54&label=PyPI)](https://pypi.org/project/rcabeam/){ target="_blank" rel="noopener noreferrer" }
[![Python versions](https://img.shields.io/pypi/pyversions/rcabeam?style=flat-square&color=0099e5&logo=python&logoColor=white)](https://pypi.org/project/rcabeam/){ target="_blank" rel="noopener noreferrer" }
[![License](https://img.shields.io/github/license/confusius-tools/rcabeam?style=flat-square&color=3ad9a4)](https://github.com/confusius-tools/rcabeam/blob/main/LICENSE){ target="_blank" rel="noopener noreferrer" }
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24571234-8b7ff7?style=flat-square)](https://doi.org/10.5281/zenodo.24571234){ target="_blank" rel="noopener noreferrer" }
</div>

</div>

!!! warning "Experimental"
    rcabeam has been validated on simulated acquisitions only. Its performance and its
    sensitivity to weak flow on acquired data are open questions, and APIs may change.
    Open an [issue on GitHub](https://github.com/confusius-tools/rcabeam/issues) for questions
    and feature requests.

## :lucide-box: Row-Column Arrays

A row-column array addresses an N × N matrix with N + N channels: the rows
transmit while the columns receive (RC), then the reverse (CR). rcabeam reconstructs 3-D
volumes from these two orthogonal plane-wave ensembles, either as power Doppler or as
complex IQ for clutter filtering and velocity estimation.

## :lucide-zap: Quick Start

```python
from rcabeam import RCAGeometry, ensemble_pd_from_channels

geom = RCAGeometry(x_el=x_elements, y_el=y_elements, fs=20e6, f_demod=15e6)
power = ensemble_pd_from_channels(rc, cr, angles, t_start, (x, z, y), geom, method="opw")  # (nx, nz, ny)
```

`rc` and `cr` are complex64 arrays shaped `(samples, channels, angles, frames)`, the grid
is in meters and the angles in radians. [`examples/quickstart.py`](https://github.com/confusius-tools/rcabeam/blob/main/examples/quickstart.py)
runs a complete example on a simulated scatterer.

## :lucide-rocket: Features

<div class="grid cards" markdown>

-   [:lucide-radar:{ .lg .middle } **Beamformers**](api/ensemble.md)

    ---

    OPW, XDoppler, RC-FMAS, St-SW and DMAS-CCF-ACF on the GPU, each with a NumPy
    reference.

-   [:lucide-filter:{ .lg .middle } **Clutter Filtering**](api/clutter.md)

    ---

    Temporal SVD filters on the CPU and the GPU, for beamformed IQ or channel data.

-   [:lucide-gauge:{ .lg .middle } **Velocity**](api/velocity.md)

    ---

    Axial velocity with the Kasai and XDoppler estimators.

-   [:lucide-waypoints:{ .lg .middle } **Backscatter Tensor Imaging**](api/bti.md)

    ---

    Fiber orientation from RC and CR channel data, with Cross-BTI and FMAS-BTI.

-   [:lucide-cpu:{ .lg .middle } **Performance**](api/gpu.md)

    ---

    Reusable GPU buffers, int16 and float16 input, and a C API.

-   [:lucide-flask-conical:{ .lg .middle } **Benchmarks and Validation**](https://github.com/confusius-tools/rcabeam/tree/main/validation)

    ---

    Timing of every method, and accuracy against ground truth and Field II.

</div>
