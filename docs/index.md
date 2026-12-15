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
[![Python versions](https://img.shields.io/badge/python-3.11%2B-0099e5?style=flat-square&logo=python&logoColor=white)](https://www.python.org){ target="_blank" rel="noopener noreferrer" }
[![License](https://img.shields.io/github/license/sdiebolt/rcabeam?style=flat-square&color=3ad9a4)](https://github.com/sdiebolt/rcabeam/blob/main/LICENSE){ target="_blank" rel="noopener noreferrer" }
[![Zenodo DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24571234-8b7ff7?style=flat-square)](https://doi.org/10.5281/zenodo.24571234){ target="_blank" rel="noopener noreferrer" }
</div>

</div>

!!! warning "Experimental"
    rcabeam has been validated on simulated acquisitions only. Its performance and its
    sensitivity to weak flow on acquired data are open questions, and APIs may change.
    Open an [issue on GitHub](https://github.com/sdiebolt/rcabeam/issues) for questions
    and feature requests.

## :lucide-box: Row-Column Arrays

A row-column array addresses an \(N \times N\) matrix with \(N + N\) channels: the rows
transmit while the columns receive (RC), then the reverse (CR). rcabeam reconstructs 3-D
volumes from these two orthogonal plane-wave ensembles, either as power Doppler or as
complex IQ for clutter filtering and velocity estimation. See
[Conventions](user-guide/conventions.md) for the geometry, delays and sign conventions.

## :lucide-zap: Quick Start

```python
from rcabeam import RCAGeometry, ensemble_pd_from_channels

geom = RCAGeometry(x_el=x_elements, y_el=y_elements, fs=20e6, f_demod=15e6)
power = ensemble_pd_from_channels(rc, cr, angles, t_start, (x, z, y), geom, method="opw")  # (nx, nz, ny)
```

`rc` and `cr` are complex64 arrays shaped `(samples, channels, angles, frames)`. The
[Quickstart](user-guide/quickstart.md) runs a complete example on a simulated scatterer.

## :lucide-rocket: Features

<div class="grid cards" markdown>

-   [:lucide-radar:{ .lg .middle } **Beamformers**](user-guide/beamformers.md)

    ---

    OPW, XDoppler, RC-FMAS, St-SW and DMAS-CCF-ACF on the GPU, each with a NumPy
    reference.

-   [:lucide-filter:{ .lg .middle } **Clutter Filtering**](user-guide/clutter.md)

    ---

    Temporal SVD filters on the CPU and the GPU, for beamformed IQ or channel data.

-   [:lucide-gauge:{ .lg .middle } **Velocity**](user-guide/velocity.md)

    ---

    Axial velocity with the Kasai and XDoppler estimators.

-   [:lucide-waypoints:{ .lg .middle } **Backscatter Tensor Imaging**](user-guide/bti.md)

    ---

    Fiber orientation from RC and CR channel data, with Cross-BTI and FMAS-BTI.

-   [:lucide-cpu:{ .lg .middle } **Performance**](user-guide/performance.md)

    ---

    Reusable GPU buffers, int16 and float16 input, and a C API.

-   [:lucide-flask-conical:{ .lg .middle } **Benchmarks and Validation**](user-guide/validation.md)

    ---

    Timing of every method, and accuracy against ground truth and Field II.

</div>
