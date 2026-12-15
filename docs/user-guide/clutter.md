---
icon: lucide/filter
---

# Clutter Filtering

The beamformers do not filter clutter. On acquired data, beamform to complex IQ, remove the slowly varying tissue
signal with a temporal SVD filter, and only then compute power.

## Temporal SVD filter

Flatten every axis but frames into rows, giving a Casorati matrix \(X \in \mathbb{C}^{M \times T}\) with \(M\) voxels
and \(T\) frames, and decompose it:

\[
X = U \Sigma V^H, \qquad \sigma_0 \ge \sigma_1 \ge \dots \ge \sigma_{T-1}.
\]

The columns \(\mathbf{v}_k\) of \(V\) are the temporal singular vectors. Tissue dominates the first ones and noise the
last ones. The filter keeps the half-open, zero-based interval of ranks \([k_0, k_1)\):

\[
X_f = X\, V_{k_0:k_1} V_{k_0:k_1}^H .
\]

```python
from rcabeam import beamform_ensemble, power_doppler, svd_clutter_filter

iq = beamform_ensemble(rc, cr, angles, t_start, grid, geom)  # (nx, nz, ny, frames)
filtered = svd_clutter_filter(iq, rank_start=10)              # Discard the first 10 components.
power = power_doppler(filtered)                               # Mean |x|^2 over frames.
```

There is no automatic cutoff: choose `rank_start` (and optionally `rank_stop`) from the singular value spectrum, which
[`temporal_basis`][rcabeam.clutter.temporal_basis] returns. Nothing is centered or windowed.

### Solvers

`method="svd"`
:   Exact SVD of \(X\) in complex128.

`method="gram"`
:   Eigendecomposition of the \(T \times T\) Gram matrix \(X^H X = V \Sigma^2 V^H\), accumulated in blocks of rows.
    Cheaper when \(M \gg T\), but it squares the condition number, so the weakest components lose accuracy.

## Filtering XDoppler and RC-FMAS

The XDoppler product \(S_{\mathrm{RC}} S_{\mathrm{CR}}^*\) is not linear in the data, so filter the two apertures
before multiplying:

```python
import numpy as np

from rcabeam import beamform_apertures, svd_clutter_filter

r, q = beamform_apertures(rc, cr, angles, t_start, grid, geom)  # Each (nx, nz, ny, frames).
r, q = (svd_clutter_filter(a, rank_start=10) for a in (r, q))
power = np.abs(np.mean(r * q.conj(), axis=-1))
```

To filter both apertures with one basis, stack them along a non-temporal axis first. For RC-FMAS, pass
`method="rc_fmas"` to `beamform_apertures` and multiply the filtered apertures.

## On the GPU

[`rcabeam.gpu_clutter`](../api/clutter.md#rcabeam.gpu_clutter) has the same filters for CuPy arrays, plus
[`apply_temporal_filter`][rcabeam.gpu_clutter.apply_temporal_filter], which applies a basis computed elsewhere, and
[`filtered_power`][rcabeam.gpu_clutter.filtered_power], which returns the power without storing the filtered IQ.
Functions that take IQ also accept a tuple of arrays that share a basis, such as the two apertures.

## Filtering channel data

The temporal filter commutes with delay-and-sum, so it can be applied to channel data before beamforming. Strong echoes
from outside the imaged volume, such as a moving layer above the region of interest, would then take singular
components and shift the cutoff. [`fast_time_window`][rcabeam.clutter.fast_time_window] returns the fast-time samples
that can reach the volume. Estimate the basis on those samples and apply it to all of them:

```python
import cupy as cp

from rcabeam import fast_time_window
from rcabeam.gpu_clutter import apply_temporal_filter, temporal_basis

n_samples = rc.shape[0]
windows = [fast_time_window(grid, geom, angles, t_start, n_samples, config) for config in ("RC", "CR")]
rc_gpu, cr_gpu = cp.asarray(rc), cp.asarray(cr)
_, basis = temporal_basis((rc_gpu[windows[0]], cr_gpu[windows[1]]))
rc_f, cr_f = apply_temporal_filter((rc_gpu, cr_gpu), basis, rank_start=10)
```

The window bounds the plane-wave time of flight over the volume, with the receive distances limited by the F-number
and a margin of three demodulation periods on each side by default.
