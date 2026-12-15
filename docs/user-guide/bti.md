---
icon: lucide/waypoints
---

# Backscatter Tensor Imaging

Backscatter tensor imaging (BTI)[^papadacci] finds the orientation of fibrous tissue from the spatial coherence of its
echoes, which decays more slowly along the fibers than across them. [`rcabeam.bti`](../api/bti.md) estimates the
in-plane fiber direction of one kernel of voxels from RC and CR channel data.

!!! warning

    Validated on simulated fiber phantoms only.

## Coherence on the lag plane

A row-column array has no 2-D receive aperture, so both estimators correlate every RC column with every CR row. Each
channel is first delayed to the kernel and compounded over angles:

`method="cross"` (Cross-BTI)
:   \(a_n = \sum_\theta d_{\theta n}\), as XDoppler does.

`method="fmas"` (FMAS-BTI, default)
:   \(a_n = \sum_\theta \hat{s}(d_{\theta n})\), with the signed square root \(\hat{s}\) of
    [RC-FMAS](beamformers.md#rc-fmas).

The kernel's lateral positions sit on the elements. At the position above column \(n_v\) and row \(n'_v\), the pair of
RC column \(n\) and CR row \(n'\) samples the 2-D coherence at the lag \((n - n_v,\; n'_v - n')\) in element pitches,
with the normalized correlation over the depth samples \(k\) (and frames) of the kernel:

\[
\rho_{nn'} = \frac{\sum_k a_n(k)\, b_{n'}^*(k)}{\sqrt{\sum_k \lvert a_n(k)\rvert^2 \sum_k \lvert b_{n'}(k)\rvert^2}},
\]

where \(a\) and \(b\) are the compounded RC and CR channels. Lags reached from several positions are averaged, and the
map \(R(\boldsymbol{\ell})\) is divided by its value at lag 0.

Summing `subaperture` adjacent channels before correlating removes most of the unfocused energy, at the cost of a
smoother map. Element-level correlation (`subaperture=1`) gives much larger orientation errors in simulation. The best
size depends on depth and probe, so there is no default.

## Orientation and anisotropy

[`tensor_orientation`][rcabeam.bti.tensor_orientation] fits a second-moment tensor to the coherence map over an
annulus of lags \(r_{\min} \le \lVert\boldsymbol{\ell}\rVert \le r_{\max}\):

\[
\mathbf{T} = \frac{\sum_{\boldsymbol{\ell}} w(\boldsymbol{\ell})\, \boldsymbol{\ell}\boldsymbol{\ell}^{\mathsf{T}}}{\sum_{\boldsymbol{\ell}} w(\boldsymbol{\ell})},
\qquad
w(\boldsymbol{\ell}) = \max\big(\operatorname{Re} R(\boldsymbol{\ell}), 0\big).
\]

With eigenvalues \(\lambda_1 \ge \lambda_2\), the principal eigenvector gives the fiber direction, in degrees from the
\(x\) axis modulo 180, and the 2-D fractional anisotropy is

\[
\mathrm{FA} = \frac{\lambda_1 - \lambda_2}{\lambda_1 + \lambda_2} \in [0, 1].
\]

Sub-aperture smoothing adds an isotropic term to \(\mathbf{T}\), which lowers FA but does not rotate the direction.

## Example

```python
import numpy as np

from rcabeam import RCAGeometry
from rcabeam.bti import bti_coherence, tensor_orientation

geom = RCAGeometry(x_el=elements, y_el=elements, fs=fs, f_demod=f0, fnumber=None)  # Full aperture for BTI.
x_index = y_index = np.arange(60, 68)                     # Element indices of the kernel's lateral positions.
depths = 10e-3 + np.arange(16) * geom.c / (2 * geom.fs)   # A window of depth samples.

coherence, lags = bti_coherence(rc, cr, angles, t_start, geom, x_index, y_index, depths, subaperture=9)
theta_deg, fa = tensor_orientation(coherence, lags, r_max=16)
```

Build the geometry with `fnumber=None`: channels outside the receive aperture would otherwise count as zero coherence.
`validation/bti_compare.py` checks both estimators on simulated fiber phantoms, compares them with the published RCA-BTI
alternatives (a motor-rotated RCA, a rotated linear probe and a sub-plane-wave vector sum), and shows how to choose the
sub-aperture.

[^papadacci]: C. Papadacci, M. Tanter, M. Pernot and M. Fink, "Ultrasound backscatter tensor imaging (BTI): analysis of
    the spatial coherence of ultrasonic speckle in anisotropic soft tissues", *IEEE Trans. Ultrason. Ferroelectr. Freq.
    Control* 61(6), 986–996, 2014. [doi:10.1109/TUFFC.2014.2994](https://doi.org/10.1109/TUFFC.2014.2994)
