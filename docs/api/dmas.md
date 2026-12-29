---
icon: lucide/sigma
---

# `rcabeam.dmas`

## Choosing a DMAS mode

`ensemble_pd_from_channels` accepts three DMAS methods. The first two share the
same receive aperture, delays, interpolation and aperture coherence factor.
Their **output units differ**.

| Method | Channel coherence factor | Temporal reduction |
| --- | --- | --- |
| `dmas` | Signed square roots, diagonal removed, negative weights clipped, active channel count | Mean response |
| `dmas_zhang` | Coherent energy of the original IQ divided by the total channel energy and the physical channel count | Mean squared response |
| `dmas_hybrid` | Approximation of `dmas` using intermediate planes | Mean response |

```python
from rcabeam import ensemble_pd_from_channels

args = (rc, cr, angles, t_start, grid, geom)
original = ensemble_pd_from_channels(*args, method="dmas", use_cuda=False)
reference = ensemble_pd_from_channels(*args, method="dmas_zhang", use_cuda=False)
power = ensemble_pd_from_channels(*args, method="dmas_zhang")  # CUDA
```

For repeated CUDA calls, `EnsembleWorkspace` also accepts `method="dmas_zhang"`.
Use `dmas_ccf_acf_frame(..., method="dmas_zhang")` to inspect the two weights
and the signed per-frame output `dmas_ccf_acf`.

### Zhang et al.

[Zhang et al., Ultrasonics 170, 108304](https://doi.org/10.1016/j.ultras.2026.108304)
define the following operations for each frame and voxel.

1. Sum delayed IQ over angles separately for each channel (Eqs. 2–3). Concatenate
   RC and CR, keeping inactive channels at zero. For these `K = 2N` entries
   `s`, compute `CCF = abs(sum(s))**2 / (K * sum(abs(s)**2))` (Eq. 4).
2. Set `r = s / sqrt(abs(s))` with zero mapped to zero. The signed pair sum
   `Y = abs(sum(r))**2 - sum(abs(s))` implements Eqs. 5–7 in linear time.
3. Separately sum the delayed IQ over receive channels for each angle
   (Eqs. 9–10). Eq. 11 uses their complex means and variances over angles.
   We use population variance (divisor `M`). The paper does not specify a
   sample correction. Undefined terms contribute zero.
4. Keep the sign of `B = Y * CCF * ACF` (Eqs. 8 and 12). Average `B**2` over
   frames (§2.3). The NumPy reference uses complex128 for the weights and
   float64 for the reduction. Both backends return float32 volumes.

The beamformer accepts baseband IQ. It applies no automatic clutter filtering.
The paper's simulations contain no tissue. For the in vivo protocol in §2.3,
filter each aperture and angle independently before selecting the central
eight angles. For example, on a complete 300-frame block of either aperture:

```python
import numpy as np
from rcabeam import svd_clutter_filter

# iq.shape == (samples, channels, angles, 300)
filtered = np.empty_like(iq)
for m in range(iq.shape[2]):
    filtered[:, :, m, :] = svd_clutter_filter(iq[:, :, m, :], rank_start=30)
```

### Comparing outputs

Compare peak-normalized profiles in amplitude dB for `dmas` (20 log10) and
power dB for `dmas_zhang` (10 log10). Squaring the final mean of a time-varying
response would give a different statistic from the mean of the squares.

Run `python -m validation.dmas_zhang --json results.json` from the repository
root with rcabeam importable. Add `--cuda` to check both GPU paths against
NumPy. The script reuses the same simulated IQ and noise for both methods.
Pass float32 coordinates and element positions to both paths for parity.
A float64 coordinate can round to the opposite side of the aperture boundary
when uploaded to CUDA.
It reports a single-target width, maxima in fixed offset bands and a
single-voxel noise experiment. These measurements depend on the simulator
and differ from the multi-target Field II protocol of the article.

### Checking parity and timing

Run these commands from a source build with the GPU extra.

```bash
python -m validation.dmas_zhang --cuda --json profiles.json
python -m benchmarks.dmas_zhang --output timing.json
```

The benchmark uses a noisy central point at 20 mm, 128 channels per aperture,
8, 16, 17 and 32 angles, 35 frames and a 33 × 5 × 25 grid. The cases straddle
the 16-angle kernel boundary and include partial frame and voxel groups.
For each method, the benchmark checks the two CUDA paths against that
method's NumPy volume. It rejects a relative L2 error or a maximum absolute
error divided by the reference peak above 0.001.

- `resident` measures synchronized reconstruction with prepacked IQ on the GPU.
  It includes geometry, reduction and writing the device output.
- `end_to_end` measures the host API with allocation, transfers, packing,
  reconstruction and a NumPy result.

Both are elapsed wall times. The benchmark discards two warmups per mode
and alternates which method runs first over ten paired trials. A positive
paired percentage means Zhang took longer. Raw samples are saved in milliseconds.
For a CPU-only timing run, use `python -m benchmarks.dmas_zhang --numpy-only --small`.
The smaller grid samples 9 × 3 × 5 of the same coordinates.

::: rcabeam.dmas.core

::: rcabeam.dmas.hybrid
