---
icon: lucide/cpu
---

# Performance

The ensemble functions allocate GPU memory, copy the channels and free everything on each call. For repeated
reconstructions with the same shapes, reuse buffers instead.

## Reusable OPW buffers

[`OpwWorkspace`][rcabeam.gpu.OpwWorkspace] allocates device buffers once for a fixed acquisition shape, geometry and
grid. Each ensemble is then packed and reconstructed without new allocations:

```python
import cupy as cp

from rcabeam.gpu import OpwWorkspace
from rcabeam.gpu_clutter import filtered_power, temporal_basis

workspace = OpwWorkspace(rc.shape, angles, t_start, grid, geom)
for rc_gpu, cr_gpu in ensembles:      # Complex64 CuPy arrays shaped like rc.
    workspace.pack(rc_gpu, cr_gpu)
    iq = workspace.reconstruct()      # (nx, nz, ny, frames), overwritten by the next call.
    _, basis = temporal_basis(iq)
    power = filtered_power(iq, basis, rank_start=10)
```

`reconstruct` and `power` return the workspace's own buffers: copy them to keep them. Calls must run on the device the
workspace was created on and on the default CUDA stream. Make a new workspace when the geometry changes.

## Smaller transfers

int16 input
:   `OpwWorkspace.pack_int16` takes interleaved int16 `(I, Q)` channels shaped
    `(samples, channels, angles, frames, 2)`, as the Verasonics BS sampling modes deliver them, and converts them to
    \(I - jQ\) on the GPU. The transfer is half that of complex64. I and Q are treated as simultaneous, whereas the BS
    modes take Q a quarter carrier period after I; the error grows with the bandwidth and is not corrected.
    `validation/spinning_ball` measures its effect on Doppler images.

float16 storage
:   `iq_storage="float16"` (OPW only) stores the channel samples on the GPU in half precision, halving their memory.
    Samples are rounded and must lie within ±65504; arithmetic stays in float32.

## Other settings

- `interpolation="cubic"` costs about 1.5 times the time of `"linear"`.
- `frame_chunk` bounds the scratch memory of `dmas_hybrid` by processing frames in batches.
- `OpwWorkspace(..., spatial_order=True)` visits voxels in small lateral patches, which can be faster, at the cost of
  one more IQ buffer.
- `ensemble_pd_from_channels(..., timings=d)` stores the time spent copying the channels to the GPU in
  `d["raw_upload_seconds"]`.

## C API

Native code can call the kernels directly through `include/rcabeam.h`. All pointers are device pointers, launches use
the default CUDA stream and every function returns an `rcabeam_status`.

## Measuring

`just bench` times the full pipeline (upload, SVD filter, beamforming) for every method; `just bench --compare
before.json after.json` compares two runs without a GPU. See [Benchmarks and Validation](validation.md).
