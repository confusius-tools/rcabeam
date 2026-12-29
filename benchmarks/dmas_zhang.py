"""Check both DMAS modes against NumPy and time paired reconstructions.

Run python -m benchmarks.dmas_zhang --output timing.json on an NVIDIA GPU.
Use --numpy-only --small to benchmark the references on a laptop.
"""

from __future__ import annotations

import argparse
import platform
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from benchmarks.common import save_report
from rcabeam import RCAGeometry, ensemble_pd_from_channels, simulate_point

METHODS = ("dmas", "dmas_zhang")
ANGLES = (8, 16, 17, 32)
TOLERANCE = 1e-3
SEED = 108304


def _scene(na, frames, small):
    # Reuse the same signal and independent noise for each physical transmission
    # across all subsets. Generate one angle at a time to bound host memory.
    first = (32 - na) // 2
    angles = np.deg2rad((np.arange(first, first + na) - 15.5) * 0.6).astype(np.float32)
    elements = ((np.arange(128) - 63.5) * 0.2e-3).astype(np.float32)
    geom = RCAGeometry(elements, elements, fs=24e6, f_demod=6e6, fnumber=1.0)
    start = np.float32(23.75e-6)
    phase = np.exp(0.3j * np.arange(frames)).astype(np.complex64)
    inputs = []
    for aperture, config in enumerate(("RC", "CR")):
        echo = simulate_point(geom, angles, (0.0, 0.02, 0.0), 128, start, config, bandwidth_hz=3.6e6)
        iq = np.empty((*echo.shape, frames), np.complex64)
        for i in range(na):
            rng = np.random.default_rng([SEED, aperture, first + i])
            channel = iq[:, :, i, :]
            noise = rng.standard_normal((*channel.shape, 2), dtype=np.float32).view(np.complex64)[..., 0]
            channel[:] = echo[:, :, i, None] * phase + np.float32(0.05) * noise
        inputs.append(iq)
    # The full case has 4125 voxels, including a partial second 4096-voxel tile.
    x = np.linspace(-1.2e-3, 1.2e-3, 33, dtype=np.float32)
    z = np.linspace(19.75e-3, 20.25e-3, 5, dtype=np.float32)
    y = np.linspace(-1.2e-3, 1.2e-3, 25, dtype=np.float32)
    grid = (x[::4], z[::2], y[::6]) if small else (x, z, y)
    return *inputs, angles, start, grid, geom


def _error(volume, reference):
    """Check all voxels. Normalize the largest absolute error by the peak, including the dark background."""
    if volume.shape != reference.shape or volume.dtype != np.float32:
        raise ValueError("Unexpected volume shape or dtype")
    if not np.isfinite(volume).all() or np.any(volume < 0):
        raise ValueError("Expected finite nonnegative DMAS output")
    ref = reference.astype(np.float64)
    if not np.isfinite(ref).all() or ref.max() <= 0:
        raise ValueError("Invalid reference volume")
    delta = volume - ref
    stats = {
        "relative_l2": float(np.linalg.norm(delta) / np.linalg.norm(ref)),
        "max_abs_over_peak": float(np.abs(delta).max() / ref.max()),
    }
    if max(stats.values()) > TOLERANCE:
        raise AssertionError(f"DMAS parity exceeded {TOLERANCE}: {stats}")
    return stats


def _paired(calls, warmup, repeat):
    """Time synchronous calls in alternating order. Keep individual timings in milliseconds."""
    samples = {method: [] for method in METHODS}
    for trial in range(-warmup, repeat):
        for method in METHODS if trial % 2 == 0 else METHODS[::-1]:
            call = calls[method]
            start = perf_counter_ns()
            result = call()
            elapsed = (perf_counter_ns() - start) / 1e6
            del result
            if trial >= 0:
                samples[method].append(elapsed)
    report = {}
    for method, times in samples.items():
        q1, median, q3 = np.percentile(times, [25, 50, 75])
        report[method] = {"median_ms": float(median), "q1_ms": float(q1), "q3_ms": float(q3), "samples_ms": times}
    factors = np.array(samples["dmas_zhang"]) / np.array(samples["dmas"])
    report["median_paired_change_pct"] = float(100 * (np.median(factors) - 1))
    return report


def _gpu_info():
    import cupy as cp

    import rcabeam._cuda_impl  # noqa: F401

    if cp.cuda.runtime.getDeviceCount() < 1:
        raise RuntimeError("An NVIDIA GPU is required")
    device = cp.cuda.Device()
    name = cp.cuda.runtime.getDeviceProperties(device.id)["name"]
    return {
        "name": name.decode() if isinstance(name, bytes) else str(name),
        "compute_capability": device.compute_capability,
        "driver_api": cp.cuda.runtime.driverGetVersion(),
        "runtime": cp.cuda.runtime.runtimeGetVersion(),
        "cupy": cp.__version__,
    }


def _case(na, options):
    args = _scene(na, options.frames, options.small)
    rc, cr, angles, start, grid, geom = args
    row = {"angles": na, "channel_shape": list(rc.shape), "grid": list(map(len, grid))}
    cpu = {m: partial(ensemble_pd_from_channels, *args, method=m, use_cuda=False) for m in METHODS}
    references = {m: cpu[m]() for m in METHODS}
    for volume in references.values():
        _error(volume, volume)
    if options.numpy_only:
        row["numpy"] = _paired(cpu, options.warmup, options.repeat)
        return row

    import cupy as cp

    from rcabeam.gpu import EnsembleWorkspace

    # Each mode has different units. Always compare against its own NumPy result.
    full = {m: partial(ensemble_pd_from_channels, *args, method=m) for m in METHODS}
    workspaces = {m: EnsembleWorkspace(rc.shape, angles, start, grid, geom, method=m) for m in METHODS}
    device_inputs = (cp.asarray(rc), cp.asarray(cr))
    for workspace in workspaces.values():
        workspace.pack(*device_inputs)
    cp.cuda.Stream.null.synchronize()
    resident = {m: ws.reconstruct for m, ws in workspaces.items()}
    row["parity"] = {}
    for m in METHODS:
        row["parity"][m] = {
            "end_to_end": _error(full[m](), references[m]),
            "resident": _error(cp.asnumpy(resident[m]()), references[m]),
        }
    # reconstruct() synchronizes the default stream before returning. The
    # one-shot call returns a NumPy volume after copying the result to the host.
    row["resident"] = _paired(resident, options.warmup, options.repeat)
    row["end_to_end"] = _paired(full, options.warmup, options.repeat)
    return row


def main(argv=None):
    """Run parity and timing checks without silently falling back to CPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numpy-only", action="store_true", help="Time the CPU references only. No CUDA parity check.")
    parser.add_argument("--small", action="store_true", help="Use a 9 by 3 by 5 grid instead of 33 by 5 by 25.")
    parser.add_argument("--frames", type=int, default=35)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args(argv)
    if options.frames < 1 or options.warmup < 1 or options.repeat < 2 or options.repeat % 2:
        parser.error("Use positive frames and warmups and an even repeat count of at least two")
    gpu = None if options.numpy_only else _gpu_info()
    report = {
        "backend": "numpy" if options.numpy_only else "cuda",
        "gpu": gpu,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "processor": platform.processor(),
        "platform": platform.system(),
        "warmup": options.warmup,
        "repeat": options.repeat,
        "seed": SEED,
        "tolerance": TOLERANCE if gpu else None,
        "cases": [],
    }
    print(report["backend"], gpu or report["processor"], flush=True)
    for na in ANGLES:
        row = _case(na, options)
        report["cases"].append(row)
        if "parity" in row:
            print(na, "parity", row["parity"])
        for stage in ("numpy", "resident", "end_to_end"):
            if stage in row:
                times = row[stage]
                print(
                    na,
                    stage,
                    *(f"{m} {times[m]['median_ms']:.3f} ms" for m in METHODS),
                    f"paired change {times['median_paired_change_pct']:+.2f}%",
                    flush=True,
                )
    save_report(report, options.output)
    return report


if __name__ == "__main__":
    main()
