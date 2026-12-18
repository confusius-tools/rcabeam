"""Time each beamformer with channel clutter filtering on the same synthetic clutter scene.

A trial covers upload, clutter filtering, beamforming and download. One untimed warm-up run compiles
the kernels and gives the reference output that later trials must reproduce.

The "rebuild" mode uploads complex64 channels and rebuilds every buffer in each trial. The
"acquisition" mode processes consecutive ensembles as an acquisition loop would: int16 (I, Q) from
pinned host memory, with the device buffers and the workspaces kept between ensembles.
"""

from random import Random
from statistics import median
from time import perf_counter

import cupy as cp
import cupyx
import numpy as np

from benchmarks.clutter_pipeline import timed_filtered_opw, variant_basis
from benchmarks.common import failed, precision, relative_l2
from rcabeam.dmas.hybrid import HybridDmasWorkspace
from rcabeam.gpu import EnsembleWorkspace
from rcabeam.gpu_clutter import apply_temporal_filter, svd_clutter_filter
from support import probe
from support.clutter_scene import clutter_scene
from support.gpu_monitor import TELEMETRY_KEY, monitor_gpu
from support.scene import hybrid_dmas, native_maps, target_voxels

# Interleaved (I, Q) int16 to complex64 I - jQ, the Verasonics convention of `rcabeam.iq`.
_iq_from_int16 = cp.ElementwiseKernel(
    "raw int16 pairs",
    "complex64 iq",
    "iq = complex<float>(pairs[2 * i], -(float)pairs[2 * i + 1])",
    "benchmark_iq_from_int16",
)


def _opw(raw, scene, bus, repeat, variant, rank_start, rank_stop, interpolation):
    """OPW through `benchmarks.clutter_pipeline`, which also times its stages."""
    trials = []
    for _ in range(repeat + 1):
        trial = timed_filtered_opw(
            raw,
            scene,
            bus,
            domain="channel",
            variant=variant,
            rank_start=rank_start,
            rank_stop=rank_stop,
            interpolation=interpolation,
        )
        if failed(trial):
            return trial
        if not np.isfinite(trial.pop("power")).all():
            raise ValueError("Nonfinite PD")
        del trial["basis"]
        trials.append(trial)
    return {"grid": [len(v) for v in scene.grid], "trials": trials[1:]}


def _methods(family, scene, interpolation, frame_chunk):
    """Map each method of a family to a function of the filtered device channels."""
    grid, geom, angles = scene.grid, scene.geom, scene.angles

    def native(method):
        return lambda data: native_maps(data, grid, geom, angles, method, interpolation)[0]

    if family == "xdoppler-rc-fmas":
        return {"xdoppler": native("xdoppler"), "rc_fmas": native("rc_fmas")}
    if family == "st-sw":
        return {"conventional": native("st_sw")}
    if family == "dmas":
        return {
            "conventional": native("dmas"),
            "hybrid": lambda data: hybrid_dmas(data, grid, geom, angles, frame_chunk=frame_chunk),
        }
    raise ValueError(f"Unknown method family {family}")


def _clutter_filter(inputs, variant, rank_start, rank_stop):
    """Filter device channels with one of `benchmarks.common.VARIANTS`."""
    if variant.startswith("svd"):
        return svd_clutter_filter(
            inputs, method="svd", precision=precision(variant), rank_start=rank_start, rank_stop=rank_stop
        )
    return apply_temporal_filter(inputs, variant_basis(inputs, variant)[1], rank_start=rank_start, rank_stop=rank_stop)


def _acquisition_methods(family, scene, shape, interpolation, frame_chunk):
    """As `_methods`, plus OPW, with every workspace built once."""

    def persistent(method):
        workspace = EnsembleWorkspace(
            shape, scene.angles, probe.T_START_S, scene.grid, scene.geom, method=method, interpolation=interpolation
        )

        def reconstruct(data):
            workspace.pack(*data)
            return cp.asnumpy(workspace.reconstruct())

        return reconstruct

    if family == "pipeline":
        return {"opw": persistent("opw")}
    if family == "xdoppler-rc-fmas":
        return {"xdoppler": persistent("xdoppler"), "rc_fmas": persistent("rc_fmas")}
    if family == "st-sw":
        return {"conventional": persistent("st_sw")}
    if family == "dmas":
        hybrid = HybridDmasWorkspace(
            shape, scene.angles, probe.T_START_S, scene.grid, scene.geom, frame_chunk=frame_chunk
        )
        return {"conventional": persistent("dmas"), "hybrid": lambda data: cp.asnumpy(hybrid.reconstruct(*data))}
    raise ValueError(f"Unknown method family {family}")


def _acquire(methods, raw, bus, repeat, variant, rank_start, rank_stop):
    """Time `repeat` consecutive ensembles per method, after one warm-up ensemble.

    Returns the records of `run` and the warm-up maps by method.
    """
    # The channels are rescaled to a quarter of the int16 range, as a receive gain would set them.
    scale = 2**13 / max(float(np.abs(part).max()) for array in raw for part in (array.real, array.imag))
    host = []
    for array in raw:
        pinned = cupyx.empty_pinned((*array.shape, 2), np.int16)
        np.rint(array.real * scale, out=pinned[..., 0], casting="unsafe")
        np.rint(-array.imag * scale, out=pinned[..., 1], casting="unsafe")
        host.append(pinned)
    device = [cp.empty(array.shape, cp.int16) for array in host]
    iq = tuple(cp.empty(array.shape, cp.complex64) for array in raw)
    results, warm = {}, {}
    for name, method in methods.items():
        totals, uploads, filters = [], [], []
        # One monitor per method: starting nvidia-smi between ensembles would let the GPU idle.
        with monitor_gpu(bus) as samples:
            for trial in range(repeat + 1):
                cp.cuda.Stream.null.synchronize()
                begin = perf_counter()
                for source, target, out in zip(host, device, iq, strict=True):
                    target.set(source)
                    _iq_from_int16(target, out)
                cp.cuda.Stream.null.synchronize()
                uploaded = perf_counter()
                filtered = _clutter_filter(iq, variant, rank_start, rank_stop)
                cp.cuda.Stream.null.synchronize()
                filtered_at = perf_counter()
                volume = method(filtered)
                end = perf_counter()
                del filtered
                if trial == 0:
                    if not np.isfinite(volume).all():
                        raise ValueError(f"Nonfinite output for {name}")
                    warm[name] = volume
                    continue
                np.testing.assert_allclose(volume, warm[name], rtol=0.002, atol=0.002)
                totals.append((end - begin) * 1e3)
                uploads.append((uploaded - begin) * 1e3)
                filters.append((filtered_at - uploaded) * 1e3)
        results[name] = {
            "trials_ms": totals,
            "stages_ms": {"upload_ms": uploads, "filter_ms": filters},
            TELEMETRY_KEY: samples,
        }
    return results, warm


def _time(method, raw, variant, rank_start, rank_stop):
    """Run one method from host channels, returning its map and stage times in milliseconds."""
    cp.get_default_memory_pool().free_all_blocks()
    cp.cuda.Stream.null.synchronize()
    begin = perf_counter()
    inputs = tuple(map(cp.asarray, raw))
    cp.cuda.Stream.null.synchronize()
    uploaded = perf_counter()
    filtered = _clutter_filter(inputs, variant, rank_start, rank_stop)
    cp.cuda.Stream.null.synchronize()
    filtered_at = perf_counter()
    volume = method(filtered)
    end = perf_counter()
    return volume, ((end - begin) * 1e3, (uploaded - begin) * 1e3, (filtered_at - uploaded) * 1e3)


def _dmas_errors(volume, reference, grid):
    """Relative L2 error and peak ratio near each target, against the conventional DMAS map."""
    peaks = []
    for voxel in target_voxels(grid):
        region = tuple(slice(max(0, i - 1), i + 2) for i in voxel)
        peak = reference[region].max()
        peaks.append(float(volume[region].max() / peak) if peak else None)
    return {"relative_l2": {"response": relative_l2(volume, reference)}, "target_peak_ratios": peaks}


def run(
    *,
    family,
    variant,
    mode,
    grid,
    elements,
    angles,
    frames,
    repeat,
    rank_start,
    rank_stop,
    sampling_mode,
    interpolation,
    frame_chunk,
):
    """Time the methods of one family on the clutter scene.

    Parameters
    ----------
    family : str
        One of `benchmarks.timing.SUITES`; "pipeline" is OPW.
    variant : str
        Clutter filter, one of `benchmarks.common.VARIANTS`.
    mode : {"rebuild", "acquisition"}
        Whether each trial rebuilds everything or continues an acquisition loop; see the module docstring.
    grid, elements, angles, frames : int
        Scene size, see `support.clutter_scene.clutter_scene`.
    repeat : int
        Timed trials per method.
    rank_start, rank_stop : int
        Kept SVD modes.
    sampling_mode : str
        Verasonics IQ sampling mode.
    interpolation : str
        Fast-time interpolation; hybrid DMAS always uses linear.
    frame_chunk : int
        Frames per hybrid DMAS batch.

    Returns
    -------
    dict
        Trials and stage times per method, or a skipped/failed record for OPW.
    """
    scene = clutter_scene(grid, elements, angles, frames, sampling_mode=sampling_mode)
    raw = scene.channels()
    bus = cp.cuda.Device().pci_bus_id
    report = {
        "filter": variant,
        "mode": mode,
        "sampling_mode": sampling_mode,
        "channel_shape": list(raw[0].shape),
        "rank_start": rank_start,
        "rank_stop": rank_stop,
    }
    if mode == "acquisition":
        methods = _acquisition_methods(family, scene, raw[0].shape, interpolation, frame_chunk)
        results, warm = _acquire(methods, raw, bus, repeat, variant, rank_start, rank_stop)
        if family == "pipeline":
            record = results["opw"]
            stages = record["stages_ms"]
            trials = [
                {"total_ms": total, "stages_ms": {"raw_h2d_ms": upload, "clutter_ms": filtering}}
                for total, upload, filtering in zip(
                    record["trials_ms"], stages["upload_ms"], stages["filter_ms"], strict=True
                )
            ]
            return report | {
                "interpolation": interpolation,
                "grid": [len(v) for v in scene.grid],
                "trials": trials,
                TELEMETRY_KEY: record[TELEMETRY_KEY],
            }
    elif family == "pipeline":
        return (
            report
            | {"interpolation": interpolation}
            | _opw(raw, scene, bus, repeat, variant, rank_start, rank_stop, interpolation)
        )
    else:
        methods = _methods(family, scene, interpolation, frame_chunk)
        warm, results = (
            {},
            {name: {"trials_ms": [], "stages_ms": {"upload_ms": [], "filter_ms": []}} for name in methods},
        )
        order, rng = list(methods), Random(42)
        for trial in range(repeat + 1):
            rng.shuffle(order)
            for name in order:
                with monitor_gpu(bus) as samples:
                    volume, (total, upload, filtering) = _time(methods[name], raw, variant, rank_start, rank_stop)
                if trial == 0:
                    if not np.isfinite(volume).all():
                        raise ValueError(f"Nonfinite {family} output for {name}")
                    warm[name] = volume
                    continue
                np.testing.assert_allclose(volume, warm[name], rtol=0.002, atol=0.002)
                record = results[name]
                record["trials_ms"].append(total)
                record["stages_ms"]["upload_ms"].append(upload)
                record["stages_ms"]["filter_ms"].append(filtering)
                record.setdefault(TELEMETRY_KEY, []).extend(samples)
    for name, record in results.items():
        record["median_ms"] = median(record["trials_ms"])
        if family == "dmas":
            reference = warm["conventional"].astype(np.float64)
            record.update(_dmas_errors(warm[name], reference, scene.grid))
    report = dict(report, interpolation=interpolation, methods=results)
    if family == "dmas":
        report["frame_chunk"] = frame_chunk
    return report
