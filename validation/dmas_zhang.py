"""Compare both DMAS modes on identical deterministic IQ data.

Run python -m validation.dmas_zhang [--cuda] [--json results.json] from the
repository root. These are point and noise probes using rcabeam's simulator,
independent of Field II. No tissue or clutter filtering is involved.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rcabeam import RCAGeometry, ensemble_pd_from_channels, simulate_point


def _maps(args, cuda, errors):
    for method in ("dmas", "dmas_zhang"):
        values = ensemble_pd_from_channels(*args, method=method, use_cuda=False)
        if cuda:
            gpu = ensemble_pd_from_channels(*args, method=method)
            relative = np.linalg.norm(gpu - values) / np.linalg.norm(values)
            if not np.isfinite(relative) or relative > 1e-3:
                raise AssertionError(f"{method} relative L2 error: {relative}")
            errors[method] = max(errors.get(method, 0), float(relative))
        yield method, values.astype(float)


def _profiles(cuda, errors):
    # Simulate the full acquisition once, then take the central eight angles.
    el = (np.arange(128) - 63.5) * 0.2e-3
    geom = RCAGeometry(el, el, fs=24e6, f_demod=6e6, fnumber=1.0)
    angles = np.deg2rad((np.arange(32) - 15.5) * 0.6)
    x = np.arange(-800, 801) * 5e-6
    grid = (x, np.array([0.02]), np.zeros(1))
    inputs = [
        simulate_point(geom, angles, (0.0, 0.02, 0.0), 1024, 0.0, cfg, bandwidth_hz=3.6e6) for cfg in ("RC", "CR")
    ]
    # CUDA receives float32 coordinates. Use the same values for NumPy so
    # channels exactly on the F-number boundary get the same mask.
    geom = RCAGeometry(el.astype(np.float32), el.astype(np.float32), fs=geom.fs, f_demod=geom.f_demod, fnumber=1.0)
    grid = tuple(axis.astype(np.float32) for axis in grid)
    angles = angles.astype(np.float32)
    profiles = {}
    for na in (8, 32):
        select = slice(16 - na // 2, 16 + na // 2)
        rc, cr = (v[:, :, select, None] for v in inputs)
        profiles[na] = {}
        for method, volume in _maps((rc, cr, angles[select], 0.0, grid, geom), cuda, errors):
            # Put the mean response and mean power on a common amplitude scale.
            amp = np.sqrt(volume.ravel()) if method == "dmas_zhang" else volume.ravel()
            db = 20 * np.log10(np.maximum(amp / amp.max(), 1e-15))
            mid = len(x) // 2
            half = db[mid:]
            k = np.flatnonzero(half < -3)[0]
            crossing = k - 1 + (half[k - 1] + 3) / (half[k - 1] - half[k])
            profiles[na][method] = {
                "width_3db_mm": float(2 * crossing * 0.005),
                "max_db_0p60_to_0p75_mm": float(half[120:151].max()),
                "max_db_0p50_to_3_mm": float(half[100:601].max()),
                "zeros": int(np.count_nonzero(amp == 0)),
                "x_mm": (x[mid:] * 1e3).round(5).tolist(),
                "level_db": half.round(5).tolist(),
            }
    return profiles


def _weak_signal(cuda, errors):
    # One voxel, identical delays, 16 + 16 channels, 8 angles. Each observation
    # has unit complex noise power. Reuse each noise realization at every SNR.
    el = np.zeros(16)
    geom = RCAGeometry(el, el, c=2, fs=1, f_demod=0, fnumber=None)
    grid = (np.zeros(1), np.ones(1), np.zeros(1))
    rng = np.random.default_rng(746)
    stats = {}
    for _ in range(20):
        shape = (2, 500, 16, 8)
        noise = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)
        for snr in ("noise", "-30", "-25", "-20", "-15"):
            amp = 0 if snr == "noise" else 10 ** (int(snr) / 20)
            raw = (noise + amp).astype(np.complex64).transpose(0, 2, 3, 1)
            rc, cr = (np.stack((v, v)) for v in raw)
            for method, volume in _maps((rc, cr, np.zeros(8), 0.0, grid, geom), cuda, errors):
                stats.setdefault(snr, {}).setdefault(method, []).append(volume.item())
    out = {}
    for snr, methods in stats.items():
        out[snr] = {}
        for method, observations in methods.items():
            ratio = np.mean(observations) / np.mean(stats["noise"][method])
            db = (10 if method == "dmas_zhang" else 20) * np.log10(ratio)
            out[snr][method] = {"output": float(np.mean(observations)), "db_above_noise": float(db)}
    return out


def main():
    """Report profiles and output levels relative to a noise-only acquisition."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="Also check the CUDA results against NumPy")
    parser.add_argument("--json", type=Path, help="Save full profiles and metrics")
    args = parser.parse_args()
    errors = {}
    profiles = _profiles(args.cuda, errors)
    weak = _weak_signal(args.cuda, errors)
    result = {"profiles": profiles, "weak_signal": weak, "cuda_max_relative_l2": errors or None}
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for na, modes in profiles.items():
        for method, metrics in modes.items():
            print(na, method, {k: v for k, v in metrics.items() if not isinstance(v, list)})
    print("Weak signal", weak)
    if errors:
        print("CUDA vs NumPy, maximum relative L2", errors)


if __name__ == "__main__":
    main()
