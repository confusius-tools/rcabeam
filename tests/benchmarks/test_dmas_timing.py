"""Guards for paired DMAS timings and numerical acceptance."""

import json

import numpy as np
import pytest

from benchmarks import dmas_zhang as bench


def test_angle_subsets_share_the_same_iq():
    small = bench._scene(8, 2, small=True)
    full = bench._scene(32, 2, small=False)
    for subset, raw in zip(small[:2], full[:2], strict=True):
        assert subset.dtype == np.complex64
        np.testing.assert_array_equal(subset, raw[:, :, 12:20, :])
    np.testing.assert_array_equal(small[2], full[2][12:20])
    assert np.prod(list(map(len, full[4]))) > 4096


def test_criteria_detect_local_and_global_errors():
    ref = np.ones(100, np.float32)
    assert bench._error(ref, ref) == {"relative_l2": 0.0, "max_abs_over_peak": 0.0}
    bad = ref.copy()
    bad[0] += 0.002  # Relative L2 alone would accept this isolated error.
    with pytest.raises(AssertionError, match="parity"):
        bench._error(bad, ref)
    sparse = np.zeros_like(ref)
    sparse[0] = 1
    with pytest.raises(AssertionError, match="parity"):
        bench._error(sparse + np.float32(0.0005), sparse)
    for invalid in [np.nan, np.inf, -1.0]:
        bad[0] = invalid
        with pytest.raises(ValueError, match="nonnegative"):
            bench._error(bad, ref)
    with pytest.raises(ValueError, match="reference"):
        bench._error(ref, np.zeros_like(ref))


def test_timings_alternate_and_exclude_warmup(monkeypatch):
    labels = []
    # One discarded warmup pair, followed by AB and BA.
    ticks = iter([0, 100, 100, 200, 200, 201, 201, 203, 203, 207, 207, 209])
    monkeypatch.setattr(bench, "perf_counter_ns", lambda: next(ticks) * 1_000_000)
    stats = bench._paired({"dmas": lambda: labels.append("a"), "dmas_zhang": lambda: labels.append("b")}, 1, 2)
    assert labels == list("baabba")
    assert stats["dmas"]["samples_ms"] == [1, 2]
    assert stats["dmas_zhang"]["samples_ms"] == [2, 4]
    assert stats["median_paired_change_pct"] == 100


def test_cpu_report_and_no_gpu_fallback(tmp_path, monkeypatch):
    def unavailable():
        raise RuntimeError("No GPU")

    monkeypatch.setattr(bench, "_gpu_info", unavailable)
    monkeypatch.setattr(bench, "ANGLES", (8,))
    path = tmp_path / "timing.json"
    with pytest.raises(RuntimeError, match="No GPU"):
        bench.main(["--output", str(path)])
    assert not path.exists()
    bench.main(["--numpy-only", "--small", "--frames", "1", "--repeat", "2", "--warmup", "1", "--output", str(path)])
    report = json.loads(path.read_text())
    assert report["backend"] == "numpy" and report["gpu"] is None
    row = report["cases"][0]
    assert row["grid"] == [9, 3, 5] and "parity" not in row
    assert row["numpy"]["dmas"]["median_ms"] > 0


@pytest.mark.cuda_extension
def test_both_gpu_paths_against_numpy(monkeypatch):
    pytest.importorskip("cupy")
    monkeypatch.setattr(bench, "ANGLES", (17,))
    report = bench.main(["--frames", "3", "--repeat", "2", "--warmup", "1"])
    row = report["cases"][0]
    assert report["gpu"]["name"]
    assert row["grid"] == [33, 5, 25]
    for stage in ("resident", "end_to_end"):
        for method in bench.METHODS:
            assert max(row["parity"][method][stage].values()) <= bench.TOLERANCE
            assert row[stage][method]["median_ms"] > 0
