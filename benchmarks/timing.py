"""Benchmark the RCA beamformers, each with channel clutter filtering, on one synthetic scene."""

import importlib
from pathlib import Path

from rich.console import Console

from benchmarks.common import VARIANTS, save_report, workload, workload_parser
from benchmarks.report import MODE_LABELS, build_report, compare, load, matrix, render
from support import probe

SUITES = ("pipeline", "xdoppler-rc-fmas", "st-sw", "dmas")
# Real-time goal: one 200-frame ensemble at 500 Hz must be processed before the next one.
TARGETS = {"frames": 200, "prf_hz": 500, "budget_ms": 400}


def main(argv=None):
    """Run every suite, or compare two saved reports, and print the result.

    Arguments are validated before the GPU modules are imported.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments; defaults to ``sys.argv``.

    Returns
    -------
    dict, list of dict or None
        The report, the reports of ``--sweep``, or None with ``--compare``.
    """
    parser = workload_parser(__doc__)
    parser.add_argument(
        "--interpolation",
        choices=("nearest", "linear", "cubic"),
        default="linear",
        help="fast-time interpolation; hybrid DMAS always uses linear (default: linear)",
    )
    parser.add_argument(
        "--sampling-mode",
        choices=tuple(probe.SAMPLING_MODES),
        default=probe.DEFAULT_MODE,
        help=f"Verasonics IQ sampling mode: BS100BW is 15 MS/s, NS200BW 30 MS/s (default: {probe.DEFAULT_MODE})",
    )
    parser.add_argument(
        "--filter",
        choices=VARIANTS,
        default="svd-single",
        help="clutter filter: direct SVD or Gram eigendecomposition, by precision (default: svd-single)",
    )
    parser.add_argument(
        "--mode",
        choices=tuple(MODE_LABELS),
        default="rebuild",
        help="rebuild everything in each trial, or loop over ensembles as an acquisition would, with int16 "
        "input from pinned memory and persistent buffers (default: rebuild)",
    )
    parser.add_argument(
        "--sweep",
        type=Path,
        metavar="DIR",
        help="run every filter in both modes, saving one report per case in DIR and reusing those already "
        "there, then print the time of every method with every filter",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("BEFORE", "AFTER"),
        help="compare two reports saved with --output instead of running",
    )
    parser.add_argument("--dmas-frame-chunk", type=int, default=128, help="frames per hybrid DMAS batch (default: 128)")
    args = parser.parse_args(argv)
    if args.compare:
        try:
            before, after = (load(path) for path in args.compare)
            compare(Console(), before, after, labels=tuple(path.name for path in args.compare))
        except (OSError, ValueError) as error:  # ValueError includes malformed JSON.
            parser.error(str(error))
        return None
    options = workload(parser, args) | dict(sampling_mode=args.sampling_mode)
    if args.angles < 2:
        parser.error("St-SW requires at least two angles")
    if args.dmas_frame_chunk < 1:
        parser.error("The DMAS frame chunk must be positive")

    def run(variant, mode):
        # Imported only now so that --help, argument errors and saved sweeps work without a GPU.
        families = importlib.import_module("benchmarks.families")
        suites = {
            suite: families.run(
                family=suite,
                variant=variant,
                mode=mode,
                **options,
                interpolation=args.interpolation,
                frame_chunk=args.dmas_frame_chunk,
            )
            for suite in SUITES
        }
        shape = suites["pipeline"].get("grid")
        description = options | dict(
            filter=variant,
            mode=mode,
            interpolation=args.interpolation,
            dmas_frame_chunk=args.dmas_frame_chunk,
            grid_shape=" x ".join(map(str, shape)) if shape else f"{args.grid} lateral",
        )
        return build_report(suites, description, TARGETS)

    console = Console()
    if args.sweep:
        args.sweep.mkdir(parents=True, exist_ok=True)
        reports = []
        for mode in MODE_LABELS:
            for variant in VARIANTS:
                path = args.sweep / f"{mode}_{variant}.json"
                if not path.exists():
                    console.print(f"Running {variant}, {MODE_LABELS[mode]}...")
                    save_report(run(variant, mode), path)
                reports.append(load(path))
        matrix(console, reports)
        return reports
    report = run(args.filter, args.mode)
    render(console, report)
    save_report(report, args.output)
    return report


if __name__ == "__main__":
    main()
