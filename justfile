set windows-shell := ["pwsh.exe", "-c"]

# Recipes run with --no-sync: syncing would rebuild the CUDA extension on every call. Run
# `uv sync --locked --extra gpu --group dev` after changing the CUDA or C++ sources.

# Print the help message.
@help:
    echo "Usage: just [RECIPE]\n"
    just --list

# Install the documentation dependencies without building the CUDA extension.
docs-deps:
    uv sync --locked --inexact --no-install-project --group docs

# Build documentation.
docs: docs-deps
    uv run --no-sync zensical build --strict

# Serve documentation locally for development.
serve-docs: docs-deps
    uv run --no-sync zensical serve

# Clean documentation build artifacts.
[unix]
clean-docs:
    rm -rf .cache/ site/

# Clean documentation build artifacts.
[windows]
clean-docs:
    foreach ($p in '.cache', 'site') { if (Test-Path $p) { Remove-Item -Recurse -Force $p } }

# Run all tests.
test:
    uv run --no-sync pytest

# Run tests with verbose output.
test-verbose:
    uv run --no-sync pytest -v

# Run all pre-commit hooks.
pre-commit:
    uv run --no-sync prek run --all-files

# Locate a simulated point scatterer.
quickstart:
    uv run --no-sync python -m examples.quickstart

# Compare all methods in napari.
visualize *args:
    uv run --no-sync python -m examples.visualize {{args}}

# Time the full pipeline (upload, SVD filter, beamforming) for every method.
bench *args:
    uv run --no-sync python -m benchmarks.timing {{args}}

# Benchmark the GPU clutter filters against the SVD reference.
bench-clutter *args:
    uv run --no-sync python -m benchmarks.clutter {{args}}

# Estimate storage and data rates of RCA, linear and matrix probes.
storage *args:
    uv run --no-sync python -m benchmarks.storage_estimate {{args}}

# Measure the interpolation error against the IQ sampling rate.
validate-interpolation *args:
    uv run --no-sync python -m validation.interpolation {{args}}

# Score every method on the Field II spinning ball.
validate-ball *args:
    uv run --no-sync python -m validation.spinning_ball {{args}}

# Compare Cross-BTI and FMAS-BTI with the published RCA-BTI methods.
compare-bti *args:
    uv run --no-sync python -m validation.bti_compare {{args}}

# Aliases
alias d := docs
alias cd := clean-docs
alias sd := serve-docs
alias t := test
alias tv := test-verbose
alias pc := pre-commit
