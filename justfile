# Common tasks. Everything runs from the repository root through uv.

default: test

test:
    uv run --no-sync pytest -q

fmt:
    uvx ruff format .

# Examples.
quickstart:
    uv run --no-sync python -m examples.quickstart

visualize *args:
    uv run --no-sync python -m examples.visualize {{args}}

# Benchmarks: how fast.
bench *args:
    uv run --no-sync python -m benchmarks.timing {{args}}

bench-clutter *args:
    uv run --no-sync python -m benchmarks.clutter {{args}}

storage *args:
    uv run --no-sync python -m benchmarks.storage_estimate {{args}}

# Validation: how accurate, against ground truth.
validate-interpolation *args:
    uv run --no-sync python -m validation.interpolation {{args}}

validate-ball *args:
    uv run --no-sync python -m validation.spinning_ball {{args}}

compare-bti *args:
    uv run --no-sync python -m validation.bti_compare {{args}}

lint:
    uv run --no-sync prek run --all-files

# Documentation. The project is not built: griffe reads the sources, so no CUDA toolkit is needed. The inexact sync
# keeps an existing build and the other extras.
docs-deps:
    uv sync --locked --inexact --no-install-project --group docs

docs: docs-deps
    uv run --no-sync zensical build --strict

serve-docs: docs-deps
    uv run --no-sync zensical serve

clean-docs:
    rm -rf site .cache
