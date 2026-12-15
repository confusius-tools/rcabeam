---
hide:
    - navigation
icon: lucide/users
---

# Community

rcabeam is developed in the open. This page gathers ways to contribute, report issues,
and connect with the people maintaining the project.

## Core Developers

<div class="grid cards" markdown>

-   [:fontawesome-brands-github: **Samuel Le Meur-Diebolt**](https://github.com/sdiebolt)

    ---

    Postdoctoral researcher,
    [Cortexlab](https://www.ucl.ac.uk/brain-sciences/cortexlab).

-   [:fontawesome-brands-github: **Henri Leroy**](https://github.com/hacheleroy)

    ---

    Department of Electrical Engineering,
    [EPFL](https://www.epfl.ch).

</div>

## Contributing

We welcome contributions to rcabeam. This guide will help you get started.

### Getting Started

1. Open an issue to discuss your idea or bug fix.
2. Fork the repository on GitHub.
3. Clone your fork locally.
4. Set up the development environment.
5. Make your changes.
6. Submit a pull request.

### Development Installation

The CUDA extension is built at install time, so the CUDA toolkit (`nvcc`) must be on the
path. See [Installation](user-guide/installation.md) to work without a GPU.

```bash
# Clone your fork
git clone https://github.com/<your-username>/rcabeam.git
cd rcabeam

# Install with development dependencies
uv sync --locked --extra gpu --group dev

# Run tests
just test

# Run pre-commit hooks
just pre-commit
```

### Code Style

- Use [ruff](https://docs.astral.sh/ruff/) for linting and formatting.
- Run pre-commits (e.g., using [prek](https://prek.j178.dev/)) and tests before
  committing.
- Add tests for new functionality, and compare CUDA kernels against their NumPy
  references.
- Update documentation as needed.

### Benchmarks and Validation

Changes to the kernels should not slow them down or make them less accurate. Run
`just bench --output before.json` before and `just bench --output after.json` after
your change, compare them with `just bench --compare before.json after.json`, and
run the relevant [validation](https://github.com/confusius-tools/rcabeam/tree/main/validation) scripts.

### Documentation

Documentation is built and checked on GitHub Actions for every pull request. Pushes to
`main` deploy the `dev` documentation, and release tags deploy the released version as
`latest`. The build reads the sources without compiling the CUDA extension.

To build and serve the docs locally:

```bash
just serve-docs
```

### Reporting Issues

If you find a bug or have a feature request:

1. Check if the issue already exists.
2. Create a new issue with a clear description.
3. Include steps to reproduce (for bugs).
4. Include code examples if applicable.
