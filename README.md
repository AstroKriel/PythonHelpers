# PythonHelpers (`jormi`; the World Serpent)

`jormi` (short for Jormungandr) is a utility library for computing all kinds of MHD turbulence related statistics, including:
- vector field decompositions (e.g., Helmholtz and Frenet-Serret basis)
- 1D and 3D power spectra
- 1D and joint probability density functions
- differential operators (e.g., curl, divergence)

as well as providing general utilities for fitting data series, managing figures, type-safe I/O, and runtime type checking. It serves as a base layer for many of my simulation-specific libraries that add interfaces on top.

## Getting set up

`jormi` is typically used as a submodule within the [Asgard](https://github.com/AstroKriel/Asgard) project. You can, however, clone this repository directly for standalone development:

```bash
git clone git@github.com:AstroKriel/PythonHelpers.git jormi  # clone and rename
cd jormi
uv sync
```

To make `jormi` importable from other projects, install it in editable mode:

```bash
uv pip install -e .
```

To volume render 3D scalar fields with [`hlidskjalf`](https://github.com/AstroKriel/SceneRenderer), as in `demos/ww_fields/render_3d_fields.py`, also install the optional `render` dependencies: depend on `jormi[render]` rather than `jormi`. `uv sync` already includes them.

## Running the test suite

Run the suite of unit tests:

```bash
uv run pytest
```

Run the suite of validation tests:

```bash
uv run vtests/run_all.py
```

## Project layout

```text
jormi/
├── demos/  # example scripts
│   ├── ww_fields/  # examples for the field models
│   └── ww_plots/  # examples for the plotting helpers
├── src/
│   └── jormi/  # package root (ww_ = "working with")
│       ├── ww_arrays/  # array operations (norms, masking, and PDFs) and 3D field-array operations
│       ├── ww_data/  # fitting and interpolating data series
│       ├── ww_fields/  # 2D/3D scalar/vector field models + operators, spectra, and decompositions (wrappers over array operations)
│       ├── ww_fns/  # function decorators and parallel dispatch
│       ├── ww_io/  # file I/O (CSV and JSON), logging, shell commands
│       ├── ww_jobs/  # HPC (PBS and SLURM) job submission
│       ├── ww_plots/  # mpl figures, styling, colormaps, annotations
│       ├── ww_types/  # type hints, enums, and positional types
│       ├── ww_validation/  # runtime validation for arrays, types, enums, and positions
│       ├── ww_dicts.py  # dict helpers
│       ├── ww_lists.py  # list helpers
│       └── ww_stats.py  # statistics helpers
├── utests/  # unit tests
├── vtests/  # validation tests
├── pyproject.toml  # project metadata and dependencies
├── uv.lock  # pinned dependency versions
└── README.md  # this file
```

## License

This project is licensed under the MIT License; see the [LICENSE.md](./LICENSE.md) file for details.
