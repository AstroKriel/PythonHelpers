# PythonHelpers (`jormi`; the World Serpent)

Analysing simulations of magnetised turbulence takes the same building blocks each time: differential operators, power spectra, probability density functions, and decompositions of vector fields, such as Helmholtz and Frenet-Serret. `jormi`, short for Jormungandr, provides these for fields on uniform grids, along with volume rendering, fits to data series, file I/O, and job submission. Its figures are drawn with [`saga`](https://github.com/AstroKriel/FigureManager). It does not read the output of any particular code; libraries for that build on top of it.

---

## Getting set up

`jormi` is typically used as a submodule within the [Asgard](https://github.com/AstroKriel/Asgard) project. To work on it by itself, clone the repository and install it with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/AstroKriel/PythonHelpers.git jormi
cd jormi
uv sync
```

To also open 3D fields in a window, add `pygame-ce`:

```bash
uv sync --extra interactive
```

To use that clone from another project, run this from the other project:

```bash
uv add --editable <path/to/jormi>
```

---

## Quick start

### Computing a power spectrum

A field holds its values together with the domain that they cover. This makes a random field with a Kolmogorov spectrum, and measures that spectrum:

```python
from heimdall import bounds_types
from jormi.ww_arrays.uniform_grid.farrays_3d import generate_farrays
from jormi.ww_fields.uniform_grid.fields_3d import compute_spectra, domain_models, field_models

unit_bounds = bounds_types.StrictlyIncreasingBounds(
    lower=0.0,
    upper=1.0,
)
domain = domain_models.UniformGridDomain_3D(
    periodicity=(True, True, True),
    resolution=(64, 64, 64),
    domain_bounds=(unit_bounds, unit_bounds, unit_bounds),
)
sfield_3d = field_models.ScalarField_3D.from_3d_sarray(
    sarray_3d=generate_farrays.generate_powerlaw_random_3d_sarray(
        resolution=domain.resolution,
        spectrum_exponent=-5.0 / 3.0,
    ),
    uniform_grid_domain_3d=domain,
    field_name="density",
    latex_label=r"\rho",
)
power_spectrum = compute_spectra.compute_isotropic_power_spectrum_field(sfield_3d)
```

### Volume rendering a 3D scalar field

```bash
uv run demos/ww_fields/demo_render_3d_fields.py
```

This saves pictures of a field over a cube and over a long box, drawn with [`hlidskjalf`](https://github.com/AstroKriel/SceneRenderer). To explore them in a window instead, change `VIEW` in the script. For a field of your own, `render_fields.create_3d_sfield_scene` makes the scene, and `render_fields.create_domain_camera` a camera that sees all of it.

### Drawing the lines of a 2D vector field

```bash
uv run demos/ww_fields/demo_plot_2d_lic.py
```

This draws the lines of a random magnetic field over its strength, with a line integral convolution (LIC) from [`vegtamr`](https://github.com/AstroKriel/LineIntegralConvolutions). For a field of your own, pass the output of `compute_lic.compute_lic_sfield` to `plot_fields.plot_2d_sfield` as `texture_sfield_2d`. Its one setting, `stroke_multiple`, sets the length of the strokes along the lines, as a multiple of the correlation length of the field. For any other setting, call `vegtamr` directly.

### Running every demo

```bash
uv run demos/run_all.py
```

---

## Running the test suite

Run the unit tests:

```bash
uv run pytest
```

Run the validation tests:

```bash
uv run vtests/run_all.py
```

Each validation test compares a calculation with an answer that is known, and saves a figure of the comparison next to its script, so that you can judge the result yourself. To see one figure, run its script by itself, e.g. `uv run vtests/ww_fields/uniform_grid/fields_3d/test_powerlaw_spectrum.py`.

| Script in `vtests/` | What its figure shows |
|---|---|
| `ww_arrays/test_estimated_1d_pdfs.py` | PDFs of samples from five known distributions, for 5 to 100 bins |
| `ww_arrays/test_estimated_joint_pdf.py` | the joint PDF of samples from a tilted 2D Gaussian |
| `ww_arrays/uniform_grid/farrays_3d/test_finite_difference_convergence.py` | derivatives of second, fourth, and sixth order against the exact one, and how fast their errors fall with resolution |
| `ww_data/test_linear_fit.py` | lines fitted to noisy data against the true line |
| `ww_data/test_series_interpolation.py` | splines through a few samples of a known function against that function |
| `ww_fields/uniform_grid/fields_2d/test_correlation_length.py` | correlation lengths measured in random fields against the length that each was made with, and how the box and the cells limit them |
| `ww_fields/uniform_grid/fields_3d/test_plane_wave_spectrum.py` | the power spectrum of a sum of plane waves against the exact one |
| `ww_fields/uniform_grid/fields_3d/test_powerlaw_spectrum.py` | the power spectra of random fields against the power law that each was made with |
| `ww_fields/uniform_grid/fields_3d/test_helmholtz_decomposition.py` | vector fields split into their divergence, solenoidal, and bulk parts, where each part is known |
| `ww_fields/point_cloud/fields_3d/test_gradient_wls_convergence.py` | gradients on scattered points against the exact gradient, and how fast their error falls with resolution |
| `ww_fields/point_cloud/fields_3d/test_gradient_wls_error_estimate.py` | the estimated error of those gradients against the true error, and which points are flagged near a jump |
| `ww_fields/point_cloud/fields_3d/test_gradient_wls_uneven_cloud.py` | the error of those gradients where the points crowd towards a centre, against evenly spread points |
| `ww_fields/point_cloud/fields_3d/test_gradient_wls_wave_resolution.py` | the error of those gradients against the number of points per wavelength |
| `ww_fields/point_cloud/fields_3d/test_resample_nearest_cell_convergence.py` | scattered points resampled onto a grid against the exact field, and how fast the error falls with resolution |

> **Note:** some of the figures need a LaTeX installation, and their tests fail without one.

---

## Project layout

```text
jormi/
├── src/jormi/  # ww_ stands for "working with"
│   ├── ww_arrays/  # operations on plain arrays: norms, derivatives, spectra, and distributions
│   ├── ww_data/  # fits and interpolation of data series
│   ├── ww_fields/  # scalar and vector fields with their domain, and operations on them
│   ├── ww_fns/  # function decorators, and running functions in parallel
│   ├── ww_io/  # CSV and JSON files
│   ├── ww_jobs/  # job submission on clusters, with PBS and SLURM
│   └── ww_types/  # type hints for 2D arrays
├── demos/  # scripts that show how to use it
├── utests/  # unit tests
└── vtests/  # validation tests
```

---

## License

This project is licensed under the MIT License; see the [LICENSE.md](./LICENSE.md) file for details.
