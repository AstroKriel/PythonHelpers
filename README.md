# PythonHelpers (`jormi`; the World Serpent)

`jormi` is my toolkit for analysing data on fields. Most of what I use it for is simulations of magnetised turbulence, but nothing in it is specific to that. It keeps each field together with its domain, and wires up my other libraries, each of which also works by itself:

- [`saga`](https://github.com/AstroKriel/FigureManager) draws the figures
- [`hlidskjalf`](https://github.com/AstroKriel/SceneRenderer) renders 3D scenes
- [`vegtamr`](https://github.com/AstroKriel/LineIntegralConvolutions) draws field lines as textures

Here is what you can do with it:

- Volume render a 3D field
- Draw the lines of a vector field over its strength
- Split a vector field into its compressive and solenoidal parts
- Measure power spectra and correlation lengths
- Take gradients on grids or scattered points

The lines of a random magnetic field over its strength (left), and a volume render of a random density field (right):

<p align="center">
  <img src="gallery/2d-field-lic.png" width="49%" alt="The lines of a random 2D magnetic field, drawn as a texture over the strength of the field" />
  <img src="gallery/3d-field-domain=cube.png" width="49%" alt="A cube of random density, darker where it is denser, with lines along its edges" />
</p>

---

## Getting set up

Clone the repository and install it with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/AstroKriel/PythonHelpers.git jormi
cd jormi
uv sync
```

To use that clone from another project, run this from the other project:

```bash
uv add --editable <path/to/jormi>
```

---

## Quick start

### Volume rendering a 3D field

This makes a random field with a Kolmogorov spectrum, and saves a picture of it as `density.png`:

```python
from pathlib import Path

from heimdall import bounds_types
from hlidskjalf.views import render_pictures
from saga import color_palettes

from jormi.ww_fields.uniform_grid.fields_3d import (
    domain_models,
    field_models,
    generate_fields,
    render_fields,
)

unit_bounds = bounds_types.StrictlyIncreasingBounds(
    lower=0.0,
    upper=1.0,
)
domain = domain_models.UniformGridDomain_3D(
    periodicity=(True, True, True),
    resolution=(128, 128, 128),
    domain_bounds=(unit_bounds, unit_bounds, unit_bounds),
)
sfield_3d = generate_fields.generate_powerlaw_random_3d_sfield(
    uniform_grid_domain_3d=domain,
    spectrum_exponent=-5.0 / 3.0,
    field_name="density_fluctuation",
    latex_label=r"\delta\rho",
)
palette = color_palettes.SequentialPalette.from_name(
    palette_name="cmr.arctic_r",
    palette_bounds=bounds_types.IncreasingBounds(
        lower=0.1,
        upper=1.0,
    ),
    value_bounds=bounds_types.IncreasingBounds(
        lower=0.0,
        upper=float(field_models.extract_3d_sarray(sfield_3d).max()),
    ),
)
picture = render_pictures.render_picture(
    render_fields.create_3d_sfield_scene(
        sfield_3d,
        palette=palette,
    ),
    camera=render_fields.create_domain_camera(
        domain,
        num_pixels_x=800,
        num_pixels_z=600,
    ),
)
render_pictures.save_picture(
    picture,
    file_path=Path("density.png"),
)
```

### Running the demos

```bash
uv run demos/run_all.py
```

The demos draw the two fields at the top, and save the pictures next to their scripts.

---

## Running the test suite

Run the unit tests:

```bash
uv run pytest
```

Run the validation tests, which compare calculations with known answers and save figures for you to judge; some of these need LaTeX:

```bash
uv run vtests/run_all.py
```

---

## License

This project is licensed under the MIT License; see the [LICENSE.md](./LICENSE.md) file for details.
