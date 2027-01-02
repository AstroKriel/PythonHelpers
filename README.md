# PythonToolkit (`jormi`; the World Serpent)

`jormi` is my core science toolkit. I mostly use it for analysing my MHD turbulence simulations, but nothing in it is specific to that. This toolkit also wires up my other libraries, each of which is also useful by itself:

- [`saga`](https://github.com/AstroKriel/FigureManager) draws the figures
- [`hlidskjalf`](https://github.com/AstroKriel/SceneRenderer) renders 3D scenes
- [`vegtamr`](https://github.com/AstroKriel/LineIntegralConvolutions) draws field lines as textures

With this toolkit you can:

- Decompose a vector field into its compressive and solenoidal parts
- Measure power spectra and correlation lengths
- Estimate 1D and joint distributions, and fit functions to data with uncertainties
- Take gradients on either grids or scattered points
- Volume render a 3D field
- Draw the lines of a vector field over its strength

A volume render of a random scalar field (left), and the lines of a random vector field over its strength (right):

<p align="center">
  <img src="gallery/3d-field-domain=cube.png" width="49%" alt="A cube filled with a random scalar field, darker where the values are higher, with a colorbar on its left" />
  <img src="gallery/2d-field-lic.png" width="49%" alt="The lines of a random 2D vector field, drawn as a texture over the strength of the field" />
</p>

---

## Getting set up

Clone the repository and install it with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/AstroKriel/PythonToolkit.git
cd PythonToolkit
uv sync
```

To use that clone from another project, run this from the other project:

```bash
uv add --editable <path/to/PythonToolkit>
```

---

## Quick start

### Running the demos

```bash
uv run demos/run_all.py
```

This runs both demos, which save their pictures next to their scripts:

- `demos/ww_fields/demo_plot_2d_lic.py` draws the lines of a random 2D vector field over its strength, for three lengths of the strokes
- `demos/ww_fields/demo_render_3d_fields.py` volume renders a random 3D scalar field, over a cube and over a long box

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
