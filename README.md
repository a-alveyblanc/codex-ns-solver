# grudge Navier-Stokes solver

This repository contains a deliberately naive 2D incompressible Navier-Stokes
solver built with `grudge`. The implementation is inspired by the
pressure-projection structure used in the Hesthaven/Warburton DG MATLAB
examples, especially the `CurvedINS2D` splitting workflow, but simplified to a
periodic Taylor-Green vortex on `[0, 2pi]^2` with explicit advection and
diffusion.

The pressure solve here is the projection pressure used to enforce
incompressibility. It is useful for the correction step, but with this
first-order split it should not be treated as a validated approximation of the
closed-form Taylor-Green pressure field.

## Repository layout

- `src/ns_solver/grudge_navier_stokes.py`: solver and CLI entry point
- `scripts/generate_readme_visual.py`: generates the README solve visualization
- `tests/test_taylor_green.py`: smoke test
- `environment.yml`: conda environment for local use and CI
- `.github/workflows/tests.yml`: GitHub Actions test workflow

## Visualization

![Taylor-Green pressure field](docs/assets/taylor-green-pressure-field.svg)

This figure comes from a denser DG run with `12x12` elements at polynomial
order `2`. The background is the projection pressure field, and the overlaid
streamlines and vectors show the velocity field.

## Environment

The tested environment is captured in `environment.yml`. In this workspace, the
solver was exercised with a project-local conda environment at `.conda-env`.

To recreate it elsewhere:

```bash
conda env create -f environment.yml -p .conda-env
.conda-env/bin/pip install -e . --no-build-isolation
```

## Run

```bash
XDG_CACHE_HOME=$PWD/.cache .conda-env/bin/python -m ns_solver.grudge_navier_stokes
```

Or, after installation:

```bash
XDG_CACHE_HOME=$PWD/.cache .conda-env/bin/ns-solver
```

## Test

```bash
XDG_CACHE_HOME=$PWD/.cache .conda-env/bin/python -m pytest
```

To regenerate the README figure:

```bash
XDG_CACHE_HOME=$PWD/.cache .conda-env/bin/python scripts/generate_readme_visual.py
```

The solver now prefers an OpenCL GPU automatically when one is visible to
PyOpenCL. You can also force device selection with `NS_SOLVER_CL_DEVICE=<name-fragment>`.

## GitHub

To initialize a new repository from this directory:

```bash
git init
git add .
git commit -m "Initial commit"
```

The local environments, caches, and generated Python artifacts are ignored via
`.gitignore`.
