# Installation and setup

## Installation

You can install the latest development version of `Megatop` directly from GitHub.

```bash
pip install git+https://github.com/CMBSciPol/Megatop.git
```

!!! note

    Megatop depends on [NaMaster](https://github.com/LSSTDESC/NaMaster).
    The method above will compile that package on your machine, and assumes you have installed its dependencies.
    Otherwise, we suggest installing it from [conda-forge](https://anaconda.org/conda-forge/namaster) beforehand.

    Check the [NaMaster documentation](https://namaster.readthedocs.io/en/latest/source/installation.html) for more information.

!!! tip

    Spherical harmonic transforms use [ducc](https://mtr.pages.mpcdf.de/ducc/index.html) under the hood. For best performance, it is recommended to compile this package from source by adding `--no-binary ducc0` (see https://gitlab.mpcdf.mpg.de/mtr/ducc#installation for details).

Most of the pipeline steps use [MPI](https://en.wikipedia.org/wiki/Message_Passing_Interface).
To run those, you will need the `mpi4py` package, an optional dependency.

```bash
pip install megatop[mpi] @ git+https://github.com/CMBSciPol/Megatop.git
```

Refer to the [mpi4py documentation](https://mpi4py.readthedocs.io/en/stable/install.html) for more information.

To use [Snakemake](https://snakemake.readthedocs.io/) to orchestrate the pipeline (recommended, requires Python >= 3.11):

```bash
pip install megatop[snake] @ git+https://github.com/CMBSciPol/Megatop.git
```

Both extras can be combined:

```bash
pip install "megatop[mpi,snake] @ git+https://github.com/CMBSciPol/Megatop.git"
```

## Remote data and offline clusters

Some inputs are downloaded on first use: the SO nominal hitmap, the Planck galactic mask,
HEALPix pixel window functions and PySM templates.
All of them go through the [astropy cache](https://docs.astropy.org/en/stable/utils/data.html),
so later runs read the cached copy without network access.

On clusters whose compute nodes have no internet access, fill the cache from a login node:

```bash
# optional, to avoid cluttering $HOME; set it in your job scripts too
export ASTROPY_CACHE_DIR=$WORK/astropy-cache
mkdir -p $ASTROPY_CACHE_DIR  # astropy ignores the variable if the directory does not exist
megatop-prefetch --config config.yml
```

Alternatively, the config can point at local copies: `nhits_map_path` in each map set, and
`masks_pars.input_galactic_mask` for a galactic mask file.

## Development

You should clone the [repository](https://github.com/CMBSciPol/Megatop) and install in editable mode with the `dev` dependency group.

```bash
pip install -e .[mpi] --group dev
```

The `dev` group includes [pytest](https://docs.pytest.org/en/stable/) for testing.
You can simply run the tests with

```bash
pytest
```

### Code quality checks

Our pre-commit hooks run automatically via GitHub actions.
To run them locally, you can follow these steps.

1. Install `prek` following the [documentation](https://prek.j178.dev/installation/).
2. Install hooks with

    ```bash
    prek install
    ```

3. That's it! Every commit will trigger the code quality checks.

!!! tip
    You can run hooks on demand with `prek run`.
