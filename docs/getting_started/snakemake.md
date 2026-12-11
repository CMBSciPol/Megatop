# Running with Snakemake

The repository's `Snakefile` runs the whole pipeline: it orders the steps, runs independent jobs in parallel (one job per step and simulation), and only reruns what is out of date.

Snakemake is an optional dependency: `pip install megatop[snake]`.

## Basic usage

Run from the repository root, passing your config with `--configfile`:

```bash
# preview: list the jobs that would run, and why
snakemake -n --configfile paramfiles/myrun.yaml

# run the pipeline up to the r estimation, for every simulation
snakemake --cores 32 --configfile paramfiles/myrun.yaml

# same, plus all the plots
snakemake plots --cores 32 --configfile paramfiles/myrun.yaml
```

Each job writes its log to `<output_dirs.root>/logs/`, e.g. `logs/compsep_0042.log` or `logs/mock_signal_0042_SO_f093.log`.

## Parallelism and clusters

Each step reserves a fixed number of threads (1 to 4, set in the Snakefile from benchmarks), and Snakemake runs as many jobs in parallel as fit in `--cores`.
Override them for a run with `--set-threads`, e.g. `--set-threads compsep=4 noisespectra=8`; steps declared per map set are named `<step>_<map_set>`, e.g. `mock_signal_SO_f093`.
Each job's wall time, peak memory and CPU load are written to `<output_dirs.root>/benchmarks/`.
On a SLURM allocation:

```bash
salloc -N1 -c 64 -t 12:00:00
snakemake --cores $SLURM_CPUS_PER_TASK --configfile paramfiles/myrun.yaml
```

With hundreds of simulations, add `-k` (`--keep-going`) so that a failing simulation does not stop the others; running the same command again picks up only what is missing.

## What gets rerun

Snakemake compares outputs with their inputs and with the config:

| Change                                     | Rerun                                                     |
| ------------------------------------------ | --------------------------------------------------------- |
| nothing                                    | nothing                                                   |
| `map_sim_pars.n_sim` increased             | the new simulations, and plots aggregating over all of them |
| `plot_pars` only                           | the plots                                                 |
| anything else in the config                | the whole pipeline                                        |

You can also select or force steps yourself:

```bash
# only the outputs of one simulation (any output file is a valid target)
snakemake --cores 4 --configfile paramfiles/myrun.yaml /path/to/outputs/mcmc/0042/mcmc_chains.npz

# stop after the noise covariance
snakemake --cores 32 --configfile paramfiles/myrun.yaml --until noisecov

# rerun component separation and everything downstream
snakemake --cores 32 --configfile paramfiles/myrun.yaml --forcerun compsep
```

## Config overrides

Several config files can be given to `--configfile`; later files override earlier ones.
This lets you keep one complete base config and describe variants with small files holding only what changes:

```yaml
# paramfiles/overrides/harmonic_1000.yaml
map_sim_pars:
  n_sim: 1000
parametric_sep_pars:
  use_harmonic_compsep: true
output_dirs:
  root: /scratch/megatop/outputs/harmonic_1000
```

```bash
snakemake --cores 64 --configfile paramfiles/myrun.yaml paramfiles/overrides/harmonic_1000.yaml
```

- **Sections merge key by key**: above, the other `map_sim_pars` and `parametric_sep_pars` entries keep their base values.
- **Lists are replaced whole**: an override of `map_sets` must list every map set.
- **The merged config is validated** like any config (unknown keys and invalid values are errors), and saved to `<output_dirs.root>/config_resolved.yaml`. All jobs read that file, so it records exactly what each run used.

!!! warning "Give each variant its own directories"

    Set a distinct `output_dirs.root` in every variant, otherwise it overwrites the outputs of the base run.
    If the variant changes the simulations (seeds, sky model, noise), also set a distinct `data_dirs.root`: simulated maps are written there.

Snakemake's `--config key=value` is not suited to this: it only sets top-level keys, and megatop settings are nested.

## Real data

Set `map_sim_pars.n_sim: 0` to analyse the maps on disk instead of simulations (see `external_sky_map` in the map set configuration).
The analysis steps then run once; noise simulations are still generated for the noise covariance and noise spectra.
