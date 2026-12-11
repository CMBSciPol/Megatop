"""
Snakemake workflow for the Megatop CMB analysis pipeline.

Pipeline:
    mask_handler, binner                                   global
    mock_noise, mock_signal                                per sim and per map set
    noise_preproc -> noisecov                              per noise sim, then global
    preproc -> compsep -> {map2cl, noisespectra} -> cl2r   per sky sim (once on real data)

Each step is one `step(...)` call below, in this order. To add one, declare its inputs and
outputs in `DataManager` and add a call; give it `threads` if it speeds up with more cores.

Usage (local):
    snakemake --cores 4 --configfile paramfiles/e2e_check.yaml
    snakemake --cores 4 --configfile paramfiles/e2e_check.yaml --dry-run
    snakemake plots --cores 4 --configfile paramfiles/e2e_check.yaml

Usage (on a SLURM allocation):
    snakemake --cores $SLURM_CPUS_PER_TASK --configfile paramfiles/e2e_check.yaml

Overrides (later files win), reruns and more: docs/getting_started/snakemake.md
"""

import hashlib
import json
from functools import partial

from megatop import Config, DataManager

if not workflow.configfiles:
    raise ValueError("Pass the megatop config: snakemake --configfile path/to/config.yaml")

# `config` is Snakemake's merge of all --configfile files (later ones override earlier ones).
# Jobs read the merged result, saved once per output directory.
megatop_config = Config.model_validate(config)
manager = DataManager(megatop_config)
CONFIG_PATH = manager.path_to_output / "config_resolved.yaml"
_tmp = CONFIG_PATH.with_suffix(".tmp.yaml")
megatop_config.dump_yaml(_tmp)
_tmp.replace(CONFIG_PATH)  # atomic: running jobs never see a partial file
assert Config.load_yaml(CONFIG_PATH) == megatop_config, "resolved config does not round-trip"

N_SKY = megatop_config.map_sim_pars.n_sim
SKY_IDS = list(range(N_SKY)) if N_SKY > 0 else [None]  # None: real data
SIM = "{sim}"
LOGS = manager.path_to_output / "logs"
BENCHMARKS = manager.path_to_output / "benchmarks"


def _config_hash(**exclude):
    dump = megatop_config.model_dump(mode="json", exclude=exclude)
    return hashlib.sha256(json.dumps(dump, sort_keys=True).encode()).hexdigest()[:16]


# Snakemake reruns a job whose params changed: these hashes make config edits invalidate outputs.
# n_sim is left out so adding realisations does not rerun existing ones (steps that aggregate over
# realisations still rerun, as their list of inputs changes).
_N_SIM = {"map_sim_pars": {"n_sim"}, "noise_sim_pars": {"n_sim"}}
HASH_RUN = _config_hash(plot_pars=True, **_N_SIM)
HASH_PLOT = _config_hash(**_N_SIM)


wildcard_constraints:
    sim=r"\d{4}",


def per_sky(outputs):
    """Outputs of a per-sky-realisation step, for all realisations."""
    return [p for i in SKY_IDS for p in outputs(i)]


# ── Targets ───────────────────────────────────────────────────────────────────
PLOTS = []  # sentinels, filled by `plot()`; `rule plots` is declared last


rule all:
    input:
        per_sky(manager.outputs_cl2r),


# ── Rule factories ────────────────────────────────────────────────────────────
def step(
    name, cli, inputs, outputs, per_sim=False, map_set=None, index_inputs=False, threads=1
):
    """Declare a pipeline step running `cli --config CONFIG_PATH [--sim i] [--map-set m]`.

    With `per_sim`, this is one wildcard rule over realisations: `inputs` and `outputs` are called
    with the `"{sim}"` pattern (`inputs` with each matched index instead if `index_inputs`).
    Otherwise they are called without arguments (global or real data).
    `threads` can be overridden per run with `--set-threads <rule>=<n>`.
    """
    suffix, cli_args = "", ""
    if map_set is not None:
        outputs = partial(outputs, map_set=map_set)
        suffix, cli_args = f"_{map_set}", f" --map-set {map_set}"

    if per_sim:
        rule_input = (lambda w: inputs(int(w.sim))) if index_inputs else inputs(SIM)
        rule_output = outputs(SIM)
        cli_args = " --sim {wildcards.sim}" + cli_args
        job_name = f"{name}_{{sim}}{suffix}"  # e.g. mock_noise_{sim}_SO_f093
    else:
        rule_input = inputs()
        rule_output = outputs()
        job_name = name + suffix

    rule:
        name: name + suffix
        input: rule_input
        output: rule_output
        log: LOGS / f"{job_name}.log"
        benchmark: BENCHMARKS / f"{job_name}.tsv"
        params: config=CONFIG_PATH, config_hash=HASH_RUN
        threads: threads
        shell: f"{cli} --config {{params.config}}{cli_args} > {{log}} 2>&1"


def plot(name, inputs, sentinel, cli=None):
    """Declare a plotter. Outputs are touch-sentinels: some plot filenames are config-dependent and
    nothing downstream reads them. `inputs` must cover every file the plotter reads."""
    PLOTS.append(sentinel)

    rule:
        name: f"plot_{name}"
        input: inputs
        output: touch(sentinel)
        log: LOGS / f"plot_{name}.log"
        params: config=CONFIG_PATH, config_hash=HASH_PLOT
        shell: f"{cli or f'megatop-{name}-plot'} --config {{params.config}} > {{log}} 2>&1"


# ── Pipeline steps ────────────────────────────────────────────────────────────
# `threads` values come from benchmarks at nside 256: past them, steps barely speed up.
SIMULATED_SKY = N_SKY > 0  # otherwise per-sky steps run once on the real data

step("mask_handler", "megatop-mask-run", manager.inputs_mask, manager.outputs_mask)
step("binner", "megatop-binning-run", manager.inputs_binner, manager.outputs_binner, threads=2)

# Map sets with `external_sky_map` are read from disk (see ExternalSkyMapConfig): no mock_signal
# rule for them, preproc reads the external file directly.
for _ms in megatop_config.map_sets:
    step(
        "mock_noise",
        "megatop-mock-noise-run",
        manager.inputs_mock_noise,
        manager.outputs_mock_noise,
        per_sim=True,
        map_set=_ms.name,
    )
    if SIMULATED_SKY and _ms.external_sky_map is None:
        step(
            "mock_signal",
            "megatop-mock-signal-run",
            manager.inputs_mock_signal,
            manager.outputs_mock_signal,
            per_sim=True,
            map_set=_ms.name,
            threads=2,
        )

step(
    "noise_preproc",
    "megatop-noise-preproc-run",
    manager.inputs_noise_preproc,
    manager.outputs_noise_preproc,
    per_sim=True,
    threads=2,
)
step("noisecov", "megatop-noisecov-run", manager.inputs_noisecov, manager.outputs_noisecov)

step(
    "preproc",
    "megatop-preproc-run",
    manager.inputs_preproc,
    manager.outputs_preproc,
    per_sim=SIMULATED_SKY,
    # external sky-map templates may format `id_sim` (e.g. `{id_sim:04d}`): needs the integer
    index_inputs=True,
    threads=2,
)
step(
    "compsep",
    "megatop-compsep-run",
    manager.inputs_compsep,
    manager.outputs_compsep,
    per_sim=SIMULATED_SKY,
    # threads do not seem to speed up fgbuster likelihood evaluations
)
step(
    "map2cl",
    "megatop-map2cl-run",
    manager.inputs_map2cl,
    manager.outputs_map2cl,
    per_sim=SIMULATED_SKY,
    threads=2,
)

# Every noisespectra job reads all noise realisations. Depending on them directly makes
# N_SKY x N_NOISE edges, which dominate DAG building at hundreds of sims: go through one node.
NOISE_PREPROC_DONE = manager.path_to_covar / ".noise_preproc_done"
_noise_preproc_outputs = manager.inputs_noisecov()


rule noise_preproc_done:
    input:
        _noise_preproc_outputs,
    output:
        touch(NOISE_PREPROC_DONE),


def inputs_noisespectra(id_sim=None):
    noise = set(_noise_preproc_outputs)
    inputs = [p for p in manager.inputs_noisespectra(id_sim) if p not in noise]
    return [*inputs, NOISE_PREPROC_DONE]


step(
    "noisespectra",
    "megatop-noisespectra-run",
    inputs_noisespectra,
    manager.outputs_noisespectra,
    per_sim=SIMULATED_SKY,
    threads=4,
)
step("cl2r", "megatop-cl2r-run", manager.inputs_cl2r, manager.outputs_cl2r, per_sim=SIMULATED_SKY)

# ── Plots ─────────────────────────────────────────────────────────────────────
# Single-realisation plotters use the first sky realisation (or the real data).
_first = SKY_IDS[0]
_mask = manager.outputs_mask()
_binner = manager.outputs_binner()

plot("mask", _mask, manager.path_to_masks_plots / ".done")
plot(
    "mock",
    [*_binner, *_mask, *manager.get_maps_filenames(_first)],
    manager.path_to_mock_plots / ".done",
)
plot(
    "noisecov",
    [*manager.outputs_noisecov(), *_binner, *_mask],
    manager.path_to_covar_plots / ".done",
)
plot(
    "preproc",
    [*manager.outputs_preproc(_first), *_mask],
    manager.path_to_preproc_plots / ".done",
)
plot(
    "compsep",
    [*per_sky(manager.outputs_compsep), *_mask],
    manager.path_to_components_plots / ".done",
)
plot(
    "map2cl",
    [*manager.outputs_map2cl(_first), *_binner],
    manager.path_to_spectra_plots / ".done_map2cl",
)
plot(
    "noisespectra",
    [*per_sky(manager.outputs_noisespectra), *per_sky(manager.outputs_map2cl)],
    manager.path_to_spectra_plots / ".done_noisespectra",
)
plot("cl2r", per_sky(manager.outputs_cl2r), manager.path_to_mcmc_plots / ".done_cl2r")
plot(
    "mcmc",
    [*per_sky(manager.outputs_cl2r), *per_sky(manager.outputs_noisespectra)],
    manager.path_to_mcmc_plots / ".done_mcmc",
    cli="megatop-cl2r_mcmc-plot",
)


rule plots:
    input:
        PLOTS,
