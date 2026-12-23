from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import healpy as hp
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import megatop.utils.harmonic as hu
from numpy.typing import NDArray
from megatop import Config, DataManager
from megatop.utils import Timer, function_timer, logger, mask, mock, passband
from megatop.utils.mpi import get_world
from megatop.utils.TF_utils import get_alms_from_cls, power_law_cl
from megatop.utils.HWP import HWPDemodOperator
from furax.obs.stokes import Stokes, StokesIQU
from furax.obs.operators._beam_operator import BeamOperator
from megabuster.BandpassOperator import BandpassOperator

if TYPE_CHECKING:
    from mpi4py.MPI import Comm

_POOL_EXECUTOR_THRESHOLD = 2

def get_noise(
    config: Config,
    binary_mask: dict[str, NDArray],
    common_nhits_map: dict[str, NDArray],
    id_sim: int = 0,
    *,
    extra_seed=None,
) -> NDArray:
    seed = [config.noise_sim_pars.seed, id_sim]
    if extra_seed is not None:
        seed.append(extra_seed)
    logger.debug(f"Noise {seed = }")

    noise_freq_maps = mock.get_full_sky_noise_freq_maps(
        config.map_sets,
        config.noise_sim_pars,
        common_nhits_map=common_nhits_map,
        nside=config.nside,
        lmax=config.lmax,
        id_sim=id_sim,
        seed=seed,
    )
    logger.debug(f"Noise maps has shape {noise_freq_maps.shape}")

    if config.noise_sim_pars.include_nhits:
        experiments_map_set = set(map_set.exp_tag for map_set in config.map_sets)
        for exp in experiments_map_set:
            indices = [i for i, m in enumerate(config.map_sets) if m.exp_tag == exp]
            logger.debug(f"Applying mask for {exp} to map_sets indices {indices}")
            noise_freq_maps[indices] = mock.include_hits_noise(
                noise_freq_maps[indices],
                common_nhits_map[exp],
                binary_mask[exp],
            )

    return noise_freq_maps


@function_timer("get-cmb-map")
def get_cmb(manager: DataManager, config: Config, id_sim: int = 0) -> NDArray:
    # Performing the CMB simulation with synfast
    logger.debug("Computing CMB map from fiducial spectra")

    # at this point, cmb_seed should be set in the config...
    cmb_seed = config.map_sim_pars.cmb_seed
    if cmb_seed is None:
        msg = "The CMB seed must be set in the configuration beforehand!"
        raise RuntimeError(msg)

    # incorporate realization id into the seed if CMB is not fixed
    seed = [cmb_seed]
    if not config.map_sim_pars.single_cmb:
        seed.append(id_sim)
    logger.debug(f"CMB {seed = }")

    Cl_cmb_model = mock.get_Cl_CMB_model_from_manager(
        manager, DEBUG_noEmodes=config.map_sim_pars.DEBUG_noEmodes
    )
    cmb_map_brut = mock.generate_map_cmb(Cl_cmb_model, config.nside, config.lmax, cmb_seed=seed)
    cmb_map = cmb_map_brut.copy()

    #Birefringence mixing E & B maps
    Beta = (np.pi/180)*manager._config.map_sim_pars.Birefringence
    cmb_map[1] = np.cos(2*Beta)*cmb_map_brut[1] - np.sin(2*Beta)*cmb_map_brut[2]
    cmb_map[2] = np.sin(2*Beta)*cmb_map_brut[1] + np.cos(2*Beta)*cmb_map_brut[2]

    logger.debug(f"CMB map has shape {cmb_map.shape}")
    return cmb_map

_ANGLE_SEED_TAG = 54321


def draw_miscalibration_angles(config: Config, id_sim: int) -> NDArray:
    """Draw one miscalibration angle (rad) per map set from its Gaussian prior.

    The seed depends on (cmb_seed, id_sim, map set name), never on the position of the
    map set in the list: the drawn angle of a channel does not change with the MPI split.
    """
    import zlib

    central = np.asarray(config.angle_central_value, dtype=float)  # rad
    sigma = np.asarray(
        [0.0 if s is None else s for s in config.angle_uncertainty], dtype=float
    )  # rad

    angles = central.copy()
    for i_m, map_set in enumerate(config.map_sets):
        if sigma[i_m] == 0:
            continue  # no uncertainty: the angle is exactly the central value
        rng = np.random.default_rng(
            [config.map_sim_pars.cmb_seed, id_sim, _ANGLE_SEED_TAG, zlib.crc32(map_set.name.encode())]
        )
        angles[i_m] = central[i_m] + rng.normal(0.0, sigma[i_m])

    for map_set, a, c, s in zip(config.map_sets, angles, central, sigma):
        logger.info(
            f"sim {id_sim} | {map_set.name}: alpha_true = {np.degrees(a):+.4f} deg "
            f"(prior {np.degrees(c):+.4f} ± {np.degrees(s):.4f} deg)"
        )
    return angles


def apply_polarization_rotation(sky: NDArray, angles: NDArray) -> NDArray:
    """Rotate Q/U of each channel by its angle: (Q + iU) -> e^{2i alpha} (Q + iU)."""
    c = np.cos(2 * angles)[:, None]
    s = np.sin(2 * angles)[:, None]
    out = sky.copy()
    out[:, 1] = c * sky[:, 1] - s * sky[:, 2]
    out[:, 2] = s * sky[:, 1] + c * sky[:, 2]
    return out


def save_true_angles(manager: DataManager, config: Config, angles: NDArray, id_sim: int) -> None:
    """Save the drawn angles (rad), one file per map set (no collisions between MPI groups)."""
    out_dir = manager.get_path_to_components(id_sim)
    out_dir.mkdir(parents=True, exist_ok=True)
    for map_set, a in zip(config.map_sets, angles):
        np.save(out_dir / f"true_angle_{map_set.name}.npy", a)


@function_timer("get-fg-map")
def get_foregrounds(config: Config) -> NDArray:
    # Generating pysm foreground simulations
    logger.debug(f"Generating pysm sky {config.sky_model}")
    fg_freq_maps = mock.generate_map_fgs_pysm(
        config.map_sets,
        config.nside,
        config.lmax,
        config.map_sim_pars.sky_model,
    )
    logger.debug(f"Foreground map has shape {fg_freq_maps.shape}")
    return fg_freq_maps


def is_hf(map_set) -> bool:
    return map_set.freq_tag > 200


@function_timer("get-sky-hwp")
def get_sky_hwp(config: Config, cmb: NDArray) -> NDArray:
    """Ciel (CMB + avant-plans) vu à travers la HWP démodulée, intégré sur la bande de chaque canal.

    Pour chaque canal : ciel aux fréquences d'intégration ν_k, HWP H(ν_k), puis intégration
    Bp. On peut ensuite calibrer le canal sur le CMB, qui y subit ρ_c·R(φ_c), avec deux
    options indépendantes :
        map_sim_pars.HWP_correct_offset : retire la rotation effective φ_c (angle) ;
        map_sim_pars.HWP_correct_gain   : divise par le gain ρ_c (efficacité de polarisation).
    Avec les deux, le CMB ressort inchangé et il ne reste que la partie chromatique
    (rotation et gain résiduels des avant-plans).

    Returns:
        Cartes IQU de forme (n_channels, 3, npix).
    """
    fg_nu = mock.generate_monochromatic_fgs_pysm(
        config.map_sets, config.nside, config.lmax, config.map_sim_pars.sky_model
    )
    sky = []
    for map_set, fg in zip(config.map_sets, fg_nu):
        # ciel total à chaque ν : fg(ν) + CMB
        sky_nu = StokesIQU(i=fg.i + cmb[0], q=fg.q + cmb[1], u=fg.u + cmb[2])

        # bande du canal : sert pour la grille de H ET pour l'intégration
        bp = [(np.atleast_1d(map_set.frequency), np.atleast_1d(map_set.weight))]
        nus = BandpassOperator.integration_frequencies(bp)
        Bp = BandpassOperator.create_from_samples(bp, in_structure=sky_nu.structure, units='K_CMB')

        if np.max(nus) < 60.0:  # LF : pas d'empilement LF, HWP idéale comme dans la compsep (lf_max)
            d = Bp(sky_nu)
            q_c, u_c = d.q[0], d.u[0]
        else:
            H = HWPDemodOperator.create(
                nus, sky_nu.structure, is_hf=is_hf(map_set), model=config.map_sim_pars.HWP_model
            )
            d = (Bp @ H)(sky_nu)
            q_c, u_c = d.q[0], d.u[0]
            correct_rotation = config.map_sim_pars.HWP_correct_offset
            correct_gain = config.map_sim_pars.HWP_correct_gain
            if correct_rotation or correct_gain:
                # Calibration du canal sur le CMB : le canal applique au CMB ρ_c·R(φ_c).
                # Chaque partie de l'inverse R(-φ_c)/ρ_c s'applique séparément.
                phi_c, rho_c = mock.hwp_channel_offset(Bp, H, sky_nu.structure)
                if correct_rotation:
                    q_c, u_c = mock.rotate_qu(q_c, u_c, -phi_c)  # calibration de l'angle
                if correct_gain:
                    q_c, u_c = q_c / rho_c, u_c / rho_c          # calibration du gain
                logger.info(
                    f"HWP {map_set.name} (modèle {config.map_sim_pars.HWP_model}): ψ_c = {np.degrees(phi_c) / 2:.3f} deg "
                    f"(rotation QU φ_c = {np.degrees(phi_c):.3f} deg) "
                    f"{'retiré' if correct_rotation else 'NON corrigé'} ; "
                    f"ρ_c = {rho_c:.4f} {'corrigé' if correct_gain else 'NON corrigé'}"
                )
        sky.append(np.stack([np.asarray(d.i[0]), np.asarray(q_c), np.asarray(u_c)]))
    return np.array(sky)  # (n_ch, 3, npix)


@function_timer("load-obsmats")
def load_obsmat(manager: DataManager, config: Config):
    logger.info("Loading observation matrices")
    return mock.load_observation_matrix(
        config.nside, config.map_sets, manager.get_obsmat_filenames()
    )


@function_timer("save-simu")
def save_simu(
    manager: DataManager,
    simulated_maps: NDArray,
    id_sim: int | None = None,
    is_noise: bool = False,
) -> None:
    """Save a sky realization."""
    # get appropriate filenames based on type
    filenames = (
        manager.get_noise_maps_filenames(id_sim) if is_noise else manager.get_maps_filenames(id_sim)
    )

    # save the maps
    for i, fname in enumerate(filenames):
        msg = "Saving noise simulation" if is_noise else "Saving simulated sky"
        logger.debug(f"{msg} to {fname}")
        hp.write_map(
            fname,
            simulated_maps[i],
            dtype=["float64", "float64", "float64"],
            overwrite=True,
        )

@function_timer("DEBUGsave-truenoisesimu")
def DEBUG_save_TRUEnoise_simulation(
    manager: DataManager,
    config: Config,
    simulated_maps: NDArray,
    id_sim: int | None = None,
) -> None:
    """Save a sky realization."""
    # get appropriate filenames based on type
    filenames = manager.get_TRUE_noise_maps_filenames(id_sim)

    # save the maps
    for i, fname in enumerate(filenames):
        msg = "DEBUG: Saving TRUE noise simulation"
        logger.debug(f"{msg} to {fname}")
        fname.parent.mkdir(parents=True, exist_ok=True)
        hp.write_map(
            fname,
            simulated_maps[i],
            dtype=["float64", "float64", "float64"],
            overwrite=True,
            )


@function_timer("save-TFsims")
def save_TFsims(
    manager: DataManager,
    unfiltered_maps_TEB: NDArray,
    filtered_maps_TEB: NDArray,
    id_sim: int | None = None,
) -> None:
    """Save an unfiltered and filtered TF realization."""
    # get appropriate filenames based on type
    filenames_unfiltered, filenames_filtered = manager.get_maps_sim_for_TF_filenames(id_sim)

    # save the maps
    for f in range(len(filenames_unfiltered)):  # loop over frequencies
        for j, s in enumerate(["T", "E", "B"]):  # loop over pure T, E, B
            msg = f"Saving unfiltered TF pure_{s} simulation"
            logger.info(f"{msg} to {filenames_unfiltered[f][j]}")
            hp.write_map(
                filenames_unfiltered[f][j],
                unfiltered_maps_TEB[j, f],
                dtype=["float64", "float64", "float64"],
                overwrite=True,
            )
            msg = f"Saving filtered TF pure_{s} simulation"
            logger.info(f"{msg} to {filenames_filtered[f][j]}")
            hp.write_map(
                filenames_filtered[f][j],
                filtered_maps_TEB[j, f],
                dtype=["float64", "float64", "float64"],
                overwrite=True,
            )


def _map(func, iterable, comm: Comm, force_seq: bool = False):
    """Map function over iterable, using MPICommExecutor if available.

    Args:
        func: Function to map over iterable.
        iterable: Iterable to map function over.
        comm: MPI communicator.
        force_seq: Force sequential processing.

    Yields:
        Results of mapping function over iterable.
    """
    if force_seq or comm is None or comm.Get_size() < _POOL_EXECUTOR_THRESHOLD:
        # Process sequentially
        logger.info("Processing sequentially")
        for result in map(func, iterable):
            yield result
    else:
        # Use CommExecutor for parallel processing
        from mpi4py.futures import MPICommExecutor

        with MPICommExecutor(comm=comm) as executor:
            if executor is not None:
                logger.info(f"Distributing work to {executor.num_workers} processes")
                for result in executor.map(func, iterable, unordered=True):
                    yield result


# needs to be defined at the top level for pickling
def func_TF_sims(
    id_sim: int,
    manager: DataManager,
    config: Config,
    binary_mask: dict[str, NDArray],
    *,
    obsmat_funcs: dict | None = None,
) -> int:
    """Generate pure E and pure B map with power law spectra for Transfer Function Computation."""

    # Getting power law spectra
    logger.debug("Generating power law spectra for TF simulations")
    ell = np.arange(3 * config.nside + 500)
    pl_spectra = power_law_cl(
        ell,
        config.map_sim_pars.TF_power_law_amp,
        config.map_sim_pars.TF_power_law_delta_ell,
        config.map_sim_pars.TF_power_law_index,
    )
    pl_spectra_new_orderhp = np.array(
        [
            pl_spectra["TT"],
            pl_spectra["EE"],
            pl_spectra["BB"],
            pl_spectra["TE"],
            pl_spectra["EB"],
            pl_spectra["TB"],
        ]
    )

    # Generating alms from power law spectra
    alms_TEB = get_alms_from_cls(
        pl_spectra_new_orderhp, 3 * config.nside, seed=config.map_sim_pars.cmb_seed
    )

    logger.info(
        f"Sum of difference between TT and EE alms / len(alms): {np.sum(alms_TEB[0] - alms_TEB[1]) / len(alms_TEB[0])}"
    )
    logger.info(f"alms T = {alms_TEB[0]}")
    logger.info(f"alms E = {alms_TEB[1]}")
    logger.info(f"alms B = {alms_TEB[2]}")

    # Generating pure T, E and B maps from alms:
    map_pure_T, map_pure_E, map_pure_B = hu.alm2map(
        np.eye(3)[:, :, None] * alms_TEB, spin=[0, 2], nside=config.nside
    )

    unfiltered_freq_map_pure_T = np.array([map_pure_T] * len(config.frequencies))
    unfiltered_freq_map_pure_E = np.array([map_pure_E] * len(config.frequencies))
    unfiltered_freq_map_pure_B = np.array([map_pure_B] * len(config.frequencies))

    # apply filtering
    if obsmat_funcs is not None:
        with Timer("filter-pure-T-E-B-maps"):
            filtered_freq_map_pure_T = unfiltered_freq_map_pure_T.copy()
            filtered_freq_map_pure_E = unfiltered_freq_map_pure_E.copy()
            filtered_freq_map_pure_B = unfiltered_freq_map_pure_B.copy()

            for i_f, (key, func) in enumerate(obsmat_funcs.items()):
                logger.debug(f"Filtering {key} channel")
                filtered_freq_map_pure_T[i_f] = mock.apply_observation_matrix(
                    func, filtered_freq_map_pure_T[i_f]
                )
                filtered_freq_map_pure_E[i_f] = mock.apply_observation_matrix(
                    func, filtered_freq_map_pure_E[i_f]
                )
                filtered_freq_map_pure_B[i_f] = mock.apply_observation_matrix(
                    func, filtered_freq_map_pure_B[i_f]
                )
    else:
        msg_no_obsmat = (
            "No observation matrices provided for filtering. Please provide obsmat_funcs."
        )
        raise ValueError(msg_no_obsmat)

    # mask unobserved pixels, per experiment
    for i_m, map_set in enumerate(config.map_sets):
        exp_mask = binary_mask[map_set.exp_tag]
        _ = mask.apply_binary_mask(unfiltered_freq_map_pure_T[i_m], exp_mask, unseen=False)
        _ = mask.apply_binary_mask(unfiltered_freq_map_pure_E[i_m], exp_mask, unseen=False)
        _ = mask.apply_binary_mask(unfiltered_freq_map_pure_B[i_m], exp_mask, unseen=False)
        _ = mask.apply_binary_mask(filtered_freq_map_pure_T[i_m], exp_mask, unseen=False)
        _ = mask.apply_binary_mask(filtered_freq_map_pure_E[i_m], exp_mask, unseen=False)
        _ = mask.apply_binary_mask(filtered_freq_map_pure_B[i_m], exp_mask, unseen=False)


    # save results
    save_TFsims(
        manager,
        np.array(
            [unfiltered_freq_map_pure_T, unfiltered_freq_map_pure_E, unfiltered_freq_map_pure_B]
        ),
        np.array([filtered_freq_map_pure_T, filtered_freq_map_pure_E, filtered_freq_map_pure_B]),
        id_sim=id_sim,
    )

    return id_sim


# needs to be defined at the top level for pickling
def func_signal(
    id_sim: int,
    manager: DataManager,
    config: Config,
    binary_mask: dict[str, NDArray],
    common_nhits_map: dict[str, NDArray],
    *,
    obsmat_funcs: dict | None = None,
) -> int:
    """Generate a sky realization."""
    # construct passbands if necessary
    if config.map_sim_pars.bandpass_function == "use_tophat":
        config.map_sets = passband.top_hat_passbands(
            config.map_sets, config.map_sim_pars.tophat_width
        )
        logger.info(
            f"Using top-hat passbands of relative width {config.map_sim_pars.tophat_width} "
            "for the mocker step."
        )
    else:
        config.map_sets = passband.passband_constructor(
            config, manager, passband_int=config.map_sim_pars.passband_int
        )
        if config.map_sim_pars.passband_int:
            logger.info("Using passband-integration for the mocker step.")

    # generate the components
    cmb = get_cmb(manager, config, id_sim=id_sim)
    if config.map_sim_pars.HWP:
        # CMB + avant-plans à travers la HWP, déjà intégrés sur les bandes
        sky = get_sky_hwp(config, cmb)
    else:
        fg = get_foregrounds(config)
        # broadcast CMB to all frequencies
        sky = cmb[None, ...] + fg
    noise = get_noise(
        config,
        binary_mask,
        common_nhits_map,
        id_sim=id_sim,
        extra_seed=config.map_sim_pars.cmb_seed,
    )

    # apply beam and pixel window function correction
    with Timer("beam-freq-maps"):
        for i_f, _f in enumerate(config.frequencies):
            print(f"Applying beam correction for frequency {i_f}: {config.beams[i_f]}")
            sky[i_f] = mock.beam_winpix_correction(
                config.nside, sky[i_f], config.beams[i_f], config.lmax
            )

    #with Timer("beam-freq-maps"):
    #    beam_fl = mock.get_beam_fl(config, include_pixwin=True)
    #    b0 = mock.get_beam_fl(config, include_pixwin=False)
    #    b1 = mock.get_beam_fl(config, include_pixwin=True)
    #    print("formes :", np.shape(b0), np.shape(b1))
    #    print("rapport aux ℓ = 0, 100, 300, 500 :", np.asarray(b1)[:, [0, 100, 300, 500]] / np.asarray(b0)[:, [0, 100, 300, 500]])

    #    sky_qu = Stokes.from_stokes(q=jnp.asarray(sky[:, 1]), u=jnp.asarray(sky[:, 2]))
    #    B = BeamOperator(
    #        lmax=config.lmax,
    #        beam_fl=beam_fl,
    #        in_structure=sky_qu.structure,
    #        unobserved_pixels=np.array([], dtype=int),  # plein ciel dans le mocker
    #    )
    #    sky_qu_beamed = B(sky_qu)
    #    sky[:, 1] = np.asarray(sky_qu_beamed.q)
    #    sky[:, 2] = np.asarray(sky_qu_beamed.u)

        # T : le BeamOperator ne travaille qu'en QU, on garde healpy pour T
    #    for i_f in range(len(config.frequencies)):
    #        sky[i_f, 0] = mock.beam_winpix_correction(
    #            config.nside, sky[i_f], config.beams[i_f], config.lmax
    #        )[0]

    # Miscalibration: each channel is rotated by an angle drawn from its prior
    # N(angle_central_value, angle_uncertainty), reproducible per (sim, map set).
    if config.map_sim_pars.use_miscalibration:
        true_angles = draw_miscalibration_angles(config, id_sim)
        sky = apply_polarization_rotation(sky, true_angles)
        save_true_angles(manager, config, true_angles, id_sim)

    # apply filtering
    #if obsmat_funcs is not None:
    #    with Timer("filter-freq-maps"):
    #        for i_f, (key, func) in enumerate(obsmat_funcs.items()):
    #            logger.debug(f"Filtering {key} channel")
    #            sky[i_f] = mock.apply_observation_matrix(func, sky[i_f])

    # add noise
    sky += noise

    # mask unobserved pixels, per experiment
    #for i_m, map_set in enumerate(config.map_sets):
        #_ = mask.apply_binary_mask(sky[i_m], binary_mask[map_set.exp_tag], unseen=False)

    # save results
    save_simu(manager, sky, id_sim=id_sim, is_noise=False)

    if config.noise_sim_pars.DEBUG_save_TRUEnoise_simulations:
        if (
            obsmat_funcs is not None
            and config.map_sim_pars.filter_noise
            and not config.map_sim_pars.DEBUGDont_Filter_purenoise_sims
        ):
            with Timer("filter-freq-maps"):
                for i_f, (key, func) in enumerate(obsmat_funcs.items()):
                    logger.debug(f"Filtering NOISE {key} channel")
                    noise[i_f] = mock.apply_observation_matrix(func, noise[i_f])
        DEBUG_save_TRUEnoise_simulation(manager, config, noise, id_sim=id_sim)

    return id_sim


# needs to be defined at the top level for pickling
def func_noise(
    manager: DataManager,
    config: Config,
    binary_mask: dict[str, NDArray],
    common_nhits_map: dict[str, NDArray],
    id_sim: int,
) -> int:
    """Generate a noise realization."""
    noise = get_noise(config, binary_mask, common_nhits_map, id_sim=id_sim)
    save_simu(manager, noise, id_sim=id_sim, is_noise=True)
    
    return id_sim


def process_signal(config: Config, manager: DataManager, comm: Comm):
    rank = 0 if comm is None else comm.Get_rank()
    n_sim = config.map_sim_pars.n_sim

    if n_sim == 0:
        return

    if rank == 0:
        logger.info(f"Generating {n_sim} sky realizations")

    # Load necessary data
    experiments = set(m.exp_tag for m in config.map_sets)
    #binary_mask = {exp: hp.read_map(manager.path_to_binary_mask(exp)) for exp in experiments}
    binary_mask = {
        exp: hp.read_map(str(manager.path_to_binary_mask(exp)).replace(".fits", "_thr1e-6.fits"))
        for exp in experiments
    }
    common_nhits_map = {exp: hp.read_map(manager.path_to_common_nhits_map(exp)) for exp in experiments}
    func = partial(
        func_signal,
        manager=manager,
        config=config,
        binary_mask=binary_mask,
        common_nhits_map=common_nhits_map,
    )

    if filtering := config.map_sim_pars.filter_sims:
        # Load the obsmat(s) for our map set(s)
        obsmat_funcs = load_obsmat(manager, config)
        func = partial(func, obsmat_funcs=obsmat_funcs)

    for result in _map(func, range(n_sim), comm, force_seq=filtering):
        logger.info(f"Finished sky realization {result + 1} / {n_sim}")


def process_noise(config: Config, manager: DataManager, comm: Comm):
    rank = 0 if comm is None else comm.Get_rank()
    n_sim = config.noise_sim_pars.n_sim_total  # 2 * n_sim if split_AB

    if not n_sim:
        return

    if rank == 0:
        logger.info(f"Generating {n_sim} noise realizations")

    # Load necessary data
    experiments = set(m.exp_tag for m in config.map_sets)
    #binary_mask = {exp: hp.read_map(manager.path_to_binary_mask(exp)) for exp in experiments}
    binary_mask = {
        exp: hp.read_map(str(manager.path_to_binary_mask(exp)).replace(".fits", "_thr1e-6.fits"))
        for exp in experiments
    }
    common_nhits_map = {exp: hp.read_map(manager.path_to_common_nhits_map(exp)) for exp in experiments}
    func = partial(func_noise, manager, config, binary_mask, common_nhits_map)

    for result in _map(func, range(n_sim), comm):
        logger.info(f"Finished noise realization {result + 1} / {n_sim}")


def process_TF_sims(config: Config, manager: DataManager, comm: Comm):
    """Generate pure T, E and pure B map with power law spectra for Transfer Function Computation."""
    rank = 0 if comm is None else comm.Get_rank()
    n_sim = config.map_sim_pars.TF_n_sim

    if n_sim == 0:
        return

    if rank == 0:
        logger.info(f"Generating {n_sim} TF simulations")

    # Load necessary data
    experiments = set(m.exp_tag for m in config.map_sets)
    #binary_mask = {exp: hp.read_map(manager.path_to_binary_mask(exp)) for exp in experiments}
    binary_mask = {
        exp: hp.read_map(str(manager.path_to_binary_mask(exp)).replace(".fits", "_thr1e-6.fits"))
        for exp in experiments
    }

    func = partial(
        func_TF_sims,
        manager=manager,
        config=config,
        binary_mask=binary_mask,
    )

    if filtering := config.map_sim_pars.filter_sims:
        # Load the obsmat(s) for our map set(s)
        obsmat_funcs = load_obsmat(manager, config)
        func = partial(func, obsmat_funcs=obsmat_funcs)

    for result in _map(func, range(n_sim), comm, force_seq=filtering):
        logger.info(f"Finished TF simulation {result + 1} / {n_sim}")


def main_signal():
    """Entry point for generating a single sky realization."""
    parser = argparse.ArgumentParser(description="Generate a single sky realization")
    parser.add_argument("--config", type=Path, required=True, help="config file")
    parser.add_argument("--sim", type=int, required=True, help="simulation index to generate")
    parser.add_argument("--map-set", type=str, default=None, help="map set name to generate")

    args = parser.parse_args()
    config = Config.load_yaml(args.config)
    if args.map_set is not None:
        config.map_sets = [ms for ms in config.map_sets if ms.name == args.map_set]
    manager = DataManager(config)
    manager.create_output_dirs(config.map_sim_pars.n_sim, config.noise_sim_pars.n_sim)

    experiments = set(m.exp_tag for m in config.map_sets)
    #binary_mask = {exp: hp.read_map(manager.path_to_binary_mask(exp)) for exp in experiments}
    binary_mask = {
        exp: hp.read_map(str(manager.path_to_binary_mask(exp)).replace(".fits", "_thr1e-6.fits"))
        for exp in experiments
    }
    common_nhits_map = {exp: hp.read_map(manager.path_to_common_nhits_map(exp)) for exp in experiments}
    func_signal(args.sim, manager, config, binary_mask, common_nhits_map)


def main_noise():
    """Entry point for generating a single noise realization."""
    parser = argparse.ArgumentParser(description="Generate a single noise realization")
    parser.add_argument("--config", type=Path, required=True, help="config file")
    parser.add_argument("--sim", type=int, required=True, help="simulation index to generate")
    parser.add_argument("--map-set", type=str, default=None, help="map set name to generate")

    args = parser.parse_args()
    config = Config.load_yaml(args.config)
    n_total = config.noise_sim_pars.n_sim_total
    if n_total is not None and not 0 <= args.sim < n_total:
        raise ValueError(f"--sim {args.sim} out of range: expected 0 <= sim < {n_total}")
    if args.map_set is not None:
        config.map_sets = [ms for ms in config.map_sets if ms.name == args.map_set]
    manager = DataManager(config)
    manager.create_output_dirs(config.map_sim_pars.n_sim, config.noise_sim_pars.n_sim)

    experiments = set(m.exp_tag for m in config.map_sets)
    #binary_mask = {exp: hp.read_map(manager.path_to_binary_mask(exp)) for exp in experiments}
    binary_mask = {
    exp: hp.read_map(str(manager.path_to_binary_mask(exp)).replace(".fits", "_thr1e-6.fits"))
    for exp in experiments
    }
    common_nhits_map = {exp: hp.read_map(manager.path_to_common_nhits_map(exp)) for exp in experiments}
    func_noise(manager, config, binary_mask, common_nhits_map, args.sim)


def main():
    parser = argparse.ArgumentParser(
        description="Script for generating signal and noise realizations"
    )
    parser.add_argument("--config", type=Path, required=True, help="config file")

    # Parse arguments
    args = parser.parse_args()
    config = Config.load_yaml(args.config)
    manager = DataManager(config)

    # Split the world communicator based on map sets
    world, rank, size = get_world()
    num_sets = len(config.map_sets)
    color = rank % num_sets
    if world is not None:
        scomm = world.Split(color=color, key=rank)
        srank = scomm.Get_rank()
        ssize = scomm.Get_size()
        num_groups = min(size, num_sets)
    else:
        scomm = None
        srank = ssize = 0
        num_groups = 1

    if rank == 0:
        manager.dump_config()
        manager.create_output_dirs(config.map_sim_pars.n_sim, config.noise_sim_pars.n_sim)
    if world is not None:
        world.Barrier()

    # Split the configuration
    sconf = config.split_map_sets(num_groups, color=color)

    if srank == 0:
        num_sets = len(sconf.map_sets)
        sets = ", ".join(s.name for s in sconf.map_sets)
        logger.info(f"Group {color} (size {ssize}) responsible for {num_sets} map sets ({sets})")

    # Update the manager's configuration before processing
    manager = DataManager(sconf)
    process_signal(sconf, manager, scomm)
    process_noise(sconf, manager, scomm)

    if config.map_sim_pars.generate_sims_for_TF:
        process_TF_sims(sconf, manager, scomm)


if __name__ == "__main__":
    main()