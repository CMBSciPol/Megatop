"""Download every remote file a config needs into the astropy cache.

Run it once where there is internet access (e.g. a login node). Later runs, including
on offline compute nodes, then read the cached copies without touching the network,
as long as they share the cache directory (set `ASTROPY_CACHE_DIR` on both).
"""

import argparse
from pathlib import Path

import healpy as hp
from astropy.config import get_cache_dir

from megatop.config import SO_NOMINAL, Config
from megatop.utils import logger, mask


def prefetch(config: Config) -> None:
    if any(m.nhits_map_path == SO_NOMINAL for m in config.map_sets) and (
        mask.SO_NOMINAL_HITMAP_PATH is None
    ):
        logger.info("Fetching SO nominal hitmap")
        mask.fetch_so_nominal_hitmap()

    if config.masks_pars.include_galactic and config.masks_pars.input_galactic_mask is None:
        logger.info("Fetching Planck galactic mask")
        mask.fetch_planck_galactic_mask()

    # HEALPix mocks and preprocessing apply the pixel window at the working nside.
    # shortcut: external input maps at another nside need their own pixwin file, fetched on first use.
    if not config.is_car and mask.HEALPY_DATA_PATH is None:
        logger.info(f"Fetching HEALPix pixel window for nside {config.nside}")
        hp.pixwin(config.nside, pol=True)

    if config.sky_model:
        # PySM reads its templates when the Sky is built; same nside as the mocker.
        from pysm3 import Sky

        from megatop.utils.mock import pysm_render_nside

        nside = pysm_render_nside(config.sky_model, config.landscape.working_nside(config.lmax))
        logger.info(f"Fetching PySM templates for {config.sky_model} at nside {nside}")
        Sky(nside=nside, preset_strings=config.sky_model)

    logger.info(f"Done. Astropy cache: {get_cache_dir()}")


def main():
    parser = argparse.ArgumentParser(description="Pre-download remote data into the astropy cache")
    parser.add_argument("--config", type=Path, required=True, help="config file")
    args = parser.parse_args()
    prefetch(Config.load_yaml(args.config))


if __name__ == "__main__":
    main()
