import argparse
from pathlib import Path
from typing import get_args

import healpy as hp
import numpy as np
from astropy.utils.data import download_file
from pixell import enmap

from megatop import DataManager
from megatop.config import Config, ValidPlanckGalKey
from megatop.utils import Timer, logger, mask
from megatop.utils.mpi import get_world

# Same file from the ESA archive, then the IRSA mirror if ESA is down.
PLANCK_MASK_GALPLANE_URLS = (
    "http://pla.esac.esa.int/pla/aio/product-action?MAP.MAP_ID=HFI_Mask_GalPlane-apo0_2048_R2.00.fits",
    "https://irsa.ipac.caltech.edu/data/Planck/release_2/ancillary-data/masks/HFI_Mask_GalPlane-apo0_2048_R2.00.fits",
)  # fmt: skip

# Resampling the galactic mask (HEALPix ud_grade or CAR reproject) makes it
# fractional; re-binarize by keeping target pixels with majority good coverage.
# TODO: expose as a config knob if a non-majority cut is ever needed.
GAL_MASK_REBINARIZE_THRESHOLD = 0.5


# TODO: check the dtypes of products


def mask_handler(manager: DataManager, config: Config):
    # Get nhits map

    with Timer("hitmap"):
        fwhm_arcmin_nhits = config.masks_pars.fwhm_arcmin_smooth_nhits
        if config.use_depth_maps:
            logger.info("Loading depth maps")
            list_depthmapname = [m.depth_map_path for m in config.map_sets]
            depth_maps = mask.read_depth_maps(list_depthmapname, nside=config.nside)
            norm_nhits_maps = mask.get_norm_smooth_nhits_from_depth(
                depth_maps=depth_maps, fwhm_arcmin_nhits=fwhm_arcmin_nhits
            )
        else:
            logger.info("Loading nhits maps")
            # list_hitmapname = [manager.path_to_nhits_map(m) for m in config.map_sets]
            list_hitmapname = [m.nhits_map_path for m in config.map_sets]
            nhits_maps = mask.read_nhits_maps(list_hitmapname, nside=config.nside)
            norm_nhits_maps = mask.norm_smooth_nhits_maps(
                nhits_maps=nhits_maps, fwhm_arcmin_nhits=fwhm_arcmin_nhits
            )

        logger.info("Creating common nhits map from geometrical mean of individual nhits maps")
        common_norm_nhits_map = mask.get_common_nhits_map(
            norm_nhits_maps, fwhm_arcmin_nhits=fwhm_arcmin_nhits
        )

    # Get the galactic mask
    with Timer("galmask"):
        galactic_mask = np.ones(hp.nside2npix(config.nside))

        if config.masks_pars.include_galactic:
            # Download Planck galactic mask
            gal_key = config.masks_pars.gal_key
            index = get_args(ValidPlanckGalKey).index(gal_key)
            logger.info(f"Using Planck {gal_key!r} galactic mask ({index = })")
            try:
                logger.debug(f"Fetching mask from {PLANCK_MASK_GALPLANE_URLS}")
                # Tries each source in order; cached under the first URL either way
                path = download_file(
                    PLANCK_MASK_GALPLANE_URLS[0],
                    cache=True,
                    timeout=60,
                    sources=list(PLANCK_MASK_GALPLANE_URLS),
                )
            except OSError as e:  # URLError, HTTPError and timeouts are all OSError
                msg = "Failed to acess URL for Planck galactic mask"
                logger.error(msg)
                raise RuntimeError(msg) from e
            galactic_mask = hp.read_map(path, field=index)
            # Rotate from galactic to equatorial coordinates
            r = hp.Rotator(coord=["G", "C"])
            galactic_mask = r.rotate_map_pixel(galactic_mask)
            # Keep fractional here; binarize once after the geometry is final
            # (below), so a CAR reproject doesn't quantize then re-quantize.
            galactic_mask = hp.ud_grade(galactic_mask, config.nside)

    # The (smooth) nhits and galactic products above are HEALPix. For a CAR run,
    # reproject the smooth products onto the target geometry FIRST (no rotation —
    # already celestial), then threshold and apodize natively in CAR so the sharp
    # survey edge follows the CAR grid rather than the intermediate HEALPix one.
    threshold = config.masks_pars.binary_mask_zero_threshold
    apod_radius = config.masks_pars.apod_radius
    landscape = config.landscape
    if config.is_car:
        with Timer("reproject-to-car"):
            # Keep per-map enmaps (np.array would strip the WCS), then stack.
            norm_nhits_maps = landscape.stack(
                [landscape.reproject_pixel(m, rot=None) for m in norm_nhits_maps]
            )
            common_norm_nhits_map = landscape.reproject_pixel(common_norm_nhits_map, rot=None)
            if config.masks_pars.include_galactic:
                galactic_mask = landscape.reproject_pixel(galactic_mask, rot=None)
                # binarize the (fractional) reprojected galactic mask to 0/1
                galactic_mask = enmap.enmap(
                    np.where(galactic_mask > GAL_MASK_REBINARIZE_THRESHOLD, 1.0, 0.0),
                    galactic_mask.wcs,
                )
            else:
                # no galactic cut: all-ones on the target geometry (skip a needless SHT)
                galactic_mask = landscape.zeros(()) + 1.0
        with Timer("binary-mask-car"):
            logger.info(f"Thresholding binary map with {threshold} (CAR-native)")
            binary_mask = mask.get_binary_mask(common_norm_nhits_map, galactic_mask, threshold)
        with Timer("apodize-car"):
            apodized_mask = mask.get_analysis_mask_car(
                common_norm_nhits_map,
                binary_mask,
                apod_radius_deg=apod_radius,
                apod_type=config.masks_pars.apod_type,
            )
    else:
        # binarize the (fractional) ud_graded galactic mask to 0/1
        galactic_mask = np.where(galactic_mask > GAL_MASK_REBINARIZE_THRESHOLD, 1.0, 0.0)
        with Timer("binary-mask"):
            logger.info(f"Thresholding binary map with {threshold}")
            binary_mask = mask.get_binary_mask(common_norm_nhits_map, galactic_mask, threshold)
        with Timer("apodize-custom"):
            # Make custom apodized mask from input hitmap, galactic mask and point sources mask
            apod_type = config.masks_pars.apod_type
            apodized_mask = mask.get_analysis_mask(
                common_norm_nhits_map, binary_mask, apod_radius_deg=apod_radius, apod_type=apod_type
            )

    # Write all products (pixel-agnostic I/O)
    with Timer("write-masks"):
        landscape.write_map(
            manager.path_to_common_nhits_map, common_norm_nhits_map, dtype=np.float32
        )
        for i_m, m in enumerate(config.map_sets):
            landscape.write_map(
                manager.path_to_nhits_map(m), norm_nhits_maps[i_m], dtype=np.float32
            )
        landscape.write_map(manager.path_to_galactic_mask, galactic_mask, dtype=np.float32)
        landscape.write_map(manager.path_to_binary_mask, binary_mask, dtype=np.float32)
        landscape.write_map(manager.path_to_analysis_mask, apodized_mask, dtype=np.float32)


# Get the point sources mask

# ps_mask = None

# if config.use_input_nhits and config.masks_pars.include_sources:
#     timer.start("point-sources")
#     if config.use_input_point_sources:
#         # Load from disk
#         mask_path: Path = config.masks_pars.input_sources_mask
#         logger.info(f"Using point source mask from {mask_path}")
#         ps_mask = hp.read_map(mask_path)
#         ps_mask = hp.ud_grade(ps_mask, config.nside)
#         ps_mask *= binary_mask
#     else:
#         # Otherwise, generate random point source mask
#         n_sources = config.masks_pars.mock_nsources
#         hole_radius = config.masks_pars.mock_sources_hole_radius
#         logger.info(f"Generating mock sources mask with {n_sources = }, {hole_radius =} arcmin")
#         ps_mask = random_src_mask(binary_mask, n_sources, hole_radius)

#     hp.write_map(manager.path_to_sources_mask, ps_mask, dtype=np.float32, overwrite=True)
#     timer.stop("point-sources")

# if config.masks_pars.DEBUG_output_apod_binary_mask:
#     # This apodized mask is NOT multiplied by the hitmap
#     # This is intended to be used in the harmonic component separation
#     # It should not be used when purification is needed.
#     with Timer("apodize-custom binary"):
#         apodized_binary_mask = get_apodized_mask_from_nhits(
#             hitmap,
#             config.nside,
#             galactic_mask=galactic_mask,
#             point_source_mask=ps_mask,
#             zero_threshold=threshold,
#             apod_radius=apod_radius,
#             apod_type=apod_type,
#             no_nhits_rescaling=True,  # do not multiply by hitmap
#         )

#     hp.write_map(
#         manager.path_to_apod_binary_mask, apodized_binary_mask, dtype=np.float32, overwrite=True
#     )


def main():
    parser = argparse.ArgumentParser(description="Mask handler")
    parser.add_argument("--config", type=Path, required=True, help="config file")

    args = parser.parse_args()
    config = Config.load_yaml(args.config)
    manager = DataManager(config)

    world, rank, size = get_world()
    if rank == 0:
        manager.dump_config()
        manager.create_output_dirs(config.map_sim_pars.n_sim, config.noise_sim_pars.n_sim)

    mask_handler(manager, config)
    # test_mask(manager)


if __name__ == "__main__":
    main()
