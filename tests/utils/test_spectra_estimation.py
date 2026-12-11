import numpy as np
import pymaster as nmt
from pixell import enmap

from megatop.utils import mask, spectra
from megatop.utils.beam import gaussian_bl

NSIDE = 8
RNG = np.random.default_rng(0)


def test_compute_auto_cross_cl_car_fields(car_landscape):
    landscape = car_landscape
    shape = landscape.shape
    wcs = landscape.wcs
    lmax = 2 * NSIDE
    # Apodized analysis mask + binary mask on the CAR patch.
    binary = enmap.zeros(shape, wcs) + 1.0
    analysis_mask = mask.get_analysis_mask_car(binary, binary.astype(bool), apod_radius_deg=1.0)

    maps_dict = {
        "CMB": enmap.enmap(RNG.standard_normal((2, *shape[-2:])), wcs),
        "Dust": enmap.enmap(RNG.standard_normal((2, *shape[-2:])), wcs),
    }
    beam = gaussian_bl(30.0, lmax)[1]
    nmt_bins = nmt.NmtBin.from_lmax_linear(lmax, 4)
    workspace = spectra.initialize_nmt_workspace(
        nmt_bins=nmt_bins,
        analysis_mask=analysis_mask,
        beam=beam,
        purify_e=False,
        purify_b=False,
        n_iter=0,
        lmax=lmax,
        landscape=landscape,
    )
    cls = spectra.compute_auto_cross_cl_from_maps_dict(
        maps_dict=maps_dict,
        analysis_mask=analysis_mask,
        workspace=workspace,
        beam=beam,
        n_iter=0,
        lmax=lmax,
        purify_b=False,
        purify_e=False,
        landscape=landscape,
    )
    assert set(cls) == {"CMBxCMB", "CMBxDust", "DustxDust"}
    for v in cls.values():
        assert np.all(np.isfinite(v))
