from megatop import prefetch as pf
from megatop.config import Config


def test_prefetch_fetches_what_the_config_needs(mocker):
    config = Config.get_example()  # SO_nominal hitmaps, HEALPix, d0+s0
    config.masks_pars.include_galactic = True
    config.masks_pars.gal_key = "GAL070"
    mocker.patch.object(pf.mask, "SO_NOMINAL_HITMAP_PATH", None)
    mocker.patch.object(pf.mask, "HEALPY_DATA_PATH", None)
    hitmap = mocker.patch.object(pf.mask, "fetch_so_nominal_hitmap")
    galmask = mocker.patch.object(pf.mask, "fetch_planck_galactic_mask")
    pixwin = mocker.patch.object(pf.hp, "pixwin")
    sky = mocker.patch("pysm3.Sky")

    pf.prefetch(config)

    hitmap.assert_called_once()
    galmask.assert_called_once()
    pixwin.assert_called_once_with(config.nside, pol=True)
    sky.assert_called_once()
    assert sky.call_args.kwargs["preset_strings"] == ["d0", "s0"]


def test_prefetch_skips_local_galactic_mask(mocker, tmp_path):
    config = Config.get_example()
    config.masks_pars.include_galactic = True
    config.masks_pars.gal_key = "GAL070"
    config.masks_pars.input_galactic_mask = tmp_path / "gal.fits"
    config.map_sim_pars.sky_model = []
    mocker.patch.object(pf.mask, "fetch_so_nominal_hitmap")
    mocker.patch.object(pf.hp, "pixwin")
    galmask = mocker.patch.object(pf.mask, "fetch_planck_galactic_mask")

    pf.prefetch(config)

    galmask.assert_not_called()
