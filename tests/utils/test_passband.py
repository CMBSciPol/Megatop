import astropy.units as au
import numpy as np
import pysm3
import pytest
from astropy.table import QTable
from fgbuster.component_model import CMB, Dust, Synchrotron
from fgbuster.mixingmatrix import MixingMatrix
from pydantic import ValidationError
from pysm3 import units as u

from megatop import Config, DataManager
from megatop.config import (
    CAMBCosmoPars,
    DataDirsConfig,
    FiducialCMBConfig,
    MapSetConfig,
    MapSimConfig,
    OutputDirsConfig,
    PassbandConfig,
)
from megatop.pipeline import parametric_separater
from megatop.utils import passband
from megatop.utils.passband import PassBand


def make_config(tmp_path, map_sets, n_samples=None, passband_int=False):
    return Config(
        data_dirs=DataDirsConfig(root=tmp_path),
        output_dirs=OutputDirsConfig(root=tmp_path / "out"),
        fiducial_cmb=FiducialCMBConfig(compute_from_camb=True, camb_cosmo_pars=CAMBCosmoPars()),
        map_sets=map_sets,
        map_sim_pars=MapSimConfig(passband_int=passband_int),
        passband_pars=PassbandConfig(n_samples=n_samples),
    )


def map_set(freq_tag=93, **kwargs):
    return MapSetConfig(
        freq_tag=freq_tag, exp_tag="SO", nhits_map_path="SO_nominal", beam=30.0, **kwargs
    )


def write_passband(path, frequency, weight):
    tab = QTable()
    tab["bandpass_frequency"] = frequency * au.GHz
    tab["bandpass_weight"] = weight
    path.parent.mkdir(parents=True, exist_ok=True)
    tab.write(path, format="ascii.ipac", overwrite=True)


def skewed_band(centre, n):
    """Asymmetric smooth band over centre * (1 +- 0.25)."""
    frequency = np.linspace(0.75 * centre, 1.25 * centre, n)
    x = (frequency - centre) / (0.1 * centre)
    return frequency, np.exp(-0.5 * x**2) * (1 + 0.3 * x)


# --- reading and checks -------------------------------------------------------


def test_read_passband_roundtrip(tmp_path):
    frequency, weight = np.linspace(80.0, 110.0, 31), np.linspace(1.0, 2.0, 31)
    write_passband(tmp_path / "band.tbl", frequency, weight)
    band = PassBand.read(tmp_path / "band.tbl")
    np.testing.assert_allclose(band.frequency, frequency)
    np.testing.assert_allclose(band.weight, weight)


def test_read_passband_missing_column(tmp_path):
    tab = QTable({"bandpass_frequency": [1.0, 2.0], "bandpass_weights": [1.0, 1.0]})
    tab.write(tmp_path / "band.tbl", format="ascii.ipac")
    with pytest.raises(ValueError, match="bandpass_weight"):
        PassBand.read(tmp_path / "band.tbl")


@pytest.mark.parametrize(
    ("frequency", "weight", "match"),
    [
        ([90.0, 100.0], [1.0], "same length"),
        ([90.0], [1.0], "at least 2"),
        ([90.0, np.nan], [1.0, 1.0], "non-finite"),
        ([0.0, 100.0], [1.0, 1.0], "non-positive"),
        ([100.0, 90.0], [1.0, 1.0], "strictly increasing"),
        ([90.0, 100.0], [1.0, -1.0], "negative"),
        ([90.0, 100.0], [0.0, 0.0], "integrate to zero"),
    ],
)
def test_passband_rejects(frequency, weight, match):
    with pytest.raises(ValueError, match=match):
        PassBand(np.array(frequency), np.array(weight))


def test_read_passband_clips_small_negative_weights(tmp_path, caplog):
    frequency, weight = skewed_band(145.0, 101)
    weight[weight < 0.05] = -1e-5  # noise-level negatives in the tails
    write_passband(tmp_path / "band.tbl", frequency, weight)
    w = PassBand.read(tmp_path / "band.tbl").weight
    assert np.all(w >= 0)
    np.testing.assert_array_equal(w[weight > 0], weight[weight > 0])
    assert "negative weights to 0" in caplog.text


def test_read_passband_rejects_large_negative_weights(tmp_path):
    frequency, weight = skewed_band(145.0, 101)
    weight[:20] = -0.5
    write_passband(tmp_path / "band.tbl", frequency, weight)
    with pytest.raises(ValueError, match="negative weights"):
        PassBand.read(tmp_path / "band.tbl")


# --- top-hat, resampling and constructor --------------------------------------


def test_tophat_passband():
    band = PassBand.tophat(100.0, 0.3)
    assert band.frequency[0] == pytest.approx(85.0)
    assert band.frequency[-1] == pytest.approx(115.0)
    assert len(band.frequency) == passband.TOPHAT_N_SAMPLES
    np.testing.assert_array_equal(band.weight, 1.0)


def test_resample_passband_preserves_linear_band():
    band = PassBand(np.linspace(80.0, 120.0, 17), np.linspace(1.0, 3.0, 17)).resample(50)
    assert len(band.frequency) == 50
    assert (band.frequency[0], band.frequency[-1]) == (80.0, 120.0)
    np.testing.assert_allclose(band.weight, np.linspace(1.0, 3.0, 50))


def test_trim_passband_keeps_one_sample_each_side():
    f = np.arange(10.0) + 1
    w = np.array([0, 1e-6, 1e-3, 0.5, 1, 0.5, 1e-3, 1e-6, 0, 0])
    band = PassBand(f, w)
    np.testing.assert_array_equal(band.trim(1e-2).frequency, [3, 4, 5, 6, 7])
    np.testing.assert_array_equal(band.trim(0.0).frequency, f[:9])


@pytest.mark.parametrize(("trim_threshold", "max_error"), [(1e-4, 1e-3), (0.0, None)])
def test_resampling_long_tailed_band(tmp_path, trim_threshold, max_error):
    """Planck-HFI-like band: narrow core, finely sampled over 0.5-5000 GHz with tiny tails.
    Resampling the whole range is wrong; trimming the tails first fixes it."""
    frequency = np.arange(0.5, 5000.0, 0.5)
    weight = np.exp(-0.5 * ((frequency - 145.0) / 12.0) ** 8) + 1e-9
    config = make_config(tmp_path, [map_set(145, passband_filename="band.tbl")], n_samples=128)
    config.passband_pars.trim_threshold = trim_threshold
    manager = DataManager(config)
    write_passband(manager.path_to_passbands / "band.tbl", frequency, weight)
    (ms,) = passband.passband_constructor(config, manager, passband_int=True)

    def dust(band):
        bands = passband.fgbuster_passband([map_set(145).model_copy(update={"passband": band})])
        return Dust(353.0, temp=TEMP_D).eval(bands, BETA_D)[0]

    error = abs(dust(ms.passband) / dust(PassBand(frequency, weight)) - 1)
    if max_error is None:
        assert error > 1e-2
    else:
        assert error < max_error


def test_tophat_config_validation():
    with pytest.raises(ValidationError, match="not both"):
        map_set(passband_filename="band.tbl", passband_tophat_width=0.3)
    with pytest.raises(ValidationError, match=r"\(0, 2\)"):
        map_set(passband_tophat_width=2.5)


def test_passband_int_accepts_tophat(tmp_path):
    make_config(tmp_path, [map_set(passband_tophat_width=0.3)], passband_int=True)
    with pytest.raises(ValidationError, match="passband_tophat_width"):
        make_config(tmp_path, [map_set()], passband_int=True)


def test_n_samples_must_be_at_least_two():
    with pytest.raises(ValidationError):
        PassbandConfig(n_samples=1)


def test_constructor_delta(tmp_path):
    config = make_config(tmp_path, [map_set(93), map_set(145)])
    map_sets = passband.passband_constructor(config, DataManager(config), passband_int=False)
    assert [m.passband for m in map_sets] == [None, None]


def test_constructor_file_tophat_and_resampling(tmp_path):
    config = make_config(
        tmp_path,
        [map_set(93, passband_filename="band.tbl"), map_set(145, passband_tophat_width=0.3)],
        n_samples=40,
    )
    manager = DataManager(config)
    write_passband(manager.path_to_passbands / "band.tbl", *skewed_band(93.0, 77))
    map_sets = passband.passband_constructor(config, manager, passband_int=True)
    assert [len(m.passband.frequency) for m in map_sets] == [40, 40]
    assert map_sets[1].passband.frequency[0] == pytest.approx(145 * 0.85)
    np.testing.assert_allclose(map_sets[1].passband.weight, 1.0)


def test_constructor_warns_far_centre(tmp_path, caplog):
    config = make_config(tmp_path, [map_set(93, passband_filename="band.tbl")])
    manager = DataManager(config)
    write_passband(manager.path_to_passbands / "band.tbl", *skewed_band(150.0, 50))
    passband.passband_constructor(config, manager, passband_int=True)
    assert "far from freq_tag" in caplog.text


def test_ragged_passbands_through_compsep(tmp_path):
    """Passbands with different numbers of samples go to fgbuster as they are, and the
    weighted component separation recovers the dust and synchrotron indices."""
    config = make_config(
        tmp_path,
        [
            map_set(27, passband_filename="b27.tbl"),
            map_set(93, passband_filename="b93.tbl"),
            map_set(145, passband_tophat_width=0.3),
            map_set(280, passband_filename="b280.tbl"),
        ],
    )
    config.general_pars.pixelisation.healpix.nside = 4
    config.parametric_sep_pars.passband_int = True
    manager = DataManager(config)
    for centre, n in [(27, 41), (93, 60), (280, 77)]:
        write_passband(manager.path_to_passbands / f"b{centre}.tbl", *skewed_band(centre, n))
    map_sets = passband.passband_constructor(config, manager, passband_int=True)
    assert [len(m.passband.frequency) for m in map_sets] == [41, 60, passband.TOPHAT_N_SAMPLES, 77]

    # noiseless data built from the band-integrated mixing matrix
    bands = passband.fgbuster_passband(map_sets)
    components = [CMB(), Dust(150.0, temp=TEMP_D), Synchrotron(150.0)]
    A = MixingMatrix(*components).evaluator(bands)([BETA_D, BETA_S])
    npix = 12 * 4**2
    amplitudes = np.random.default_rng(0).normal(size=(3, 3, npix))  # (comp, IQU, pix)
    maps = np.einsum("fc, csp -> fsp", A, amplitudes)
    for path, m in [
        (manager.get_path_to_preprocessed_maps(0), maps),
        (manager.path_to_pixel_noisecov, np.full_like(maps, 1e-4)),
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, m)
    manager.path_to_binary_mask.parent.mkdir(parents=True, exist_ok=True)
    config.landscape.write_map(manager.path_to_binary_mask, np.ones(npix))

    res = parametric_separater.weighted_comp_sep(manager, config, id_sim=0)
    np.testing.assert_allclose(res.x, [BETA_D, BETA_S], rtol=1e-4)
    np.testing.assert_allclose(res.A_maxL, A, rtol=1e-4)


# --- simulation (pysm3) vs component separation (fgbuster) --------------------

NSIDE_PYSM = 4
BETA_D, TEMP_D, BETA_S = 1.54, 20.0, -3.0


def pysm_band_ratio(component, nu0, frequency, weight):
    """Band-integrated pysm3 emission in K_CMB over the emission at nu0 (K_CMB)."""
    sky = pysm3.Sky(nside=NSIDE_PYSM, component_objects=[component], output_unit=u.uK_CMB)
    band = sky.get_emission(frequency * u.GHz, weights=weight).value[1, 0]
    ref = sky.get_emission(nu0 * u.GHz).value[1, 0]
    return band / ref


def constant_maps(**params):
    one = np.ones(12 * NSIDE_PYSM**2)
    maps = {f"map_{s}": one * u.uK_RJ for s in "IQU"}
    return maps | {k: v * one * unit for k, (v, unit) in params.items()}


@pytest.mark.parametrize("kind", ["file", "tophat", "resampled"])
def test_pysm_and_fgbuster_band_integration_agree(tmp_path, kind):
    if kind == "tophat":
        ms = map_set(145, passband_tophat_width=0.3)
    else:
        ms = map_set(145, passband_filename="band.tbl")
    config = make_config(tmp_path, [ms], n_samples=33 if kind == "resampled" else None)
    manager = DataManager(config)
    write_passband(manager.path_to_passbands / "band.tbl", *skewed_band(145.0, 80))
    (ms,) = passband.passband_constructor(config, manager, passband_int=True)
    bands = passband.fgbuster_passband([ms])

    dust = pysm3.ModifiedBlackBody(
        freq_ref_I=353 * u.GHz,
        freq_ref_P=353 * u.GHz,
        nside=NSIDE_PYSM,
        **constant_maps(
            map_mbb_index=(BETA_D, u.dimensionless_unscaled), map_mbb_temperature=(TEMP_D, u.K)
        ),
    )
    sync = pysm3.PowerLaw(
        freq_ref_I=23 * u.GHz,
        freq_ref_P=23 * u.GHz,
        nside=NSIDE_PYSM,
        **constant_maps(map_pl_index=(BETA_S, u.dimensionless_unscaled)),
    )
    np.testing.assert_allclose(
        pysm_band_ratio(dust, 353.0, ms.passband.frequency, ms.passband.weight),
        Dust(353.0, temp=TEMP_D).eval(bands, BETA_D)[0],
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        pysm_band_ratio(sync, 23.0, ms.passband.frequency, ms.passband.weight),
        Synchrotron(23.0).eval(bands, BETA_S)[0],
        rtol=1e-8,
    )
    np.testing.assert_allclose(CMB().eval(bands), 1.0, rtol=1e-12)
