import numpy as np
from astropy.table import QTable
from fgbuster.observation_helpers import _jysr2rj, _rj2cmb

from ..config import Config
from ..data_manager import DataManager
from .logger import logger

try:
    from numpy import trapezoid
except ImportError:
    from numpy import trapz as trapezoid

TOPHAT_N_SAMPLES = 101
"""Number of frequencies sampling a top-hat passband (before any resampling)."""

_CENTRE_WARN_TOL = 0.2
"""Warn when the band centre differs from freq_tag by more than this fraction."""

NEGATIVE_WEIGHT_TOL = 1e-3
"""Negative weights integrating to at most this fraction of the positive ones are set to 0."""


def check_passband(frequency, weight, name: str = "") -> None:
    """Raise a ValueError if a sampled passband is not usable for integration."""
    frequency = np.asarray(frequency, dtype=float)
    weight = np.asarray(weight, dtype=float)
    problems = []
    if frequency.ndim != 1 or frequency.shape != weight.shape:
        problems.append(
            f"frequency and weight must be 1D with the same length, got {frequency.shape} and {weight.shape}"
        )
    elif frequency.size < 2:
        problems.append("at least 2 samples are needed")
    else:
        if not np.all(np.isfinite(frequency)) or not np.all(np.isfinite(weight)):
            problems.append("non-finite values")
        if np.any(frequency <= 0):
            problems.append("non-positive frequencies")
        if np.any(np.diff(frequency) <= 0):
            problems.append("frequencies are not strictly increasing")
        if np.any(weight < 0):
            problems.append("negative weights")
        if not problems and trapezoid(weight, frequency) <= 0:
            problems.append("weights integrate to zero")
    if problems:
        msg = f"Invalid passband {name}: " + "; ".join(problems) + "."
        raise ValueError(msg)


def clip_small_negative_weights(frequency, weight, name: str = "") -> np.ndarray:
    """Set negative weights to 0 when they are negligible (measurement noise, as in the
    Planck HFI transmissions); otherwise return the weights unchanged."""
    negative = trapezoid(np.clip(-weight, 0, None), frequency)
    positive = trapezoid(np.clip(weight, 0, None), frequency)
    if not 0 < negative <= NEGATIVE_WEIGHT_TOL * positive:
        return weight
    logger.warning(
        f"Passband {name}: setting {np.sum(weight < 0)} negative weights to 0 "
        f"(they integrate to {negative / positive:.1e} of the positive ones)."
    )
    return np.clip(weight, 0, None)


def trim_passband(frequency, weight, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Drop the tails where the weight is below threshold * max(weight), keeping one
    sample on each side of the retained range."""
    above = np.nonzero(weight > threshold * weight.max())[0]
    sl = slice(max(above[0] - 1, 0), above[-1] + 2)
    return frequency[sl], weight[sl]


def read_passband(path) -> tuple[np.ndarray, np.ndarray]:
    """Read a passband IPAC table with columns ``bandpass_frequency`` (GHz) and
    ``bandpass_weight``, and check it. Negligible negative weights are set to 0."""
    tab = QTable.read(path, format="ascii.ipac")
    for col in ("bandpass_frequency", "bandpass_weight"):
        if col not in tab.colnames:
            msg = f"Passband file {path} has no '{col}' column (columns: {tab.colnames})."
            raise ValueError(msg)
    frequency = np.array(tab["bandpass_frequency"], dtype=float)
    weight = np.array(tab["bandpass_weight"], dtype=float)
    if np.all(np.isfinite(weight)) and np.any(weight < 0):
        weight = clip_small_negative_weights(frequency, weight, name=str(path))
    check_passband(frequency, weight, name=str(path))
    return frequency, weight


def tophat_passband(
    freq_centre: float, width: float, n_samples: int = TOPHAT_N_SAMPLES
) -> tuple[np.ndarray, np.ndarray]:
    """Top-hat passband, flat in power units, spanning freq_centre * (1 +- width / 2)."""
    frequency = np.linspace(freq_centre * (1 - width / 2), freq_centre * (1 + width / 2), n_samples)
    return frequency, np.ones(n_samples)


def resample_passband(frequency, weight, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate a passband onto n_samples evenly spaced frequencies spanning
    its original range."""
    new_frequency = np.linspace(frequency[0], frequency[-1], n_samples)
    return new_frequency, np.interp(new_frequency, frequency, weight)


def passband_centre(frequency, weight) -> float:
    """Power-weighted mean frequency of a passband."""
    return trapezoid(weight * frequency, frequency) / trapezoid(weight, frequency)


def passband_constructor(config: Config, manager: DataManager, passband_int: bool) -> list:
    """Attach the sampled passband of each map_set as ``map_set.frequency`` (GHz) and
    ``map_set.weight``.

    With ``passband_int=False`` the passband is a delta at ``freq_tag`` (weight 1).
    Otherwise it is a top-hat (``passband_tophat_width``) or read from
    ``passband_filename``, then trimmed and resampled if ``passband_pars.n_samples`` is set.
    """
    n_samples = config.passband_pars.n_samples
    trim_threshold = config.passband_pars.trim_threshold
    for map_set in config.map_sets:
        if not passband_int:
            map_set.frequency = map_set.freq_tag
            map_set.weight = 1.0
            continue
        if map_set.passband_tophat_width is not None:
            frequency, weight = tophat_passband(map_set.freq_tag, map_set.passband_tophat_width)
        else:
            frequency, weight = read_passband(manager.path_to_passbands / map_set.passband_filename)
        if n_samples is not None:
            frequency, weight = trim_passband(frequency, weight, trim_threshold)
            frequency, weight = resample_passband(frequency, weight, n_samples)
            check_passband(frequency, weight, name=f"{map_set.name} (resampled)")
        centre = passband_centre(frequency, weight)
        if abs(centre / map_set.freq_tag - 1) > _CENTRE_WARN_TOL:
            logger.warning(
                f"Passband of map set '{map_set.name}' is centred at {centre:.1f} GHz, "
                f"far from freq_tag={map_set.freq_tag} GHz."
            )
        map_set.frequency = frequency
        map_set.weight = weight
    return config.map_sets


def fgbuster_passband(map_sets: list) -> list:
    """Convert the map_set passbands into fgbuster ``[frequency, weight]`` pairs.

    The weights (response to Jy/sr) are multiplied by the K_CMB -> Jy/sr conversion and
    normalised, so that fgbuster's plain trapezoid of a K_CMB SED gives the band-averaged
    signal in K_CMB, as pysm3 does with ``output_unit=uK_CMB``.
    """
    passbands_norm = []
    for map_set in map_sets:
        weight = map_set.weight / _jysr2rj(map_set.frequency)
        weight /= _rj2cmb(
            map_set.frequency
        )  # so now on top of the weight we have the conversion factor from K_CMB to Jy/sr
        weight /= trapezoid(np.nan_to_num(weight, nan=0), map_set.frequency * 1e9)
        passbands_norm.append([map_set.frequency, np.nan_to_num(weight, nan=0)])
    if len({len(frequency) for frequency, _ in passbands_norm}) > 1:
        msg = (
            "Passbands have different numbers of samples, which the pinned fgbuster cannot "
            "handle; set passband_pars.n_samples to resample them onto a common length."
        )
        raise ValueError(msg)
    return passbands_norm
