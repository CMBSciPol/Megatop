r"""Opérateur HWP démodulé, avec les règles de réduction associées au BandpassOperator.

Modèle de données : d = Bp · H · A · s

    A  : composantes          → ciel aux fréquences d'intégration ν_k   (n_nu, n_pix)
    H  : HWP démodulée (4f) à chaque ν_k                                 (n_nu, n_pix)
    Bp : intégration sur la bande de chaque canal                        (n_ch, n_pix)

Sous la forme calibrée (HWP idéale = identité), la HWP s'écrit à chaque fréquence

    Q' = a(ν)·Q − b(ν)·U
    U' = b(ν)·Q + a(ν)·U        soit   H(ν) = a(ν)·1 + b(ν)·J,   J(Q, U) = (−U, Q).

J ne dépend pas de ν : il commute avec les SED et avec la somme sur la bande, d'où

    (Bp @ H @ A).reduce()  =  (Bp_a @ A).reduce()  +  J @ (Bp_b @ A).reduce()

avec Bp_a, Bp_b de poids W_ck·a_k et W_ck·b_k. Chaque terme est un BlockRowOperator de
BroadcastDiagonalOperator, comme sans HWP.

La réduction se fait en trois règles, sur le modèle de BandpassOperator.py :
    1. BandpassHWPRule              Bp @ H                → HWPBandpassOperator(W·a, W·b)
    2. HWPBandpassBlockRowRule      HB @ [A₁ | A₂ | ...]  → [HB @ A₁ | HB @ A₂ | ...]
    3. HWPBandpassSEDRule           HB @ SED              → diag(W·a SED) + J @ diag(W·b SED)

Les règles ne s'appliquent qu'aux cartes QU (StokesQU), celles de la séparation de
composantes. En IQU, H s'applique normalement mais la composition n'est pas réduite.

Les coefficients a(ν), b(ν) viennent d'un des deux modèles de HWP (argument `model`) :
    'stack' : HWPStack, modèle d'empilement de kwitchi (HWPStackOperator / HWPStackHFOperator),
              recopié dans ce fichier : il ne dépend que de jax, numpy et furax ;
    'tf'    : HWPTF, matrice de transfert de kwitchi (tm.Mueller, comme MixedStokesOperator),
              avec revêtements anti-reflet. Demande kwitchi installé. Incidence normale
              seulement : en incidence oblique la matrice de Mueller dépend de l'orientation
              de la HWP et ne s'applique plus directement aux cartes.

Limite : H dépend de ν seulement, pas du canal. Si deux canaux de HWP différentes (MF et HF)
partageaient des fréquences d'intégration, il faudrait un H par canal. Avec les bandes des
SAT de SO (MF ≤ ~170 GHz, UHF ≥ ~190 GHz), les fréquences ne se recouvrent pas.
"""

from dataclasses import field

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PyTree

from furax import AbstractLinearOperator, BlockRowOperator, BroadcastDiagonalOperator
from furax.core.rules import AbstractCompositionRule, NoReduction
from furax.obs.operators._seds import AbstractSEDOperator
from furax.obs.stokes import StokesIQU, StokesQU

from .BandpassOperator import BandpassOperator

__all__ = [
    'HWPOperator',
    'HWPBandpassOperator',
    'QUJOperator',
    'check_hwp_bandpass_compatibility',
    'hwp_mixing_diagonals',
    'hwp_4f_coefficients',
    'channel_hwp_coefficients',
    'HWPModel',
    'HWPStack',
    'HWPTF',
    'HWP_MODELS',
    'get_hwp_model',
]



###############################################################################
# HWP STACK MODEL (copied from kwitchi/hwp/operators.py: HWPStackOperator / HWPStackHFOperator)
###############################################################################

c   = 2.998e8          # m/s
GHz = 1e9
deg = jnp.pi / 180.
mm  = 0.001

# Épaisseurs et angles des plaques de saphir (même empilement que kwitchi)
# MF
thicknesses = [0.394*mm, 0.04*mm, 0.212*mm,
               3.75*mm, 3.75*mm, 3.75*mm,
               0.212*mm, 0.04*mm, 0.394*mm]
angles = [0., 0., 0., 0., 54.*deg, 0., 0., 0., 0.]

# HF
thicknesses_HF = [0.183*mm, 0.04*mm, 0.097*mm,
                  1.60*mm, 1.60*mm, 1.60*mm,
                  0.097*mm, 0.04*mm, 0.183*mm]
angles_HF = [0., 0., 0., 0., 57.*deg, 0., 0., 0., 0.]


def get_delta(nu, theta, n, nO=3.05):
    return 2 * jnp.pi * nu * (nO - n) * theta / c


def compute_effective_index(angleIncidence, chi, nE=3.38, nO=3.05):
    sin_inc_sq = jnp.sin(angleIncidence)**2
    cos_chi_sq = jnp.cos(chi)**2
    return nE * jnp.sqrt(1 + (nE**-2 - nO**-2) * sin_inc_sq * cos_chi_sq)


def rotation_matrix_mueller(angle):
    c2 = jnp.cos(2 * angle)
    s2 = jnp.sin(2 * angle)
    return jnp.array([
        [1, 0, 0, 0],
        [0, c2, -s2, 0],
        [0, s2, c2, 0],
        [0, 0, 0, 1]
    ])


def HWP_layer(nu, theta, angleIncidence, chi, nE=3.38, nO=3.05):
    n = compute_effective_index(angleIncidence, chi, nE, nO)
    d = get_delta(nu, theta, nE, nO)
    cos_d = jnp.cos(d)
    sin_d = jnp.sin(d)

    return jnp.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, cos_d, sin_d],
        [0.0, 0.0, -sin_d, cos_d]
    ])


def hwp_stack_mueller(nu: float, *, is_hf: bool, angle_incidence: float = 5.0) -> np.ndarray:
    """Matrice de Mueller IQU (3×3) de l'empilement de 3 plaques, à ν [GHz].

    Même calcul que `HWPStackOperator.mv` (MF) et `HWPStackHFOperator.mv` (HF) de kwitchi,
    flip de U compris (il met M dans la même convention que la matrice de transfert),
    sans epsilon / phi.
    """
    thickness = (thicknesses_HF if is_hf else thicknesses)[3]
    alpha = (angles_HF if is_hf else angles)[4]

    H1 = HWP_layer(nu * GHz, thickness, angle_incidence * deg, 0.)
    H2 = HWP_layer(nu * GHz, thickness, angle_incidence * deg, alpha)

    M = H1 @ rotation_matrix_mueller(alpha).T @ H2 @ rotation_matrix_mueller(alpha) @ H1
    M = M.at[2, :].multiply(-1).at[:, 2].multiply(-1)[:-1, :-1]   # flip de U, enlève V
    return np.asarray(M)


###############################################################################
# HWP MODELS: 'stack' (HWPStack) and 'tf' (HWPTF, transfer matrix)
###############################################################################


class HWPModel:
    """Modèle de HWP : matrice de Mueller IQU (3×3) à une fréquence, et coefficients 4f.

    Les deux modèles rendent M dans la même convention (stack : flip de U comme
    HWPStackOperator ; tf : tm.Mueller tel quel, comme MixedStokes_TMOperator), donc
    a = (M_QQ − M_UU)/2 et b = (M_QU + M_UQ)/2 ont le même sens pour les deux.
    """

    name: str = ''

    def __init__(self, angle_incidence: float = 0.0):
        self.angle_incidence = float(angle_incidence)

    def mueller(self, nu: float, *, is_hf: bool) -> np.ndarray:
        """Matrice de Mueller IQU (3×3) à ν [GHz], pour l'empilement MF ou HF."""
        raise NotImplementedError

    def coefficients(self, nu: float, *, is_hf: bool) -> tuple[float, float]:
        """Coefficients 4f a = (M_QQ − M_UU)/2 et b = (M_QU + M_UQ)/2 à ν [GHz]."""
        M = self.mueller(nu, is_hf=is_hf)
        return 0.5 * float(M[1, 1] - M[2, 2]), 0.5 * float(M[1, 2] + M[2, 1])

    def __repr__(self) -> str:
        return f'{type(self).__name__}(angle_incidence={self.angle_incidence})'


class HWPStack(HWPModel):
    """Modèle d'empilement de 3 plaques de saphir (HWPStackOperator de kwitchi).

    Pas de revêtement anti-reflet. Note : comme dans kwitchi, `HWP_layer` calcule l'indice
    effectif mais `get_delta` reçoit nE : l'incidence n'a aucun effet sur ce modèle.
    """

    name = 'stack'

    def __init__(self, angle_incidence: float = 5.0):
        super().__init__(angle_incidence)

    def mueller(self, nu: float, *, is_hf: bool) -> np.ndarray:
        return hwp_stack_mueller(nu, is_hf=is_hf, angle_incidence=self.angle_incidence)


class HWPTF(HWPModel):
    """Modèle par matrice de transfert (tm.Mueller de kwitchi), revêtements anti-reflet compris.

    Même empilement que MixedStokesOperator de kwitchi :
    Duroid / Epo-Tek / Mullite / 3 × saphir / Mullite / Epo-Tek / Duroid, plaque du milieu à
    54° (MF) ou 57° (HF). Par défaut sans flip de U (convention de MixedStokes_TMOperator) :
    tm.Mueller est déjà dans la convention du modèle stack flippé (même signe de b, mêmes ψ à
    0.1° près sur les bandes 93-280 GHz).

    Incidence normale seulement (angle_incidence = 0) : en incidence oblique, l'angle entre
    l'axe optique et le plan d'incidence tourne avec la HWP, la matrice de Mueller dépend de
    l'orientation de la HWP et n'est plus une matrice fixe tournée par R(±2φ).

    Args:
        angle_incidence: Angle d'incidence [deg]. Doit valoir 0.
        flip_u: Applique le flip de U de MixedStokesOperator (ligne et colonne U × −1), qui
            change le signe de b. False par défaut : c'est la convention du modèle stack.
    """

    name = 'tf'

    def __init__(self, angle_incidence: float = 0.0, flip_u: bool = False):
        if angle_incidence != 0.0:
            raise ValueError(
                f'HWPTF : angle_incidence = {angle_incidence} deg. Le modèle de matrice de '
                'transfert ne s\'applique aux cartes qu\'en incidence normale (0 deg) : en '
                'incidence oblique, sa matrice de Mueller dépend de l\'orientation de la HWP.'
            )
        super().__init__(angle_incidence)
        self.flip_u = bool(flip_u)
        self._stacks = None

    def _get_stacks(self):
        if self._stacks is None:
            try:
                import kwitchi.transfer_matrixJAX as tm
            except ImportError as error:
                raise ImportError(
                    "Le modèle HWP 'tf' demande kwitchi (kwitchi.transfer_matrixJAX)."
                ) from error
            sapphire = tm.material(3.05, 3.38, 2.3e-4, 1.25e-4, 'Sapphire', materialType='uniaxial')
            duroid = tm.material(1.41, 1.41, 1.2e-3, 1.2e-3, 'RT Duroid', materialType='isotropic')
            mullite = tm.material(2.52, 2.52, 0.0121, 0.0121, 'Mullite', materialType='isotropic')
            epoteck = tm.material(1.7, 1.7, 0., 0., 'Epoteck', materialType='isotropic')
            materials = [duroid, epoteck, mullite, sapphire, sapphire, sapphire, mullite, epoteck, duroid]
            thick_mf = [0.394*tm.mm, 0.04*tm.mm, 0.212*tm.mm,
                        3.75*tm.mm, 3.75*tm.mm, 3.75*tm.mm,
                        0.212*tm.mm, 0.04*tm.mm, 0.394*tm.mm]
            angles_mf = [0., 0., 0., 0., 54.*tm.deg, 0., 0., 0., 0.]
            thick_hf = [0.183*tm.mm, 0.04*tm.mm, 0.097*tm.mm,
                        1.60*tm.mm, 1.60*tm.mm, 1.60*tm.mm,
                        0.097*tm.mm, 0.04*tm.mm, 0.183*tm.mm]
            angles_hf = [0., 0., 0., 0., 57.*tm.deg, 0., 0., 0., 0.]
            self._stacks = (
                tm,
                tm.Stack(thick_mf, materials, angles_mf),
                tm.Stack(thick_hf, materials, angles_hf),
            )
        return self._stacks

    def mueller(self, nu: float, *, is_hf: bool) -> np.ndarray:
        tm, stack_mf, stack_hf = self._get_stacks()
        M = jnp.array(tm.Mueller(stack_hf if is_hf else stack_mf, nu * GHz,
                                 self.angle_incidence * deg, 0., reflected=False))
        if self.flip_u:
            M = M.at[2, :].multiply(-1).at[:, 2].multiply(-1)
        return np.asarray(M[:-1, :-1])


HWP_MODELS = {'stack': HWPStack, 'tf': HWPTF}


def get_hwp_model(model: 'str | HWPModel' = 'stack', **kwargs) -> HWPModel:
    """Le modèle de HWP : une instance de HWPModel est rendue telle quelle, un nom ('stack' ou
    'tf') est instancié avec `kwargs` (ex. angle_incidence)."""
    if isinstance(model, HWPModel):
        if kwargs:
            raise ValueError('kwargs are only used when the model is given by its name.')
        return model
    try:
        cls = HWP_MODELS[str(model).lower()]
    except KeyError:
        raise ValueError(f'Unknown HWP model {model!r}: choose among {sorted(HWP_MODELS)}.') from None
    return cls(**kwargs)


def hwp_4f_coefficients(
    nu: float, *, is_hf: bool, angle_incidence: float | None = None, model: 'str | HWPModel' = 'stack'
) -> tuple[float, float]:
    """Coefficients 4f a = (M_QQ − M_UU)/2 et b = (M_QU + M_UQ)/2 de la HWP à ν [GHz].

    Args:
        model: 'stack' (défaut), 'tf', ou une instance de HWPModel.
        angle_incidence: Incidence [deg] ; None garde celle par défaut du modèle
            (5 pour 'stack', 0 pour 'tf'). Ignoré si `model` est une instance.
    """
    kwargs = {} if angle_incidence is None or isinstance(model, HWPModel) else {'angle_incidence': angle_incidence}
    return get_hwp_model(model, **kwargs).coefficients(nu, is_hf=is_hf)


def _stack_name(nu: float, lf_max: float, hf_min: float) -> str:
    if nu < lf_max:
        return 'none'
    return 'HF' if nu >= hf_min else 'MF'


def channel_hwp_coefficients(
    channel_nus,
    channel_weights,
    *,
    model: 'str | HWPModel' = 'stack',
    angle_incidence: float | None = None,
    lf_max: float = 60.0,
    hf_min: float = 190.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients 4f a, b de la HWP aux fréquences d'intégration de chaque canal.

    Même choix d'empilement que `HWPOperator.from_kwitchi` (a = 1, b = 0 sous lf_max).
    Sert à l'ensemble des canaux de `likelihood.py`, où chaque canal a ses propres
    fréquences d'intégration.

    Args:
        channel_nus: Fréquences d'intégration de chaque canal, `(n_channels, n_samp)` [GHz].
        channel_weights: Poids de chaque canal, `(n_channels, n_samp)`.
        model: Modèle de HWP, 'stack', 'tf' ou une instance de HWPModel.
        angle_incidence: Incidence [deg], None pour celle par défaut du modèle.

    Returns:
        a et b, de forme `(n_channels, n_samp)`.

    Raises:
        ValueError: si la bande d'un canal (poids non nuls) contient plusieurs empilements.
    """
    kwargs = {} if angle_incidence is None or isinstance(model, HWPModel) else {'angle_incidence': angle_incidence}
    hwp_model = get_hwp_model(model, **kwargs)
    nus = np.asarray(channel_nus, dtype=float)
    weights = np.asarray(channel_weights, dtype=float)
    a = np.ones(nus.shape)
    b = np.zeros(nus.shape)
    cache: dict[float, tuple[float, float]] = {}
    for channel in range(nus.shape[0]):
        support = np.nonzero(weights[channel])[0]
        stacks = {_stack_name(nus[channel, k], lf_max, hf_min) for k in support}
        if len(stacks) > 1:
            raise ValueError(
                f'La bande du canal {channel} contient plusieurs empilements HWP '
                f'({sorted(stacks)}) : un seuil lf_max / hf_min tombe dans sa bande.'
            )
        for k, nu in enumerate(nus[channel]):
            stack = _stack_name(nu, lf_max, hf_min)
            if stack == 'none':
                continue
            if nu not in cache:
                cache[nu] = hwp_model.coefficients(nu, is_hf=(stack == 'HF'))
            a[channel, k], b[channel, k] = cache[nu]
    return a, b


class HWPOperator(AbstractLinearOperator):
    r"""HWP démodulée (4f), forme calibrée, appliquée à chaque fréquence d'intégration.

    Entrée / sortie : StokesQU ou StokesIQU dont les champs ont la forme `(..., n_nu, n_pix)`,
    la fréquence étant l'avant-dernier axe, comme pour `BandpassOperator`.

        I' = I
        Q' = a(ν)·Q − b(ν)·U
        U' = b(ν)·Q + a(ν)·U

    Attributes:
        a: (M_QQ − M_UU)/2 à chaque fréquence, forme `(n_nu,)`.
        b: (M_QU + M_UQ)/2 à chaque fréquence, forme `(n_nu,)`.
        stacks: Nom de l'empilement utilisé à chaque fréquence (ex. 'MF', 'HF', 'none'), ou
            None s'il est inconnu. Sert à vérifier, lors de la composition avec un
            `BandpassOperator`, que chaque canal ne voit qu'une seule HWP.
    """

    a: Float[Array, ' nu']
    b: Float[Array, ' nu']
    stacks: tuple[str, ...] | None = field(default=None, metadata={'static': True})

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, 'a', jnp.asarray(self.a, dtype=float))
        object.__setattr__(self, 'b', jnp.asarray(self.b, dtype=float))
        n_nu = self.a.shape[0]
        if self.a.shape != (n_nu,) or self.b.shape != (n_nu,):
            raise ValueError(f'a and b must have shape (n_nu,), got {self.a.shape}, {self.b.shape}.')
        if self.stacks is not None:
            object.__setattr__(self, 'stacks', tuple(str(s) for s in self.stacks))
            if len(self.stacks) != n_nu:
                raise ValueError(f'stacks must have {n_nu} entries, got {len(self.stacks)}.')
        for leaf in jax.tree.leaves(self.in_structure):
            if len(leaf.shape) < 2 or leaf.shape[-2] != n_nu:
                raise ValueError(
                    f'The input maps must have {n_nu} integration frequencies on their '
                    f'second-to-last axis, got shape {leaf.shape}.'
                )

    @classmethod
    def from_kwitchi(
        cls,
        frequencies: Float[Array, ' nu'],
        in_structure: PyTree[jax.ShapeDtypeStruct],
        *,
        model: 'str | HWPModel' = 'stack',
        angle_incidence: float | None = None,
        lf_max: float = 60.0,
        hf_min: float = 190.0,
    ) -> 'HWPOperator':
        """Coefficients a, b calculés avec un modèle de HWP de kwitchi.

        `model` : 'stack' (HWPStack, défaut), 'tf' (HWPTF, matrice de transfert) ou une
        instance de HWPModel. `angle_incidence` [deg] : None pour celle par défaut du modèle.

        Choix de l'empilement selon la fréquence d'intégration ν [GHz] :
            ν < lf_max           : pas d'empilement connu, HWP idéale (a = 1, b = 0)
            lf_max ≤ ν < hf_min  : empilement MF
            ν ≥ hf_min           : empilement HF

        Les matrices de Mueller sont calculées ici, une fois : ne pas appeler cette méthode
        dans une fonction jittée ou dans la boucle d'optimisation.
        """
        kwargs = {} if angle_incidence is None or isinstance(model, HWPModel) else {'angle_incidence': angle_incidence}
        hwp_model = get_hwp_model(model, **kwargs)
        nus = np.atleast_1d(np.asarray(frequencies, dtype=float))
        a = np.ones(nus.size)
        b = np.zeros(nus.size)
        stacks = []
        for k, nu in enumerate(nus):
            if nu < lf_max:
                stacks.append('none')
                continue
            is_hf = bool(nu >= hf_min)
            stacks.append('HF' if is_hf else 'MF')
            a[k], b[k] = hwp_model.coefficients(nu, is_hf=is_hf)
        return cls(a, b, tuple(stacks), in_structure=in_structure)

    def mv(self, x: StokesQU | StokesIQU) -> StokesQU | StokesIQU:
        a = self.a[:, None]
        b = self.b[:, None]
        q = a * x.q - b * x.u
        u = b * x.q + a * x.u
        if isinstance(x, StokesIQU):
            return StokesIQU(i=x.i, q=q, u=u)
        if isinstance(x, StokesQU):
            return StokesQU(q=q, u=u)
        raise NotImplementedError(f'Stokes type {type(x).__name__} not supported.')


class QUJOperator(AbstractLinearOperator):
    """Rotation de 90° dans le plan QU : (Q, U) → (−U, Q). Sa transposée est (Q, U) → (U, −Q)."""

    def mv(self, x: StokesQU) -> StokesQU:
        return StokesQU(q=-x.u, u=x.q)


class HWPBandpassOperator(AbstractLinearOperator):
    r"""Composition Bp @ H réduite : intégration sur la bande d'une HWP chromatique.

        d_c^Q = Σ_k W^a_ck Q_k − W^b_ck U_k
        d_c^U = Σ_k W^b_ck Q_k + W^a_ck U_k

    avec W^a = W·a et W^b = W·b. Entrée `(..., n_nu, n_pix)`, sortie `(..., n_ch, n_pix)`.
    Uniquement pour des cartes StokesQU.
    """

    weights_a: Float[Array, 'channel nu']
    weights_b: Float[Array, 'channel nu']

    def mv(self, x: StokesQU) -> StokesQU:
        q = _integrate(self.weights_a, x.q) - _integrate(self.weights_b, x.u)
        u = _integrate(self.weights_b, x.q) + _integrate(self.weights_a, x.u)
        return StokesQU(q=q, u=u)


def _integrate(weights: Float[Array, 'c n'], x: Float[Array, '... n p']) -> Float[Array, '... c p']:
    return jnp.einsum('cn,...np->...cp', weights, x)


def _is_qu(structure: PyTree[jax.ShapeDtypeStruct]) -> bool:
    return isinstance(structure, StokesQU)


def check_hwp_bandpass_compatibility(Bp: BandpassOperator, H: HWPOperator) -> None:
    """Vérifie que chaque canal ne voit qu'une seule HWP sur sa bande.

    H ne dépend que de ν : si la bande d'un canal (fréquences de poids non nul) contient des
    fréquences auxquelles H applique des empilements différents, ce canal recevrait une HWP qui
    n'est pas la sienne sur une partie de sa bande. Cela arrive quand les bandes de canaux de HWP
    différentes se recouvrent, ou quand un seuil lf_max / hf_min tombe dans une bande.

    Ne vérifie rien si H.stacks vaut None.

    Raises:
        ValueError: si un canal voit plusieurs empilements.
    """
    if H.stacks is None:
        return
    weights = np.asarray(Bp.weights)
    for channel, row in enumerate(weights):
        support = np.nonzero(row)[0]
        stacks = {H.stacks[k] for k in support}
        if len(stacks) > 1:
            details = []
            for stack in sorted(stacks):
                idx = [int(k) for k in support if H.stacks[k] == stack]
                details.append(f'{stack} : {len(idx)} fréquences, indices {idx[0]} à {idx[-1]}')
            details = ' ; '.join(details)
            raise ValueError(
                'Une fréquence de poids non nul est utilisée par deux canaux de HWP différentes : '
                f'la bande du canal {channel} contient plusieurs empilements HWP ({details}). '
                'Les bandes de canaux de HWP différentes se recouvrent, ou un seuil lf_max / '
                'hf_min de HWPOperator.from_kwitchi tombe dans la bande de ce canal.'
            )


def hwp_mixing_diagonals(A: AbstractLinearOperator) -> tuple[Array, Array]:
    """Extrait les deux matrices de mélange de `(Bp @ H @ A).reduce()`.

    Après réduction, chaque bloc (une composante) vaut `A_a + J @ A_b`. Renvoie les SED
    intégrées des deux termes, empilées sur les composantes, dans l'ordre de `A.block_leaves`
    (cmb, dust, synchrotron), chacune de forme `(n_ch, n_comp, n_pix ou 1)` :

        matrix_A_a[c, i] = Σ_k W_ck a_k SED_i(ν_k)
        matrix_A_b[c, i] = Σ_k W_ck b_k SED_i(ν_k)
    """
    diag_a, diag_b = [], []
    for block in A.block_leaves:
        op_a, op_jb = block.operand_leaves          # A_a  et  J @ A_b
        diag_a.append(op_a._diagonal)
        diag_b.append(op_jb.operands[1]._diagonal)  # operands = [J, A_b]
    return jnp.stack(diag_a, axis=1), jnp.stack(diag_b, axis=1)


class BandpassHWPRule(AbstractCompositionRule):
    """`Bp @ H = HWPBandpassOperator(W·a, W·b)`."""

    left_operator_class = BandpassOperator
    right_operator_class = HWPOperator

    def check(self, left: AbstractLinearOperator, right: AbstractLinearOperator) -> None:
        super().check(left, right)
        if not _is_qu(right.in_structure):
            raise NoReduction

    def apply(
        self, left: AbstractLinearOperator, right: AbstractLinearOperator
    ) -> list[AbstractLinearOperator]:
        assert isinstance(left, BandpassOperator)  # ty assert
        assert isinstance(right, HWPOperator)  # ty assert
        check_hwp_bandpass_compatibility(left, right)
        return [
            HWPBandpassOperator(
                left.weights * right.a[None, :],
                left.weights * right.b[None, :],
                in_structure=right.in_structure,
            )
        ]


class HWPBandpassBlockRowRule(AbstractCompositionRule):
    """`HB @ [A₁ | A₂ | ...] = [HB @ A₁ | HB @ A₂ | ...]`."""

    left_operator_class = HWPBandpassOperator
    right_operator_class = BlockRowOperator

    def apply(
        self, left: AbstractLinearOperator, right: AbstractLinearOperator
    ) -> list[AbstractLinearOperator]:
        assert isinstance(right, BlockRowOperator)  # ty assert
        return [BlockRowOperator(right._tree_map(lambda block: left @ block)).reduce()]


class HWPBandpassSEDRule(AbstractCompositionRule):
    """`HB @ SED = diag(W·a SED) + J @ diag(W·b SED)`."""

    left_operator_class = HWPBandpassOperator
    right_operator_class = AbstractSEDOperator

    def apply(
        self, left: AbstractLinearOperator, right: AbstractLinearOperator
    ) -> list[AbstractLinearOperator]:
        assert isinstance(left, HWPBandpassOperator)  # ty assert
        assert isinstance(right, AbstractSEDOperator)  # ty assert

        def integrated_sed(weights: Float[Array, 'c n']) -> BroadcastDiagonalOperator:
            return BroadcastDiagonalOperator(
                weights @ right._diagonal,
                axis_destination=right.axis_destination,
                insert_axes=right.insert_axes,
                in_structure=right.in_structure,
            )

        A_a = integrated_sed(left.weights_a)
        A_b = integrated_sed(left.weights_b)
        J = QUJOperator(in_structure=A_b.out_structure)
        return [A_a + J @ A_b]