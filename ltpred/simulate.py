"""Liability-threshold simulations with retained generating truth.

Role-family draws use a canonical Cholesky factor for reproducibility across
LAPACK builds. Age-aware simulations distinguish threshold-crossing,
stochastic and liability-dependent onset from the bounds written for cases.
Register simulation draws one coherent population liability field, using
either dense kinship or phensim's linear-storage Mendelian recursion, and
standardises inbred liabilities. Follow-up simulation supports delayed entry
and competing Gompertz death; the two-trait simulator uses A/C/M/E kernels.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import warnings

import numpy as np
from numpy.typing import ArrayLike

from .covariance import construct_covmat_single, kinship_from_pedigree, _parent_links
from .family import Family, Member, families_from_columns
from .fit import _component_matrix
from ._mathfun import norm_cdf, norm_ppf
from ._validation import phenotype_names, reject_masked
from .thresholds import (liability_threshold, convert_liability_to_aoo,
                         prevalence_thresholds, _logistic_cir, _validate_age_curve,
                         _convert_cir_to_age, _validate_cip_curve,
                         _validate_pop_prev)

__all__ = ["Simulation", "simulate_under_LTM_single",
           "pedigree_birth_times", "simulate_pedigree",
           "RegisterSimulation", "simulate_register_liabilities",
           "FollowupSimulation", "simulate_followup_records",
           "MultiTraitSimulation", "simulate_under_LTM_multi"]

# Mean years older than the proband. Used only when use_age=True, so parents
# are not drawn independently younger than their children.
_AGE_GAP = {
    "o": 0.0, "s": 0.0, "mhs": 0.0, "phs": 0.0,
    "m": 29.0, "f": 31.0, "mau": 29.0, "pau": 31.0,
    "mgm": 56.0, "mgf": 58.0, "pgm": 56.0, "pgf": 58.0,
    "c": -28.0,
}

_ONSET_MODELS = ("threshold_crossing", "stochastic", "liability_dependent")
_CASE_ENCODINGS = ("pin", "interval", "lifetime")
_DEFAULT_ONSET_RHO = 0.6


def _role_stem(role):
    """Role without its numbering: ``"s2"`` -> ``"s"``, ``"c1.2"`` -> ``"c"``."""
    # Children carry a two-part index (``c1.2``): strip digits, the dot, then digits.
    return role.rstrip("0123456789").rstrip(".").rstrip("0123456789")


def _draw_ages(roles, n, rng):
    """Draw current ages around role-specific gaps from the proband."""
    age_o = rng.uniform(20.0, 55.0, size=n)
    ages = {}
    for role in roles:
        stem = _role_stem(role)
        gap = _AGE_GAP.get(stem, 0.0)
        sd = 0.0 if stem == "o" else (4.0 if abs(gap) >= 20.0 else 3.0)
        ages[role] = np.clip(age_o + gap + rng.normal(0.0, sd, n), 1.0, 110.0)
    return ages


@dataclass
class Simulation:
    """Output of `simulate_under_LTM_single`.

    ``liabilities`` is ``(n_sim, d)`` with columns in ``roles`` order (``g``, ``o``,
    relatives); ``genetic``/``full`` are its first two columns for convenience.
    ``status`` maps each non-``g`` role to its boolean *observed* case array.
    ``ages`` / ``onset`` are per-role arrays when ``use_age=True`` (onset is
    ``inf`` for never-affected people). ``families`` is the list of one-proband
    families (bounds only) to pass to the estimator. ``covmat`` is the
    generating covariance in ``roles`` order and ``pop_prev`` the generating
    prevalence. ``onset_model``/``case_encoding`` are the resolved age options
    (``None`` without ages); ``onset_rho`` is set only for
    ``onset_model="liability_dependent"``."""
    roles: list
    covmat: np.ndarray
    liabilities: np.ndarray
    status: dict
    families: list
    pop_prev: float
    ages: dict = None
    onset: dict = None
    onset_model: str = None
    case_encoding: str = None
    onset_rho: float = None

    @property
    def genetic(self):
        """True genetic liabilities, the ``g`` column."""
        return self.liabilities[:, self.roles.index("g")]

    @property
    def full(self):
        """True full liabilities of the proband, the ``o`` column."""
        return self.liabilities[:, self.roles.index("o")]


def _record_onset(aoo, onset_resolution):
    """Record onset in years on the common grid for all case encodings."""
    if onset_resolution is None:
        return aoo
    return round(aoo / onset_resolution) * onset_resolution


def _threshold_crossing_case_bounds(aoo, current_age, onset_resolution,
                                    case_encoding, pop_prev, mid_point, slope):
    """Bounds implied by an exact or nearest-grid crossing age.

    If a register reports ``r`` to the nearest grid width ``w``, the latent
    onset lies in ``[r - w/2, r + w/2]``.  The liability threshold decreases
    with age, so this age bin maps to the reversed liability interval
    ``[T(r + w/2), T(r - w/2)]``.  At the age-zero clamp the upper liability is
    unbounded.  ``case_encoding='interval'`` deliberately keeps only the
    conservative lower edge, preserving its one-sided semantics.
    """
    if onset_resolution is None:
        thr = float(-norm_ppf(_logistic_cir(np.float64(aoo), pop_prev, mid_point, slope)))
        # The inverse CIP clamps every earlier crossing to birth; even an
        # exactly recorded zero therefore identifies a tail, not a point.
        return (thr, np.inf) if case_encoding == "interval" or aoo <= 0.0 else (thr, thr)

    recorded = _record_onset(aoo, onset_resolution)
    half_width = onset_resolution / 2.0
    # Observed case status also says onset preceded the current/censoring age.
    latest_onset = min(recorded + half_width, current_age)
    lower = float(-norm_ppf(_logistic_cir(np.float64(latest_onset), pop_prev, mid_point, slope)))
    if case_encoding == "interval":
        return lower, np.inf

    earliest_onset = recorded - half_width
    if earliest_onset <= 0.0:
        return lower, np.inf
    upper = float(-norm_ppf(_logistic_cir(np.float64(earliest_onset), pop_prev, mid_point, slope)))
    return lower, upper


def _validate_onset_resolution(onset_resolution):
    """Return ``None`` or a finite positive float; reject bools."""
    if onset_resolution is None:
        return None
    if isinstance(onset_resolution, (bool, np.bool_)):
        raise TypeError("onset_resolution must be a positive number or None, "
                        "not bool")
    try:
        onset_resolution = float(onset_resolution)
    except (TypeError, ValueError):
        raise TypeError(
            "onset_resolution must be a positive number or None") from None
    if not np.isfinite(onset_resolution) or onset_resolution <= 0.0:
        raise ValueError("onset_resolution must be finite and > 0, or None")
    return onset_resolution


def _validate_onset_rho(onset_rho, default=_DEFAULT_ONSET_RHO):
    """Return ``onset_rho`` (``default`` when ``None``) as a float in [0, 1]."""
    if onset_rho is None:
        return float(default)
    if isinstance(onset_rho, (bool, np.bool_)):
        raise TypeError("onset_rho must be a number in [0, 1]")
    try:
        rho = float(onset_rho)
    except (TypeError, ValueError) as exc:
        raise TypeError("onset_rho must be a number in [0, 1]") from exc
    if not np.isfinite(rho) or rho < 0.0 or rho > 1.0:
        raise ValueError("onset_rho must be in [0, 1]")
    return rho


def _resolve_age_options(use_age, onset_model, case_encoding, onset_rho=None):
    """Validate and default ``(onset_model, case_encoding, onset_rho)``.

    All ``None`` without ages. Defaults: onset ``threshold_crossing``;
    encoding ``pin`` for it, else ``lifetime``; rho only for
    ``liability_dependent``. Warns when ``pin`` meets a stochastic onset."""
    if not use_age:
        if (onset_model is not None or case_encoding is not None
                or onset_rho is not None):
            raise ValueError(
                "onset_model, case_encoding and onset_rho apply only when "
                "use_age=True")
        return None, None, None
    if onset_model is None:
        onset_model = "threshold_crossing"
    if onset_model not in _ONSET_MODELS:
        raise ValueError(
            f"onset_model must be one of {_ONSET_MODELS}, got {onset_model!r}")
    if case_encoding is None:
        case_encoding = "pin" if onset_model == "threshold_crossing" else "lifetime"
    if case_encoding not in _CASE_ENCODINGS:
        raise ValueError(
            f"case_encoding must be one of {_CASE_ENCODINGS}, got {case_encoding!r}")
    if onset_model == "liability_dependent":
        onset_rho = _validate_onset_rho(onset_rho)
    elif onset_rho is not None:
        raise ValueError(
            "onset_rho applies only when onset_model='liability_dependent'")
    if case_encoding == "pin" and onset_model != "threshold_crossing":
        warnings.warn(
            f"case_encoding='pin' with onset_model={onset_model!r} pins each "
            "case at T(onset), but under this onset model onset is not "
            "deterministic given liability, so the pin records information the "
            "generating process does not contain (use 'interval' or "
            "'lifetime')", stacklevel=2)
    return onset_model, case_encoding, onset_rho


def _onset_times(liab, pop_prev, mid_point, slope, onset_model, lifetime_t, rng,
                 onset_rho=0.0):
    """Per-person onset age; ``inf`` means never affected in this lifetime."""
    n = liab.shape[0]
    onset = np.full(n, np.inf)
    if onset_model == "threshold_crossing":
        aoo = convert_liability_to_aoo(liab, pop_prev=pop_prev,
                                       mid_point=mid_point, slope=slope)
        finite = np.isfinite(aoo)
        onset[finite] = np.maximum(aoo[finite], 0.0)
        return onset
    # Lifetime case if l > T. Among those cases, onset is drawn from the CIP:
    # independently of l when onset_rho = 0 (``stochastic``), or with a
    # Gaussian copula of strength onset_rho toward the crossing quantile
    # (``liability_dependent``). Pinning at T(onset) is then *not* the true
    # liability unless onset_rho = 1.
    lifetime_case = liab > lifetime_t
    if not np.any(lifetime_case):
        return onset
    u = rng.random(int(lifetime_case.sum()))
    rho = 0.0 if onset_model == "stochastic" else float(onset_rho)
    if rho == 0.0:
        cir = np.clip(u * pop_prev, 1e-12, pop_prev * (1.0 - 1e-12))
    else:
        l_case = liab[lifetime_case]
        q_dep = np.clip(norm_cdf(-l_case) / pop_prev, 1e-12, 1.0 - 1e-12)   # Phi(-x) == 1-Phi(x), tail-safe
        z_dep = norm_ppf(q_dep)
        z_ind = norm_ppf(np.clip(u, 1e-12, 1.0 - 1e-12))
        z = rho * z_dep + np.sqrt(max(0.0, 1.0 - rho * rho)) * z_ind
        cir = np.clip(norm_cdf(z), 1e-12, 1.0 - 1e-12) * pop_prev
    onset[lifetime_case] = _convert_cir_to_age(
        cir, pop_prev=pop_prev, mid_point=mid_point, slope=slope)
    return onset


def _stable_factor(cov):
    """Return a reproducible lower-triangular covariance factor.

    Cholesky avoids the arbitrary signs/bases of SVD. For a numerically
    singular but PSD matrix, lift its spectrum by the first successful tiny
    increment (1e-12 through 1e-4 of scale) and retry. Materially indefinite
    matrices and failed factorisation raise. The lift is negligible relative
    to simulation error and preserves seeded cross-platform draws.
    """
    cov = np.asarray(cov, dtype=float)
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        pass
    evals = np.linalg.eigvalsh(cov)
    scale = max(float(np.trace(cov)) / cov.shape[0], 1.0)
    # eigvalsh returns eigenvalues a rounding step below zero for a singular
    # covariance. A materially negative eigenvalue is not that case.
    if evals.min() < -1e-8 * scale:
        raise np.linalg.LinAlgError(
            "covariance is not positive-semidefinite")
    base = max(0.0, -float(evals.min()))
    eye = np.eye(cov.shape[0])
    for step in (1e-12, 1e-10, 1e-8, 1e-6, 1e-4):
        try:
            return np.linalg.cholesky(cov + (base + step * scale) * eye)
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError(
        "covariance could not be factored even after lifting its spectrum")


def simulate_under_LTM_single(fam_vec: Sequence[str] | None = ("m", "f", "s1", "mgm",
                                                              "mgf", "pgm", "pgf"),
                              add_ind: bool = True, h2: float = 0.5,
                              n_sim: int = 1000, pop_prev: float = 0.1,
                              use_age: bool = False, mid_point: float = 60.0,
                              slope: float = 1.0 / 8.0, seed: int | None = None,
                              onset_model: str | None = None,
                              case_encoding: str | None = None,
                              onset_resolution: float | None = 1.0,
                              onset_rho: float | None = None) -> Simulation:
    """Simulate single-trait role families and their observed bounds.

    ``fam_vec`` supplies the family roles. Keep ``add_ind=True`` to include
    the proband and its genetic liability. ``n_sim`` counts families.
    ``h2`` and ``pop_prev`` are the generating heritability and prevalence,
    and ``seed`` follows NumPy's `default_rng`. With ``use_age=False``, all
    members use classic LT-FH bounds. With ages, current ages are
    generation-consistent and ``onset_model`` can be ``"threshold_crossing"``
    (the default), ``"stochastic"`` or ``"liability_dependent"`` (Gaussian copula
    strength ``onset_rho``).

    ``case_encoding`` selects onset pins, age-specific intervals or lifetime
    intervals. ``onset_resolution`` is the register's recording grid (one year
    by default, or exact onset with ``None``). Under threshold crossing, a
    finite grid maps the age bin to a two-sided liability interval even for
    ``"pin"``; one-sided interval cases retain their conservative lower edge,
    the end of the recorded bin, under every onset model. The age-zero bin is
    upper-open. ``use_age`` requires a finite ``mid_point`` and a finite,
    positive ``slope``. The returned `Simulation` retains true
    liabilities, onset, status and families for validation.
    """
    reject_masked(n_sim, context="n_sim")
    onset_resolution = _validate_onset_resolution(onset_resolution)
    onset_model, case_encoding, onset_rho = _resolve_age_options(
        use_age, onset_model, case_encoding, onset_rho)
    if use_age:
        _validate_age_curve(mid_point, slope)
        mid_point, slope = float(mid_point), float(slope)
    cov_obj = construct_covmat_single(fam_vec=fam_vec,
                                      add_ind=add_ind, h2=h2)
    roles = cov_obj.roles
    if "g" not in roles or "o" not in roles:
        raise ValueError("simulation requires add_ind=True (needs g and o)")
    d = len(roles)
    rng = np.random.default_rng(seed)
    liab = rng.standard_normal((n_sim, d)) @ _stable_factor(cov_obj.matrix).T

    t = float(liability_threshold(pop_prev))
    non_g = [r for r in roles if r != "g"]

    if use_age:
        prevalence = float(pop_prev)
        ages = _draw_ages(non_g, n_sim, rng)
        onset = {
            r: _onset_times(liab[:, roles.index(r)], pop_prev, mid_point, slope,
                            onset_model, t, rng,
                            onset_rho=0.0 if onset_rho is None else onset_rho)
            for r in non_g
        }
        status = {r: onset[r] <= ages[r] for r in non_g}
        control_thr = {r: -norm_ppf(_logistic_cir(ages[r], prevalence, mid_point, slope))
                       for r in non_g}
    else:
        ages = onset = None
        status = {r: liab[:, roles.index(r)] > t for r in non_g}
        # Classic LT-FH bounds, vectorised once per role (the same builder
        # simulate_under_LTM_multi uses).
        plain_bounds = {r: prevalence_thresholds(status[r], pop_prev)
                        for r in non_g}

    families = []
    for i in range(n_sim):
        members = []
        for r in non_g:
            is_case = bool(status[r][i])
            if not use_age:
                lower = float(plain_bounds[r][0][i])
                upper = float(plain_bounds[r][1][i])
            elif is_case:
                aoo = float(onset[r][i])
                if case_encoding == "lifetime":
                    lower, upper = t, np.inf
                elif onset_model == "threshold_crossing" or case_encoding == "interval":
                    # The interval's lower edge is the end of the recorded age
                    # bin under every onset model: onset is recorded on the
                    # same grid. An observed case has a finite onset at or
                    # before their current age; the guard covers only a
                    # hand-built onset array.
                    lower, upper = _threshold_crossing_case_bounds(
                        aoo if np.isfinite(aoo) else 0.0, ages[r][i],
                        onset_resolution, case_encoding, prevalence, mid_point,
                        slope)
                else:
                    # A pin under a non-crossing onset model is the deliberate
                    # misspecification these models exist to measure.
                    aoo_r = (0.0 if not np.isfinite(aoo)
                             else _record_onset(aoo, onset_resolution))
                    thr = float(-norm_ppf(_logistic_cir(np.float64(aoo_r), prevalence, mid_point, slope)))
                    lower, upper = thr, thr
            else:
                lower, upper = -np.inf, float(control_thr[r][i])
            members.append(Member(role=r, lower=lower, upper=upper,
                                   pid=f"fam_{i}_{r}"))
        families.append(Family(fam_id=f"fam_{i}", members=members))

    return Simulation(roles=roles, covmat=cov_obj.matrix, liabilities=liab,
                      status=status, families=families, pop_prev=pop_prev,
                      ages=ages, onset=onset, onset_model=onset_model,
                      case_encoding=case_encoding, onset_rho=onset_rho)


# Population-register simulation (use I / use III input, with known truth)

def _phensim():
    """phensim (the ``[sim]`` extra), which draws pedigrees and Mendelian values."""
    try:
        import phensim
    except ImportError as exc:
        raise ImportError(
            "simulate_pedigree and method='mendelian' need phensim "
            '(the [sim] extra): pip install -e ".[fast,sim]"') from exc
    return phensim


def simulate_pedigree(rng: np.random.Generator, n_founder_pairs: int = 150,
                      gens: int = 3,
                      remarry: float = 0.10) -> tuple[list, list, list]:
    """Simulate trio columns ``(ids, father, mother)`` with phensim.

    Builds up to ``gens`` descendant generations below ``n_founder_pairs`` unrelated
    founder couples. With probability ``remarry`` per couple, the father
    has another child with a new founder partner.
    Pairs who share a recorded parent are excluded. More distant relatives,
    including first cousins, may mate. The register liability draw uses the
    resulting inbreeding. ``rng`` supplies the random stream and the ``[sim]``
    extra supplies phensim.
    """
    return _phensim().simulate_pedigree(n_founder_pairs, gens, remarry, seed=rng)


def pedigree_birth_times(ids: Sequence, father: Sequence, mother: Sequence, *,
                         base_birth_year: float = 1920.0,
                         generation_years: float = 30.0) -> np.ndarray:
    """Assign generation-coherent calendar birth times to a pedigree.

    ``ids``, ``father`` and ``mother`` are aligned pedigree columns.
    Co-parents are placed in the same generation (a union-find over couples) and
    every child at least one generation later than its recorded parents --
    exactly one unless a mating skips generations, as with an uncle and his
    niece, where the uncle moves down to his partner's generation -- so birth
    times are ``base_birth_year + generation_years * generation``. Both calendar
    arguments must be finite and ``generation_years`` must be positive. Use this to
    obtain the ``birth_time`` column `ltpred.pipeline.estimate_liabilities`
    needs for ``use="prediction"`` calendar-time censoring when the pedigree
    itself carries no dates. (`phensim.pedigree_birth_times` gives the same
    years on simulated pedigrees but refuses generation-skipping matings, so
    this permissive placement for real pedigrees stays here.)

    Warns if there are non-null parent references but none match ``ids``.
    Raises ``ValueError`` on invalid parent records or a generational cycle,
    including a parent and child constrained to the same co-parent generation.
    Unlike `simulate_pedigree`, this consumes no randomness and is deterministic
    for a given pedigree."""
    reject_masked(base_birth_year, context="base_birth_year")
    reject_masked(generation_years, context="generation_years")
    if not np.isfinite(base_birth_year):
        raise ValueError("base_birth_year must be finite")
    if not np.isfinite(generation_years) or generation_years <= 0:
        raise ValueError("generation_years must be finite and positive")
    ids, _, sire, dam, children, (unresolved, _) = _parent_links(ids, father, mother)
    if unresolved and not any(children):
        warnings.warn(
            f"None of {unresolved} parent links matched ids. All individuals are "
            "founders. Check parent ID types and missing values.", UserWarning, stacklevel=2)
    n = len(ids)
    representative = list(range(n))

    def find(i):
        """Union-find root of ``i``, halving the path."""
        while representative[i] != i:
            representative[i] = representative[representative[i]]
            i = representative[i]
        return i

    def union(i, j):
        """Merge the co-parent classes of ``i`` and ``j``."""
        left, right = find(i), find(j)
        if left != right:
            representative[right] = left

    for fa, mo in zip(sire, dam):
        if fa != -1 and mo != -1:
            union(fa, mo)

    component = np.array([find(i) for i in range(n)], dtype=np.intp)
    members = {root: [] for root in set(component.tolist())}
    for i, root in enumerate(component):
        members[root].append(i)
    children = {root: set() for root in members}
    indegree = {root: 0 for root in members}
    for child, (fa, mo) in enumerate(zip(sire, dam)):
        child_root = int(component[child])
        for parent in (fa, mo):
            if parent == -1:
                continue
            parent_root = int(component[parent])
            if child_root == parent_root:
                raise ValueError("pedigree contains a generational cycle: a parent "
                                 "and child cannot share a co-parent generation")
            if child_root not in children[parent_root]:
                children[parent_root].add(child_root)
                indegree[child_root] += 1

    frontier = [root for root, count in indegree.items() if count == 0]
    generation = {root: 0 for root in frontier}
    visited = 0
    while frontier:
        root = frontier.pop()
        visited += 1
        for child_root in children[root]:
            generation[child_root] = max(
                generation.get(child_root, 0), generation[root] + 1)
            indegree[child_root] -= 1
            if indegree[child_root] == 0:
                frontier.append(child_root)
    if visited != len(members):
        raise ValueError("pedigree contains a generational cycle")
    return np.array([
        base_birth_year + generation_years * generation[int(root)]
        for root in component
    ])


@dataclass
class RegisterSimulation:
    """Output of `simulate_register_liabilities`.

    ``ids``/``father``/``mother``/``status``/``age``/``birth_time`` are the
    columns `ltpred.pipeline.estimate_liabilities` consumes, aligned by
    position. ``onset`` is the age at diagnosis (``inf`` if never affected);
    ``genetic`` is the **true** standardised additive genetic liability and
    ``residual_var`` the matching residual variance, so an estimate can be scored
    against the truth rather than only against itself."""
    ids: list
    father: list
    mother: list
    status: np.ndarray
    age: np.ndarray
    onset: np.ndarray
    birth_time: np.ndarray
    genetic: np.ndarray
    residual_var: np.ndarray


def simulate_register_liabilities(rng: np.random.Generator, ids: Sequence,
                                  father: Sequence, mother: Sequence, *,
                                  h2: float, cip_ages: ArrayLike,
                                  cip_values: ArrayLike,
                                  eval_age: float,
                                  method: str = "dense") -> RegisterSimulation:
    """Simulate one coherent pedigree liability field and register records.

    With ``rng``, draw ``G ~ N(0, h2 A)`` once for the population plus independent
    residuals, then standardise genetic and full liabilities by each person's
    raw full-liability SD. Shared relatives therefore have one status and one
    genetic value across all probands. Supply aligned ``ids``, ``father`` and
    ``mother`` pedigree columns.

    Onset is the supplied CIP's threshold crossing; observed status is onset
    by finite, nonnegative ``eval_age`` and age is onset for cases, ``eval_age``
    otherwise. ``cip_ages`` must be finite, nonnegative and strictly increasing.
    The aligned ``cip_values`` must lie in [0, 1), start at zero and strictly
    increase so the curve can be inverted by interpolation. Onsets below
    ``1e-9`` years are recorded at that floor.
    ``method="dense"`` factors dense A; ``"mendelian"`` uses phensim's exact
    linear-storage recursion. They agree in distribution, not draw-for-draw.
    Returns register columns, true genetic values and residual variances.
    """
    # Reuse scoring's curve checks without imposing a simulation clipping floor.
    cip_ages, cip_values, _ = _validate_cip_curve(
        cip_ages, cip_values, min_cip=np.nextafter(0.0, 1.0))
    if cip_values.size < 2 or np.any(np.diff(cip_values) <= 0.0):
        raise ValueError("cip_values must have at least two strictly increasing "
                         "entries to be invertible by interpolation")
    if cip_values[0] != 0.0:
        raise ValueError(
            "cip_values must start at 0, a zero-incidence anchor: inverting a "
            "curve that starts at a positive value records every earlier onset "
            "at the first age, where scoring treats it as an exact onset")
    eval_age = float(eval_age)
    if not np.isfinite(eval_age) or eval_age < 0.0:
        raise ValueError("eval_age must be finite and nonnegative")
    if not (0.0 < h2 <= 1.0):
        raise ValueError("h2 must be in (0, 1]")
    if method not in ("dense", "mendelian"):
        raise ValueError("method must be 'dense' or 'mendelian'")
    birth_time = pedigree_birth_times(ids, father, mother)
    n = len(ids)
    if method == "dense":
        _, A_full = kinship_from_pedigree(ids, father, mother)
        raw_genetic = rng.standard_normal(n) @ _stable_factor(h2 * A_full).T
        diagonal = np.diag(A_full)
    elif method == "mendelian":
        innovations = rng.standard_normal(n)
        # ltpred's parser (its missing-id set, pandas NA included, and id
        # checks) resolves the parents; phensim draws on the clean columns
        people, _, sire, dam, _, _ = _parent_links(ids, father, mother)
        raw_genetic, diagonal = _phensim().mendelian_draw(
            people, [people[s] if s != -1 else None for s in sire],
            [people[d] if d != -1 else None for d in dam], innovations=innovations)
        raw_genetic *= np.sqrt(h2)
    residual = rng.standard_normal(n) * np.sqrt(1.0 - h2)
    scale = np.sqrt(h2 * diagonal + (1.0 - h2))
    genetic = raw_genetic / scale
    liability = (raw_genetic + residual) / scale
    residual_var = (1.0 - h2) / scale ** 2

    onset = np.full(n, np.inf)
    need = norm_cdf(-liability)   # Phi(-x) == 1-Phi(x), tail-safe
    event = need <= cip_values[-1]
    # Tiny positive floor avoids a zero-length follow-up event in the
    # Aalen-Johansen estimate for the rare extreme liability.
    onset[event] = np.maximum(
        np.interp(need[event], cip_values, cip_ages), 1e-9)
    status = onset <= eval_age
    age = np.where(status, onset, float(eval_age))
    return RegisterSimulation(
        ids=list(ids), father=list(father), mother=list(mother), status=status,
        age=age, onset=onset, birth_time=birth_time, genetic=genetic,
        residual_var=residual_var)


# Follow-up records for cumulative-incidence (step 2) estimation

@dataclass
class FollowupSimulation:
    """Output of `simulate_followup_records`.

    Pass ``age_entry``, ``age_exit`` and ``event`` to
    `ltpred.cip.aalen_johansen_cip`. Events are 0 for administrative
    censoring, 1 for diagnosis and 2 for death. For net diagnosis incidence
    with `ltpred.cip.kaplan_meier_cip`, pass ``event == 1`` only if treating
    deaths as independent censoring is appropriate. ``onset`` and
    ``death_age`` are the underlying latent times (``inf`` when the event never
    happens), kept so an estimate can be checked against the generating curve.
    ``n_dropped`` counts records removed because ``age_exit <= age_entry``."""
    age_entry: np.ndarray
    age_exit: np.ndarray
    event: np.ndarray
    onset: np.ndarray
    death_age: np.ndarray
    n_dropped: int


def simulate_followup_records(rng: np.random.Generator, n: int, *,
                              pop_prev: float, mid_point: float, slope: float,
                              mortality: bool = False,
                              gompertz_log_a: float = -9.0,
                              gompertz_b: float = 0.085,
                              birth_year_range: tuple[float, float] = (
                                  1900.0, 2000.0),
                              admin_end: float = 2015.0,
                              register_start_year: float | None = None
                              ) -> FollowupSimulation:
    """Simulate follow-up records from a logistic incidence curve.

    Draw ``n`` people using ``rng``. Birth years are uniform on the finite,
    ordered ``birth_year_range``, which may specify a single year.
    Follow-up starts at birth or ``register_start_year``, whichever comes later.
    With ``register_start_year=None``, entry is at birth. ``admin_end`` is the
    calendar end of follow-up. Supply finite calendar years.
    Lifetime cases draw onset from the logistic curve defined by lifetime
    probability ``pop_prev``, age ``mid_point`` and positive ``slope``.
    ``mortality=True`` adds independent Gompertz death as a competing event.
    ``gompertz_log_a`` is the log hazard at birth and ``gompertz_b`` is its
    age slope. A zero slope gives constant hazard. With a negative slope,
    draws beyond the limiting cumulative hazard have infinite death age.
    Events use 0=censored, 1=diagnosis, 2=death. Records without positive
    follow-up are dropped and counted in ``n_dropped``.
    """
    pop_prev = float(_validate_pop_prev(pop_prev))
    _validate_age_curve(mid_point, slope)
    mid_point, slope = float(mid_point), float(slope)
    reject_masked(admin_end, context="admin_end")
    reject_masked(register_start_year, context="register_start_year")
    reject_masked(birth_year_range, context="birth_year_range")
    if not np.isfinite(admin_end):
        raise ValueError("admin_end must be finite")
    if register_start_year is not None and not np.isfinite(register_start_year):
        raise ValueError("register_start_year must be finite or None")
    birth_year_range = np.asarray(birth_year_range, dtype=float)
    if (birth_year_range.shape != (2,) or not np.all(np.isfinite(birth_year_range))
            or birth_year_range[0] > birth_year_range[1]):
        raise ValueError("birth_year_range must hold two finite years in ascending order")
    if mortality and not (np.isfinite(gompertz_log_a) and np.isfinite(gompertz_b)):
        raise ValueError("gompertz_log_a and gompertz_b must be finite")
    birth_year = rng.uniform(birth_year_range[0], birth_year_range[1], n)
    entry_age = np.zeros(n)
    if register_start_year is not None:
        entry_age = np.maximum(0.0, register_start_year - birth_year)

    u = rng.uniform(size=n)
    is_case = u < pop_prev
    onset = np.full(n, np.inf)
    v = rng.uniform(size=int(is_case.sum()))
    onset[is_case] = mid_point + np.log(v / (1 - v)) / slope
    onset = np.maximum(onset, 0.0)

    if mortality:
        w = rng.uniform(size=n)
        waiting = -np.log(w) / np.exp(gompertz_log_a)
        if gompertz_b == 0.0:
            death_age = waiting
        elif gompertz_b > 0.0:
            death_age = np.log1p(gompertz_b * waiting) / gompertz_b
        else:
            scaled = gompertz_b * waiting
            death_age = np.full_like(waiting, -np.inf)
            np.log1p(scaled, out=death_age, where=scaled > -1.0)
            death_age /= gompertz_b
    else:
        death_age = np.full(n, np.inf)

    admin = np.maximum(entry_age, admin_end - birth_year)
    exit_age = np.minimum(np.minimum(onset, death_age), admin)
    event = np.zeros(n, dtype=int)
    event[(onset <= exit_age) & np.isfinite(onset)] = 1
    event[(death_age <= exit_age) & (onset > death_age)] = 2
    ok = exit_age > entry_age
    return FollowupSimulation(
        age_entry=entry_age[ok], age_exit=exit_age[ok], event=event[ok],
        onset=onset[ok], death_age=death_age[ok],
        n_dropped=int(n - int(ok.sum())))


# Multi-trait families under the liability-threshold model

_MULTI_ROLES = ("o", "m", "f", "s1", "s2")
_MULTI_FATHER = ("f", None, None, "f", "f")
_MULTI_MOTHER = ("m", None, None, "m", "m")


@dataclass
class MultiTraitSimulation:
    """Output of `simulate_under_LTM_multi`.

    ``liabilities`` is ``(n_families, d, n_traits)`` with ``roles`` ordering the
    ``d`` people; ``status`` is the ``(n_families * d, n_traits)`` person-major
    boolean case matrix the bounds were built from; ``families`` is the list to
    pass to `ltpred.pairwise_multi.fit_pairwise_multi`. ``phen_names`` and
    ``pop_prev`` give each trait's name and prevalence; ``covmat`` is the
    ``(n_traits * d, n_traits * d)`` generating covariance, trait-major (row
    ``p * d + j`` is person ``j``, trait ``p``). ``truth`` echoes the
    generating variance parameters, so a fit can be scored against them."""
    roles: list
    phen_names: tuple
    liabilities: np.ndarray
    status: np.ndarray
    families: list
    pop_prev: np.ndarray
    covmat: np.ndarray
    truth: dict


def simulate_under_LTM_multi(n_families: int = 1000, *,
                             seed: int | None = None,
                             roles: Sequence[str] = _MULTI_ROLES,
                             father: Sequence = _MULTI_FATHER,
                             mother: Sequence = _MULTI_MOTHER,
                             h2: ArrayLike = (0.35, 0.40), rg: float = 0.50,
                             sib_shared: ArrayLike = (
                                 (0.15, 0.075), (0.075, 0.15)),
                             couple_shared: ArrayLike = (
                                 (0.10, 0.02), (0.02, 0.10)),
                             residual_re: float = -0.35,
                             pop_prev: ArrayLike = (0.10, 0.20),
                             phen_names: Sequence[str] = ("trait_1", "trait_2")
                             ) -> MultiTraitSimulation:
    """Simulate independent two-trait families under A/C/M/E components.

    Draw ``n_families`` using NumPy's `default_rng` with ``seed``. The
    trait-major covariance is ``kron(G,A) + kron(S,C) + kron(T,M) +
    kron(E,I)`` from the supplied genetic, sibship, couple and residual
    parameters. Threshold liabilities at the two ``pop_prev`` prevalences in
    the order of ``phen_names`` and retain the generating truth. ``roles`` must
    align to ``father`` and ``mother``, and
    the pedigree must imply the additive relationships the role grammar gives
    the fitters, so list every parent as a member.
    ``h2`` lies in (0, 1], ``rg`` and ``residual_re`` in [-1, 1], the shared
    matrices are symmetric PSD, and ``h2 + diag(sib_shared + couple_shared)``
    may not exceed one, so every residual variance is non-negative.
    If either is zero, the residual correlation is undefined and recorded
    as NaN. Supply two distinct strings in ``phen_names``.
    """
    for name, value in (("h2", h2), ("pop_prev", pop_prev), ("rg", rg),
                        ("residual_re", residual_re), ("sib_shared", sib_shared),
                        ("couple_shared", couple_shared)):
        reject_masked(value, context=name)
    roles = list(roles)
    d = len(roles)
    h2 = np.asarray(h2, dtype=float)
    n_traits = h2.size
    if h2.shape != (2,):
        raise ValueError(
            f"simulate_under_LTM_multi simulates two traits; h2 must have shape (2,), got {h2.shape}")
    phen_names = phenotype_names(phen_names, n_traits)
    pop_prev = np.array(pop_prev, dtype=float, copy=True)
    if pop_prev.shape != (n_traits,):
        raise ValueError(
            f"pop_prev must have one prevalence per trait ({n_traits}); got "
            f"shape {pop_prev.shape}")
    if not np.all(np.isfinite(h2) & (h2 > 0.0) & (h2 <= 1.0)):
        raise ValueError(f"h2 must lie in (0, 1] for every trait; got {h2.tolist()}")
    if not np.all(np.isfinite(pop_prev) & (pop_prev > 0.0) & (pop_prev < 1.0)):
        raise ValueError(f"pop_prev must lie in (0, 1); got {pop_prev.tolist()}")
    for name, value in (("rg", rg), ("residual_re", residual_re)):
        if isinstance(value, (bool, np.bool_)) or not -1.0 <= float(value) <= 1.0:
            raise ValueError(f"{name} is a correlation and must lie in [-1, 1]; got {value!r}")
    _, a = kinship_from_pedigree(roles, father, mother)
    # The fitters read additive relationships from the role names. A pedigree
    # implying others would generate data the fitted model cannot describe:
    # siblings of an unlisted couple are unrelated founders here.
    grammar = _component_matrix(roles, "A")
    disagree = np.argwhere(a != grammar)
    if disagree.size:
        i, j = disagree[0]
        raise ValueError(
            f"roles {roles[i]!r} and {roles[j]!r} have additive relationship "
            f"{grammar[i, j]:g} in the role grammar the fitters use but "
            f"{a[i, j]:g} in the father/mother pedigree. List every parent as "
            "a member (an unlisted parent is an unknown founder) and drop the "
            "parents' observations before fitting if they are unobserved.")
    c = np.asarray(_component_matrix(roles, "C"), dtype=float)
    m = np.asarray(_component_matrix(roles, "M"), dtype=float)

    g = rg * np.sqrt(np.outer(h2, h2))
    np.fill_diagonal(g, h2)
    s = np.asarray(sib_shared, dtype=float)
    t = np.asarray(couple_shared, dtype=float)
    for name, mat in (("sib_shared", s), ("couple_shared", t)):
        if mat.shape != (n_traits, n_traits):
            raise ValueError(
                f"{name} must be ({n_traits}, {n_traits}); got {mat.shape}")
        if not np.all(np.isfinite(mat)) or not np.allclose(mat, mat.T, rtol=0.0, atol=1e-12):
            raise ValueError(f"{name} must be a finite symmetric matrix")
        if np.min(np.linalg.eigvalsh(mat)) < -1e-12:
            raise ValueError(f"{name} must be positive semi-definite")
    residual = 1.0 - np.diag(g + s + t)
    if np.any(residual < -1e-12):
        # A negative residual variance makes the covariance NaN: the trait's
        # liabilities, statuses and bounds would all be silently invalid.
        raise ValueError(
            "h2 + sib_shared + couple_shared must not exceed 1 for any trait; "
            f"residual variances {residual.tolist()}")
    e = np.diag(np.maximum(residual, 0.0))
    e[0, 1] = e[1, 0] = residual_re * np.sqrt(e[0, 0] * e[1, 1])
    sigma = (np.kron(g, a) + np.kron(s, c) + np.kron(t, m)
             + np.kron(e, np.eye(d)))

    rng = np.random.default_rng(seed)
    latent = rng.standard_normal((n_families, n_traits * d))
    latent = latent @ _stable_factor(sigma).T
    # Covariance coordinates are trait-major; family rows are people.
    latent = latent.reshape(n_families, n_traits, d).transpose(0, 2, 1)
    person = latent.reshape(-1, n_traits)
    status = person > -norm_ppf(pop_prev)
    bounds = [prevalence_thresholds(status[:, p], pop_prev=float(pop_prev[p]))
              for p in range(n_traits)]
    lower = np.column_stack([lo for lo, hi in bounds])
    upper = np.column_stack([hi for lo, hi in bounds])
    families = families_from_columns(
        fam_id=np.repeat(np.arange(n_families), d),
        role=np.tile(roles, n_families), lower=lower, upper=upper,
        pid=np.arange(d * n_families))
    return MultiTraitSimulation(
        roles=roles, phen_names=tuple(phen_names), liabilities=latent,
        status=status, families=families, pop_prev=pop_prev, covmat=sigma,
        truth={"h2": h2.copy(), "rg": float(rg), "sib_shared": s.copy(),
               "couple_shared": t.copy(),
               "residual_re": float(residual_re) if np.all(e.diagonal() > 0) else np.nan,
               "target_trait_corr": float(g[0, 1] + s[0, 1] + t[0, 1]
                                          + e[0, 1])})
