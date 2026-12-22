"""Convert status, age and cumulative incidence into liability bounds.

Thresholds are computed tail-safely as ``T = -Phi^-1(K)``. Cases can be pinned
at their onset threshold or bounded below by it; controls lie below their
follow-up-age threshold. Uninformative rows use ``(-inf, inf)``. With
relatives these bounds support LT-FH/LT-FH++; without relatives, ADuLT.
Optional ``K_i``/``K_pop`` arrays feed the PA censoring mixture.

Every public helper whose result depends on ``pop_prev`` requires that value
explicitly. There is no disease-independent prevalence default: the ``0.05`` and
``0.10`` values in examples are properties of those examples, not package
constants.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from numpy.typing import ArrayLike

from ._mathfun import norm_cdf, norm_ppf
from ._validation import reject_masked, validate_binary

__all__ = ["convert_age_to_cir", "convert_age_to_thresh",
           "convert_liability_to_aoo", "prevalence_thresholds",
           "age_thresholds", "liability_threshold", "pa_thresholds",
           "thresholds_from_cip"]


def _validate_pop_prev(pop_prev):
    """Require prevalences in (0, 1) so liability thresholds are finite."""
    reject_masked(pop_prev, context="pop_prev")
    prev = np.asarray(pop_prev, dtype=float)
    if np.any(~np.isfinite(prev) | (prev <= 0.0) | (prev >= 1.0)):
        raise ValueError("pop_prev must lie in the open interval (0, 1); supply a fraction, not a percentage (0.05 for 5%)")
    return prev


def _validate_status(status):
    """Return a one-dimensional Boolean array from Boolean or exact 0/1 codes."""
    # Boolean coercion would turn missing codes such as -9 and NaN into cases.
    return validate_binary(status, name="status", ndim=1)


def liability_threshold(pop_prev: ArrayLike) -> np.ndarray | np.floating:
    """Return ``T = Phi^-1(1 - K)`` for each prevalence ``pop_prev`` in (0, 1)."""
    # -ppf(K), not ppf(1-K): the subtraction 1.0 - K discards the tail below
    # ~1e-16 and returns +inf for K <= 2**-54 (~5.6e-17), even though
    # _validate_pop_prev admits the whole open interval.
    # Phi^-1(1-K) = -Phi^-1(K) exactly.
    return -norm_ppf(_validate_pop_prev(pop_prev))


def _validate_age_curve(mid_point, slope):
    """Require a finite midpoint and a positive, finite logistic slope."""
    reject_masked(mid_point, context="mid_point")
    reject_masked(slope, context="slope")
    if isinstance(mid_point, (bool, np.bool_)) or not np.all(np.isfinite(mid_point)):
        raise ValueError("mid_point must be finite")
    slope = np.asarray(slope)
    if slope.dtype.kind == "b" or np.any(~np.isfinite(slope) | (slope <= 0)):
        raise ValueError("slope must be finite and positive")


def _logistic_cir(age, pop_prev, mid_point, slope):
    """Evaluate the logistic curve for prevalidated inputs."""
    return pop_prev * expit((age - mid_point) * slope)


def convert_age_to_cir(age: ArrayLike, pop_prev: ArrayLike,
                       mid_point: float = 60.0,
                       slope: float = 1.0 / 8.0) -> np.ndarray | np.floating:
    """Cumulative incidence rate at a given age (logistic curve).

    ``pop_prev * expit((age - mid_point) * slope)`` rises from zero toward
    ``pop_prev`` and reaches half its lifetime value at the finite ``mid_point``.
    The ``slope`` must be finite and positive.
    The standalone curve is vectorised over ``age`` and also evaluates before
    age zero.
    """
    _validate_age_curve(mid_point, slope)
    pop_prev = _validate_pop_prev(pop_prev)
    reject_masked(age, context="age")
    age = np.asarray(age, dtype=float)
    return _logistic_cir(age, pop_prev, mid_point, slope)


def _convert_cir_to_age(cir, pop_prev, mid_point=60.0, slope=1.0 / 8.0):
    """Invert `convert_age_to_cir`: the age at a cumulative incidence ``cir``.

    ``mid_point - log(pop_prev/cir - 1) / slope``, clamped at 0. Returns ``nan``
    where ``cir >= pop_prev`` (that incidence is never reached). Vectorised."""
    _validate_age_curve(mid_point, slope)
    pop_prev = _validate_pop_prev(pop_prev)
    cir = np.asarray(cir, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        age = mid_point - np.log(pop_prev / cir - 1.0) / slope
    age = np.where(cir >= pop_prev, np.nan, age)
    return np.maximum(age, 0.0)


def convert_age_to_thresh(age: ArrayLike, pop_prev: ArrayLike,
                          mid_point: float = 60.0,
                          slope: float = 1.0 / 8.0) -> np.ndarray | np.floating:
    """Liability threshold implied by an age (or age of onset).

    The threshold is ``Phi^-1(1 - cir(age))`` where ``cir`` is
    `convert_age_to_cir`, so a younger onset (lower incidence) gives a
    higher threshold, i.e. a more extreme liability. Vectorised over ``age``.
    ``pop_prev``, ``mid_point`` and ``slope`` define the curve in
    `convert_age_to_cir`, which also evaluates before age zero.
    Port of LTFHPlus::convert_age_to_thresh (the logistic branch; the
    truncated-normal ``dist="normal"`` alternative is not ported)."""
    cir = convert_age_to_cir(age, pop_prev=pop_prev, mid_point=mid_point,
                             slope=slope)
    return -norm_ppf(cir)          # -ppf(p) avoids the 1-p tail cancellation


def convert_liability_to_aoo(liability: ArrayLike, pop_prev: ArrayLike,
                             mid_point: float = 60.0,
                             slope: float = 1.0 / 8.0) -> np.ndarray | np.floating:
    """Age of onset implied by a case's true liability.

    Higher liability -> earlier onset: the logistic curve of
    `convert_age_to_cir` inverted at the incidence ``1 - Phi(liability)``.
    Supply ``pop_prev``, a finite ``mid_point`` and a positive finite ``slope``
    for that curve.
    Returns ``nan`` where ``1 - Phi(liability) >= pop_prev`` (the liability
    never reaches the lifetime threshold, a non-case) and 0 where the implied
    age would be negative. Vectorised. Port of
    LTFHPlus::convert_liability_to_aoo (the logistic branch; the
    truncated-normal ``dist="normal"`` alternative is not ported)."""
    reject_masked(liability, context="liability")
    liability = np.asarray(liability, dtype=float)
    cir = norm_cdf(-liability)   # Phi(-x) == 1 - Phi(x), without tail cancellation
    return _convert_cir_to_age(cir, pop_prev=pop_prev, mid_point=mid_point,
                               slope=slope)


def prevalence_thresholds(status: ArrayLike, pop_prev: ArrayLike
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Classic LT-FH bounds from binary status and a single prevalence.

    Cases get ``(T, inf)`` and controls ``(-inf, T)`` with ``T = Phi^-1(1 - K)``.
    ``status`` must be a one-dimensional Boolean or exact numeric 0/1 array;
    missing-value and other numeric codes are rejected, and ``pop_prev`` must
    be a scalar in (0, 1). Returns ``(lower, upper)`` arrays -- no age
    information, the special case ``LT-FH`` before ``++``."""
    status = _validate_status(status)
    t = float(liability_threshold(pop_prev))
    lower = np.where(status, t, -np.inf)
    upper = np.where(status, np.inf, t)
    return lower, upper


def _status_age_prevalence(status, age, pop_prev, mid_point, slope):
    """Aligned 1-D ``status`` and finite, nonnegative ``age`` (a scalar applies to
    everyone); a scalar or per-person ``pop_prev``. Broadcasting would
    otherwise turn a length mismatch or an ``(n, 1)`` column into a silently
    reshaped cohort."""
    status = _validate_status(status)
    reject_masked(age, context="age")
    age = np.asarray(age, dtype=float)
    if age.shape not in ((), status.shape):
        raise ValueError(
            f"age must be a scalar or match status in length; got shapes "
            f"{status.shape} and {age.shape}")
    if np.any(~np.isfinite(age) | (age < 0)):
        raise ValueError("age must contain only finite, nonnegative values")
    for name, value in (("pop_prev", pop_prev), ("mid_point", mid_point), ("slope", slope)):
        shape = np.shape(value)
        if shape not in ((), status.shape):
            raise ValueError(
                f"{name} must be a scalar or have one value per person; got shape "
                f"{shape} for {status.shape[0]} people")
    return status, age


def age_thresholds(status: ArrayLike, age: ArrayLike, pop_prev: ArrayLike,
                   mid_point: float = 60.0, slope: float = 1.0 / 8.0
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Return onset-pinned case bounds and age-censored control bounds.

    Supply one-dimensional binary ``status`` and finite, nonnegative ``age``
    at onset for cases and at last follow-up for controls. A scalar age applies
    to everyone. ``pop_prev`` is lifetime prevalence, either scalar or one value
    per person. ``mid_point`` and ``slope`` have the same shape options and set the curve as in
    `convert_age_to_cir`. For stratum-specific empirical curves, use
    `thresholds_from_cip`.
    """
    status, age = _status_age_prevalence(status, age, pop_prev, mid_point, slope)
    thr = convert_age_to_thresh(age, pop_prev=pop_prev,
                                mid_point=mid_point, slope=slope)
    thr = np.asarray(thr, dtype=float)
    lower = np.where(status, thr, -np.inf)
    # Both pinned cases and censored controls end at their age threshold.
    upper = np.broadcast_to(thr, lower.shape).copy()
    return lower, upper


def pa_thresholds(status: ArrayLike, age: ArrayLike, pop_prev: ArrayLike,
                  mid_point: float = 60.0, slope: float = 1.0 / 8.0
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return age-specific interval bounds and PA mixture inputs.

    Cases use ``[T(onset), inf)`` with NaN mixture values; controls use
    ``(-inf, T(follow-up))`` plus their current and lifetime incidence. With
    ``use_mixture=True``, the control's age-specific upper only flags
    censoring: PA splits at the lifetime threshold and does not apply age
    twice. Without the mixture, all supplied bounds apply directly.

    This is an age-dependent PA-FGRS-style variant, not base PA-FGRS. For the
    latter, use lifetime bounds from `prevalence_thresholds` and add control
    ``K_i``/``K_pop`` values. ``pop_prev`` may be a scalar or a per-person
    array, broadcasting with finite, nonnegative ``age`` and binary ``status``.
    ``mid_point`` and ``slope`` may also be scalar or one value per person.
    """
    status, age = _status_age_prevalence(status, age, pop_prev, mid_point, slope)
    # One logistic evaluation: thr is -Phi^-1(cir) by definition
    # (convert_age_to_thresh), so derive it from cir directly.
    cir = np.asarray(convert_age_to_cir(age, pop_prev=pop_prev, mid_point=mid_point,
                                        slope=slope), dtype=float)
    thr = np.asarray(-norm_ppf(cir), dtype=float)
    lower = np.where(status, thr, -np.inf)
    upper = np.where(status, np.inf, thr)
    K_i = np.where(status, np.nan, cir)
    K_pop = np.where(status, np.nan, np.asarray(pop_prev, dtype=float))
    return lower, upper, K_i, K_pop


def thresholds_from_cip(status: ArrayLike, age: ArrayLike, cip_ages: ArrayLike,
                        cip_values: ArrayLike, k_pop: float | None = None,
                        case_mode: str = "pin", min_cip: float = 1e-5
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build liability bounds and mixture inputs from an empirical CIP.

    Supply aligned 1-D binary ``status`` and finite, nonnegative ``age``.
    The strictly increasing ``cip_ages`` are finite and nonnegative.
    ``cip_values`` align with those ages, are nondecreasing and lie in [0, 1).
    CIP is linearly interpolated, with constant values beyond the grid, then
    clipped to ``[min_cip, k_pop]`` before conversion to a threshold.
    ``k_pop`` is the intended lifetime prevalence and defaults to the curve
    maximum. If an endpoint rounds above ``k_pop`` at the supplied curve's
    precision and both values agree at that precision, we use ``k_pop`` there.

    ``case_mode="pin"`` fixes cases at their onset threshold;
    ``"interval"`` bounds them below by it. Controls always use an upper bound
    at their follow-up age and receive ``K_i``/``K_pop`` (NaN for cases).
    Call once per population stratum. These encodings are not base PA-FGRS,
    whose cases use the lifetime threshold.
    """
    status = _validate_status(status)
    reject_masked(age, context="age")
    age = np.asarray(age, dtype=float)
    if status.ndim != 1 or age.ndim != 1 or status.shape != age.shape:
        raise ValueError("status and age must be one-dimensional arrays of equal length")
    if np.any(~np.isfinite(age) | (age < 0)):
        raise ValueError("age must contain only finite, nonnegative values")
    curve = _validate_cip_curve(cip_ages, cip_values, k_pop, min_cip)
    if case_mode not in ("pin", "interval"):
        raise ValueError("case_mode must be 'pin' or 'interval'")
    return _cip_bounds(status, age, curve, case_mode, min_cip)


def _validate_cip_curve(cip_ages, cip_values, k_pop=None, min_cip=1e-5):
    """Validate one CIP curve once; returns ``(cip_ages, cip_values, k_pop)``.

    Split from `thresholds_from_cip` so a caller scoring many people
    against one curve (the register driver) pays the O(curve) checks once."""
    reject_masked(cip_ages, cip_values, k_pop, context="CIP curve")
    cip_ages = np.asarray(cip_ages, dtype=float)
    cip_values = np.asarray(cip_values)
    source_dtype = cip_values.dtype
    cip_values = cip_values.astype(float, copy=False)
    if cip_ages.ndim != 1 or cip_values.ndim != 1 or cip_ages.size == 0:
        raise ValueError("cip_ages and cip_values must be non-empty one-dimensional arrays")
    if cip_ages.shape != cip_values.shape:
        raise ValueError("cip_ages and cip_values must have equal length")
    if np.any(~np.isfinite(cip_ages) | (cip_ages < 0)):
        raise ValueError("cip_ages must contain only finite, nonnegative values")
    if not np.all(np.isfinite(cip_values)):
        raise ValueError("cip_values must contain only finite values")
    if np.any(np.diff(cip_ages) <= 0):
        raise ValueError("cip_ages must be strictly increasing")
    if np.any(np.diff(cip_values) < 0):
        raise ValueError("cip_values must be non-decreasing (a cumulative incidence)")
    if np.any((cip_values < 0.0) | (cip_values >= 1.0)):
        raise ValueError("cip_values must lie in [0, 1)")
    if not np.isfinite(min_cip) or not 0.0 < min_cip < 1.0:
        raise ValueError("min_cip must lie in (0, 1)")
    cip_max = float(cip_values[-1])
    kpop = cip_max if k_pop is None else float(k_pop)
    if not np.isfinite(kpop) or not 0.0 < kpop < 1.0:
        raise ValueError("k_pop must lie in (0, 1)")
    if min_cip > kpop:
        raise ValueError("min_cip must not exceed k_pop")
    if kpop < cip_max:
        if (source_dtype.kind == "f" and source_dtype.itemsize < cip_values.itemsize
                and float(source_dtype.type(kpop)) == cip_max):
            cip_values = np.minimum(cip_values, kpop)
        else:
            raise ValueError(
                f"k_pop ({kpop}) is below max(cip_values) ({cip_max}); lifetime "
                "prevalence must be at least the largest cumulative incidence")
    return cip_ages, cip_values, kpop


def _cip_bounds(status, age, curve, case_mode="pin", min_cip=1e-5):
    """Bounds for validated ``status``/``age`` against a validated curve."""
    cip_ages, cip_values, kpop = curve
    cip = np.interp(age, cip_ages, cip_values)          # CIP at each person's age
    cip = np.clip(cip, min_cip, kpop)
    thr = -norm_ppf(cip)           # -ppf(p) avoids the 1-p tail cancellation
    lower = np.where(status, thr, -np.inf)
    if case_mode == "pin":
        upper = thr.copy()
    else:
        upper = np.where(status, np.inf, thr)
    K_i = np.where(status, np.nan, cip)
    K_pop = np.where(status, np.nan, kpop)
    return lower, upper, K_i, K_pop
