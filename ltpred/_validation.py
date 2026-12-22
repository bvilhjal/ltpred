"""Shared validation helpers for public numerical APIs."""

from __future__ import annotations

import numpy as np


def reject_masked(*values, context="input"):
    """Raise when an input hides entries behind a NumPy mask.

    Array conversion keeps the value under a mask, so a masked diagnosis would
    silently become whatever bit it hides. Check once per call, before
    conversion; missing records need an explicit observation policy."""
    for value in values:
        if np.ma.is_masked(value):
            raise ValueError(
                f"{context} contains masked entries, and conversion would use "
                "the values hidden under the mask. Drop those records or give "
                "them an explicit observation (for example uninformative "
                "bounds), then pass plain arrays")


def phenotype_names(names, n_traits):
    """Own the labels in trait order, regardless of a Series' index."""
    if names is None:
        return [f"phenotype{i + 1}" for i in range(n_traits)]
    reject_masked(names, context="phen_names")
    if isinstance(names, str):
        raise ValueError("phen_names must contain one string per trait")
    labels = list(names)
    if len(labels) != n_traits:
        raise ValueError(f"phen_names has {len(labels)} names for {n_traits} traits")
    if any(not isinstance(name, str) for name in labels):
        raise ValueError("phen_names must contain one string per trait")
    if len(set(labels)) != n_traits:
        raise ValueError(f"phen_names contains duplicates {labels!r}")
    return labels


def validate_binary(values, *, name="values", ndim=None):
    """Return Boolean data after rejecting masked, missing, sentinel and non-binary codes."""
    reject_masked(values, context=name)
    array = np.asarray(values)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}-dimensional array")
    if array.dtype.kind == "b":
        return array
    if array.dtype.kind not in "iuf" or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only boolean or 0/1 values")
    if np.any((array != 0) & (array != 1)):
        raise ValueError(f"{name} must contain only boolean or 0/1 values")
    return array.astype(bool)


#: Values ``float()`` accepts that are not liabilities: a Boolean case-status
#: column passed as bounds would become pins at 0 and 1, strings would be
#: parsed, and complex numbers would lose their imaginary part.
_NON_REAL_KINDS = "bUSc"
_NON_REAL_SCALARS = (bool, np.bool_, str, bytes, complex, np.complexfloating)


def is_non_real(value):
    """Reject hidden bounds and flag Boolean, string or complex entries."""
    if isinstance(value, _NON_REAL_SCALARS):
        return True
    # NumPy would promote ``[1.5, True]`` to float, so inspect list elements.
    if isinstance(value, (list, tuple)):
        return any(is_non_real(v) for v in value)
    if not isinstance(value, np.ndarray):
        if not hasattr(value, "__array__"):
            return False
        value = np.asarray(value)
    elif isinstance(value, np.ma.MaskedArray):
        reject_masked(value, context="bounds")
    return (value.dtype.kind in _NON_REAL_KINDS
            or (value.dtype == object and any(is_non_real(v) for v in value.flat)))


def reject_non_real(*values, context="bounds"):
    """Raise `TypeError` when a value is Boolean, string or complex."""
    for value in values:
        if is_non_real(value):
            raise TypeError(
                f"{context} must be real-valued liability bounds; got a Boolean, "
                "string or complex value. Convert case status to thresholds "
                "first (age_thresholds, prevalence_thresholds)")


def validate_bounds(lower, upper, *, context="bounds"):
    """Validate liability truncation bounds without rejecting valid infinities.

    Infinite endpoints and finite point pins are valid. NaN endpoints,
    reversed intervals, and coincident *infinite* bounds are not: they can
    otherwise reach a fixed-coordinate mask or numerical kernel and silently
    change the statistical model.
    """
    lower = np.asarray(lower)
    upper = np.asarray(upper)
    if lower.shape != upper.shape:
        raise ValueError(
            f"{context}: lower and upper must have the same shape; got "
            f"{lower.shape} and {upper.shape}")
    if np.any(np.isnan(lower)) or np.any(np.isnan(upper)):
        raise ValueError(f"{context}: lower and upper must not contain NaN")
    reversed_bounds = upper < lower
    if np.any(reversed_bounds):
        locations = np.argwhere(reversed_bounds)
        if reversed_bounds.ndim == 1:
            locations = locations[:, 0].tolist()
        else:
            locations = [tuple(index) for index in locations.tolist()]
        raise ValueError(
            f"{context}: upper must be >= lower at every coordinate; reversed "
            f"bounds at indices {locations}")
    infinite_pin = (lower == upper) & ~np.isfinite(lower)
    if np.any(infinite_pin):
        raise ValueError(
            f"{context}: a point pin (lower == upper) must be finite; a "
            "coincident infinite bound is not an observation")


def validate_mixture_inputs(K_i, K_pop, *, expected_shape=None,
                            require_pair=False, lower=None, upper=None,
                            context="mixture inputs"):
    """Validate cumulative-incidence pairs for the PA censoring mixture.

    ``NaN``/``NaN`` marks unused coordinates. Supplied pairs must be finite
    with ``0 <= K_i <= K_pop < 1`` and positive ``K_pop``. With bounds, pairs
    are allowed only on unpinned controls with finite upper bounds and a lower
    bound below the lifetime threshold. ``require_pair`` demands at least one
    active coordinate. Returns normalised arrays; ``None`` means all NaN.
    """
    shape = None if expected_shape is None else tuple(expected_shape)

    def _coerce(value):
        if value is None:
            return np.full((), np.nan) if shape is None else np.full(shape, np.nan)
        reject_masked(value, context=context)
        array = np.asarray(value)
        if not np.issubdtype(array.dtype, np.floating) or array.dtype.itemsize > 8:
            try:
                array = np.asarray(value, dtype=float)
            except (TypeError, ValueError):
                raise TypeError(f"{context}: K_i and K_pop must be numeric") from None
        return array

    K_i = _coerce(K_i)
    K_pop = _coerce(K_pop)
    if K_i.shape != K_pop.shape:
        raise ValueError(
            f"{context}: K_i and K_pop must have the same shape; got "
            f"{K_i.shape} and {K_pop.shape}")
    if shape is not None and K_i.shape != shape:
        raise ValueError(
            f"{context}: K_i and K_pop must have shape {shape}; got {K_i.shape}")

    unused = np.isnan(K_i) & np.isnan(K_pop)
    supplied = ~unused
    if np.any(supplied & (~np.isfinite(K_i) | ~np.isfinite(K_pop))):
        raise ValueError(
            f"{context}: every supplied coordinate requires finite K_i and K_pop; "
            "use NaN/NaN where the mixture is unused")
    if np.any(supplied & ((K_i < 0.0) | (K_i > K_pop) |
                          (K_pop <= 0.0) | (K_pop >= 1.0))):
        raise ValueError(
            f"{context}: every supplied pair must satisfy "
            "0 <= K_i <= K_pop < 1 with K_pop > 0")
    if (lower is None) != (upper is None):
        raise ValueError(f"{context}: lower and upper must be given together")
    if lower is not None:
        lower = np.asarray(lower)
        upper = np.asarray(upper)
        if lower.shape != K_i.shape or upper.shape != K_i.shape:
            raise ValueError(
                f"{context}: lower and upper must have shape {K_i.shape}; got "
                f"{lower.shape} and {upper.shape}")
        if np.any(supplied & (lower == upper)):
            raise ValueError(
                f"{context}: K_i/K_pop on a pinned row (lower == upper) is not "
                "meaningful -- a pinned observation needs no censoring mixture; "
                "use NaN/NaN there")
        if np.any(supplied & (upper == np.inf)):
            raise ValueError(
                f"{context}: K_i/K_pop must be NaN/NaN on observed-case or "
                "unbounded rows (upper == +inf); the censoring mixture is only "
                "defined for controls with a finite upper bound")
        active = supplied & np.isfinite(upper)
        # A valid lifetime split is finite, so an ordinary control with
        # lower = -inf never needs a quantile for this check.
        bounded = active & (lower != -np.inf)
        if np.any(bounded):
            from ._mathfun import _mixture_splits, norm_ppf
            # A finite interval must have positive width under both the
            # public threshold and the quantile used in the PA kernel.
            p = K_pop[bounded].astype(np.float64, copy=False)
            split = np.minimum(-norm_ppf(p), _mixture_splits(p))
            if np.any(lower[bounded] >= split):
                raise ValueError(
                    f"{context}: every active censored-control row must satisfy "
                    "lower < Phi^-1(1 - K_pop)")
    else:
        active = supplied
    if require_pair and not np.any(active):
        raise ValueError(
            f"{context}: use_mixture=True requires at least one active "
            "censored-control K_i/K_pop pair")
    return K_i, K_pop
