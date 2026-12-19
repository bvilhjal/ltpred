"""Observed/liability heritability and probit variance transformations.

The Lee factor converts observed case/control heritability to liability scale
using population prevalence ``K`` and, for ascertained studies, sample case
fraction ``P``. The inverse transformation divides by the same factor.

For SNP effect ``beta`` and allele frequency ``f``, probit residual-scale
variance is ``q = 2 f (1-f) beta^2``; its single-predictor fraction of total
latent variance is ``q/(1+q)``. GWAS z-based variance subtracts one unit of
null noise by default.
"""
from __future__ import annotations

import numpy as np
from scipy.special import erfcx

from numpy.typing import ArrayLike

from ._mathfun import norm_ppf
from ._validation import reject_masked

__all__ = ["observed_to_liability_h2", "liability_to_observed_h2",
           "probit_liability_r2", "liability_r2_from_z"]


def _master_factor(pop_prev, prop_cases):
    """Return Lee's per-trait variance factor, using P = K in a random sample."""
    reject_masked(pop_prev, context="pop_prev")
    pop_prev = np.asarray(pop_prev, dtype=float)
    if np.any(~np.isfinite(pop_prev) | (pop_prev <= 0) | (pop_prev >= 1)):
        raise ValueError("pop_prev must be finite and lie in (0, 1)")
    if prop_cases is None:
        prop_cases = pop_prev
    else:
        reject_masked(prop_cases, context="prop_cases")
        prop_cases = np.asarray(prop_cases, dtype=float)
        if np.any(~np.isfinite(prop_cases) | (prop_cases <= 0) | (prop_cases >= 1)):
            raise ValueError("prop_cases must be finite and lie in (0, 1)")
    # For p = min(K, 1-K) and t = |Phi^-1(K)|, p/phi(t) is a normal tail
    # ratio. The scaled erfc evaluates it without squaring a tiny density.
    p = np.minimum(pop_prev, 1.0 - pop_prev)
    t = -norm_ppf(p)
    ratio = (1.0 - p) * np.sqrt(np.pi / 2.0) * erfcx(t / np.sqrt(2.0))
    return ratio**2 / (prop_cases * (1.0 - prop_cases))


def observed_to_liability_h2(obs_h2: ArrayLike, pop_prev: ArrayLike,
                             prop_cases: ArrayLike | None = None) -> np.ndarray | np.floating:
    """Observed-scale h² -> liability scale (Lee et al. 2011).

    Multiplies ``obs_h2`` by ``K(1-K)/z²`` with ``z = phi(Phi^-1(1-K))``.
    When the sample case fraction is supplied, also multiply by the
    ascertainment factor ``K(1-K)/(P(1-P))``.
    ``pop_prev`` is the population prevalence ``K`` and ``prop_cases``
    the sample case fraction ``P`` (``None`` for an unascertained sample, which
    drops the ascertainment factor); both must be finite and lie in (0, 1), or
    ``ValueError`` is raised. Vectorised over the inputs.
    """
    reject_masked(obs_h2, context="obs_h2")
    return np.asarray(obs_h2, dtype=float) * _master_factor(pop_prev, prop_cases)


def liability_to_observed_h2(liab_h2: ArrayLike, pop_prev: ArrayLike,
                             prop_cases: ArrayLike | None = None) -> np.ndarray | np.floating:
    """Liability-scale h² -> observed scale (Lee et al. 2011).

    The inverse of `observed_to_liability_h2`: divides ``liab_h2`` by the same
    factor, with ``pop_prev`` (``K``) and ``prop_cases`` (``P``, or ``None``)
    under the same rules.
    """
    reject_masked(liab_h2, context="liab_h2")
    return np.asarray(liab_h2, dtype=float) / _master_factor(
        pop_prev, prop_cases)


def probit_liability_r2(beta: ArrayLike, maf: ArrayLike, *,
                        fraction: bool = False) -> np.ndarray | np.floating:
    """Return probit residual-scale variance ``2 f (1-f) beta²`` for a SNP.

    ``beta`` is the per-allele probit coefficient and ``maf`` is the allele
    frequency ``f`` in [0, 1].
    With ``fraction=True``, return the single-predictor fraction ``q/(1+q)``.
    Sum residual-scale variances across independent SNPs before applying that
    nonlinear transformation, not the fractions themselves.
    """
    if not isinstance(fraction, (bool, np.bool_)):
        raise TypeError("fraction must be bool")
    reject_masked(beta, context="beta")
    reject_masked(maf, context="maf")
    beta = np.asarray(beta, dtype=float)
    maf = np.asarray(maf, dtype=float)
    if np.any(~np.isfinite(maf) | (maf < 0.0) | (maf > 1.0)):
        raise ValueError("maf must be finite and lie in [0, 1] (allele frequency; 2f(1-f) is symmetric)")
    r2 = 2.0 * maf * (1.0 - maf) * beta * beta
    if fraction:
        r2 = r2 / (1.0 + r2)
    return r2


def liability_r2_from_z(z: ArrayLike, n: ArrayLike, pop_prev: ArrayLike,
                        prop_cases: ArrayLike | None = None, *,
                        subtract_null: bool = True) -> np.ndarray | np.floating:
    """Estimate small-effect liability variance from GWAS z statistics.

    Returns ``((z² - 1) / n) * c`` by default, where ``c`` is the same Lee
    factor used by `observed_to_liability_h2`; ``subtract_null=False`` omits
    the unit null term. Supply population prevalence ``pop_prev`` and, for an
    ascertained sample, the sample case fraction ``prop_cases``.
    Estimates can be negative per SNP and assume a
    calibrated null. Sum only independent or LD-pruned signals, or use an
    LD-aware aggregate. ``n`` must be finite and positive; a NaN ``z`` returns
    NaN for that SNP.
    """
    reject_masked(z, context="z")
    reject_masked(n, context="n")
    z = np.asarray(z, dtype=float)
    n = np.asarray(n, dtype=float)
    if np.any(np.isinf(z)):
        raise ValueError("z must be finite (NaN marks a missing SNP and propagates)")
    if np.any(~np.isfinite(n) | (n <= 0)):
        raise ValueError("n must be finite and positive")
    if not isinstance(subtract_null, (bool, np.bool_)):
        raise TypeError("subtract_null must be bool")
    signal = z * z - (1.0 if subtract_null else 0.0)
    return signal / n * _master_factor(pop_prev, prop_cases)
