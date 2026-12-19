"""Tetrachoric maximum-likelihood correlation for binary pairs.

Marginal case proportions set the thresholds. With those margins fixed, the
saturated 2x2 model gives a unique root ``p_both(rho) = a/n``, solved by
Brent's method on the angle scale of the Plackett integral. The
reported Wald SE comes from observed information conditional on the
thresholds. Pairwise estimates need not form a PSD matrix.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

from ._validation import validate_binary

__all__ = ["TetrachoricResult", "tetrachoric", "tetrachoric_table",
           "tetrachoric_matrix"]


@dataclass
class TetrachoricResult:
    """One tetrachoric estimate.

    ``rho`` the MLE; ``se`` the observed-information standard error,
    conditional on the estimated marginal thresholds and Wald-shaped, so it is
    optimistic near the ``|rho| -> 1`` boundary and in small samples;
    ``thresholds`` the two marginal thresholds; ``n`` the observed pair count
    (the raw table total, never inflated by the continuity correction);
    ``corrected`` whether the 0.5 continuity correction was applied to a
    zero cell."""
    rho: float
    se: float
    thresholds: tuple
    n: int
    corrected: bool


def _angle_density(theta, s, d):
    """Plackett density times sin(theta), stable at small angles."""
    return math.exp(-s / math.cos(theta / 2)**2
                    -d / math.sin(theta / 2)**2) / (2 * math.pi)


def _discordance(theta, s, d):
    """Smaller discordant cell at correlation cos(theta), zero at theta=0."""
    if not theta:
        return 0.
    # Near-equal margins give a narrow transition at theta ~ sqrt(d).
    # Cluster nodes near zero to resolve it even on a wide interval.
    if 0 < d < 1e-4 * theta**2:
        return quad(lambda u: 4 * theta * u**3 * _angle_density(theta * u**4, s, d),
                    0, 1, epsabs=0., epsrel=2e-12)[0]
    return quad(_angle_density, 0, theta, args=(s, d), epsabs=0., epsrel=2e-12)[0]


def _bvn_cdf(a, b, rho):
    """P(X < a, Y < b) for standard bivariate normal with correlation rho."""
    if a == -math.inf or b == -math.inf:
        return 0.
    if a == math.inf:
        return float(ndtr(b))
    if b == math.inf:
        return float(ndtr(a))
    s, d = (a + b)**2 / 8, (a - b)**2 / 8
    if rho >= 0:
        return float(ndtr(min(a, b))) - _discordance(math.acos(rho), s, d)
    return max(0., float(ndtr(a) - ndtr(-b))) + _discordance(math.acos(-rho), d, s)


def tetrachoric_table(a: float, b: float, c: float, d: float, *,
                      continuity_correction: bool = True) -> TetrachoricResult:
    """Tetrachoric MLE from a 2x2 table of counts.

    The table reads ``a`` = both cases, ``b`` = first case only, ``c`` =
    second case only, ``d`` = neither. Cell counts must be finite,
    nonnegative integers; fractional or non-finite counts are rejected. A
    zero cell adds 0.5 to all four counts by default. With
    ``continuity_correction=False`` a zero cell raises. Monomorphic margins
    (one variable all-one-level) are rejected before correction.
    ``se`` conditions on the fitted thresholds. If the estimate rounds to
    exactly ±1, the function warns and withholds the Wald SE (NaN).
    """
    a, b, c, d = float(a), float(b), float(c), float(d)
    if min(a, b, c, d) < 0:
        raise ValueError("cell counts must be nonnegative")
    # The finiteness gate precedes the integer gate: math.floor(inf) raises
    # OverflowError and math.floor(nan) a bare-messaged ValueError.
    if not all(math.isfinite(v) for v in (a, b, c, d)):
        raise ValueError("cell counts must be finite")
    # Counts are data, so fractional cells are rejected rather than fitted.
    # (Integral floats such as 5.0 pass: they are the same number.)
    if any(v != math.floor(v) for v in (a, b, c, d)):
        raise ValueError("cell counts must be nonnegative integers")
    n_raw = a + b + c + d
    if not math.isfinite(n_raw):
        raise ValueError("the table total must be finite")
    if n_raw == 0:
        raise ValueError("empty 2x2 table")
    # monomorphism is structural (no correlation information); it is checked
    # on the raw table -- the continuity correction must not mask it
    if min(a + b, a + c, b + d, c + d) == 0:
        raise ValueError("monomorphic variable: a tetrachoric correlation "
                         "needs both levels of both variables present")
    n_pairs = int(round(n_raw))
    corrected = False
    if min(a, b, c, d) == 0.0:
        if not continuity_correction:
            raise ValueError("zero cell in the 2x2 table (enable "
                             "continuity_correction or supply more data)")
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        corrected = True
    n = a + b + c + d
    # Use the smaller marginal tail, including when a phenotype is reversed.
    t1 = float(-ndtri((a+b)/n) if a+b <= c+d else ndtri((c+d)/n))
    t2 = float(-ndtri((a+c)/n) if a+c <= b+d else ndtri((b+d)/n))

    # Flip the second trait for negative association. The smaller discordant
    # cell grows from zero at theta=0 to its independent mass at pi/2. Solve
    # for the angle itself, since rho=cos(theta) can round to one.
    determinant = (a/n)*(d/n) - (b/n)*(c/n)
    sign = 1 if determinant >= 0 else -1
    target = (min(b, c) if sign > 0 else min(a, d)) / n
    s, delta = (t1 + sign*t2)**2 / 8, (t1 - sign*t2)**2 / 8

    def gap(theta):
        if theta == math.pi/2:
            return abs(determinant)
        return _discordance(theta, s, delta) - target

    angle = brentq(gap, 0., math.pi/2, xtol=1e-24, rtol=2e-14)
    rho = sign * math.cos(angle) if determinant else 0.

    # At the saturated MLE p_i = count_i/n. The second derivatives sum to
    # zero, leaving n^2 * phi2^2 * sum(1/count_i) as observed information.
    if abs(rho) == 1:
        warnings.warn("tetrachoric correlation rounds to ±1. Wald SE unavailable.",
                      RuntimeWarning, stacklevel=2)
        se = math.nan
    else:
        density = _angle_density(angle, s, delta) / math.sin(angle)
        se = 1 / (n * math.sqrt(1/a + 1/b + 1/c + 1/d) * density)
    return TetrachoricResult(rho=float(rho), se=float(se),
                             thresholds=(t1, t2), n=n_pairs, corrected=corrected)


def tetrachoric(x: ArrayLike, y: ArrayLike, *,
                continuity_correction: bool = True) -> TetrachoricResult:
    """Tetrachoric MLE between two binary arrays of equal length.

    ``x`` and ``y`` are 1-D boolean or 0/1 arrays (NaN or other codes raise),
    one entry per pair. They are tabulated with ``x`` as the first variable,
    so ``x``-only cases form cell ``b``, and fitted by `tetrachoric_table`,
    which sets the zero-cell handling (``continuity_correction``) and rejects a
    monomorphic array.
    """
    xb = validate_binary(x, name="x")
    yb = validate_binary(y, name="y")
    if xb.shape != yb.shape or xb.ndim != 1:
        raise ValueError("x and y must be 1-D arrays of equal length")
    if xb.size == 0:
        raise ValueError("need at least one pair")
    a = float(np.sum(xb & yb))
    b = float(np.sum(xb & ~yb))
    c = float(np.sum(~xb & yb))
    d = float(np.sum(~xb & ~yb))
    return tetrachoric_table(a, b, c, d,
                             continuity_correction=continuity_correction)


def tetrachoric_matrix(X: ArrayLike, *, continuity_correction: bool = True,
                       check_psd: bool = True) -> np.ndarray:
    """Return pairwise tetrachoric correlations among columns of binary ``X``.

    Each pair uses `tetrachoric_table` with the supplied ``continuity_correction``.
    Independent estimates need not be PSD.
    ``check_psd=True`` warns on a materially negative eigenvalue.
    """
    if not isinstance(check_psd, (bool, np.bool_)):
        raise TypeError("check_psd must be bool")
    Xb = validate_binary(X, name="X")
    if Xb.ndim != 2:
        raise ValueError("X must be a 2-D (pairs, variables) array")
    m = Xb.shape[1]
    R = np.eye(m)
    Xi = Xb.astype(np.float64)
    n_a = Xi.T @ Xi                      # both 1
    col = Xi.sum(0)[:, None]             # per-variable case count
    n_b = col - n_a                      # first-only
    n_c = n_b.T                          # second-only
    n_d = Xb.shape[0] - (n_a + n_b + n_c)
    for i in range(m):
        for j in range(i + 1, m):
            r = tetrachoric_table(n_a[i, j], n_b[i, j], n_c[i, j], n_d[i, j],
                                  continuity_correction=continuity_correction)
            R[i, j] = R[j, i] = r.rho
    if check_psd and m:
        min_eig = float(np.linalg.eigvalsh(R).min())
        if min_eig < -1e-8:
            warnings.warn(
                "pairwise tetrachoric estimates are not positive-semidefinite "
                f"(minimum eigenvalue {min_eig:.3g}); do not use this matrix as a "
                "covariance without a justified joint fit or projection",
                RuntimeWarning, stacklevel=2)
    return R
