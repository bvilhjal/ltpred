"""Joint binary-trait covariance fitting by pairwise composite likelihood.

The trait-major model is ``Sigma = G ⊗ A + S ⊗ C + T ⊗ M + E ⊗ I`` with PSD
components and unit total variance per trait. Jointly observed coordinate pairs
are tabulated by trait pair and kernel row, then fitted with analytic scores
under component and correlation constraints. A projected-score check certifies
stationarity.

Family-cluster sandwiches and delta methods provide h2/rg/re/rp SEs at
identifiable interior fits; all are withheld at a covariance boundary.
Missingness must preserve pair distributions. Thresholds and weights are fixed.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import quad
from scipy.linalg import null_space
from scipy.optimize import minimize
from scipy.special import ndtr

from ._validation import phenotype_names
from .estimate import (_assert_nonempty_families, _check_unique_roles,
                       _group_by_structure, _validate_multitrait_bounds)
from .fit import (_component_matrix, _assert_common_thresholds,
                  _assert_nonoverlapping_pids, _assert_population_case_rate,
                  _member_bounds, _validate_population_sampling,
                  _validate_weights, _validate_eps,
                  _validate_optimizer_controls, _normalized_weights)
from .pairwise import _cluster_sandwich, _refine_fit

__all__ = ["MultiTraitPairwiseResult", "fit_pairwise_multi"]


def _correlation(cov, variance_tol=1e-8):
    """``cov_ab / sqrt(cov_aa cov_bb)``, NaN where either variance is at most ``variance_tol``.

    Clipped to ``[-1, 1]`` to remove solver roundoff."""
    sd = np.sqrt(np.maximum(np.diag(cov), 0))
    active = np.diag(cov) > variance_tol
    denom = np.outer(sd, sd)
    out = np.full_like(cov, np.nan)
    np.divide(cov, denom, out=out, where=np.outer(active, active))
    # Only solver roundoff: a zero-variance component remains undefined.
    return np.clip(out, -1., 1.)


@dataclass
class MultiTraitPairwiseResult:
    """Joint A/C/M/E matrices and sampling diagnostics.

    ``parameter_covariance`` follows ``parameter_order``; ``se`` contains
    delta-method h2/rg/re/rp SEs. ``at_boundary`` uses ``boundary_tolerance``
    on the component eigenvalues and the residual eigenvalue floor.
    ``inference_status`` records whether sampling covariance is available.
    ``phen_names`` gives trait order. ``n_families`` counts input families,
    ``n_pairs`` counts informative observed pairs and ``n_iter`` counts solver
    iterations. ``re`` standardises residual E and ``rp`` sums all components.
    Zero-variance component correlations are NaN. ``composite_loglik`` is a
    pairwise composite likelihood.
    """
    components: dict[str, np.ndarray]
    parameter_order: tuple
    parameter_covariance: np.ndarray
    se: dict[str, np.ndarray]
    phen_names: list[str]
    at_boundary: bool
    inference_status: str
    composite_loglik: float
    n_families: int
    n_pairs: int
    n_iter: int
    boundary_tolerance: float

    @property
    def h2(self):
        """Per-trait liability-scale heritability, ``diag(G)``."""
        return np.diag(self.components["A"]).copy()

    @property
    def genetic_cov(self):
        """Additive genetic trait covariance ``G``."""
        return self.components["A"]

    @property
    def env_cov(self):
        """Within-person residual trait covariance ``E`` (excludes ``C``/``M``)."""
        return self.components["E"]

    @property
    def correlations(self):
        """Each component matrix standardised to a correlation (NaN for negligible variance)."""
        return {name: _correlation(cov, self.boundary_tolerance) for name, cov in self.components.items()}

    @property
    def rg(self):
        """Genetic correlation matrix, ``G`` standardised."""
        return _correlation(self.genetic_cov, self.boundary_tolerance)

    @property
    def re(self):
        """Residual environmental correlation matrix, ``E`` standardised."""
        return _correlation(self.env_cov, self.boundary_tolerance)

    @property
    def rp(self):
        """Within-person liability correlation: the sum of all component matrices."""
        return sum(self.components.values())


def _bivariate_probabilities(t1, t2, rho):
    """Four binary cells and two rho derivatives, with unequal thresholds.

    Cell order is both cases, first only, second only, neither. Plackett
    integration from independence (``p11 = K1 K2 + I(0, asin rho)``, and so on,
    with ``I`` the integral of ``phi2(t1, t2; sin u) cos u``) is fast away from
    cancellation. If a cell falls below ``1e-8``, all cells are recomputed as
    positive integrals from the Frechet endpoints ``rho = -1`` (concordant) and
    ``rho = +1`` (discordant). The angle transform removes the density's
    square-root singularity. Derivatives are ``+-phi2(t1, t2; rho)`` and its
    ``rho`` derivative; requires ``-1 < rho < 1``.
    """
    if not np.all(np.isfinite([t1, t2, rho])) or not -1 < rho < 1:
        raise ValueError("pair probabilities need finite thresholds and -1 < rho < 1")
    k1, k2 = float(ndtr(-t1)), float(ndtr(-t2))
    c1, c2 = float(ndtr(t1)), float(ndtr(t2))
    angle = math.asin(rho)

    def integrand(theta):
        """``phi2(t1, t2; r) dr / d theta`` with ``r = sin(theta)``."""
        r = math.sin(theta)
        exponent = ((t1 + t2)**2 / (4 * (1 + r))
                    + (t1 - t2)**2 / (4 * (1 - r)))
        return math.exp(-exponent) / (2 * math.pi)

    extra = quad(integrand, 0., angle, epsabs=0., epsrel=2e-11)[0] if rho else 0.
    prob = np.array([k1*k2 + extra, k1*c2 - extra,
                     c1*k2 - extra, c1*c2 + extra])
    if np.min(prob) < 1e-8:
        # Stable marginal differences, including thresholds deep in either tail.
        d12 = k1-k2 if k1 <= .5 else c2-c1
        base11 = k1-c2 if k1 <= .5 else k2-c1
        concordant = quad(integrand, -math.pi/2, angle, epsabs=0., epsrel=2e-11)[0]
        discordant = quad(integrand, angle, math.pi/2, epsabs=0., epsrel=2e-11)[0]
        prob = np.array([max(base11, 0.) + concordant,
                         max(d12, 0.) + discordant,
                         max(-d12, 0.) + discordant,
                         max(-base11, 0.) + concordant])
    if np.any(prob <= 0) or not np.all(np.isfinite(prob)):
        raise FloatingPointError("binary pair probability underflow; thresholds/correlation too extreme")
    one_minus = 1 - rho*rho
    density = integrand(angle) / math.sqrt(one_minus)
    first = density * np.array([1., -1., -1., 1.])
    log_derivative = (rho / one_minus
                      + ((1 + rho*rho)*t1*t2 - rho*(t1*t1 + t2*t2)) / one_minus**2)
    return prob, first, first * log_derivative


def _covariance_basis(components, p):
    """Affine map ``x -> (Comp_c)_c`` for the components plus ``E``.

    Returns ``(order, offset, basis)`` with ``matrices = offset + basis @ x``:
    ``order`` lists ``(component, a, b)`` for each free entry, ``offset`` puts
    ``I`` in ``E``, and each diagonal parameter also enters ``E_aa`` with sign -1."""
    order = tuple((c, i, j) for c in components for i in range(p) for j in range(i, p))
    order += tuple(("E", i, j) for i in range(p) for j in range(i+1, p))
    basis = np.zeros((len(components)+1, p, p, len(order)))
    offset = np.zeros(basis.shape[:-1])
    offset[-1] = np.eye(p)
    for t, (c, i, j) in enumerate(order):
        ci = len(components) if c == "E" else components.index(c)
        basis[ci, i, j, t] = basis[ci, j, i, t] = 1.
        if i == j:
            basis[-1, i, i, t] = -1.
    return order, offset, basis


def _prepare_multi_pairs(families, components, p, order, weights, member_bounds):
    """Aggregate pair counts from pre-stacked, role-sorted member bounds.

    ``member_bounds`` is `_member_bounds`'s ``(lo, hi, roles, fam_index)``
    output — stacked family-major with members sorted by role within each
    family, so each structure group's rows are one fancy index and the
    case/observed masks are vectorised. ``thresholds[a]`` is the last observed
    member's value in (structure group, family, role) order; L1 holds them
    equal to ``rtol=1e-6``."""
    lo_all, hi_all, _roles, fam_index = member_bounds
    patterns, counts, groups, thresholds = [], [], [], np.full(p, np.nan)
    lookup = {}
    n_pairs = 0
    for _key, indices in _group_by_structure(families):
        roles = sorted(m.role for m in families[indices[0]].members)
        k = len(roles)
        kernels = {c: _component_matrix(roles, c) for c in components}
        kernels["E"] = np.eye(k)
        indices = np.asarray(indices, dtype=int)
        starts = np.searchsorted(fam_index, indices, side="left")
        rows = (starts[:, None] + np.arange(k)).ravel()
        lo = lo_all[rows].reshape(len(indices), k, p)
        hi = hi_all[rows].reshape(len(indices), k, p)
        case = np.isfinite(lo)
        observed = case | np.isfinite(hi)
        cases = case.transpose(0, 2, 1).reshape(len(indices), p * k)
        observed = observed.transpose(0, 2, 1).reshape(len(indices), p * k)
        for a in range(p):
            where = np.argwhere(observed[:, a*k:(a+1)*k])
            if len(where):
                slot, i = where[-1]
                thresholds[a] = lo[slot, i, a] if case[slot, i, a] else hi[slot, i, a]
        pairs = []
        for u in range(p*k):
            a, i = divmod(u, k)
            for v in range(u+1, p*k):
                b, j = divmod(v, k)
                keep = observed[:, u] & observed[:, v]
                if not np.any(keep):
                    continue
                row = tuple(float(kernels[c][i, j]) if (a, b) == (pa, pb) else 0.
                            for c, pa, pb in order)
                if not any(row):
                    continue
                key = (a, b, row)
                if key not in lookup:
                    lookup[key] = len(patterns)
                    patterns.append(key)
                    counts.append(np.zeros(4))
                pi = lookup[key]
                cells = 2*(~cases[keep, u]).astype(int) + (~cases[keep, v])
                counts[pi] += np.bincount(cells, weights=weights[indices[keep]], minlength=4)
                pairs.append((u, v, pi))
                n_pairs += int(keep.sum())
        groups.append((indices, cases, observed, pairs))
    design = np.asarray([r for _, _, r in patterns]).reshape(-1, len(order))
    if len(design) < len(order) or np.linalg.matrix_rank(design) < len(order):
        raise ValueError("joint covariance components not identified from observed pairs: rank-deficient design")
    pair_thresholds = np.array([(thresholds[a], thresholds[b]) for a, b, _ in patterns])
    return design, np.asarray(counts), pair_thresholds, groups, n_pairs


#: Cross-call memo for `_probability_limits`. The bisection is a deterministic
#: function of ``(t1, t2, eps)``, but it costs a 32-step bisection per sign per
#: distinct threshold pair (up to three adaptive quads a step) — 22% of a
#: multi-trait fit — and `bootstrap_fit` repays it B+1 times on inputs that never change
#: between resamples of one cohort. Keyed by eps, then by the float pair.
_PROBABILITY_LIMITS_MEMO = {}


def _probability_limits(thresholds, eps):
    """Locate safe trial-step continuation points without flooring any cell.

    Unequal thresholds make discordant cells exponentially small near |rho|=1.
    Leave a large floating-point margin for optimization; the returned fit is
    always re-evaluated with the unextended probability and score.
    """
    memo = _PROBABILITY_LIMITS_MEMO.setdefault(float(eps), {})
    for t1, t2 in thresholds:
        key = (float(t1), float(t2))
        if key in memo:
            continue
        limits = []
        for sign in (-1., 1.):
            lo, hi = 0., 1-eps
            for _ in range(32):
                value = hi if _ == 0 else (lo+hi)/2
                try:
                    safe = np.min(_bivariate_probabilities(t1, t2, sign*value)[0]) >= 1e-100
                except FloatingPointError:
                    safe = False
                if safe:
                    lo = value
                    if _ == 0:
                        break
                else:
                    hi = value
            limits.append(sign*lo)
        memo[key] = limits
    return np.asarray([memo[(float(t1), float(t2))] for t1, t2 in thresholds])


def _multi_criterion(values, thresholds, design, counts, rho_limits=None):
    """Negative composite log likelihood, gradient, sensitivity and cell scores.

    As `ltpred.pairwise._criterion` with per-row thresholds. With ``rho_limits``,
    a ``rho`` outside the limits is clipped and the loss extended by a C1
    quadratic with curvature ``max(|curvature|, 1)``; use none at the final fit."""
    value = 0.
    gradient = np.zeros(len(values))
    hessian = np.zeros((len(values), len(values)))
    cell_scores = []
    for pi, (row, cells, (t1, t2)) in enumerate(zip(design, counts, thresholds)):
        raw_rho = float(row @ values)
        rho = raw_rho if rho_limits is None else float(np.clip(raw_rho, *rho_limits[pi]))
        prob, first, second = _bivariate_probabilities(t1, t2, rho)
        score = first / prob
        loss = -float(cells @ np.log(prob))
        slope = -float(cells @ score)
        curvature = float(cells @ (score*score - second/prob))
        if raw_rho != rho:
            # SLSQP can evaluate infeasible trial points even with linear
            # constraints. A C1 quadratic extension supplies a finite restoring
            # score there; final estimates are checked and evaluated unextended.
            excess = raw_rho-rho
            curvature = max(abs(curvature), 1.)
            loss += slope*excess + .5*curvature*excess**2
            slope += curvature*excess
        value += loss
        gradient += slope * row
        hessian += curvature * np.outer(row, row)
        cell_scores.append(score[:, None] * row)
    return value, gradient, hessian, np.asarray(cell_scores)


def _derived_se(matrices, basis, covariance, ai):
    """Delta-method SEs ``sqrt(g' V g)`` of ``h2``, ``rg``, ``re`` and ``rp``.

    ``g`` is the gradient in ``x`` of each derived entry; all NaN if ``V`` is not
    finite (withheld)."""
    p = matrices.shape[1]
    if not np.all(np.isfinite(covariance)):
        return {name: np.full(shape, np.nan) for name, shape in
                (("h2", (p,)), ("rg", (p, p)), ("re", (p, p)), ("rp", (p, p)))}
    def propagate(derivative):
        """``sqrt(g' V g)`` over the trailing parameter axis."""
        return np.sqrt(np.maximum(np.einsum('...i,ij,...j->...', derivative,
                                            covariance, derivative), 0.))

    def corr_gradient(ci):
        """Gradient of ``M_ab / sqrt(M_aa M_bb)`` for component ``ci``."""
        matrix, deriv = matrices[ci], basis[ci]
        diagonal = np.diag(matrix)
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = np.sqrt(np.outer(diagonal, diagonal))
            corr = matrix / denom
            grad = deriv / denom[:, :, None]
            for i in range(p):
                for j in range(p):
                    grad[i, j] -= .5*corr[i, j]*(deriv[i, i]/diagonal[i]
                                                + deriv[j, j]/diagonal[j])
        return grad

    return dict(h2=propagate(basis[ai, np.arange(p), np.arange(p)]),
                rg=propagate(corr_gradient(ai)), re=propagate(corr_gradient(-1)),
                rp=propagate(basis.sum(axis=0)))


def fit_pairwise_multi(families: Sequence, *, components: Sequence[str] = ("A",),
                       sampling: str | None = None, weights: ArrayLike | None = None,
                       phen_names: Sequence[str] | None = None, eps: float = 1e-6,
                       maxiter: int = 300, tol: float = 1e-10) -> MultiTraitPairwiseResult:
    """Fit joint heritabilities and genetic/residual trait correlations.

    Each member in ``families`` needs one lower and upper bound per trait,
    with a common threshold per trait. Uninformative traits contribute no
    pairs. ``components`` contains A and optional C/M. Component matrices are
    PSD with unit total variance and residual eigenvalues at least ``eps``.
    ``phen_names`` labels the traits.

    Families must be independent and non-overlapping. Use
    ``sampling="population"`` for a population sample or ``sampling="ipw"``
    with strictly positive family ``weights``. Omitting ``sampling`` warns
    and assumes population sampling, as in `fit_pairwise`.
    ``maxiter`` and ``tol`` control SLSQP and stationarity checks. Interior fits
    return family-cluster/delta-method SEs; any covariance boundary withholds
    them. Composite likelihood does not support ordinary likelihood-ratio tests.
    """
    components = tuple(components)
    if ("A" not in components or any(c not in ("A", "C", "M") for c in components)
            or len(set(components)) != len(components)):
        raise ValueError("components must contain A and optionally C/M, without duplicates")
    eps = _validate_eps(eps)
    maxiter, tol = _validate_optimizer_controls(maxiter, tol)
    families = list(families)
    if not families:
        raise ValueError("fit_pairwise_multi needs at least one family")
    _assert_nonempty_families(families)
    _check_unique_roles(families, check_pids=False)
    _assert_nonoverlapping_pids(families, "fit_pairwise_multi")
    p = np.asarray(families[0].members[0].lower).size
    if p < 2:
        raise ValueError("fit_pairwise_multi needs at least 2 traits")
    _validate_multitrait_bounds(families, p)
    # Stack the member bounds once for both threshold guards and the pair
    # aggregation (three separate O(members x traits) scans otherwise).
    member_bounds = _member_bounds(families, p)
    _assert_common_thresholds(families, p, context="fit_pairwise_multi",
                              member_bounds=member_bounds)
    names = phenotype_names(phen_names, p)
    # After the common-threshold check a finite lower bound marks a case and a
    # finite upper bound a control. A trait with only one of the two has no
    # discordant pairs: its correlations run to the boundary, where the pair
    # probabilities underflow, instead of being estimated.
    lo_all, hi_all = member_bounds[0], member_bounds[1]
    for i, name in enumerate(names):
        n_case = int(np.count_nonzero(np.isfinite(lo_all[:, i])))
        n_control = int(np.count_nonzero(np.isfinite(hi_all[:, i]) & ~np.isfinite(lo_all[:, i])))
        if n_case == 0 or n_control == 0:
            raise ValueError(
                f"fit_pairwise_multi: trait {name!r} is not identified: it has "
                f"{n_case} affected and {n_control} unaffected informative "
                "members, and both are needed to estimate its heritability and "
                "correlations")
    weights = _validate_weights(weights, len(families), "fit_pairwise_multi")
    _validate_population_sampling(sampling, "fit_pairwise_multi", weights=weights)
    w = _normalized_weights(weights)
    if w is None:
        w = np.ones(len(families))
    _assert_population_case_rate(families, p, context="fit_pairwise_multi",
                                 weights=None if weights is None else w,
                                 member_bounds=member_bounds)
    order, offset, basis = _covariance_basis(components, p)
    design, counts, thresholds, groups, n_pairs = _prepare_multi_pairs(
        families, components, p, order, w, member_bounds)
    probability_limits = _probability_limits(thresholds, eps)
    n, d = len(families), len(order)
    def matrices(x):
        """Component matrices (requested, then ``E``) at ``x``."""
        return offset + np.einsum('cpqt,t->cpq', basis, x)

    def cone(x):
        """Eigenvalues of every component (``E`` shifted by ``-eps``); feasible when >= 0."""
        values = np.linalg.eigvalsh(matrices(x))
        values[-1] -= eps
        return values.ravel()

    def cone_jac(x):
        """Eigenvalue derivatives ``v_k' B_t v_k`` of `cone`."""
        _, vectors = np.linalg.eigh(matrices(x))
        return np.einsum('cik,cijt,cjk->ckt', vectors, basis, vectors).reshape(-1, d)

    initial = np.array([.5/len(components) if i == j else 0. for _, i, j in order])
    _, initial_score, initial_hessian, _ = _multi_criterion(initial, thresholds, design, counts)
    # SLSQP stops on absolute objective changes, and its first step follows
    # the gradient. Per-family scaling let a sparse trait's score fall below
    # the tolerance at the start value. As in `ltpred.pairwise._fit_simplex`,
    # scale by local likelihood sensitivity and give each parameter a step
    # proportionate to its curvature; the floor keeps the transform finite.
    scale = max(np.linalg.norm(initial_score, ord=np.inf),
                np.linalg.norm(initial_hessian, ord=np.inf))
    if not np.isfinite(scale) or scale <= 0:
        raise RuntimeError("joint pairwise optimization failed: likelihood sensitivity is numerically zero or non-finite")
    step = 1/np.sqrt(np.maximum(np.abs(np.diag(initial_hessian))/scale, np.finfo(float).eps))
    step_design = design*step
    constraints = [dict(type="ineq", fun=lambda z: cone(z*step), jac=lambda z: cone_jac(z*step)*step),
                   dict(type="ineq", fun=lambda z: np.r_[1-eps-step_design@z, 1-eps+step_design@z],
                        jac=lambda z: np.r_[-step_design, step_design])]
    def objective(z):
        """Scaled extended criterion and gradient in step coordinates ``z = x / step``."""
        value, gradient, _, _ = _multi_criterion(z*step, thresholds, design, counts, probability_limits)
        return value/scale, gradient*step/scale

    bounds = [((0. if i == j else -1+eps)/s, (1-eps)/s) for (_, i, j), s in zip(order, step)]
    fit = minimize(objective, initial/step, jac=True, method="SLSQP", constraints=constraints, bounds=bounds,
                   options=dict(maxiter=maxiter, ftol=tol))
    check_tol = max(1e-5, 10*math.sqrt(tol))
    step_tol = tol / step.max()**2

    def stationary(z, score):
        """Project the score step onto the feasible set, then check in covariance units."""
        target = z - score

        def projection(w):
            delta = w - target
            return .5 * float(delta @ delta), delta

        projected = minimize(projection, z, jac=True, method="SLSQP",
                             constraints=constraints, bounds=bounds,
                             options=dict(maxiter=maxiter, ftol=min(step_tol, 1e-12)))
        return (projected.success and np.all(np.isfinite(projected.x))
                and np.max(np.abs((projected.x - z) * step)) <= check_tol)

    # A nonzero raw score is normal on a cone face. Retry only when a
    # feasible score step remains, and charge it to the same iteration limit.
    if (fit.success and fit.nit < maxiter and np.max(np.abs(fit.jac * step)) > check_tol
            and not stationary(fit.x, fit.jac)):
        used = fit.nit
        tighter = min(step_tol, max(tol * tol, 64 * np.finfo(float).eps))
        fit = minimize(objective, fit.x, jac=True, method="SLSQP", constraints=constraints,
                       bounds=bounds, options=dict(maxiter=maxiter-used, ftol=tighter))
        fit.nit += used
    x = np.asarray(fit.x)*step
    # SLSQP meets constraints only to about its tolerance: at tol=1e-6 a
    # boundary fit ends near -1.7e-7, so an unscaled gate rejected valid fits.
    cone_slack = max(1e-8, 10*tol)
    if (not fit.success or x.shape != (d,) or not np.all(np.isfinite(x))
            or not np.isfinite(fit.fun) or np.min(cone(x)) < -cone_slack
            or np.max(np.abs(design@x)) > 1-eps+1e-8):
        raise RuntimeError(f"joint pairwise optimization failed or returned an invalid result: {fit.message}")
    if np.min(cone(x)[:-p]) < 0.0:
        # Clip the requested components' negative eigenvalues so the returned
        # matrices are PSD as documented. E's diagonal follows the components'
        # (unit total variance); the change is within ``cone_slack``.
        mats = matrices(x)
        for ci in range(len(components)):
            values, vectors = np.linalg.eigh(mats[ci])
            mats[ci] = (vectors * np.maximum(values, 0.0)) @ vectors.T
        x = np.array([mats[len(components) if c == "E" else components.index(c), i, j]
                      for c, i, j in order])
    mats = matrices(x)
    eigenvalues = np.linalg.eigvalsh(mats)
    max_correlation = np.max(np.abs(design @ x))
    margin = 8 * p * np.finfo(float).eps
    if eigenvalues[-1, 0] < eps or max_correlation > 1 - eps:
        # Moving toward x=0 scales A/C/M down, moves E toward identity,
        # and shrinks every fitted pair correlation by the same factor.
        x = x * ((1 - eps - margin) / max(1 - eigenvalues[-1, 0], max_correlation))
        mats = matrices(x)
        eigenvalues = np.linalg.eigvalsh(mats)
        max_correlation = np.max(np.abs(design @ x))
    if (eigenvalues[-1, 0] < eps or eigenvalues[:-1].min() < -margin
            or max_correlation > 1 - eps):
        raise RuntimeError("joint pairwise optimization failed to restore covariance feasibility")

    def tangent(y):
        # To move in either direction on a PSD face a perturbation must
        # annihilate its null vectors. Include any active correlation caps.
        vals, vectors = np.linalg.eigh(matrices(y))
        vals[-1] -= eps
        fixed = [design[np.abs(design @ y) >= 1 - eps - 1e-10]]
        for v, u, b in zip(vals, vectors, basis):
            if v[0] <= 1e-10:
                fixed.append(np.einsum("ijt,jk->ikt", b, u[:, v <= 1e-10]).reshape(-1, d))
        return null_space(np.concatenate(fixed))

    def clearance(y):
        vals = cone(y)
        return min(vals[:-p].min() + margin, vals[-p:].min(),
                   1 - eps - np.max(np.abs(design @ y)))

    try:
        x, terms, refinements = _refine_fit(
            x, lambda y: _multi_criterion(y, thresholds, design, counts),
            clearance, tangent, tol, maxiter - fit.nit)
        value, gradient, hessian, cell_scores = terms
        if refinements:
            fit.nit += refinements
            mats = matrices(x)
            eigenvalues = np.linalg.eigvalsh(mats)
    except (FloatingPointError, ZeroDivisionError) as exc:
        raise RuntimeError(
            "joint pairwise optimization ended at a correlation whose pair "
            f"probabilities underflow ({exc}); too few informative families "
            "for this model") from None
    # Check the final point again after feasibility repair and refinement.
    if not stationary(x / step, gradient * step / scale):
        raise RuntimeError("joint pairwise optimization failed its constrained score check")
    # An objective tolerance bounds squared parameter error locally. Use its
    # square root when deciding whether an eigenvalue is numerically interior.
    boundary_tol = max(1e-7, 10*math.sqrt(tol))
    boundary = bool(min(eigenvalues[:-1].min(), eigenvalues[-1, 0] - eps) <= boundary_tol)
    covariance, status = _cluster_sandwich(hessian, groups, cell_scores, w, boundary,
                                           design=design)
    if status != "interior_cluster_sandwich":
        warnings.warn("joint pairwise sampling SEs unavailable: " + status,
                      RuntimeWarning, stacklevel=2)
    se = _derived_se(mats, basis, covariance, components.index("A"))
    return MultiTraitPairwiseResult(
        components=dict(zip((*components, "E"), mats)), parameter_order=order,
        parameter_covariance=covariance, se=se, phen_names=names,
        at_boundary=boundary, inference_status=status, composite_loglik=-float(value),
        n_families=n, n_pairs=n_pairs, n_iter=int(fit.nit), boundary_tolerance=boundary_tol)
