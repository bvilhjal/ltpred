"""Single-trait A/C/M fitting by binary-pair composite likelihood.

Jointly observed relative pairs are aggregated into weighted 2x2 tables keyed
by their covariance-kernel row. The fit uses a bracketed score root for a
single row and parameter, and SLSQP with analytic derivatives otherwise.
A family-cluster sandwich estimates sampling covariance at identifiable
interior optima; it is withheld at boundaries or with insufficient information.

The input and sampling contracts match `ltpred.fit`. Thresholds and weights
are fixed; the composite likelihood is not a full-family likelihood or a basis
for ordinary likelihood-ratio tests. See Algorithm L in ``docs/algorithm.md``.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import quad
from scipy.optimize import brentq, minimize
from scipy.special import ndtr

from .estimate import _assert_nonempty_families, _check_unique_roles, _group_by_structure
from .fit import (_validate_components, _component_matrix, _assert_common_thresholds,
                  _assert_nonoverlapping_pids, _assert_population_case_rate,
                  _member_bounds, _validate_population_sampling,
                  _validate_weights, _validate_eps,
                  _validate_optimizer_controls, _normalized_weights)

__all__ = ["PairwiseFitResult", "fit_pairwise"]


@dataclass
class PairwiseFitResult:
    """Component fractions, optimizer diagnostics and optional sandwich SEs.

    ``components`` gives the fitted fractions and ``residual`` is their
    unallocated remainder. ``n_families`` counts input families, ``n_pairs``
    counts informative observed pairs and ``n_iter`` counts solver iterations.
    ``covariance`` follows ``component_order`` and ``se`` is its diagonal SD.
    Both are NaN when ``at_boundary`` is true or clusters or information are
    insufficient. ``inference_status`` records why. ``composite_loglik`` is
    a pairwise composite likelihood.
    """

    components: dict[str, float]
    residual: float
    component_order: tuple[str, ...]
    covariance: np.ndarray
    se: dict[str, float]
    at_boundary: bool
    inference_status: str
    composite_loglik: float
    n_families: int
    n_pairs: int
    n_iter: int


def _pair_probabilities(threshold, rho):
    """Same-threshold probabilities and first two correlation derivatives.

    Cell order is both cases, first only, second only, neither. With
    ``I(a, b) = int_a^b exp(-t^2 / (1 + sin u)) / (2 pi) du`` (Plackett's
    identity with ``rho = sin u``, which removes the endpoint singularity),
    ``p11 = K^2 + I(0, asin rho)``, ``p00 = (1-K)^2 + I(0, asin rho)`` and
    ``p10 = p01 = I(asin rho, pi/2)``: discordant cells are integrated *from rho
    to one*, avoiding subtraction of nearly equal tails. Derivatives are
    ``+-phi2(t, t; rho)`` and its ``rho`` derivative. Requires ``0 <= rho < 1``;
    no probability flooring silently changes the likelihood.
    """
    if not np.isfinite(threshold) or not np.isfinite(rho) or not 0 <= rho < 1:
        raise ValueError("pair probabilities require a finite threshold and 0 <= rho < 1")
    threshold = float(threshold)
    rho = float(rho)
    case, control = float(ndtr(-threshold)), float(ndtr(threshold))
    if rho == 0:
        prob = np.array([case * case, case * control, case * control, control * control])
    else:
        angle = math.asin(rho)
        t2 = threshold * threshold

        def integrand(theta):
            """``phi2(t, t; rho) d rho / d theta`` with ``rho = sin(theta)``."""
            return math.exp(-t2 / (1 + math.sin(theta))) / (2 * math.pi)

        extra = quad(integrand, 0, angle, epsabs=0, epsrel=5e-12)[0]
        discordant = quad(integrand, angle, math.pi / 2, epsabs=0, epsrel=5e-12)[0]
        prob = np.array([case * case + extra, discordant, discordant,
                         control * control + extra])
    density = math.exp(-threshold * threshold / (1 + rho)) / (
        2 * math.pi * math.sqrt(1 - rho * rho))
    derivative = density * np.array([1., -1., -1., 1.])
    second = derivative * (rho / (1 - rho * rho) + threshold * threshold / (1 + rho) ** 2)
    if np.any(prob <= 0) or not np.all(np.isfinite(prob)):
        raise FloatingPointError("pair probabilities underflowed; the threshold is too extreme for this fitter")
    return prob, derivative, second


def _prepare_pairs(families, components, weights, member_bounds):
    """Algorithm L2: aggregate weighted 2x2 pair tables by kernel row.

    Returns ``(threshold, design rows, counts, groups, n_pairs)``; ``groups``
    keeps each role-set's Boolean case/observed masks and pair-to-row map for
    the family scores, and ``n_pairs`` counts unweighted observed pairs.
    The validated ``member_bounds`` are already role-sorted within families.
    """
    lo_all, hi_all, _, family_index = member_bounds
    case_flat = np.isfinite(lo_all[:, 0])
    observed_flat = np.isfinite(hi_all[:, 0])
    observed_flat |= case_flat
    patterns, counts, groups = [], [], []
    lookup = {}
    threshold = None
    n_pairs = 0
    for roles, indices in _group_by_structure(families):
        kernels = [_component_matrix(roles, component) for component in components]
        indices = np.asarray(indices, dtype=int)
        shape = len(indices), len(roles)
        if len(indices) == len(families):
            rows = None
            cases = case_flat.reshape(shape)
            observed = observed_flat.reshape(shape)
        else:
            starts = np.searchsorted(family_index, indices, side="left")
            rows = starts[:, None] + np.arange(len(roles))
            cases = case_flat[rows]
            observed = observed_flat[rows]
        if threshold is None and observed.any():
            # Retain the first observed threshold in the original group order.
            slot = observed.argmax()
            threshold_bounds = lo_all if cases.flat[slot] else hi_all
            member = slot if rows is None else rows.flat[slot]
            threshold = threshold_bounds[member, 0]
        pairs = []
        for i in range(len(roles)):
            for j in range(i + 1, len(roles)):
                pattern = tuple(float(kernel[i, j]) for kernel in kernels)
                keep = observed[:, i] & observed[:, j]
                if not any(pattern) or not np.any(keep):
                    continue
                if pattern not in lookup:
                    lookup[pattern] = len(patterns)
                    patterns.append(pattern)
                    counts.append(np.zeros(4))
                k = lookup[pattern]
                # Boolean subtraction is disallowed by NumPy; cell 0 means 11.
                cells = 2 * (~cases[keep, i]).astype(int) + (~cases[keep, j])
                counts[k] += np.bincount(cells, weights=weights[indices[keep]], minlength=4)
                n_pairs += int(keep.sum())
                pairs.append((i, j, k))
        groups.append((indices, cases, observed, pairs))
    design = np.asarray(patterns, dtype=float).reshape(-1, len(components))
    if design.shape[0] < len(components) or np.linalg.matrix_rank(design) < len(components):
        raise ValueError("variance components not identified from observed pairs: relationship design is rank-deficient")
    return float(threshold), design, np.asarray(counts), groups, n_pairs


def _criterion(values, threshold, design, counts, *, independence=None):
    """Negative composite log likelihood, gradient and observed sensitivity.

    The sensitivity is the exact Hessian ``sum n_ab (s^2 - p''/p) x x'`` with
    ``s = p'/p``; ``cell_scores[k, ab] = s_ab x_k`` is ``d log p_ab / d theta``.
    When given the cell probabilities at independence, return the change
    in negative log likelihood from independence.
    """
    value = 0.
    gradient = np.zeros(len(values))
    hessian = np.zeros((len(values), len(values)))
    cell_scores = []
    for row, cells in zip(design, counts):
        prob, derivative, second = _pair_probabilities(threshold, float(row @ values))
        score = derivative / prob
        if independence is None:
            log_prob = np.log(prob)
        else:
            # Correlation adds the same mass to both concordant cells. Read
            # it from the smaller cell so it survives even when the larger
            # cell rounds to one. Use the directly integrated discordant
            # probability when cancellation would distort its ratio.
            rare = 0 if threshold >= 0 else 3
            extra = prob[rare] - independence[rare]
            fraction = extra / independence[1]
            discordant = (math.log1p(-fraction) if fraction < .5
                          else math.log(prob[1]) - math.log(independence[1]))
            log_prob = np.array([math.log1p(extra / independence[0]), discordant,
                                 discordant, math.log1p(extra / independence[3])])
        value -= float(cells @ log_prob)
        gradient -= float(cells @ score) * row
        hessian += float(cells @ (score * score - second / prob)) * np.outer(row, row)
        cell_scores.append(score[:, None] * row)
    return value, gradient, hessian, np.asarray(cell_scores)


def _family_scores(groups, cell_scores, weights, *, design=None):
    """Per-family composite scores ``w_f sum_(pairs in f) d log p / d theta``.

    One row per input family; families without observed pairs score zero.
    In a joint fit, each design row selects its trait pair's parameters.
    """
    scores = np.zeros((len(weights), cell_scores.shape[-1]))
    columns = None if design is None else [np.flatnonzero(row) for row in design]
    for indices, cases, observed, pairs in groups:
        for i, j, k in pairs:
            keep = observed[:, i] & observed[:, j]
            cells = 2 * (~cases[keep, i]).astype(int) + (~cases[keep, j])
            rows = indices[keep]
            if columns is None:
                scores[rows] += cell_scores[k, cells]
            else:
                for col in columns[k]:
                    scores[rows, col] += cell_scores[k, cells, col]
    return scores * weights[:, None]


def _cluster_sandwich(hessian, groups, cell_scores, weights, at_boundary, *, design=None):
    """Sampling covariance from independent family scores, or a reason to withhold it.

    Algorithm L5: ``H^-1 J H^-1`` with centred family scores and factor
    ``n/(n-1)``. Returns ``(covariance, inference_status)``; the status is
    ``interior_cluster_sandwich`` or ``unavailable_boundary``/``_clusters``/``_information``."""
    n, p = len(weights), hessian.shape[0]
    covariance = np.full((p, p), np.nan)
    if at_boundary:
        inference_status = "unavailable_boundary"
    elif n <= p:
        inference_status = "unavailable_clusters"
    else:
        score = _family_scores(groups, cell_scores, weights, design=design)
        score -= score.mean(axis=0)
        meat = (score.T @ score) * n / (n - 1)
        if (not np.all(np.isfinite(hessian)) or np.linalg.eigvalsh(hessian).min() <= 0
                or np.linalg.matrix_rank(hessian) < p or np.linalg.matrix_rank(meat) < p):
            inference_status = "unavailable_information"
        else:
            left = np.linalg.solve(hessian, meat)
            covariance = np.linalg.solve(hessian, left.T).T
            covariance = (covariance + covariance.T) / 2
            if not np.all(np.isfinite(covariance)) or np.any(np.diag(covariance) < 0):
                covariance[:] = np.nan
                inference_status = "unavailable_information"
            else:
                inference_status = "interior_cluster_sandwich"
    return covariance, inference_status


def _fit_single_row(threshold, coefficient, cells, cap, maxiter, tol):
    """Solve the constrained one-row likelihood in the component fraction."""
    def score(fraction):
        prob, _, _ = _pair_probabilities(threshold, coefficient * fraction)
        # Negative log likelihood is convex in the joint case probability,
        # which increases with the fraction. Multiply its derivative by the
        # positive discordant-cell probability to avoid dividing by its tail.
        return (cells[1] + cells[2] - cells[0] * (prob[1] / prob[0])
                - cells[3] * (prob[1] / prob[3]))

    if score(0.) >= 0.:
        return np.zeros(1), 0
    if score(cap) <= 0.:
        return np.array([cap]), 0
    fraction, result = brentq(score, 0., cap, xtol=tol, maxiter=maxiter,
                              full_output=True, disp=False)
    if not result.converged:
        raise RuntimeError(f"pairwise optimization failed: {result.flag}")
    return np.array([fraction]), int(result.iterations)


def _refine_fit(x, evaluate, margin, tangent, tol, remaining):
    """Check stationarity in parameter units along joint directions.

    A small score in every coordinate can hide a large Newton correction
    along a weak contrast. Use the full observed curvature on the already
    tabulated pairs. The minimum constraint slack is concave, so linear
    interpolation to zero slack gives a feasible fraction of a trial step.
    A solver can stop on the wrong face. Try the full step first, then
    restrict the solve to free directions if that step is infeasible.
    """
    terms = evaluate(x)
    used = 0
    while len(x) > 1:
        value, gradient, hessian, _ = terms
        gap = margin(x)
        step = None
        if np.linalg.eigvalsh(hessian)[0] > 0:
            step = np.linalg.solve(hessian, gradient)
        on_face = gap <= 1e-10
        if on_face and (step is None or margin(x - step) < 0):
            directions = tangent(x)
            if not directions.shape[1]:
                break
            gradient = directions.T @ gradient
            hessian = directions.T @ hessian @ directions
            if np.linalg.eigvalsh(hessian)[0] <= 0:
                break
            step = directions @ np.linalg.solve(hessian, gradient)
            if np.max(np.abs(step)) <= max(1e-5, 10 * math.sqrt(tol)):
                break
        if step is None:
            break  # No positive information matrix. Withhold the sandwich SE.
        if not np.all(np.isfinite(step)):
            raise RuntimeError("pairwise optimization failed its joint score check")
        if np.max(np.abs(step)) <= max(1e-8, tol):
            break
        end = margin(x - step)
        fraction = gap / (gap - end) if end < 0 and not on_face else 1.
        while True:
            if used >= remaining or fraction < np.finfo(float).eps:
                raise RuntimeError("pairwise optimization failed its joint score check")
            candidate = x - fraction * step
            used += 1
            if margin(candidate) >= 0:
                trial = evaluate(candidate)
                if trial[0] <= value + 16 * np.finfo(float).eps * max(1., abs(value)):
                    break
            fraction *= .5
        x, terms = candidate, trial
    return x, terms, used


def _fit_simplex(threshold, design, counts, cap, maxiter, tol):
    """Minimise the scaled composite loss on the component simplex."""
    p = design.shape[1]
    initial = np.full(p, cap / (2 * p))
    independence = _pair_probabilities(threshold, 0.)[0]
    _, initial_score, initial_hessian, _ = _criterion(initial, threshold, design, counts)
    # SLSQP stops on absolute objective changes. Scale by local likelihood
    # sensitivity so rare outcomes and families with no pairs cannot shrink
    # a material change in component fractions below its tolerance.
    scale = max(np.linalg.norm(initial_score, ord=np.inf),
                np.linalg.norm(initial_hessian, ord=np.inf))
    if not np.isfinite(scale) or scale <= 0:
        raise RuntimeError("pairwise optimization failed: likelihood sensitivity is numerically zero or non-finite")

    # Give weak contrasts proportionate steps in the component fractions.
    # The floor keeps the coordinate transform finite at near-zero curvature.
    curvature = np.abs(np.diag(initial_hessian)) / scale
    step_scale = 1 / np.sqrt(np.maximum(curvature, np.finfo(float).eps))

    def objective(z):
        value, gradient, _, _ = _criterion(
            z * step_scale, threshold, design, counts, independence=independence)
        return value / scale, (gradient / scale) * step_scale

    result = minimize(objective, initial / step_scale, jac=True, method="SLSQP",
                      bounds=[(0, cap / s) for s in step_scale],
                      constraints={"type": "ineq", "fun": lambda z: cap - z @ step_scale,
                                   "jac": lambda z: -step_scale},
                      options={"maxiter": maxiter, "ftol": tol})
    z = np.asarray(result.x)
    if (not result.success or z.shape != (p,) or not np.all(np.isfinite(z))
            or not np.isfinite(result.fun)):
        raise RuntimeError(f"pairwise optimization failed or returned an invalid result: {result.message}")
    values = z * step_scale
    if np.min(values) < -1e-10 or values.sum() > cap + 1e-10:
        raise RuntimeError(f"pairwise optimization failed or returned an invalid result: {result.message}")
    # Remove solver roundoff at a constraint.
    values = np.maximum(values, 0)
    if values.sum() > cap:
        values *= cap / values.sum()
    return values, int(result.nit), scale, step_scale


def fit_pairwise(families: Sequence, *, components: Sequence[str] = ("A",),
                 sampling: str | None = None, weights: ArrayLike | None = None,
                 eps: float = 1e-6, maxiter: int = 200,
                 tol: float = 1e-9) -> PairwiseFitResult:
    """Fit A/C/M fractions by deterministic binary-pair composite likelihood.

    Supply independent, non-overlapping ``families`` with common case/control
    thresholds and identifying relationship contrasts. ``components`` selects
    A and optional C/M. Use ``sampling="population"`` for a population sample
    or ``sampling="ipw"`` with strictly positive family ``weights``, normalised
    to mean one. Omitting ``sampling`` warns and assumes population sampling.
    Personalised bounds, pins and two-sided intervals raise.

    Fractions are nonnegative and sum to at most ``1 - eps``. ``maxiter`` and
    ``tol`` control the bracketed root solver for a single relationship contrast
    and parameter, or SLSQP and its stationarity checks otherwise. Joint
    fits use likelihood curvature along free directions to refine weak contrasts. Failures
    raise. Interior fits return family-cluster sandwich SEs. Boundaries and
    insufficient information withhold them with a warning.
    """
    components = tuple(_validate_components(components))
    eps = _validate_eps(eps)
    maxiter, tol = _validate_optimizer_controls(maxiter, tol)
    families = list(families)
    weights = _validate_weights(weights, len(families), "fit_pairwise")
    _validate_population_sampling(sampling, "fit_pairwise", weights=weights)
    _check_unique_roles(families, check_pids=False)
    _assert_nonempty_families(families)
    _assert_nonoverlapping_pids(families, "fit_pairwise")
    member_bounds = _member_bounds(families, 1)
    _assert_common_thresholds(families, 1, context="fit_pairwise",
                              member_bounds=member_bounds)
    normalized_weights = _normalized_weights(weights)
    if normalized_weights is None:
        normalized_weights = np.ones(len(families))
    _assert_population_case_rate(families, 1, context="fit_pairwise",
                                 weights=None if weights is None else normalized_weights,
                                 member_bounds=member_bounds)
    threshold, design, counts, groups, n_pairs = _prepare_pairs(
        families, components, normalized_weights, member_bounds)
    cap = 1 - eps
    scale = None
    if design.shape == (1, 1):
        values, n_iter = _fit_single_row(threshold, design[0, 0], counts[0], cap, maxiter, tol)
    else:
        values, n_iter, scale, step_scale = _fit_simplex(threshold, design, counts, cap, maxiter, tol)
    def tangent(x):
        # A zero component stays fixed. At the total-variance cap, the
        # remaining coordinates can trade mass only in opposite directions.
        free = np.eye(len(x))[:, x > 1e-10]
        return free[:, 1:] - free[:, :1] if cap - x.sum() <= 1e-10 else free

    values, terms, refinements = _refine_fit(
        values, lambda x: _criterion(x, threshold, design, counts),
        lambda x: min(x.min(), cap - x.sum()), tangent, tol, maxiter - n_iter)
    value, gradient, hessian, cell_scores = terms
    n_iter += refinements
    boundary_tol = max(1e-7, 10 * tol)
    at_boundary = bool(np.any(values <= boundary_tol) or cap - values.sum() <= boundary_tol)
    # Solver success alone is not a numerical certificate. Check the simplex
    # KKT equations for the SLSQP fit using the same sensitivity scale.
    if scale is not None:
        gradient /= scale
        positive = values > boundary_tol
        multiplier = (max(0., -float(gradient[positive].mean()))
                      if cap - values.sum() <= boundary_tol and np.any(positive) else 0.)
        reduced = (gradient + multiplier) * step_scale
        violation = np.max(np.where(positive, np.abs(reduced), np.maximum(-reduced, 0.)))
        if not np.isfinite(violation) or violation > max(1e-5, 10 * math.sqrt(tol)):
            raise RuntimeError("pairwise optimization failed its constrained score check")
    if not np.isfinite(value):
        raise RuntimeError("pairwise optimization returned a non-finite likelihood")
    covariance, inference_status = _cluster_sandwich(
        hessian, groups, cell_scores, normalized_weights, at_boundary)
    if inference_status != "interior_cluster_sandwich":
        warnings.warn("pairwise sampling SEs unavailable: " + inference_status
                      + "; boundary-aware profile or design-appropriate bootstrap inference needs separate calibration",
                      RuntimeWarning, stacklevel=2)
    return PairwiseFitResult(
        components=dict(zip(components, map(float, values))),
        residual=float(1 - values.sum()), component_order=components,
        covariance=covariance, se=dict(zip(components, map(float, np.sqrt(np.diag(covariance))))),
        at_boundary=at_boundary, inference_status=inference_status,
        composite_loglik=float(-value), n_families=len(families), n_pairs=n_pairs,
        n_iter=n_iter)
