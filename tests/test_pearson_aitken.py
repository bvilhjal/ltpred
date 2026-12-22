"""Pearson-Aitken inference: exactness, agreement with Gibbs, and PA-FGRS mixture."""

import math

import numpy as np
import pytest
from scipy import stats

from scipy.stats import truncnorm

from ltpred.covariance import construct_covmat_single
from ltpred.family import Family, Member
from ltpred.pearson_aitken import (pa_algorithm, pa_estimate_batched,
                                   _std_tnorm_moments, _tnorm_mixture)
from ltpred.thresholds import pa_thresholds
from ltpred.estimate import (estimate_liability, _estimate_liability_pa,
                             estimate_liability_pa_arrays,
                             estimate_liability_gibbs_arrays,
                             estimate_liability_from_kinship)

from _helpers import imr


def _tnorm_moments(mu=0.0, var=1.0, lower=-np.inf, upper=np.inf):
    """Mean and variance of ``N(mu, var)`` truncated to ``(lower, upper)``.

    Test-local stand-in for the removed public ``tnorm_moments`` wrapper,
    exercising the private standardized kernel directly. Mirrors the module's
    own ``_tnorm_moments_loc`` guards: the degenerate point-mass and
    unbounded intervals never reach ``_std_tnorm_moments`` (the narrow-interval
    quadrature divides by the zero width)."""
    if lower == -np.inf and upper == np.inf:
        return mu, var
    if lower == upper:
        return lower, 0.0
    sd = math.sqrt(var)
    m, v = _std_tnorm_moments((lower - mu) / sd, (upper - mu) / sd)
    return mu + sd * m, var * v


@pytest.mark.parametrize("lo,hi", [(-np.inf, np.inf), (0.5, 2.0), (-1.0, 1.0),
                                   (1.5, np.inf), (-np.inf, -0.5)])
def test_tnorm_moments_match_scipy(lo, hi):
    m, v = _tnorm_moments(0.3, 1.7, lo, hi)
    ref = stats.truncnorm((lo - 0.3) / np.sqrt(1.7), (hi - 0.3) / np.sqrt(1.7),
                          loc=0.3, scale=np.sqrt(1.7))
    assert m == pytest.approx(ref.mean(), abs=1e-9)
    assert v == pytest.approx(ref.var(), abs=1e-9)


def test_tnorm_moments_point_mass_and_infinite():
    assert _tnorm_moments(0.0, 1.0, 1.3, 1.3) == (1.3, 0.0)
    m, v = _tnorm_moments(0.7, 2.0, -np.inf, np.inf)
    assert m == pytest.approx(0.7) and v == pytest.approx(2.0)


@pytest.mark.parametrize("threshold", [8.0, 9.0])
def test_tnorm_moments_are_stable_in_extreme_tails(threshold):
    expected = stats.truncnorm(threshold, np.inf)
    mean, var = _tnorm_moments(lower=threshold)
    assert mean == pytest.approx(expected.mean(), abs=2e-10)
    assert var == pytest.approx(expected.var(), abs=2e-10)
    assert mean > threshold
    assert 0.0 < var < 0.02


@pytest.mark.parametrize("lower,upper", [(8.0, 9.0), (9.0, 10.0)])
def test_tnorm_moments_are_stable_in_finite_tail_intervals(lower, upper):
    expected = stats.truncnorm(lower, upper)
    mean, var = _tnorm_moments(lower=lower, upper=upper)
    assert mean == pytest.approx(expected.mean(), abs=2e-10)
    assert var == pytest.approx(expected.var(), abs=2e-10)


@pytest.mark.parametrize("width", [1e-6, 1e-5])
def test_tnorm_moments_are_stable_in_narrow_tail_intervals(width):
    lower = 8.0
    upper = lower + width
    actual_width = upper - lower
    center = lower + 0.5 * actual_width
    # Over a microscopic interval the normal density is locally exponential.
    # These leading centered-series terms have errors far below the tolerances.
    expected_mean = center - center * actual_width ** 2 / 12.0
    expected_var = actual_width ** 2 / 12.0
    mean, var = _tnorm_moments(lower=lower, upper=upper)
    assert mean == pytest.approx(expected_mean, abs=1e-12)
    assert var == pytest.approx(expected_var, rel=1e-6)


@pytest.mark.parametrize("threshold", [8.0, 9.0])
def test_tnorm_moments_extreme_tail_symmetry(threshold):
    right_mean, right_var = _tnorm_moments(lower=threshold)
    left_mean, left_var = _tnorm_moments(upper=-threshold)
    assert left_mean == pytest.approx(-right_mean, abs=1e-12)
    assert left_var == pytest.approx(right_var, abs=1e-12)


@pytest.mark.parametrize("threshold", [1_000.0, 10_000.0, 100_000.0])
def test_tnorm_moments_are_stable_in_far_one_sided_tails(threshold):
    # Inverse-Mills asymptotics, through terms well below double precision at
    # these thresholds.  SciPy's direct variance formula also cancels here, so
    # it is not a usable reference for this regression.
    inv = 1.0 / threshold
    expected_mean = threshold + inv - 2.0 * inv ** 3 + 10.0 * inv ** 5
    expected_var = inv ** 2 - 6.0 * inv ** 4 + 50.0 * inv ** 6

    right_mean, right_var = _tnorm_moments(lower=threshold)
    left_mean, left_var = _tnorm_moments(upper=-threshold)

    assert right_mean == pytest.approx(expected_mean,
                                       abs=2.0 * np.spacing(expected_mean))
    assert right_var == pytest.approx(expected_var, rel=2e-13)
    assert right_mean > threshold
    assert 0.0 < right_var < inv ** 2
    assert left_mean == -right_mean
    assert left_var == right_var


@pytest.mark.parametrize("lower,upper", [
    (1_000.0, 1_001.0),
    (100_000.0, 100_000.0005),
])
def test_tnorm_moments_are_stable_in_far_finite_tail_intervals(lower, upper):
    one_sided_mean, one_sided_var = _tnorm_moments(lower=lower)
    right_mean, right_var = _tnorm_moments(lower=lower, upper=upper)
    left_mean, left_var = _tnorm_moments(lower=-upper, upper=-lower)

    # The excluded upper-tail mass is below double precision in both cases, so
    # these finite-interval moments equal the one-sided result numerically.  The
    # second case also guards routing before the generic narrow-interval path.
    assert right_mean == one_sided_mean
    assert right_var == one_sided_var
    assert lower < right_mean < upper
    assert 0.0 < right_var < 1.0 / lower ** 2
    assert left_mean == -right_mean
    assert left_var == right_var


def test_pa_single_case_is_exact():
    h2, prev = 0.5, 0.05
    t = float(stats.norm.isf(prev))
    cov = np.array([[h2, h2], [h2, 1.0]])  # roles g, o
    est, var = pa_algorithm(cov, lower=[-np.inf, t], upper=[np.inf, np.inf], target=0)
    assert est == pytest.approx(h2 * imr(t), abs=1e-9)
    assert var > 0


def test_pa_single_extreme_case_propagates_stable_tail_moments():
    h2, threshold = 0.5, 9.0
    cov = np.array([[h2, h2], [h2, 1.0]])
    mean, selected_var = _tnorm_moments(lower=threshold)
    est, var = pa_algorithm(cov, lower=[-np.inf, threshold],
                            upper=[np.inf, np.inf], target=0)
    assert est == pytest.approx(h2 * mean, abs=1e-10)
    assert var == pytest.approx(h2 + h2 ** 2 * (selected_var - 1.0), abs=1e-10)
    assert np.isfinite(est) and 0.0 < var < h2


def test_pa_single_control_is_negative():
    h2, prev = 0.5, 0.2
    t = float(stats.norm.isf(prev))
    cov = np.array([[h2, h2], [h2, 1.0]])
    est, _ = pa_algorithm(cov, lower=[-np.inf, -np.inf], upper=[np.inf, t], target=0)
    assert est == pytest.approx(h2 * (-stats.norm.pdf(t) / stats.norm.cdf(t)), abs=1e-9)


def test_pa_pinned_case_conditions_exactly():
    # Family-free ADuLT point mass: only o is pinned at c -> E[g] = h2*c.
    h2, c = 0.5, 1.3
    cov = np.array([[h2, h2], [h2, 1.0]])
    est, var = pa_algorithm(cov, lower=[-np.inf, c], upper=[np.inf, c], target=0)
    assert est == pytest.approx(h2 * c)
    assert var == pytest.approx(h2 - h2 ** 2)




@pytest.mark.slow
@pytest.mark.jit_required
def test_pa_conditional_variance_matches_gibbs_multi_truncation():
    # PA's `var` is exact for a single truncation (pinned by the tests above),
    # but real families fold several, where the sequential approximation is only
    # approximate. Both engines now report a posterior variance, so check PA's
    # against the sampler's on a family that folds seven observations -- the
    # regime where `var` is actually used and was previously unchecked.
    t = float(stats.norm.isf(0.05))
    roles = ["o", "m", "f", "s1", "mgm", "mgf", "pgm"]
    rng = np.random.default_rng(0)
    status = rng.random((24, len(roles))) < 0.35
    lower = np.where(status, t, -np.inf)
    upper = np.where(status, np.inf, t)

    _pa_est, pa_var = estimate_liability_pa_arrays(roles, lower, upper, h2=0.5)
    _gb_est, _se, gb_var = estimate_liability_gibbs_arrays(
        roles, lower, upper, h2=0.5, n_sim=200_000, burn_in=2000, seed=5,
        tol=0.005, return_var=True)

    rel = np.abs(pa_var - gb_var) / gb_var
    assert np.all(pa_var > 0)
    assert rel.max() < 0.05, f"worst relative deviation {rel.max():.3f}"
    assert rel.mean() < 0.02


def test_pa_result_has_zero_se_and_variance():
    t = float(stats.norm.isf(0.05))
    fam = Family("f", [Member("o", t, np.inf), Member("m", -np.inf, t)])
    res = _estimate_liability_pa([fam], h2=0.5, out=("genetic", "full"))
    assert np.all(res.se["genetic"] == 0)
    assert res.var is not None and res.var["genetic"][0] > 0


def test_mixture_raises_young_control_liability():
    # a young control (K_i << K_pop) is weaker evidence of low liability
    K_i, K_pop = 0.01, 0.15
    t_i = float(stats.norm.isf(K_i))
    nomix, _ = _tnorm_moments(0.0, 1.0, -np.inf, t_i)
    mix, _ = _tnorm_mixture(0.0, 1.0, -np.inf, t_i, K_i=K_i, K_pop=K_pop)
    assert mix > nomix


def test_mixture_weight_stable_when_no_future_cases_and_extreme_mean():
    # K_i == K_pop is a legal input (0 <= K_i <= K_pop): the individual is old
    # enough that no future cases remain, so the "eventual case not yet onset"
    # component has weight (K_pop - K_i)/K_pop == 0. Combined with a conditional
    # mean so extreme that P(control) underflows to exactly 0.0, the mixture-weight
    # denominator becomes 0 and the ratio an unguarded 0/0 -> NaN that would then
    # poison the whole PA fold. The guard resolves that limit to a certain genuine
    # control (mixture_prob = 1), i.e. the plain truncated normal on the lifetime
    # interval (-inf, thr_pop).
    K = 0.10
    thr_pop = float(stats.norm.isf(K))          # split = Phi^-1(1 - K_pop)
    mean, var = _tnorm_mixture(50.0, 1.0, -np.inf, thr_pop,
                               K_i=K, K_pop=K)
    assert np.isfinite(mean) and np.isfinite(var)
    ref_mean, ref_var = _tnorm_moments(50.0, 1.0, -np.inf, thr_pop)
    assert mean == pytest.approx(ref_mean)
    assert var == pytest.approx(ref_var)


@pytest.mark.parametrize(
    "K_i,K_pop,match",
    [(0.01, np.nan, "finite K_i and K_pop"),
     (np.nan, 0.10, "finite K_i and K_pop"),
     (np.inf, 0.10, "finite K_i and K_pop"),
     (-0.01, 0.10, "0 <= K_i <= K_pop < 1"),
     (0.20, 0.10, "0 <= K_i <= K_pop < 1"),
     (0.00, 0.00, "K_pop > 0"),
     (0.10, 1.00, "K_pop > 0")],
)
def test_mixture_pair_validation_scalar_object_and_array_apis(K_i, K_pop, match):
    t = float(stats.norm.isf(0.10))
    fam = Family("f", [Member("o", -np.inf, t, K_i=K_i, K_pop=K_pop)])
    with pytest.raises(ValueError, match=match):
        estimate_liability([fam], h2=0.5, method="pa", use_mixture=True)

    with pytest.raises(ValueError, match=match):
        estimate_liability_pa_arrays(
            ["o"], np.array([[-np.inf]]), np.array([[t]]), 0.5,
            K_i=np.array([[K_i]]), K_pop=np.array([[K_pop]]),
            use_mixture=True)

    with pytest.raises(ValueError, match=match):
        pa_algorithm(
            np.array([[0.5, 0.5], [0.5, 1.0]]),
            [-np.inf, -np.inf], [np.inf, t], target=0,
            K_i=[np.nan, K_i], K_pop=[np.nan, K_pop])


def test_public_pa_allows_nan_nan_at_unused_coordinates():
    t = float(stats.norm.isf(0.10))
    plain = _tnorm_moments(0.0, 1.0, -np.inf, t)
    assert _tnorm_mixture(
        0.0, 1.0, -np.inf, t, K_i=np.nan, K_pop=np.nan) == pytest.approx(plain)

    cov = np.array([[0.5, 0.5, 0.25],
                    [0.5, 1.0, 0.25],
                    [0.25, 0.25, 1.0]])
    est, var = pa_algorithm(
        cov, [-np.inf, t, -np.inf], [np.inf, np.inf, t], target=0,
        K_i=[np.nan, np.nan, 0.02], K_pop=[np.nan, np.nan, 0.10])
    assert np.isfinite(est) and np.isfinite(var)


def test_public_pa_rejects_K_pair_on_observed_case_without_global_gate():
    """A supplied pair on upper=+inf is invalid even when require_pair is false."""
    t = float(stats.norm.isf(0.10))
    cov = np.array([[0.5, 0.5], [0.5, 1.0]])
    with pytest.raises(ValueError, match=r"upper == \+inf"):
        pa_algorithm(
            cov, [-np.inf, t], [np.inf, np.inf], target=0,
            K_i=[np.nan, 0.02], K_pop=[np.nan, 0.10])


def test_pa_algorithm_normalises_float16_mixture_inputs_for_numba():
    t = float(stats.norm.isf(0.10))
    cov = np.array([[0.5, 0.5], [0.5, 1.0]])
    K_i = np.array([np.nan, 0.02], dtype=np.float16)
    K_pop = np.array([np.nan, 0.10], dtype=np.float16)
    args = (cov, [-np.inf, -np.inf], [np.inf, t])

    got = pa_algorithm(*args, target=0, K_i=K_i, K_pop=K_pop)
    ref = pa_algorithm(
        *args, target=0, K_i=K_i.astype(np.float64),
        K_pop=K_pop.astype(np.float64))
    assert got == pytest.approx(ref)


def test_mixture_path_applies_the_pin_checks_of_the_standard_path():
    # Two pins on perfectly correlated coordinates (one person recorded twice).
    # The mixture kernel folds pins sequentially; after the first, the second
    # has zero conditional variance. Both paths must agree: equal pins score as
    # one, unequal pins are rejected, and neither divides by zero.
    h2 = 0.5
    cov = np.array([[h2, h2, h2], [h2, 1.0, 1.0], [h2, 1.0, 1.0]])
    no_k = np.full((1, 3), np.nan)
    same = np.array([[-np.inf, 1.0, 1.0]])
    upper = same.copy()
    upper[0, 0] = np.inf
    plain = pa_estimate_batched(cov, same, upper)
    mixture = pa_estimate_batched(cov, same, upper, K_is=no_k, K_pops=no_k)
    np.testing.assert_array_equal(mixture[0], plain[0])
    np.testing.assert_array_equal(mixture[1], plain[1])
    clash_lower = np.array([[-np.inf, 1.0, 2.0]])
    clash_upper = clash_lower.copy()
    clash_upper[0, 0] = np.inf
    for kwargs in ({}, dict(K_is=no_k, K_pops=no_k)):
        with pytest.raises(ValueError, match="incompatible"):
            pa_estimate_batched(cov, clash_lower, clash_upper, **kwargs)

    # With a genuine censored-control row, a duplicated pin changes nothing.
    cov4 = np.array([[h2, h2, h2, h2 / 2], [h2, 1.0, 1.0, 0.25],
                     [h2, 1.0, 1.0, 0.25], [h2 / 2, 0.25, 0.25, 1.0]])
    lo = np.array([-np.inf, 1.2, 1.2, -np.inf])
    hi = np.array([np.inf, 1.2, 1.2, 0.8])
    K_i = np.array([np.nan, np.nan, np.nan, 0.03])
    K_pop = np.array([np.nan, np.nan, np.nan, 0.1])
    keep = [0, 1, 3]
    assert pa_algorithm(cov4, lo, hi, K_i=K_i, K_pop=K_pop) == pytest.approx(
        pa_algorithm(cov4[np.ix_(keep, keep)], lo[keep], hi[keep],
                     K_i=K_i[keep], K_pop=K_pop[keep]), abs=1e-12)
    lo[2] = hi[2] = 1.5
    with pytest.raises(ValueError, match="incompatible"):
        pa_algorithm(cov4, lo, hi, K_i=K_i, K_pop=K_pop)


def _hybrid_cohort(n=24, seed=3):
    """Nuclear families with pinned onsets on cases and the age mixture on controls."""
    rng = np.random.default_rng(seed)
    cases = rng.random((n, 4)) < .3
    follow = rng.uniform(.06, .24, (n, 4))
    pins = rng.normal(1.5, .3, (n, 4))
    lower = np.where(cases, pins, -np.inf)
    upper = np.where(cases, pins, -stats.norm.ppf(follow))
    return (lower, upper, np.where(cases, np.nan, follow),
            np.where(cases, np.nan, .25))


def test_certified_hybrid_pa_skips_the_pin_support_scan(monkeypatch):
    # The high-level estimators build or repair a strictly positive-definite
    # covariance. Its support is all of R^d, so no pin can contradict another
    # or determine a remaining row, yet the hybrid path rescanned the cohort
    # once per pin mask (0.33 of 0.37 s in a 17-role profile). Without the
    # certificate the scan runs and returns the same bytes.
    import ltpred.estimate as estimate_module
    import ltpred.pearson_aitken as pa
    calls = []
    scan = pa._check_pin_support
    monkeypatch.setattr(pa, "_check_pin_support",
                        lambda *args: calls.append(1) or scan(*args))
    lower, upper, K_i, K_pop = _hybrid_cohort()
    assert np.any(lower == upper) and np.any(~np.isnan(K_i))
    A = np.array([[1., .5, .5, .5], [.5, 1., 0., .5], [.5, 0., 1., .5],
                  [.5, .5, .5, 1.]])

    def run():
        arrays = estimate_liability_pa_arrays(
            ["o", "m", "f", "s1"], lower, upper, h2=.5, K_i=K_i, K_pop=K_pop,
            use_mixture=True)
        kinship = estimate_liability_from_kinship(
            A, lower, upper, h2=.5, K_i=K_i, K_pop=K_pop, use_mixture=True)
        return (*arrays, kinship[0], kinship[2])

    certified = run()
    assert calls == []
    monkeypatch.setattr(estimate_module, "_PD_CERTIFIED", object())
    checked = run()
    assert len(calls) == 2
    for got, expected in zip(checked, certified):
        np.testing.assert_array_equal(got, expected)


def test_pin_support_scan_finds_a_contradiction_in_a_later_mask_group():
    # Row 2 copies row 1. Families cycle through three pin masks; only family
    # 7 pins the copies at different values. The direct API keeps the scan.
    h2 = .5
    cov = np.array([[h2, h2, h2, .2], [h2, 1., 1., .3], [h2, 1., 1., .3],
                    [.2, .3, .3, 1.]])
    lower = np.tile([-np.inf, -np.inf, -np.inf, -np.inf], (9, 1))
    upper = np.tile([np.inf, np.inf, np.inf, .8], (9, 1))
    K_i = np.tile([np.nan, np.nan, np.nan, .05], (9, 1))
    K_pop = np.tile([np.nan, np.nan, np.nan, .1], (9, 1))
    for f in range(9):
        if f % 3 == 1:
            lower[f, 1:3] = upper[f, 1:3] = 1.2
        elif f % 3 == 2:
            lower[f, 1] = upper[f, 1] = .7
    pa_estimate_batched(cov, lower, upper, K_is=K_i, K_pops=K_pop)
    lower[7, 2] = upper[7, 2] = 1.3
    with pytest.raises(ValueError, match="incompatible"):
        pa_estimate_batched(cov, lower, upper, K_is=K_i, K_pops=K_pop)


def test_target_determined_by_a_pin_reports_that_value_on_both_paths():
    # Perfect correlation between the target and a pinned relative: after the
    # pin's fold the target's conditional variance has collapsed, so the
    # mixture kernel returns early. It must report the value the pin
    # determines (not 0, and not the target's own bound), with zero variance,
    # and agree with Algorithm P in every case.
    cov = np.array([[1.0, 1.0], [1.0, 1.0]])
    no_k = np.full(2, np.nan)
    hi = np.array([np.inf, 2.0])
    for lo in (np.array([-np.inf, 2.0]),   # unbounded target
               np.array([1.5, 2.0])):      # bounded below; 2.0 satisfies it
        assert pa_algorithm(cov, lo, hi) == (pytest.approx(2.0), 0.0)
        assert pa_algorithm(cov, lo, hi, K_i=no_k, K_pop=no_k) == (
            pytest.approx(2.0), 0.0)
    e, v = pa_estimate_batched(cov, np.array([[1.5, 2.0]]),
                               np.array([[np.inf, 2.0]]),
                               K_is=np.full((1, 2), np.nan),
                               K_pops=np.full((1, 2), np.nan))
    assert e[0] == pytest.approx(2.0) and v[0] == 0.0
    # a bound the determined value violates is rejected on both paths
    lo = np.array([2.5, 2.0])
    for kwargs in ({}, dict(K_i=no_k, K_pop=no_k)):
        with pytest.raises(ValueError, match="excludes"):
            pa_algorithm(cov, lo, hi, **kwargs)
    # both rows pinned compatibly: the target is its own pin
    lo = np.array([2.0, 2.0])
    assert pa_algorithm(cov, lo, lo) == (pytest.approx(2.0), 0.0)
    assert pa_algorithm(cov, lo, lo, K_i=no_k, K_pop=no_k) == (
        pytest.approx(2.0), 0.0)


def test_pin_compatibility_absorbs_float32_storage_rounding():
    # A pin on row 2 determines row 1 exactly (weight 1.5; every product is
    # exact in float64), and the float64 bounds touch: 1.5 * p == l. Storing
    # both at float32 rounds the pin down (2.0) and the bound up, so the value
    # the pin determines lands 2.4e-7 below the stored bound. That is storage
    # rounding, not a contradiction: the batched APIs accept it, while a
    # genuine float32 violation still raises on both paths.
    a = 1.5
    cov = np.array([[1.0, 0.0, 0.0], [0.0, a * a, a], [0.0, a, 1.0]])
    p = 2.0000001                       # rounds down to 2.0 at float32
    l = a * p                           # the value the pin determines
    lowers = np.array([[-np.inf, l, p]])
    uppers = np.array([[np.inf, np.inf, p]])
    assert a * np.float32(p) < np.float32(l)      # rounding flipped the pair
    no_k = np.full((1, 3), np.nan)
    lo32, hi32 = lowers.astype(np.float32), uppers.astype(np.float32)
    for kwargs in ({}, dict(K_is=no_k, K_pops=no_k)):
        pa_estimate_batched(cov, lowers, uppers, **kwargs)   # float64: touching
        pa_estimate_batched(cov, lo32, hi32, **kwargs)       # float32: rounding
    bad_lo = np.array([[-np.inf, 3.01, 2.0000001]], dtype=np.float32)
    bad_hi = np.array([[np.inf, np.inf, 2.0000001]], dtype=np.float32)
    for kwargs in ({}, dict(K_is=no_k, K_pops=no_k)):
        with pytest.raises(ValueError, match="excludes"):
            pa_estimate_batched(cov, bad_lo, bad_hi, **kwargs)


def test_mixture_changes_genetic_estimate():
    # a proband case with a single young control sibling: the mixture (accounting
    # for the sibling's residual risk) should not decrease the genetic estimate.
    status = np.array([1, 0])          # proband case, sibling control
    age = np.array([55, 25])
    lo, hi, ki, kp = pa_thresholds(status, age, pop_prev=0.1)
    fam = Family("f", [Member("o", lo[0], hi[0]),
                       Member("s1", lo[1], hi[1], K_i=ki[1], K_pop=kp[1])])
    with_mix = _estimate_liability_pa([fam], h2=0.5, out=("genetic",), use_mixture=True)
    no_mix = _estimate_liability_pa([fam], h2=0.5, out=("genetic",), use_mixture=False)
    assert with_mix.est["genetic"][0] >= no_mix.est["genetic"][0] - 1e-9
    assert with_mix.est["genetic"][0] != no_mix.est["genetic"][0]


def test_mixture_split_is_lifetime_threshold_not_passed_upper():
    # PA-FGRS (Krebs et al. 2024, eqs S3-S5): the censored-control mixture splits at
    # the *lifetime* threshold Phi^-1(1-K_pop), not the passed `upper`. Age enters
    # only through K_i. So a censored control encoded with the age-specific bound
    # Phi^-1(1-K_i) must yield the SAME estimate as one encoded with the lifetime
    # bound Phi^-1(1-K_pop). Before the fix the split was taken from `upper`, so the
    # age bound got corrected a second time and the two disagreed.
    K_i, K_pop = 0.02, 0.10
    thr_age = float(stats.norm.isf(K_i))          # Phi^-1(1 - K_i), age-specific
    thr_life = float(stats.norm.isf(K_pop))       # Phi^-1(1 - K_pop), lifetime

    m_age, v_age = _tnorm_mixture(0.3, 0.8, -np.inf, thr_age,
                                  K_i=K_i, K_pop=K_pop)
    m_life, v_life = _tnorm_mixture(0.3, 0.8, -np.inf, thr_life,
                                    K_i=K_i, K_pop=K_pop)
    assert m_age == pytest.approx(m_life)
    assert v_age == pytest.approx(v_life)

    # ...and end-to-end through a family estimate (proband case + control sibling)
    fam_age = Family("f", [Member("o", thr_life, np.inf),
                           Member("s1", -np.inf, thr_age, K_i=K_i, K_pop=K_pop)])
    fam_life = Family("f", [Member("o", thr_life, np.inf),
                            Member("s1", -np.inf, thr_life, K_i=K_i, K_pop=K_pop)])
    e_age = _estimate_liability_pa([fam_age], h2=0.5, use_mixture=True).est["genetic"][0]
    e_life = _estimate_liability_pa([fam_life], h2=0.5, use_mixture=True).est["genetic"][0]
    assert e_age == pytest.approx(e_life)


def _simulate_pa_calibration(n_sim=8000, h2=0.5, pop_prev=0.1, seed=0):
    """proband + parents + 2 sibs, young ages; returns g_true and pa_thresholds cols."""
    from ltpred.covariance import construct_covmat_single
    from ltpred.thresholds import (liability_threshold, convert_liability_to_aoo)
    rng = np.random.default_rng(seed)
    cov = construct_covmat_single(fam_vec=("m", "f", "s1", "s2"), add_ind=True, h2=h2)
    roles, mat = cov.roles, cov.matrix
    liab = rng.multivariate_normal(np.zeros(len(roles)), mat, size=n_sim)
    t = float(liability_threshold(pop_prev))
    non_g = [r for r in roles if r != "g"]
    ranges = {"o": (10, 40), "s1": (10, 40), "s2": (10, 40), "m": (40, 70), "f": (40, 70)}

    fam_id, role, age, status = [], [], [], []
    for i in range(n_sim):
        for r in non_g:
            col = roles.index(r)
            is_case = liab[i, col] > t
            if is_case:
                aoo = convert_liability_to_aoo(liab[i, col], pop_prev=pop_prev)
                a = 0.0 if not np.isfinite(aoo) else round(float(aoo))
            else:
                a = int(rng.integers(*ranges[r]))
            fam_id.append(f"fam_{i}"); role.append(r); age.append(a)
            status.append(bool(is_case))
    return liab[:, roles.index("g")], (np.array(fam_id), np.array(role, dtype=object),
                                       np.array(status), np.array(age, dtype=float))


def test_mixture_is_calibrated_no_double_correction():
    # Calibration regression guard for the PA-FGRS censored-control mixture. On data
    # simulated under the LTM (young controls, so censoring bites), the mixture fed
    # `pa_thresholds`' mixture is checked against the same interval-case bounds with
    # no mixture, computed on the same data. Anchoring to that in-test
    # reference is seed-robust and independent of the absolute slope. Splitting at
    # the passed `upper` (the old double correction) still passes here;
    # test_mixture_split_is_lifetime_threshold_not_passed_upper pins the split.
    from ltpred.family import families_from_columns
    from ltpred.thresholds import pa_thresholds

    g, (fam_id, role, status, age) = _simulate_pa_calibration()
    lo, hi, ki, kp = pa_thresholds(status, age, pop_prev=0.1)

    mix = families_from_columns(fam_id, role, lo, hi, K_i=ki, K_pop=kp)
    est = estimate_liability(mix, h2=0.5, method="pa", use_mixture=True).est["genetic"]
    interval = families_from_columns(fam_id, role, lo, hi)   # same bounds, no mixture
    est0 = estimate_liability(interval, h2=0.5, method="pa",
                              use_mixture=False).est["genetic"]

    slope = np.cov(g, est)[0, 1] / np.var(est)
    slope0 = np.cov(g, est0)[0, 1] / np.var(est0)
    assert np.corrcoef(g, est)[0, 1] > 0.50            # not degraded (pre-fix: ~0.47)
    assert abs(float(np.mean(est - g))) < 0.45         # no blow-up (pre-fix bias ~+0.84)
    assert abs(slope - slope0) < 0.04, (slope, slope0)  # calibrated like the exact model

    # the mixture on age bounds must closely reproduce the direct interval encoding --
    # the split is at the lifetime threshold, so the age bound only flags
    # censoring. Pre-fix these diverged (corr ~0.98, mean off by ~0.6).
    assert np.corrcoef(est, est0)[0, 1] > 0.999
    assert abs(np.mean(est) - np.mean(est0)) < 0.05


def test_method_dispatch_and_multi_trait_error():
    t = float(stats.norm.isf(0.05))
    fam = Family("f", [Member("o", t, np.inf)])
    for m in ("pa", "pearson-aitken", "PA"):
        res = estimate_liability([fam], h2=0.5, method=m, out=("genetic",))
        assert res.est["genetic"][0] > 0
    # the former extra spellings are gone: one canonical name + one alias
    for m in ("aitken", "pearson_aitken"):
        with pytest.raises(ValueError, match="unknown method"):
            estimate_liability([fam], h2=0.5, method=m)
    with pytest.raises(NotImplementedError):
        estimate_liability([fam], h2=[0.5, 0.5], method="pa",
                           genetic_corrmat=np.eye(2), full_corrmat=np.eye(2))
    with pytest.raises(ValueError):
        estimate_liability([fam], h2=0.5, method="bogus")


def test_mixture_rejects_K_on_pinned_rows():
    # a pinned observation needs no censoring mixture; K's there can invert
    # the mixture interval and produce NaN moments
    t = float(stats.norm.isf(0.10))
    pin = 1.3
    cov = np.array([[0.5, 0.5], [0.5, 1.0]])
    with pytest.raises(ValueError, match="pinned"):
        pa_algorithm(cov, [-np.inf, pin], [np.inf, pin], target=0,
                     K_i=[np.nan, 0.02], K_pop=[np.nan, 0.10])
    with pytest.raises(ValueError, match="pinned"):
        pa_estimate_batched(cov, np.array([[-np.inf, pin]]),
                            np.array([[np.inf, pin]]), target=0,
                            K_is=np.array([[np.nan, 0.02]]),
                            K_pops=np.array([[np.nan, 0.10]]))
    fam = Family("f", [Member("o", t, np.inf),
                       Member("m", pin, pin, K_i=0.02, K_pop=0.10)])
    with pytest.raises(ValueError, match="pinned"):
        _estimate_liability_pa([fam], h2=0.5, use_mixture=True)
    from ltpred.estimate import estimate_liability_pa_arrays
    with pytest.raises(ValueError, match="pinned"):
        estimate_liability_pa_arrays(
            ["o", "m"], np.array([[-np.inf, pin]]), np.array([[np.inf, pin]]),
            h2=0.5,
            K_i=np.array([[np.nan, 0.02]]), K_pop=np.array([[np.nan, 0.10]]),
            use_mixture=True)


def test_mixture_allows_pinned_rows_with_nan_K():
    # the legitimate case: an onset-pinned case (NaN/NaN) alongside a
    # genuinely censored control still runs
    t = float(stats.norm.isf(0.10))
    pin = 1.3
    fam = Family("f", [Member("o", pin, pin),
                       Member("s1", -np.inf, t, K_i=0.02, K_pop=0.10)])
    res = _estimate_liability_pa([fam], h2=0.5, use_mixture=True)
    assert np.isfinite(res.est["genetic"][0])


def test_pa_entry_points_validate_bounds():
    # unlike rtmvnorm_gibbs the public PA entries never called validate_bounds:
    # NaN bounds propagated silently, and a reversed pair narrower than 1e-3 was
    # "sorted" by the narrow-interval quadrature
    h2 = 0.5
    cov = np.array([[h2, h2], [h2, 1.0]])
    with pytest.raises(ValueError, match="NaN"):
        pa_algorithm(cov, [-np.inf, np.nan], [np.inf, np.inf])
    with pytest.raises(ValueError, match="reversed bounds"):
        pa_algorithm(cov, [-np.inf, 1.0], [np.inf, 0.9995])
    with pytest.raises(ValueError, match="NaN"):
        pa_estimate_batched(cov, [[-np.inf, np.nan]], [[np.inf, np.inf]])
    with pytest.raises(ValueError, match="reversed bounds"):
        pa_estimate_batched(cov, [[-np.inf, 1.0]], [[np.inf, 0.9995]])


@pytest.mark.parametrize(
    "cov,match",
    [(np.array([[np.nan, 0.0], [0.0, 1.0]]), "finite"),
     (np.array([[np.inf, 0.0], [0.0, 1.0]]), "finite"),
     (np.array([[1.0, 0.9], [0.1, 1.0]]), "symmetric"),
     (np.array([[1.0, 2.0], [2.0, 1.0]]), "positive-semidefinite"),
     (np.diag([1.0, 0.0]), "strictly positive"),
     (np.zeros((2, 3)), "square")],
)
def test_pa_entry_points_validate_covariance(cov, match):
    # Unlike Gibbs, PA accepts singular PSD matrices, but an indefinite matrix is
    # not a covariance and zero marginal variance is unsupported by truncation.
    lo, hi = [-np.inf, 1.0], [np.inf, np.inf]
    with pytest.raises(ValueError, match=match):
        pa_algorithm(cov, lo, hi)
    with pytest.raises(ValueError, match=match):
        pa_estimate_batched(cov, [lo], [hi])


def test_pa_accepts_merely_psd_covariance():
    # A singular PSD covariance with positive marginal variances remains valid.
    psd = np.ones((2, 2))
    est, var = pa_algorithm(psd, [-np.inf, 1.0], [np.inf, np.inf])
    assert np.isfinite(est) and np.isfinite(var)
    est, var = pa_estimate_batched(psd, [[-np.inf, 1.0]], [[np.inf, np.inf]])
    assert np.isfinite(est[0]) and np.isfinite(var[0])


def test_pa_checks_symmetry_in_each_pairs_own_units():
    cov = np.diag([1e-12, 1e-12, 1.0])
    cov[0, 1] = 0.9e-12
    with pytest.raises(ValueError, match="symmetric"):
        pa_algorithm(cov, [-np.inf] * 3, [np.inf] * 3)


@pytest.mark.parametrize("scale", [1e-320, 1e-12, 1e-11, 1e8])
def test_pa_rejects_an_indefinite_covariance_at_any_scale(scale):
    # [[1, 2], [2, 1]] is no covariance in any units. A raw-scale tolerance
    # floored at one admitted it below 1e-10 and returned a standardised mean
    # of 1.596 with zero variance.
    cov = scale * np.array([[1.0, 2.0], [2.0, 1.0]])
    lo, hi = [-np.inf, np.sqrt(scale)], [np.inf, np.inf]
    with pytest.raises(ValueError, match="positive-semidefinite"):
        pa_algorithm(cov, lo, hi)
    with pytest.raises(ValueError, match="positive-semidefinite"):
        pa_estimate_batched(cov, [lo], [hi])


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e8])
def test_pa_accepts_singular_psd_covariance_at_any_scale(scale):
    # Correlation one is valid singular support; the scale-free check keeps it.
    est, var = pa_algorithm(scale * np.ones((2, 2)), [-np.inf, np.sqrt(scale)], [np.inf, np.inf])
    assert np.isfinite(est) and np.isfinite(var)


@pytest.mark.parametrize("fn", ["pa_algorithm", "pa_estimate_batched"])
@pytest.mark.parametrize("delta", [-2, +2])
def test_pa_entry_points_check_bounds_width(fn, delta):
    # Both public entry points fancy-index the bounds by a length-d
    # permutation. Before this check an over-wide bounds vector had its tail
    # silently dropped -- a confident wrong estimate on exactly the path where
    # a mis-packed column matrix is most likely -- and a short one raised a
    # bare IndexError. The F4 fix reached only the private role-array helpers.
    cov = np.eye(4) * 1.0
    cov[0, 1] = cov[1, 0] = 0.4
    d = cov.shape[0] + delta
    lo = np.full(d, -np.inf)
    hi = np.full(d, np.inf)
    with pytest.raises(ValueError, match=r"shape"):
        if fn == "pa_algorithm":
            pa_algorithm(cov, lo, hi)
        else:
            pa_estimate_batched(cov, lo[None, :], hi[None, :])


@pytest.mark.parametrize("target", [-1, 4, 99])
def test_pa_entry_points_check_target_range(target):
    # An out-of-range target used to reach np.delete/np.ix_ and fail obscurely.
    cov = np.eye(4)
    lo, hi = np.full(4, -np.inf), np.full(4, np.inf)
    with pytest.raises(ValueError, match="target"):
        pa_algorithm(cov, lo, hi, target=target)
    with pytest.raises(ValueError, match="target"):
        pa_estimate_batched(cov, lo[None, :], hi[None, :], target=target)


def test_pa_batched_rejects_1d_bounds():
    # (F,) instead of (F, d) is the natural single-family slip; it previously
    # produced an IndexError from inside the kernel.
    cov = np.eye(3)
    lo, hi = np.full(3, -np.inf), np.full(3, np.inf)
    with pytest.raises(ValueError, match=r"shape \(F, 3\)"):
        pa_estimate_batched(cov, lo, hi)


# --- Gaussian observation reduction before interval PA: analytic oracles
# --- (merged from tests/test_pa_reduction.py)

@pytest.mark.parametrize('h2', [.2, .5, .8])
@pytest.mark.parametrize('pin', [1., 3., 4.])
def test_pin_plus_interval_matches_conditional_gaussian_oracle(h2, pin):
    cov = construct_covmat_single(['o', 'm'], h2=h2).matrix
    # g and mother's o conditional on the proband's full-liability pin.
    retained = [0, 2]
    m = cov[retained, 1] * pin
    v = cov[np.ix_(retained, retained)] - np.outer(cov[retained, 1], cov[1, retained])
    upper = 2.
    selected = truncnorm(-np.inf, (upper-m[1])/np.sqrt(v[1,1]), loc=m[1], scale=np.sqrt(v[1,1]))
    beta = v[0,1]/v[1,1]
    oracle = (m[0]+beta*(selected.mean()-m[1]),
              v[0,0]+beta**2*(selected.var()-v[1,1]))
    assert pa_algorithm(cov, [-np.inf,pin,-np.inf], [np.inf,pin,upper]) == pytest.approx(oracle, abs=2e-13)


def test_all_pins_match_joint_gaussian_conditioning_and_pin_order():
    rng = np.random.default_rng(48231)
    B = rng.normal(size=(6,6)); cov = B @ B.T + np.eye(6)
    values = rng.normal(size=(7,5))
    lo=np.c_[np.full(7,-np.inf),values];hi=np.c_[np.full(7,np.inf),values]
    weights=np.linalg.solve(cov[1:,1:],cov[1:,0])
    m=values@weights;v=cov[0,0]-cov[0,1:]@weights
    actual=pa_estimate_batched(cov,lo,hi)
    np.testing.assert_allclose(actual[0],m,rtol=0,atol=2e-14)
    np.testing.assert_allclose(actual[1],v,rtol=0,atol=2e-14)
    order=[0,3,5,2,1,4]
    perm=pa_estimate_batched(cov[np.ix_(order,order)],lo[:,order],hi[:,order])
    np.testing.assert_allclose(perm,actual,rtol=0,atol=2e-14)


def test_unobserved_coordinates_are_marginalized_without_changing_order():
    rng=np.random.default_rng(831)
    B=rng.normal(size=(10,10));cov=B@B.T+np.eye(10)
    keep=[0,2,4,8]
    lo=np.full(10,-np.inf);hi=np.full(10,np.inf)
    lo[[2,8]]=[1.,-.4];hi[4]=.2
    full=pa_algorithm(cov,lo,hi)
    reduced=pa_algorithm(cov[np.ix_(keep,keep)],lo[keep],hi[keep])
    np.testing.assert_array_equal(full,reduced)


def test_mixed_masks_and_nonzero_target_match_separate_calls():
    rng=np.random.default_rng(53)
    B=rng.normal(size=(4,4));cov=B@B.T+np.eye(4)
    lo=np.array([[-np.inf,1,-np.inf,2],[-np.inf,-np.inf,-1,-np.inf],
                 [-np.inf,2,3,0],[-np.inf,-np.inf,-np.inf,-np.inf]])
    hi=np.array([[np.inf,1,.5,2],[np.inf,.2,np.inf,np.inf],
                 [np.inf,2,3,0],[np.inf,np.inf,np.inf,np.inf]])
    for target in range(4):
        batch=pa_estimate_batched(cov,lo,hi,target=target)
        separate=np.array([pa_algorithm(cov,l,u,target=target) for l,u in zip(lo,hi)]).T
        np.testing.assert_allclose(batch,separate,rtol=0,atol=1e-14)


def test_singular_compatible_pins_have_exact_deterministic_target():
    cov=np.ones((3,3))
    assert pa_algorithm(cov,[-np.inf,2,2],[np.inf,2,2]) == pytest.approx((2.,0.),abs=1e-14)
    with pytest.raises(ValueError,match='incompatible'):
        pa_algorithm(cov,[-np.inf,2,3],[np.inf,2,3])
    with pytest.raises(ValueError,match='deterministic'):
        pa_algorithm(cov,[-np.inf,2,-np.inf],[np.inf,2,1])


def test_repeated_singular_pins_reject_impossible_remaining_observation():
    # Spectral subtraction previously left a variance of 2.22e-16 and treated
    # an impossible interval as merely extremely unlikely, returning ~1.
    with pytest.raises(ValueError, match="deterministic"):
        pa_algorithm(np.ones((4, 4)), [-np.inf, 2., 2., -np.inf],
                     [np.inf, 2., 2., 1.])


def test_singular_pin_support_tolerance_tracks_roundoff_at_large_values():
    with pytest.raises(ValueError, match="incompatible"):
        pa_algorithm(np.ones((3, 3)), [-np.inf, 1e10, 1e10 + .1],
                     [np.inf, 1e10, 1e10 + .1])


def test_scaled_singular_pins_preserve_support_and_boundary_observations():
    factor = np.array([1., .3, .7, 1.3])
    cov = np.outer(factor, factor)
    lower = [-np.inf, .6, 1.4, -np.inf]
    assert pa_algorithm(cov, lower, [np.inf, .6, 1.4, 2.6]) == pytest.approx((2., 0.), abs=1e-14)
    with pytest.raises(ValueError, match="deterministic"):
        pa_algorithm(cov, lower, [np.inf, .6, 1.4, 1.3])


def test_floating_point_rank_one_covariances_reject_impossible_evidence():
    rng = np.random.default_rng(236)
    for _ in range(100):
        factor = rng.uniform(.1, 2., 4)
        cov = np.outer(factor, factor)
        lower = [-np.inf, 2 * factor[1], 2 * factor[2], -np.inf]
        with pytest.raises(ValueError, match="deterministic"):
            pa_algorithm(cov, lower,
                         [np.inf, 2 * factor[1], 2 * factor[2], factor[3]])
        actual = pa_algorithm(cov, lower,
                              [np.inf, 2 * factor[1], 2 * factor[2], 3 * factor[3]])
        assert actual == pytest.approx((2 * factor[0], 0.), abs=1e-13)


@pytest.mark.parametrize("epsilon", [1e-10, 1e-14, 1e-15])
def test_small_positive_conditional_variance_is_not_rounded_to_determinism(epsilon):
    cov = np.array([[1. + epsilon, 1.], [1., 1.]])
    mean, variance = pa_algorithm(cov, [-np.inf, 2.], [np.inf, 2.])
    assert mean == pytest.approx(2.)
    assert variance > 0.
    # Near machine precision, conditioning loses relative digits. It must
    # nevertheless preserve the positive support, not return a point mass.
    assert variance == pytest.approx(cov[0, 0] - 1., rel=.25)


@pytest.mark.parametrize("n_families", [None, 1, 129])
@pytest.mark.parametrize("epsilon", [1e-10, 1e-14])
def test_mixture_preserves_small_positive_target_variance(n_families, epsilon):
    # The independent control activates Algorithm M. Conditioning on the pin
    # leaves positive target variance, so its own lower bound must still apply.
    rho = 1. - epsilon
    cov = np.array([[1., rho, 0.], [rho, 1., 0.], [0., 0., 1.]])
    lower, upper = np.array([2.5, 2., -np.inf]), np.array([np.inf, 2., .8])
    ki, kp = np.array([np.nan, np.nan, .03]), np.array([np.nan, np.nan, .1])
    expected = pa_algorithm(cov, lower, upper)
    if n_families is None:
        mean, variance = pa_algorithm(cov, lower, upper, K_i=ki, K_pop=kp)
    else:
        rows = lambda x: np.tile(x, (n_families, 1))
        mean, variance = pa_estimate_batched(
            cov, rows(lower), rows(upper), K_is=rows(ki), K_pops=rows(kp))
    assert np.all(mean >= lower[0]) and np.all(variance > 0.)
    np.testing.assert_allclose(mean, expected[0], rtol=1e-13)
    np.testing.assert_allclose(variance, expected[1], rtol=1e-12, atol=0.)


def test_mixture_folds_small_positive_relative_variance():
    # The relative's residual correlates r with the target. Truncating it two
    # conditional SDs above its mean gives closed-form regression moments.
    rho = 1. - 1e-14
    v = 1. - rho * rho
    r = .5
    cov = np.array([[1., r * np.sqrt(v), 0., 0.],
                    [r * np.sqrt(v), 1., rho, 0.],
                    [0., rho, 1., 0.], [0., 0., 0., 1.]])
    lower = np.array([-np.inf, 2. * rho + 2. * np.sqrt(v), 2., -np.inf])
    upper = np.array([np.inf, np.inf, 2., .8])
    ki = np.array([np.nan, np.nan, np.nan, .03])
    kp = np.array([np.nan, np.nan, np.nan, .1])
    mean, variance = pa_algorithm(cov, lower, upper, K_i=ki, K_pop=kp)
    cutoff = (lower[1] - 2. * rho) / np.sqrt(v)
    m, var = stats.truncnorm.stats(cutoff, np.inf, moments="mv")
    expected = (r * m, 1. + r * r * (var - 1.))
    assert (mean, variance) == pytest.approx(expected, rel=1e-8)


def test_singular_pin_block_does_not_discard_independent_small_variance():
    cov = np.array([[1e-20, 0., 0.], [0., 1., 1.], [0., 1., 1.]])
    assert pa_algorithm(cov, [-np.inf, 2., 2.], [np.inf, 2., 2.]) == pytest.approx(
        (0., 1e-20), rel=1e-14, abs=0.)


def test_small_variance_pins_are_not_lost_in_singular_block():
    # The independent low-variance pin matters for the target even though
    # the two ordinary-variance pins are redundant.
    cov = np.array([[1., 5e-11, 0., 0.], [5e-11, 1e-20, 0., 0.],
                    [0., 0., 1., 1.], [0., 0., 1., 1.]])
    assert pa_algorithm(cov, [-np.inf, 1e-10, 2., 2.],
                        [np.inf, 1e-10, 2., 2.]) == pytest.approx((.5, .75))


def test_target_pin_is_not_approximated_by_other_intervals():
    cov=np.array([[1.,.7],[.7,1.]])
    assert pa_algorithm(cov,[2.,-np.inf],[2.,.1]) == (2.,0.)


def test_empty_batch_and_all_unobserved():
    cov=np.array([[.5,.2],[.2,1.]])
    e,v=pa_estimate_batched(cov,np.empty((0,2)),np.empty((0,2)))
    assert e.size==v.size==0
    assert pa_algorithm(cov,[-np.inf,-np.inf],[np.inf,np.inf]) == pytest.approx((0.,.5))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("target", [0, 4, 34])
def test_long_observation_masks_match_individual_families_without_mutating_inputs(dtype, target):
    # Masks differ only near the end, beyond a machine word. Include pins,
    # absent rows, repeated patterns, and a target that is itself observed.
    d = 35
    cov = .15 * np.ones((d, d)) + .85 * np.eye(d)
    lower = np.full((12, d), -np.inf, dtype=dtype)
    upper = np.full((12, d), 1.3, dtype=dtype)
    upper[:, 0] = np.inf
    for f in range(12):
        lower[f, 1] = upper[f, 1] = 1.9 + .03 * f
        j = 30 + f % 5
        if f % 2:
            upper[f, j] = np.inf
        else:
            lower[f, j] = upper[f, j] = -.4 + .01 * f
    original = (lower.copy(), upper.copy(), cov.copy())
    lower.flags.writeable = upper.flags.writeable = cov.flags.writeable = False
    batch = pa_estimate_batched(cov, lower, upper, target=target)
    separate = np.array([pa_algorithm(cov, lo, hi, target=target)
                         for lo, hi in zip(lower, upper)]).T
    np.testing.assert_allclose(batch, separate, rtol=0, atol=3e-14)
    for actual, expected in zip((lower, upper, cov), original):
        np.testing.assert_array_equal(actual, expected)


def test_float32_bounds_keep_double_precision_after_pin_conditioning():
    cov = np.array([[.5, .5, .25], [.5, 1., .25], [.25, .25, 1.]])
    lower = np.array([[-np.inf, 2.7182818, -np.inf]], dtype=np.float32)
    upper = np.array([[np.inf, 2.7182818, .22345678]], dtype=np.float32)
    expected = pa_algorithm(cov, lower[0].astype(float), upper[0].astype(float))
    actual = pa_estimate_batched(cov, lower, upper)
    np.testing.assert_allclose([actual[0][0], actual[1][0]], expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("mixture", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_readonly_unreduced_batch_matches_scalar_calls(mixture, dtype):
    cov = np.array([[.5, .5, .25], [.5, 1., .25], [.25, .25, 1.]])
    lower = np.full((3, 3), -np.inf, dtype=dtype)
    upper = np.array([[np.inf, 1.5, 2.], [np.inf, 1.7, 1.4],
                      [np.inf, 1.9, 1.8]], dtype=dtype)
    ki, kp = np.full_like(lower, .02), np.full_like(lower, .1)
    ki[:, 0] = kp[:, 0] = np.nan
    for array in (cov, lower, upper, ki, kp):
        array.flags.writeable = False
    batch = pa_estimate_batched(cov, lower, upper,
                               K_is=ki if mixture else None,
                               K_pops=kp if mixture else None)
    separate = np.array([pa_algorithm(cov, lower[f], upper[f],
                                     K_i=ki[f] if mixture else None,
                                     K_pop=kp[f] if mixture else None)
                         for f in range(len(lower))]).T
    np.testing.assert_allclose(batch, separate, rtol=0, atol=1e-14)


def test_mixture_path_skips_absent_rows_like_deleted_rows(monkeypatch):
    # An absent row carries no bound and no mixture pair, so folding it must
    # be the identity: a family scores exactly what the same family scores
    # with those rows deleted from the input, not a last-ulp variation.
    import ltpred.pearson_aitken as pa
    monkeypatch.setattr(pa, "_PARALLEL_MIN_FAMILIES", 10 ** 9)
    cov = construct_covmat_single(fam_vec=["m", "f"], add_ind=True,
                                  h2=0.5).matrix        # g, o, m, f
    # family 0: case proband, both relatives absent; family 1: censored-control
    # proband (the K pair the mixture gate requires), both relatives absent
    lo4 = np.array([[-np.inf, 1.5, -np.inf, -np.inf],
                    [-np.inf, -np.inf, -np.inf, -np.inf]])
    hi4 = np.array([[np.inf, np.inf, np.inf, np.inf],
                    [np.inf, 2.0, np.inf, np.inf]])
    ki4 = np.array([[np.nan] * 4, [np.nan, .1, np.nan, np.nan]])
    kp4 = np.array([[np.nan] * 4, [np.nan, .25, np.nan, np.nan]])
    e4, v4 = pa_estimate_batched(cov, lo4, hi4, K_is=ki4, K_pops=kp4)
    # the same two families on the g/o principal block, relatives deleted
    cov2 = cov[np.ix_([0, 1], [0, 1])]
    lo2 = lo4[:, :2]
    hi2 = hi4[:, :2]
    ki2 = np.column_stack([ki4[:, 0], ki4[:, 1]])
    kp2 = np.column_stack([kp4[:, 0], kp4[:, 1]])
    e2, v2 = pa_estimate_batched(cov2, lo2, hi2, K_is=ki2, K_pops=kp2)
    np.testing.assert_array_equal(e4, e2)
    np.testing.assert_array_equal(v4, v2)


def test_pa_batched_serial_and_parallel_kernels_agree(monkeypatch):
    # Batches below _PARALLEL_MIN_FAMILIES run on serial kernel twins; the
    # two dispatch routes must return identical values, with and without the
    # censoring mixture (each family folds its own copy of the covariance).
    import ltpred.pearson_aitken as pa
    rng = np.random.default_rng(4)
    cov_obj = construct_covmat_single(fam_vec=["m", "f", "s1"], add_ind=True,
                                      h2=0.5)
    cov = cov_obj.matrix                       # g, o, m, f, s1
    case = rng.random((300, 5)) < .3
    lower = np.where(case, 1.5, -np.inf)
    upper = np.where(case, np.inf, 1.5)
    lower[:, 0], upper[:, 0] = -np.inf, np.inf     # target g unbounded
    lower[:, 1], upper[:, 1] = 1.5, np.inf         # proband always a case
    ki = np.where((~case) & (upper != np.inf), .02, np.nan)
    kp = np.where((~case) & (upper != np.inf), .1, np.nan)
    monkeypatch.setattr(pa, "_PARALLEL_MIN_FAMILIES", 10 ** 9)
    serial = pa_estimate_batched(cov, lower, upper)
    serial_mix = pa_estimate_batched(cov, lower, upper, K_is=ki, K_pops=kp)
    monkeypatch.setattr(pa, "_PARALLEL_MIN_FAMILIES", 1)
    parallel = pa_estimate_batched(cov, lower, upper)
    parallel_mix = pa_estimate_batched(cov, lower, upper, K_is=ki, K_pops=kp)
    np.testing.assert_array_equal(serial[0], parallel[0])
    np.testing.assert_array_equal(serial[1], parallel[1])
    np.testing.assert_array_equal(serial_mix[0], parallel_mix[0])
    np.testing.assert_array_equal(serial_mix[1], parallel_mix[1])


def test_mixture_weight_respects_finite_lower_bound():
    from scipy import integrate, stats
    mu, var, lower, K_i, K_pop = 0.3, 1.0, -0.4, 0.02, 0.1
    thr = -stats.norm.ppf(K_pop)
    mean, v = _tnorm_mixture(mu, var, lower, 5.0, K_i, K_pop)
    # independent integration of the two-component mixture on (lower, inf)
    pdf = lambda x: stats.norm.pdf(x, mu)
    ctrl = stats.norm.cdf(thr - mu) - stats.norm.cdf(lower - mu)
    fut = stats.norm.sf(thr - mu) * (K_pop - K_i) / K_pop
    w = ctrl / (ctrl + fut)
    m0 = integrate.quad(lambda x: x * pdf(x), lower, thr)[0] / ctrl
    m1 = integrate.quad(lambda x: x * pdf(x), thr, np.inf)[0] / stats.norm.sf(thr - mu)
    np.testing.assert_allclose(mean, w * m0 + (1 - w) * m1, rtol=1e-8)
    # a lower bound above the split leaves only the future-case component
    m, _ = _tnorm_mixture(mu, var, thr + 0.5, 5.0, K_i, K_pop)
    assert m > thr + 0.5


def _finite_lower_mixture_oracle(mu, var, lower, K_i, K_pop, split=None):
    """Integrate shifted moments, scaling out the negligible tail density."""
    from scipy.integrate import quad
    split = float(stats.norm.isf(K_pop)) if split is None else split
    width = split - lower
    future = (K_pop - K_i) / K_pop

    def integrand(y, power):
        return y**power * np.exp(-((lower - mu) * y + 0.5 * y*y) / var)

    moments = [quad(integrand, 0., width, args=(power,), epsabs=1e-13)[0]
               + future * quad(integrand, width, np.inf, args=(power,),
                               epsabs=1e-13)[0]
               for power in range(3)]
    shift = moments[1] / moments[0]
    return lower + shift, moments[2] / moments[0] - shift**2


@pytest.mark.parametrize("underflow", [False, True])
def test_mixture_tail_weights_match_scaled_integration(underflow):
    split = float(stats.norm.isf(.05))
    if underflow:
        # Both component probabilities underflow, but their ratio is ordinary.
        mu, var, lower = split - 40., 1., split - .01
    else:
        # Both ordinary CDFs round to one; the control component dominates.
        mu, var, lower = -1.9, .0975, 1.
    expected = _finite_lower_mixture_oracle(mu, var, lower, .025, .05)
    actual = _tnorm_mixture(mu, var, lower, stats.norm.isf(.025), .025, .05)
    np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=2e-11)


@pytest.mark.parametrize("width", [None, 1e-14])
@pytest.mark.parametrize("a", [0., 40.])
def test_narrow_mixture_mass_uses_physical_interval_width(width, a):
    from ltpred._mathfun import _norm_ppf
    K_pop = .05
    K_i = np.nextafter(K_pop, 0.)
    # Fix the exact split used by the kernel: a one-ulp quantile difference
    # would itself change these deliberately one-ulp intervals.
    split = -_norm_ppf(K_pop)
    lower = np.nextafter(split, -np.inf) if width is None else split - width
    mu = 0. if a == 0. else split - a
    expected = _finite_lower_mixture_oracle(mu, 1., lower, K_i, K_pop, split=split)
    actual = _tnorm_mixture(mu, 1., lower, 2., K_i, K_pop)
    np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=2e-11)


def test_narrow_mixture_with_no_future_cases_keeps_physical_variance():
    from ltpred._mathfun import _norm_ppf
    split = -_norm_ppf(.05)
    lower = np.nextafter(split, -np.inf)
    mean, variance = _tnorm_mixture(-40., 1., lower, 2., .05, .05)
    assert lower <= mean <= split
    assert variance == pytest.approx((split - lower)**2 / 12., rel=1e-12, abs=0.)


def test_kinship_mixture_tail_weights_match_independent_integration():
    from ltpred import estimate_liability_from_kinship
    # Identical genomes, independent residual environments. Conditioning on
    # the second full liability gives N(-1.9, .0975) for the first.
    result = estimate_liability_from_kinship(
        np.ones((2, 2)), lower=[1., -2.],
        upper=[stats.norm.isf(.025), -2.], h2=.95, out="full",
        use_mixture=True, K_i=[[.025, np.nan]], K_pop=[[.05, np.nan]])
    expected = _finite_lower_mixture_oracle(-1.9, .0975, 1., .025, .05)
    np.testing.assert_allclose([result[0][0], result[2][0]], expected,
                               rtol=2e-9, atol=2e-11)


def test_no_incidence_mixture_retains_small_variance_at_large_mean():
    # With Ki=0 and no lower bound, the mixture is the original Gaussian.
    # E[X^2] - E[X]^2 would erase its unit variance at this location.
    mean, var = _tnorm_mixture(1e8, 1., -np.inf, 2., 0., .1)
    assert mean == 1e8
    assert var == pytest.approx(1., abs=1e-12)


@pytest.mark.parametrize("target", [0, 2])
def test_unused_mixture_arrays_preserve_joint_pin_conditioning(target):
    cov = np.array([[1., .7, .7], [.7, 1., .8], [.7, .8, 1.]])
    lo, hi = np.array([-np.inf, -2., 2.]), np.array([np.inf, -2., np.inf])
    no_k = np.full(3, np.nan)
    expected = pa_algorithm(cov, lo, hi, target=target)
    assert pa_algorithm(cov, lo, hi, target=target,
                        K_i=no_k, K_pop=no_k) == expected
    batched = pa_estimate_batched(cov, lo[None], hi[None], target=target,
                                  K_is=no_k[None], K_pops=no_k[None])
    assert (batched[0][0], batched[1][0]) == expected


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mixed_cohort_preserves_inactive_family_pa_result(dtype):
    # The first family has a pin and one interval, hence an exact PA answer.
    # Another family's censoring mixture must not change its conditioning.
    families = [Family("plain", [Member("o", -2., -2.), Member("s1", 2., np.inf)]),
                Family("mixture", [Member("o", -np.inf, 1.645, K_i=.02, K_pop=.05),
                                    Member("s1", -np.inf, np.inf)])]
    expected = estimate_liability(families[:1], h2=.5, c2=.5, dtype=dtype)
    actual = estimate_liability(families, h2=.5, c2=.5, dtype=dtype, use_mixture=True)
    assert actual.genetic[0] == expected.genetic[0]
    assert actual.var["genetic"][0] == expected.var["genetic"][0]
    lo = np.array([[-2., 2.], [-np.inf, -np.inf]], dtype=dtype)
    hi = np.array([[-2., np.inf], [1.645, np.inf]], dtype=dtype)
    ki = np.array([[np.nan, np.nan], [.02, np.nan]], dtype=dtype)
    kp = np.array([[np.nan, np.nan], [.05, np.nan]], dtype=dtype)
    array = estimate_liability_pa_arrays(
        ["o", "s1"], lo, hi, .5, c2=.5, K_i=ki, K_pop=kp, use_mixture=True)
    assert array[0][0] == expected.genetic[0]
    assert array[1][0] == expected.var["genetic"][0]


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("mixture", [False, True])
@pytest.mark.parametrize("sign", [1., -1.])
def test_singular_interval_support_is_rejected(batched, mixture, sign):
    # X1 = +/-X0, so X0 >= 1 and +/-X1 <= 0 cannot both hold.
    cov = np.array([[1., sign], [sign, 1.]])
    lo = np.array([1., -np.inf if sign > 0 else 0.])
    hi = np.array([np.inf, 0. if sign > 0 else np.inf])
    if mixture:
        # Ki=Kpop: no future-case mass may relax the control's bound.
        cov = np.pad(cov, ((0, 1), (0, 1)))
        cov[-1, -1] = 1.
        lo = np.r_[lo, -np.inf]
        hi = np.r_[hi, 0.]
        ki = np.array([np.nan, np.nan, .5])
        kp = ki.copy()
    kwargs = ({"K_is": ki[None, :], "K_pops": kp[None, :]} if batched else
              {"K_i": ki, "K_pop": kp}) if mixture else {}
    with pytest.raises(ValueError, match="dependent interval"):
        if batched:
            pa_estimate_batched(cov, lo[None, :], hi[None, :], **kwargs)
        else:
            pa_algorithm(cov, lo, hi, **kwargs)


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("upper", [0., 3.])
def test_dependent_intervals_after_pins_are_outside_pa_domain(batched, upper):
    # X2 = X0 + X1. After X0=1, the two interval coordinates remain dependent.
    # upper=0 is impossible and upper=3 is feasible; neither is supported.
    cov = np.array([[1., 0., 1.], [0., 1., 1.], [1., 1., 2.]])
    lo, hi = np.array([1., 1., -np.inf]), np.array([1., np.inf, upper])
    with pytest.raises(ValueError, match="dependent interval"):
        if batched:
            pa_estimate_batched(cov, lo[None], hi[None])
        else:
            pa_algorithm(cov, lo, hi)


@pytest.mark.parametrize("batched", [False, True])
def test_singular_interval_rank_uses_tolerance_not_cholesky(batched):
    # X2=X0+X1 exactly, with Var(X0)=1 and Var(X1)=6. Cholesky can succeed
    # on the rounded correlation matrix even though these bounds are impossible.
    cov = np.array([[1., 0., 1.], [0., 6., 6.], [1., 6., 7.]])
    lo, hi = np.array([1., 1., -np.inf]), np.array([np.inf, np.inf, 0.])
    with pytest.raises(ValueError, match="dependent interval"):
        if batched:
            pa_estimate_batched(cov, lo[None], hi[None])
        else:
            pa_algorithm(cov, lo, hi)


def test_dependent_contradictory_pins_are_rejected_when_cholesky_succeeds():
    # X2 = X0 + X1, so pins 1, 1, 5 are impossible; the block's Cholesky
    # succeeds by rounding and used to skip the support check.
    base = np.array([[1., 0., 1.], [0., 6., 6.], [1., 6., 7.]])
    cov = np.zeros((4, 4))
    cov[1:, 1:] = base
    cov[0, 0] = 1.
    cov[0, 1:] = cov[1:, 0] = [.3, .3, .6]
    lo = np.array([-np.inf, 1., 1., 5.])
    hi = lo.copy()
    hi[0] = np.inf
    with pytest.raises(ValueError, match="incompatible"):
        pa_algorithm(cov, lo, hi)
    with pytest.raises(ValueError, match="incompatible"):
        pa_estimate_batched(cov, lo[None], hi[None])
    lo[3] = hi[3] = 2.0
    assert pa_algorithm(cov, lo, hi)[0] == pytest.approx(.35, abs=1e-9)


@pytest.mark.parametrize("s", [.25, .5625, 1.])
def test_pinned_copy_of_a_lifetime_control_is_rejected_on_the_mixture_path(s):
    # Row 1 copies pinned row 2 (liability 2.0) but, with K_i == K_pop, must
    # lie below the lifetime threshold 1.28. The plain bound raised; the
    # mixture path accepted it. These s have exact square roots, so the
    # copy's conditional variance is exactly zero under every LAPACK; for
    # other s it is rounding noise near 1e-16, which the mixture keeps as
    # informative wherever LAPACK's Cholesky certifies the matrix (0.8.2).
    cov = np.array([[.5, .3, .3], [.3, s, s], [.3, s, s]])
    threshold = float(-stats.norm.ppf(.1))
    lo = np.array([-np.inf, -np.inf, 2.0])
    hi = np.array([np.inf, threshold, 2.0])
    k_i = np.array([np.nan, .1, np.nan])
    k_pop = k_i.copy()
    with pytest.raises(ValueError, match="deterministic liability"):
        pa_algorithm(cov, lo, hi, K_i=k_i, K_pop=k_pop)
    # With incidence remaining the row may be a future case: still accepted.
    k_i[1] = .05
    assert np.isfinite(pa_algorithm(cov, lo, hi, K_i=k_i, K_pop=k_pop)[0])


@pytest.mark.parametrize("K_pop, sd", [(1e-9, 1e-6), (1e-9, 1e-7), (1e-12, 1e-7)])
def test_mixture_variance_keeps_its_digits_at_a_large_mean(K_pop, sd):
    # E[X^2] - E[X]^2 at a mean near 6 and sd 1e-7 lost the variance (0.71 or
    # 2.1 times the truth); the centred form keeps it.
    from ltpred.pearson_aitken import _tnorm_mixture
    split = float(-stats.norm.ppf(K_pop))
    mean, var = _tnorm_mixture(split - .3 * sd, sd * sd, -np.inf, split + 5 * sd,
                               K_pop / 2, K_pop)
    control, future = stats.norm.cdf(.3), stats.norm.sf(.3) * .5
    p, q = control / (control + future), future / (control + future)
    m0, v0 = truncnorm.stats(-np.inf, .3, moments="mv")
    m1, v1 = truncnorm.stats(.3, np.inf, moments="mv")
    expected = p * v0 + q * v1 + p * q * (m0 - m1) ** 2
    assert var / sd ** 2 == pytest.approx(float(expected), rel=1e-6)


@pytest.mark.parametrize("batched", [False, True])
def test_pa_rejects_masked_covariance(batched):
    cov = np.ma.array([[1., .5], [.5, 1.]], mask=[[False, True], [True, False]])
    lo, hi = [-np.inf, 1.], [np.inf, 1.]
    with pytest.raises(ValueError, match="masked"):
        if batched:
            pa_estimate_batched(cov, [lo], [hi])
        else:
            pa_algorithm(cov, lo, hi)


@pytest.mark.parametrize("fraction", [0., .9, 1.])
def test_mixture_conditions_pins_before_intervals(fraction):
    # Mother pinned at t. A sibling above the lifetime threshold is diagnosed
    # with probability fraction. The other sibling supplies no information.
    h, t, K = .8, 3., .2
    cov = construct_covmat_single(["m", "s1", "s2"], h2=h).matrix
    lo = np.array([-np.inf, -np.inf, t, -np.inf, -np.inf])
    hi = np.array([np.inf, np.inf, t, stats.norm.isf(K), 2.])
    ki = np.array([np.nan, np.nan, np.nan, K * fraction, 0.])
    kp = np.array([np.nan, np.nan, np.nan, K, K])
    a = h / 2
    sd = np.sqrt(1 - a*a)
    z = (hi[3] - a*t) / sd
    weight = fraction * stats.norm.pdf(z) / (1 - fraction * stats.norm.sf(z))
    slope = (a - a*a) / sd
    expected = (a*t - slope*weight, h - a*a - slope**2 * weight * (z + weight))
    assert pa_algorithm(cov, lo, hi, K_i=ki, K_pop=kp) == pytest.approx(expected, abs=1e-14)
    rows = lambda a: np.tile(a, (129, 1))
    mean, var = pa_estimate_batched(cov, rows(lo), rows(hi), K_is=rows(ki), K_pops=rows(kp))
    np.testing.assert_allclose(mean, expected[0], rtol=0, atol=1e-14)
    np.testing.assert_allclose(var, expected[1], rtol=0, atol=1e-14)


def test_mixture_validation_skips_unbounded_control_quantiles(monkeypatch):
    import ltpred._mathfun as mathfun
    calls = []
    quantile = mathfun.ndtri
    monkeypatch.setattr(mathfun, "ndtri", lambda p: calls.append(np.size(p)) or quantile(p))
    kw = dict(K_i=[[.02, .03]], K_pop=[[.1, .1]], use_mixture=True)
    estimate_liability_pa_arrays(["o", "m"], [[-np.inf, -np.inf]], [[2., 2.]], .5, **kw)
    assert not calls
    with pytest.raises(ValueError, match="lower <"):
        estimate_liability_pa_arrays(["o", "m"], [[-np.inf, 1.5]], [[2., 2.]], .5, **kw)
    assert calls == [1]


def test_pa_missingness_does_not_repeat_pin_solves(monkeypatch):
    roles = ["o", "m", "f"] + [f"s{i}" for i in range(1, 8)]
    n = 64
    lo = np.full((n, len(roles)), -np.inf)
    hi = np.ones_like(lo)
    lo[:, :2] = hi[:, :2] = np.arange(2*n).reshape(n, 2) / n
    hi[:, 4:] = np.where(np.arange(n)[:, None] & (1 << np.arange(6)), np.inf, 1.)
    single = [estimate_liability_pa_arrays(roles, l[None], u[None], .5)
              for l, u in zip(lo, hi)]
    calls = []
    factor = np.linalg.cholesky
    monkeypatch.setattr(np.linalg, "cholesky", lambda a: calls.append(len(a)) or factor(a))
    result = estimate_liability_pa_arrays(roles, lo, hi, .5)
    np.testing.assert_allclose(result, np.array(single)[:, :, 0].T, rtol=0, atol=1e-14)
    assert calls.count(2) == 1


@pytest.mark.parametrize("mixture", [False, True])
@pytest.mark.parametrize("n", [1, 129])
def test_pa_both_targets_share_one_fold(monkeypatch, n, mixture):
    # The full target is available at the last update of the genetic target.
    # Include missing own status and, in the hybrid design, onset pins.
    import ltpred.estimate as estimator
    families = []
    for i in range(n):
        own = (-np.inf, np.inf) if i % 2 == 0 else (1.2, 1.2 if mixture else np.inf)
        mother = (2., 2.) if mixture and i % 3 == 0 else (1., np.inf)
        families.append(Family(i, [Member("m", *mother), Member("o", *own),
                                   Member("s1", -np.inf, 1.5, K_i=.03, K_pop=.1)]))
    names = ("full", "genetic")
    expected = [estimate_liability(families, .6, out=name, use_mixture=mixture)
                for name in names]
    launches = []
    original = estimator.pa_estimate_batched
    monkeypatch.setattr(estimator, "pa_estimate_batched",
                        lambda *a, **k: launches.append(1) or original(*a, **k))
    actual = estimate_liability(families, .6, out=names, use_mixture=mixture)
    for name, result in zip(names, expected):
        np.testing.assert_array_equal(actual.est[name], result.est[name])
        np.testing.assert_array_equal(actual.var[name], result.var[name])
    assert len(launches) <= 1


@pytest.mark.parametrize("mix", [False, True])
@pytest.mark.parametrize("cov,pins", [
    (np.full((2, 2), .5), [2.]),
    (np.array([[2., 2., 0.], [2., 3., -1.], [0., -1., 1.]]), [1., 1.]),
    (np.array([[1., .5, .5], [.5, .5, 0.], [.5, 0., .5]]), [1., 1.]),
])
def test_exact_dependent_pins_survive_scale_change(cov, pins, mix):
    # The first coordinate must equal 2, both for a copy and for G+E.
    lo, hi = np.array([-np.inf, *pins]), np.array([stats.norm.isf(.1), *pins])
    ks = np.array([.1] + [np.nan] * len(pins))
    with pytest.raises(ValueError, match="deterministic"):
        pa_algorithm(cov, lo, hi, **(dict(K_i=ks, K_pop=ks) if mix else {}))
    with pytest.raises(ValueError, match="deterministic"):
        pa_estimate_batched(cov, lo[None], hi[None],
                            **(dict(K_is=ks[None], K_pops=ks[None]) if mix else {}))


def test_mixture_split_uses_kernel_quantile():
    from ltpred._mathfun import _norm_ppf
    p = .02
    split = -_norm_ppf(p)
    # SciPy's split is one ulp higher here. With no remaining incidence a
    # lower bound at the kernel split leaves no continuous control support.
    with pytest.raises(ValueError, match="lower <"):
        pa_algorithm([[1.]], [split], [3.], K_i=[p], K_pop=[p])
    lo = np.nextafter(split, -np.inf)
    mean, var = pa_algorithm([[1.]], [lo], [3.], K_i=[p], K_pop=[p])
    assert lo <= mean <= split
    assert var == pytest.approx((split - lo)**2 / 12, rel=1e-12, abs=0.)


@pytest.mark.parametrize("p,lower", [(.02, 2.0537488), (.4, .25334707)])
def test_float32_lifetime_control(p, lower):
    p, lower = np.float32(p), np.float32(lower)
    k = np.array([[p]])
    mean, _ = pa_estimate_batched([[1.]], np.array([[lower]]), np.array([[3.]], np.float32),
                                  K_is=k, K_pops=k)
    assert float(lower) <= mean[0] <= stats.norm.isf(float(p))
