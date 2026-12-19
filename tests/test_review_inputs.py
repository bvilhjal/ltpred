"""Regressions for input contracts and liability scaling."""

import math

import numpy as np
import pytest
from scipy import integrate, stats

from ltpred import (
    aalen_johansen_cip,
    age_thresholds,
    convert_age_to_cir,
    convert_age_to_thresh,
    convert_liability_to_aoo,
    liability_r2_from_z,
    liability_to_observed_h2,
    observed_to_liability_h2,
    pa_thresholds,
    pedigree_birth_times,
    probit_liability_r2,
    simulate_followup_records,
    simulate_under_LTM_multi,
    simulate_under_LTM_single,
    thresholds_from_cip,
)


@pytest.mark.parametrize("build", [age_thresholds, pa_thresholds])
def test_logistic_bounds_require_nonnegative_age(build):
    with pytest.raises(ValueError, match="age.*nonnegative"):
        build([1, 0], [-9, 20], 0.1)


def test_cip_bounds_require_nonnegative_age():
    with pytest.raises(ValueError, match=r"^age .*nonnegative"):
        thresholds_from_cip([1], [-9], [0, 80], [0, 0.1])


def test_cip_grid_requires_nonnegative_age():
    with pytest.raises(ValueError, match="cip_ages.*nonnegative"):
        thresholds_from_cip([0], [20], [-9, 80], [0, 0.1])


@pytest.mark.parametrize("evaluate,arg", [
    (convert_age_to_cir, 30),
    (convert_age_to_thresh, 30),
    (convert_liability_to_aoo, 2),
])
@pytest.mark.parametrize("param,bad", [
    ("slope", 0.0),
    ("slope", -0.125),
    ("slope", np.inf),
    ("mid_point", np.nan),
    ("mid_point", np.ma.array(60.0, mask=True)),
    ("slope", np.ma.array(0.125, mask=True)),
])
def test_logistic_curve_rejects_bad_controls(evaluate, arg, param, bad):
    with np.errstate(divide="ignore", invalid="ignore"):
        with pytest.raises(ValueError, match=param):
            evaluate(arg, 0.1, **{param: bad})


def test_standalone_logistic_curve_extends_below_age_zero():
    assert 0 < convert_age_to_cir(-9, 0.1) < convert_age_to_cir(0, 0.1)


@pytest.mark.parametrize("dtype,k_pop", [(np.float32, 0.1), (np.float32, 0.2),
                                       (np.float16, 0.3)])
def test_cip_endpoint_uses_source_precision(dtype, k_pop):
    ages = [0, 40, 80]
    query = [20, 40, 80]
    original = np.array([0, k_pop, k_pop], dtype=dtype)
    original.setflags(write=False)
    assert float(original[-1]) > k_pop
    bounds = thresholds_from_cip([0, 1, 0], query, ages, original, k_pop=k_pop)
    expected = thresholds_from_cip([0, 1, 0], query, ages, [0, k_pop, k_pop], k_pop=k_pop)
    for result, reference in zip(bounds, expected):
        np.testing.assert_array_equal(result, reference)
    higher = np.nextafter(dtype(k_pop), dtype(1.0))
    with pytest.raises(ValueError, match="below max"):
        thresholds_from_cip([0], [80], [0, 80], np.array([0, higher], dtype=dtype),
                            k_pop=k_pop)


_CONVERSION_ARGS = (
    (observed_to_liability_h2, dict(obs_h2=0.1, pop_prev=0.02, prop_cases=0.5)),
    (liability_to_observed_h2, dict(liab_h2=0.1, pop_prev=0.02, prop_cases=0.5)),
    (probit_liability_r2, dict(beta=0.2, maf=0.25)),
    (liability_r2_from_z, dict(z=3.0, n=1000, pop_prev=0.02, prop_cases=0.5)),
)


@pytest.mark.parametrize("convert,args,param", [
    pytest.param(convert, args, param, id=f"{convert.__name__}-{param}")
    for convert, args in _CONVERSION_ARGS for param in args
])
def test_conversions_reject_masked_inputs(convert, args, param):
    masked = dict(args, **{param: np.ma.array([args[param], args[param]], mask=[True, False])})
    with pytest.raises(ValueError, match=f"{param}.*masked"):
        convert(**masked)
    visible = dict(args, **{param: np.ma.array([args[param]] * 2, mask=False)})
    np.testing.assert_array_equal(convert(**visible), np.repeat(convert(**args), 2))


@pytest.mark.parametrize("k", [1e-8, 1e-160, 1e-165, np.nextafter(0.0, 1.0)])
def test_lee_factor_survives_extreme_prevalence(k):
    # For threshold t, integrate phi(t + u)/phi(t) over u >= 0.
    t = stats.norm.isf(k)
    mills, _ = integrate.quad(lambda u: math.exp(-t * u - 0.5 * u**2),
                              0, np.inf, epsabs=1e-14)
    expected = 4 * (mills * (1 - k))**2  # P = 0.5
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        liability = observed_to_liability_h2(0.2, k, 0.5)
        observed = liability_to_observed_h2(0.2 * expected, k, 0.5)
    assert liability == pytest.approx(0.2 * expected, rel=5e-14, abs=0)
    assert observed == pytest.approx(0.2, rel=5e-14, abs=0)


def test_integer_selectors_reject_masks():
    for cause, expected in [(1, 2/3), (2, 1/3)]:
        args = ([0, 0, 0], [1, 1, 1], [1, 1, 2])
        with pytest.raises(ValueError, match="cause.*masked"):
            aalen_johansen_cip(*args, cause=np.ma.array(cause, mask=True))
        assert aalen_johansen_cip(*args, cause=np.int32(cause)).values[-1] == expected


def test_family_count_rejects_mask():
    with pytest.raises(ValueError, match="n_sim.*masked"):
        simulate_under_LTM_single(n_sim=np.ma.array(4, mask=True), seed=41)
    assert len(simulate_under_LTM_single(n_sim=np.int32(4), seed=41).families) == 4


@pytest.mark.parametrize("param,value", [
    ("h2", [0.35, 0.4]),
    ("pop_prev", [0.1, 0.2]),
    ("rg", 0.5),
    ("residual_re", -0.35),
    ("sib_shared", [[0.15, 0.075], [0.075, 0.15]]),
    ("couple_shared", [[0.10, 0.02], [0.02, 0.10]]),
])
def test_two_trait_simulation_rejects_masked_model_parameters(param, value):
    with pytest.raises(ValueError, match=f"{param}.*masked"):
        simulate_under_LTM_multi(n_families=2, seed=41, **{param: np.ma.array(value, mask=True)})


@pytest.mark.parametrize("param,value", [
    ("admin_end", np.nan), ("admin_end", np.inf),
    ("register_start_year", np.nan), ("register_start_year", np.inf),
    ("birth_year_range", (1900, np.inf)), ("birth_year_range", (2000, 1900)),
])
def test_followup_simulation_rejects_bad_calendar(param, value):
    with pytest.raises(ValueError, match=param):
        simulate_followup_records(np.random.default_rng(41), 100, pop_prev=0.1,
                                  mid_point=60, slope=0.125, **{param: value})


def test_followup_allows_fixed_birth_year_and_empty_observation_window():
    args = dict(pop_prev=0.1, mid_point=60, slope=0.125,
                birth_year_range=(1970, 1970), admin_end=2000)
    sim = simulate_followup_records(np.random.default_rng(41), 10, **args)
    assert len(sim.age_exit) + sim.n_dropped == 10
    assert np.all((sim.age_exit > 0) & (sim.age_exit <= 30))
    empty = simulate_followup_records(np.random.default_rng(41), 10,
                                     register_start_year=2001, **args)
    assert len(empty.age_exit) == 0
    assert empty.n_dropped == 10


@pytest.mark.parametrize("param,value", [
    ("base_birth_year", np.nan), ("base_birth_year", np.inf),
    ("generation_years", np.inf), ("generation_years", 0.0),
    ("generation_years", -25.0),
])
def test_pedigree_birth_times_reject_bad_calendar(param, value):
    trio = (["dad", "mum", "child"], [None, None, "dad"], [None, None, "mum"])
    with pytest.raises(ValueError, match=param):
        pedigree_birth_times(*trio, **{param: value})
    np.testing.assert_array_equal(pedigree_birth_times(*trio), [1920, 1920, 1950])
