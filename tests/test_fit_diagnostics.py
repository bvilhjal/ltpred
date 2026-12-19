"""Accuracy at the limits of the moment and tetrachoric fits."""

import math
import warnings

import numpy as np
import pytest

from ltpred import (fit_heritability, fit_variance_components,
                    simulate_under_LTM_single, tetrachoric_table)


@pytest.mark.jit_required
@pytest.mark.parametrize("fitter", [fit_heritability, fit_variance_components])
def test_dependent_batches_warn_without_changing_estimates(fitter):
    families = simulate_under_LTM_single(
        fam_vec=["m", "f", "s1"], n_sim=512, h2=.2, pop_prev=.01, seed=1).families
    kwargs = {} if fitter is fit_heritability else {"components": ("A",)}
    with pytest.warns(RuntimeWarning) as caught:
        fit = fitter(families, sampling="population", n_iter=500, burn_in=150,
                     seed=100000, **kwargs)
    assert any("batch" in str(w.message) and "Monte Carlo" in str(w.message)
               for w in caught)
    assert any("rare" in str(w.message) and "1%" in str(w.message) for w in caught)
    if fitter is fit_heritability:
        samples, estimate, se = fit.samples, fit.h2, fit.h2_se
    else:
        samples, estimate, se = fit.traces["A"], fit.components["A"], fit.se["A"]
    # 350 retained updates, 19 complete batches of 18 for the MC diagnostic.
    batches = samples[:342].reshape(19, 18).mean(axis=1)
    assert np.corrcoef(batches[1:], batches[:-1])[0, 1] > .7
    assert estimate == pytest.approx(samples.mean(), abs=1e-14)
    assert se == pytest.approx(batches.std(ddof=1) / math.sqrt(19), abs=1e-14)


def test_drift_screen_separates_shift_from_serial_dependence():
    from ltpred.fit import _check_fit_batches

    # One hundred batches of 100. Alternating fluctuations keep lag-one
    # autocorrelation negative even with the two end windows displaced.
    batches = np.tile([.49, .51], 50)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _check_fit_batches(batches.repeat(100)[:, None], ["A"],
                           [batches.std(ddof=1) / 10])
    batches[:25] -= .01
    batches[-25:] += .01
    assert np.corrcoef(batches[:-1], batches[1:])[0, 1] < 0
    with pytest.warns(RuntimeWarning, match="drift"):
        _check_fit_batches(batches.repeat(100)[:, None], ["A"],
                           [batches.std(ddof=1) / 10])


@pytest.mark.parametrize("major, minor", [(70_000, 1), (140_000, 1),
                                          (250_000, 1), (5_000_000, 0)])
@pytest.mark.parametrize("sign", [1, -1])
def test_tetrachoric_balanced_margin_limit(major, minor, sign):
    # For equal halves the discordance probability is acos(rho) / pi.
    table = (major, minor, minor, major) if sign > 0 else (minor, major, major, minor)
    fit = tetrachoric_table(*table, continuity_correction=(minor == 0))
    n = sum(table) + (2 if minor == 0 else 0)
    u = (2 * minor + (minor == 0)) / n
    angle = math.pi * u
    assert fit.n == sum(table)
    assert fit.rho == pytest.approx(sign * math.cos(angle), abs=2e-16)
    se = math.pi * math.sin(angle) * math.sqrt(u * (1 - u) / n)
    assert fit.se == pytest.approx(se, rel=1e-10, abs=0)


def test_tetrachoric_unrepresentable_interior_root_withholds_se():
    with pytest.warns(RuntimeWarning, match="rounds to"):
        fit = tetrachoric_table(10**9, 1, 1, 10**9)
    assert fit.rho == 1 and math.isnan(fit.se)


@pytest.mark.parametrize("prev", [.01, .99])
def test_rare_fit_caution_once_per_bootstrap_even_without_drift(prev):
    from ltpred import bootstrap_fit

    families = simulate_under_LTM_single(
        fam_vec=["m", "f"], n_sim=10, h2=.2, pop_prev=prev, seed=10).families
    # Four retained steps cannot support a trace diagnostic. The design
    # warning still applies, once on the observed families.
    def estimate(f):
        return fit_heritability(f, sampling="population", n_iter=8, burn_in=4,
                                inner_sweeps=1, seed=1).h2

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bootstrap_fit(families, estimate, n_boot=3, seed=1)
    rare = [w for w in caught if "rare" in str(w.message) and "fit_pairwise" in str(w.message)]
    assert len(rare) == 1
