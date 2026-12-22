"""Fitting liability-scale heritability from family data (data-augmentation Gibbs).

The multi-trait genetic-correlation, factor-model, MCEM variance-component, and
significance-test fits moved to ``research/advanced_fitting.py``; their tests live
in ``research/tests/test_advanced_fitting.py``.
"""

import numpy as np
import pytest

from ltpred import (simulate_under_LTM_single, fit_heritability,
                    fit_variance_components)
from ltpred.family import Family, Member


@pytest.mark.parametrize("components", [("A",), ("A", "C")])
def test_missing_phenotypes_cannot_identify_components(components):
    fams = [Family(i, [Member("o", -np.inf if i % 2 else 0., 0. if i % 2 else np.inf),
                       Member("m", -np.inf, np.inf), Member("s1", -np.inf, np.inf)])
            for i in range(20)]
    with pytest.raises(ValueError, match="not identified from observed pairs"):
        fit_variance_components(fams, components, n_iter=10, burn_in=3, sampling="population")
    with pytest.raises(ValueError, match="not identified from observed pairs"):
        fit_heritability(fams, n_iter=10, burn_in=3, sampling="population")


@pytest.mark.slow
@pytest.mark.parametrize("h2_true", [0.3, 0.6])
def test_recovers_simulated_heritability(h2_true):
    sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1", "s2"], h2=h2_true,
                                    n_sim=2500, pop_prev=0.1, seed=3)
    res = fit_heritability(
        sim.families, n_iter=500, burn_in=150, inner_sweeps=5,
        damp=0.2, seed=1, sampling="population")
    assert res.h2 == pytest.approx(h2_true, abs=0.07)
    assert 0.0 < res.h2 < 1.0
    assert res.h2_se > 0
    assert res.samples.shape == (350,)
    assert res.trace.shape == (500,)


@pytest.mark.slow
def test_converges_from_different_inits():
    sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1"], h2=0.5, n_sim=3000,
                                    pop_prev=0.1, seed=4)
    lo = fit_heritability(
        sim.families, h2_init=0.15, n_iter=500, burn_in=150, seed=1,
        sampling="population").h2
    hi = fit_heritability(
        sim.families, h2_init=0.85, n_iter=500, burn_in=150, seed=1,
        sampling="population").h2
    assert abs(lo - hi) < 0.05          # the fit forgets its starting point


def test_fit_preparers_align_bounds_by_role():
    import importlib
    fit_mod = importlib.import_module("ltpred.fit")

    scalar = [
        Family(0, [Member("m", -1.0, 0.0), Member("f", 0.0, 1.0)]),
        Family(1, [Member("f", 0.2, 1.2), Member("m", -0.8, 0.2)]),
    ]
    expected_scalar = np.array([[0.0, -1.0], [0.2, -0.8]])
    group = fit_mod._prepare_component_group(scalar, [0, 1], ["A"])
    assert group["roles"] == ["f", "m"]
    assert np.allclose(group["lowers"], expected_scalar)


def test_fit_preparers_reject_nan_and_reversed_bounds():
    import importlib
    fit_mod = importlib.import_module("ltpred.fit")

    scalar = [Family(0, [Member("m", np.nan, np.inf),
                         Member("f", -np.inf, np.inf)])]
    with pytest.raises(ValueError, match="NaN"):
        fit_mod._prepare_component_group(scalar, [0], ["A"])


def test_lone_probands_raise():
    # no relatives -> no related pairs -> h2 not identified
    t = 1.64
    fams = [Family(i, [Member("o", -np.inf, t)]) for i in range(20)]
    with pytest.raises(ValueError, match="no related pairs"):
        fit_heritability(fams, n_iter=50, burn_in=10, sampling="population")


def test_empty_family_raises_before_fitting():
    t = 1.64
    fams = [Family(0, [Member("o", -np.inf, t), Member("m", t, np.inf)]),
            Family(1, [])]
    with pytest.raises(ValueError, match="no members"):
        fit_heritability(fams, n_iter=10, burn_in=4, sampling="population")
    with pytest.raises(ValueError, match="no members"):
        fit_variance_components(
            fams, ("A",), n_iter=10, burn_in=4, sampling="population")


def test_overlapping_pids_raise_and_unique_or_missing_pids_pass():
    # A shared mother across two fam_ids is the register-extraction pattern:
    # valid for per-proband scores, invalid for the iid-family moment fit.
    t = 1.64
    overlap = [
        Family(0, [Member("o", -np.inf, t, pid="p0"),
                   Member("m", t, np.inf, pid="mom")]),
        Family(1, [Member("o", t, np.inf, pid="p1"),
                   Member("m", -np.inf, t, pid="mom")]),
    ]
    with pytest.raises(ValueError, match="appears in families"):
        fit_heritability(overlap, n_iter=10, burn_in=4, sampling="population")
    with pytest.raises(ValueError, match="appears in families"):
        fit_variance_components(
            overlap, ("A",), n_iter=10, burn_in=4, sampling="population")

    twice = [Family(0, [Member("o", -np.inf, t, pid="same"),
                        Member("m", t, np.inf, pid="same")])]
    with pytest.raises(ValueError, match="more than once"):
        fit_heritability(twice, n_iter=10, burn_in=4, sampling="population")

    # numpy scalar vs python int must still count as one person
    overlap_np = [
        Family(0, [Member("o", -np.inf, t, pid=np.int64(10)),
                   Member("m", t, np.inf, pid=np.int64(99))]),
        Family(1, [Member("o", t, np.inf, pid=11),
                   Member("m", -np.inf, t, pid=99)]),
    ]
    with pytest.raises(ValueError, match="appears in families"):
        fit_heritability(overlap_np, n_iter=10, burn_in=4, sampling="population")

    unique = [Family(i, [Member("o", -np.inf, t, pid=f"p{i}"),
                         Member("m", t, np.inf, pid=f"m{i}")])
              for i in range(2)]
    fit_heritability(unique, n_iter=20, burn_in=6, inner_sweeps=1,
                     sampling="population")
    pidless = [Family(i, [Member("o", -np.inf, t), Member("m", t, np.inf)])
               for i in range(2)]
    fit_heritability(pidless, n_iter=20, burn_in=6, inner_sweeps=1,
                     sampling="population")


def test_variance_components_additive_matches_heritability():
    # single-component fit == fit_heritability (same data-augmentation)
    sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1", "s2"], h2=0.5,
                                    n_sim=150, pop_prev=0.1, seed=2)
    vc = fit_variance_components(
        sim.families, ("A",), n_iter=40, burn_in=12, seed=1,
        sampling="population")
    he = fit_heritability(
        sim.families, n_iter=40, burn_in=12, seed=1,
        sampling="population")
    assert vc.components["A"] == pytest.approx(he.h2, abs=1e-12)
    assert vc.residual == pytest.approx(1.0 - sum(vc.components.values()))
    assert vc.traces["A"].shape == (28,)
    np.testing.assert_allclose(vc.traces["A"], he.samples, rtol=0.0, atol=1e-12)


@pytest.mark.slow
def test_variance_components_recovers_A_and_C():
    # additive + common-environment: multiple HE regression separates them.
    # simulate liabilities with a full-sib shared-environment component directly.
    import numpy as np
    from ltpred.covariance import correct_positive_definite
    from ltpred.thresholds import liability_threshold
    from ltpred.fit import _component_matrix
    roles = ["m", "f", "s1", "s2", "s3", "s4"]
    a2, c2 = 0.4, 0.2
    Sig = (1 - a2 - c2) * np.eye(len(roles)) + a2 * _component_matrix(roles, "A") \
        + c2 * _component_matrix(roles, "C")
    Sig, _ = correct_positive_definite(Sig)
    rng = np.random.default_rng(0)
    liab = rng.multivariate_normal(np.zeros(len(roles)), Sig, size=3500)
    t = float(liability_threshold(0.1))
    fams = []
    for i in range(liab.shape[0]):
        members = [Member(r, (t if liab[i, c] > t else -np.inf),
                          (np.inf if liab[i, c] > t else t)) for c, r in enumerate(roles)]
        fams.append(Family(i, members))
    r = fit_variance_components(
        fams, ("A", "C"), n_iter=800, burn_in=250, seed=1,
        sampling="population")
    # a real C is recovered (not collapsed to 0, not absorbed into A); the bands
    # cover the estimator's sampling error at n=3500
    assert 0.28 < r.components["A"] < 0.52          # true 0.40
    assert 0.12 < r.components["C"] < 0.30          # true 0.20
    assert r.residual == pytest.approx(1.0 - a2 - c2, abs=0.12)


def test_variance_components_validates_input():
    sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1", "s2"], h2=0.5,
                                    n_sim=400, pop_prev=0.1, seed=1)
    with pytest.raises(ValueError, match="unknown component"):
        fit_variance_components(sim.families, ("A", "Z"), n_iter=50, burn_in=10)
    with pytest.raises(ValueError, match="unknown component"):        # D not supported
        fit_variance_components(sim.families, ("A", "D"), n_iter=50, burn_in=10)
    with pytest.raises(ValueError, match="duplicate"):
        fit_variance_components(sim.families, ("A", "A"), n_iter=50, burn_in=10)
    with pytest.raises(ValueError, match="at least one component"):
        fit_variance_components(sim.families, (), n_iter=50, burn_in=10)
    with pytest.raises(ValueError, match="burn_in"):
        fit_variance_components(sim.families, ("A",), n_iter=50)
    # C with no full-sib pairs -> not identified
    par = simulate_under_LTM_single(fam_vec=["m", "f"], h2=0.5, n_sim=300,
                                    pop_prev=0.1, seed=1)
    with pytest.raises(ValueError, match="not identified"):
        fit_variance_components(
            par.families, ("A", "C"), n_iter=100, burn_in=30,
            sampling="population")


def test_variance_components_is_he_only():
    # the MCEM/likelihood route moved to
    # research.advanced_fitting.fit_variance_components_mcem; fit_variance_components
    # is the Haseman-Elston moment fit only (no `method` switch), and its result
    # carries no likelihood fields.
    import dataclasses
    from ltpred.fit import VarCompResult
    sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1", "s2"], h2=0.5,
                                    n_sim=200, pop_prev=0.1, seed=8)
    with pytest.raises(TypeError):
        fit_variance_components(sim.families, ("A",), method="mcem",
                                n_iter=50, burn_in=10)
    assert {f.name for f in dataclasses.fields(VarCompResult)} == {
        "components", "residual", "se", "traces", "n_iter", "burn_in"}


@pytest.mark.slow
def test_bootstrap_fit_scalar_and_calibration():
    from ltpred import bootstrap_fit
    sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1", "s2"], h2=0.5,
                                    n_sim=800, pop_prev=0.1, seed=5)
    full = fit_heritability(
        sim.families, n_iter=400, burn_in=120, seed=1,
        sampling="population")
    bs = bootstrap_fit(sim.families,
                       lambda f: fit_heritability(
                           f, n_iter=400, burn_in=120, seed=1,
                           sampling="population").h2,
                       n_boot=12, seed=0)
    assert bs.estimate.shape == ()                       # scalar estimator -> 0-d
    assert bs.samples.shape == (12,)
    assert bs.se > 0
    assert bs.ci_low < float(bs.estimate) < bs.ci_high
    assert bs.ci_level == 0.95
    # the whole point: the bootstrap SE is far larger than the within-dataset se
    assert bs.se > 5 * full.h2_se


def test_bootstrap_fit_vector_statistic():
    from ltpred import bootstrap_fit, fit_variance_components
    sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1", "s2", "s3"], h2=0.5,
                                    n_sim=300, pop_prev=0.1, seed=6)
    bs = bootstrap_fit(
        sim.families,
        lambda f: np.array(list(fit_variance_components(
            f, ("A", "C"), n_iter=300, burn_in=100, seed=1,
            sampling="population").components.values())),
        n_boot=4, seed=1)
    assert bs.estimate.shape == (2,)
    assert bs.se.shape == (2,) and np.all(bs.se > 0)
    assert bs.ci_low.shape == (2,) and bs.ci_high.shape == (2,)


def test_bootstrap_fit_percentile_interval_and_sample_sd():
    from ltpred import bootstrap_fit

    families = [Family(i) for i in range(5)]
    result = bootstrap_fit(families, lambda f: np.mean([x.fam_id for x in f]),
                           n_boot=16, seed=2, ci_level=0.8)
    assert result.estimate == 2.0
    assert result.ci_low == pytest.approx(np.percentile(result.samples, 10.0), rel=1e-13)
    assert result.ci_high == pytest.approx(np.percentile(result.samples, 90.0), rel=1e-13)
    assert result.se == pytest.approx(result.samples.std(ddof=1), rel=1e-13)


def test_bootstrap_fit_rejects_one_family_and_bad_ci_level():
    from ltpred import bootstrap_fit
    with pytest.raises(ValueError, match="at least 2 families"):
        bootstrap_fit([Family(0)], lambda f: 0.0, n_boot=3)
    with pytest.raises(ValueError, match="ci_level"):
        bootstrap_fit([Family(0), Family(1)], lambda f: 0.0, n_boot=3, ci_level=1.5)


@pytest.mark.parametrize("n_boot", [0, 1])
def test_bootstrap_fit_requires_at_least_two_resamples(n_boot):
    from ltpred import bootstrap_fit

    families = [Family(0), Family(1)]
    with pytest.raises(ValueError, match="n_boot must be >= 2"):
        bootstrap_fit(families, lambda f: 0.0, n_boot=n_boot)


def test_bootstrap_fit_rejects_changing_statistic_shape():
    from ltpred import bootstrap_fit

    families = [Family(0), Family(1)]
    calls = 0

    def changing_shape(_families):
        nonlocal calls
        calls += 1
        return np.zeros(2 if calls == 1 else 3)

    with pytest.raises(ValueError, match="expected stable shape"):
        bootstrap_fit(families, changing_shape, n_boot=2, seed=0)


def test_bootstrap_fit_resamples_ipw_weights_with_families():
    from ltpred import bootstrap_fit

    families = [Family(i) for i in range(5)]
    weights = np.arange(1.0, 6.0)

    def aligned_mean(sampled_families, sampled_weights):
        expected = np.array([weights[fam.fam_id] for fam in sampled_families])
        assert np.array_equal(sampled_weights, expected)
        return sampled_weights.mean()

    result = bootstrap_fit(
        families, aligned_mean, weights=weights, n_boot=4, seed=0)
    assert result.estimate == pytest.approx(weights.mean())
    assert result.samples.shape == (4,)

    with pytest.raises(ValueError, match="one entry per family"):
        bootstrap_fit(
            families, aligned_mean, weights=weights[:-1], n_boot=2, seed=0)


def test_is_mates_predicate():
    from ltpred.fit import _is_mates
    assert _is_mates("m", "f") and _is_mates("f", "m")
    assert _is_mates("mgm", "mgf") and _is_mates("pgm", "pgf")
    # not mates: a parent and a grandparent, two sibs, an unrelated cross-couple
    assert not _is_mates("m", "mgm")
    assert not _is_mates("s1", "s2")
    assert not _is_mates("m", "pgf")
    assert not _is_mates("o", "m")


def test_component_matrix_rejects_non_psd(monkeypatch):
    # a bogus "vertical" environment shared by parent-offspring pairs chains across
    # generations (o-m and m-mgm share, but o-mgm do not) -> non-PSD -> rejected.
    from ltpred.fit import _component_matrix, _COMPONENT_OFFDIAG

    def vertical(a, b):
        chain = {frozenset({"o", "m"}), frozenset({"m", "mgm"})}
        return 1.0 if frozenset({a, b}) in chain else 0.0

    monkeypatch.setitem(_COMPONENT_OFFDIAG, "V", vertical)
    with pytest.raises(ValueError, match="positive-semidefinite"):
        _component_matrix(["o", "m", "mgm"], "V")
    # the two supported environment components are valid (PSD) partitions
    for comp in ("C", "M"):
        K = _component_matrix(["o", "s1", "m", "f", "mgm", "mgf"], comp)
        assert np.min(np.linalg.eigvalsh(K)) > -1e-8


def test_variance_component_preparer_keeps_exact_singular_kernels(simulate_variance_components):
    import importlib

    fit_mod = importlib.import_module("ltpred.fit")
    families = simulate_variance_components(["o", "s1", "m", "f"], {"A": 0.4, "C": 0.2},
                       10, seed=21)
    group = fit_mod._prepare_component_group(families, list(range(10)), ["A", "C"])
    roles = group["roles"]
    oi, si = roles.index("o"), roles.index("s1")
    assert group["K"]["C"][oi, si] == 1.0
    assert np.min(np.linalg.eigvalsh(group["K"]["C"])) > -1e-8
    mate_families = simulate_variance_components(["m", "f"], {"A": 0.4, "M": 0.2},
                            10, seed=23)
    mate_group = fit_mod._prepare_component_group(
        mate_families, list(range(10)), ["A", "M"])
    np.testing.assert_array_equal(
        mate_group["K"]["M"], np.ones((2, 2)))


def test_scalar_preparer_keeps_exact_additive_kernel(simulate_variance_components):
    import importlib

    fit_mod = importlib.import_module("ltpred.fit")
    families = simulate_variance_components(["o", "s1", "m", "f"], {"A": 0.4}, 10, seed=22)
    group = fit_mod._prepare_component_group(families, list(range(10)), ["A"])
    roles = group["roles"]
    expected = np.array([
        [fit_mod.get_relatedness(a, b, h2=1.0) for b in roles]
        for a in roles
    ])
    np.testing.assert_array_equal(group["K"]["A"], expected)


def test_c_component_groups_same_side_avuncular(simulate_variance_components):
    # a parent and their full sibs (aunts/uncles) form one sibship for C: the block
    # {m, mau1, mau2} must be a complete PSD block, not a non-PSD chain.
    from ltpred.fit import _is_full_sib, _component_matrix
    assert _is_full_sib("mau1", "mau2") and _is_full_sib("pau1", "pau2")
    assert _is_full_sib("m", "mau1") and _is_full_sib("f", "pau2")
    assert not _is_full_sib("mau1", "pau1")          # opposite sides: unrelated
    K = _component_matrix(["m", "mau1", "mau2"], "C")
    assert np.allclose(K, np.ones((3, 3)))           # full sibship block, not a chain
    assert np.min(np.linalg.eigvalsh(K)) > -1e-8
    # so fitting A+C on such a structure no longer trips the PSD guard
    fams = simulate_variance_components(["o", "m", "mau1", "mau2"], {"A": 0.4, "C": 0.2}, 300, seed=21)
    r = fit_variance_components(
        fams, ("A", "C"), n_iter=80, burn_in=25, seed=1,
        sampling="population")
    assert set(r.components) == {"A", "C"}


@pytest.mark.slow
def test_variance_components_recovers_couple_env(simulate_variance_components):
    # additive + couple (spousal) environment: M loads on the genetically-unrelated
    # mate pairs (m,f), (mgm,mgf), (pgm,pgf); A on the related pairs. The HE
    # regression separates them because mates have A=0.
    fam = ["o", "m", "f", "mgm", "mgf", "pgm", "pgf"]
    fams = simulate_variance_components(fam, {"A": 0.4, "M": 0.2}, 3500, seed=11)
    r = fit_variance_components(
        fams, ("A", "M"), n_iter=800, burn_in=250, seed=1,
        sampling="population")
    assert 0.28 < r.components["A"] < 0.52          # true 0.40
    assert 0.10 < r.components["M"] < 0.32          # true 0.20 (not collapsed / absorbed)
    assert r.residual == pytest.approx(1.0 - 0.4 - 0.2, abs=0.12)


@pytest.mark.slow
def test_variance_components_no_spurious_couple_env(simulate_variance_components):
    # purely additive data -> M should stay near 0 (no spurious couple environment)
    fam = ["o", "m", "f", "mgm", "mgf", "pgm", "pgf"]
    fams = simulate_variance_components(fam, {"A": 0.5}, 3500, seed=12)
    r = fit_variance_components(
        fams, ("A", "M"), n_iter=700, burn_in=200, seed=1,
        sampling="population")
    assert r.components["M"] < 0.10                 # true 0.0
    assert 0.38 < r.components["A"] < 0.62          # true 0.50, unbiased by fitting M


def test_variance_components_couple_env_needs_mate_pairs(simulate_variance_components):
    # M is identified only from mate pairs; a sib-only structure has none -> singular
    fams = simulate_variance_components(["o", "s1", "s2"], {"A": 0.5}, 400, seed=13)
    with pytest.raises(ValueError, match="not identified"):
        fit_variance_components(
            fams, ("A", "M"), n_iter=100, burn_in=30,
            sampling="population")


@pytest.mark.slow
def test_variance_components_joint_A_C_M_identified(simulate_variance_components):
    # a 3-generation pedigree identifies all three at once: A from the related pairs,
    # C from the full-sib excess (o,s1,s2), M from the mate pairs (m,f)/(mgm,mgf).
    fam = ["o", "s1", "s2", "m", "f", "mgm", "mgf"]
    fams = simulate_variance_components(fam, {"A": 0.35, "C": 0.2, "M": 0.15}, 4000, seed=14)
    r = fit_variance_components(
        fams, ("A", "C", "M"), n_iter=900, burn_in=300, seed=1,
        sampling="population")
    for comp in ("A", "C", "M"):
        assert r.components[comp] > 0.03            # none collapsed to the boundary
    assert 0.20 < r.components["A"] < 0.55          # true 0.35
    assert r.components["C"] < 0.40 and r.components["M"] < 0.40
    assert r.residual == pytest.approx(1.0 - 0.7, abs=0.15)


def test_init_chain_holds_extreme_pin_at_its_value():
    # regression: a pinned coordinate at |z| >~ 8.2 saturated the CDF-average
    # init and fell back to 0.0 -- and fixed coordinates are never resampled,
    # so the family was conditioned on 0.0 forever. The fit paths share the
    # sampler's _init_chain with a unit marginal SD (pre-standardised bounds).
    from ltpred.gibbs import _init_chain
    lowers = np.array([9.0, -np.inf])
    uppers = np.array([9.0, 0.0])
    x = _init_chain(lowers, uppers, np.ones(2))
    assert x[0] == 9.0                     # the pin, not the old 0.0 fallback
    assert np.isfinite(x).all()
    # a free coordinate far into the tail starts inside its interval
    x = _init_chain(np.array([9.0]), np.array([np.inf]), np.ones(1))
    assert 9.0 <= x[0] < np.inf


def test_prepare_group_starts_pinned_member_at_pin():
    import importlib
    fit_mod = importlib.import_module("ltpred.fit")
    fams = [Family(0, [Member("m", 9.0, 9.0), Member("f", -np.inf, 0.0)])]
    group = fit_mod._prepare_component_group(fams, [0], ["A"])
    assert group["x"][0, group["roles"].index("m")] == 9.0


def test_fit_heritability_validates_burn_in_and_h2_init():
    sim = simulate_under_LTM_single(fam_vec=["m", "s1"], h2=0.5, n_sim=30,
                                    pop_prev=0.1, seed=1)
    with pytest.raises(ValueError, match="burn_in"):
        fit_heritability(sim.families, n_iter=10, burn_in=10)
    with pytest.raises(ValueError, match="h2_init"):
        fit_heritability(sim.families, h2_init=1.5, n_iter=10, burn_in=6)
    with pytest.raises(ValueError, match="h2_init"):
        fit_heritability(sim.families, h2_init=-0.1, n_iter=10, burn_in=6)
    with pytest.raises(TypeError, match="h2_init.*bool"):
        fit_heritability(sim.families, h2_init=True, n_iter=10, burn_in=6)
    # valid inputs still run (4 post-burn-in samples is the _batch_means minimum)
    res = fit_heritability(
        sim.families, h2_init=0.5, n_iter=10, burn_in=6,
        inner_sweeps=1, seed=1, sampling="population")
    assert np.isfinite(res.h2)


@pytest.mark.parametrize(("n_iter", "burn_in"), [(3, 0), (5, 2), (10, 7)])
def test_fitters_require_four_retained_iterates_up_front(monkeypatch, n_iter,
                                                         burn_in):
    # _batch_means needs 4 retained iterates; reject before running the fit
    import importlib
    fit_mod = importlib.import_module("ltpred.fit")

    def never(*args, **kwargs):
        raise AssertionError("fit ran before the iteration controls were checked")

    monkeypatch.setattr(fit_mod, "_fit_component_engine", never)
    sim = simulate_under_LTM_single(fam_vec=["m", "s1"], h2=0.5, n_sim=30,
                                    pop_prev=0.1, seed=1)
    with pytest.raises(ValueError, match=r"n_iter - burn_in .* must be >= 4"):
        fit_heritability(sim.families, n_iter=n_iter, burn_in=burn_in,
                         sampling="population")
    with pytest.raises(ValueError, match=r"n_iter - burn_in .* must be >= 4"):
        fit_variance_components(sim.families, ("A",), n_iter=n_iter,
                                burn_in=burn_in, sampling="population")


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        ("n_iter", True, TypeError),
        ("n_iter", 10.0, TypeError),
        ("n_iter", 0, ValueError),
        ("burn_in", False, TypeError),
        ("burn_in", 1.0, TypeError),
        ("burn_in", -1, ValueError),
        ("inner_sweeps", True, TypeError),
        ("inner_sweeps", 1.0, TypeError),
        ("inner_sweeps", 0, ValueError),
    ],
)
def test_moment_fitters_require_strict_integer_iteration_controls(
        name, value, error):
    sim = simulate_under_LTM_single(
        fam_vec=["m", "s1"], h2=0.5, n_sim=10, pop_prev=0.1, seed=1)
    kwargs = {"n_iter": 10, "burn_in": 6, "inner_sweeps": 1, name: value}
    with pytest.raises(error, match=name):
        fit_heritability(sim.families, **kwargs)
    with pytest.raises(error, match=name):
        fit_variance_components(sim.families, ("A",), **kwargs)


@pytest.mark.parametrize(
    ("name", "value", "match"),
    [
        ("damp", 0.0, "damp"),
        ("damp", 1.1, "damp"),
        ("damp", np.nan, "damp"),
        ("eps", 0.0, "eps"),
        ("eps", 1e-13, "eps"),
        ("eps", 0.5, "eps"),
        ("eps", np.inf, "eps"),
    ],
)
def test_moment_fitters_validate_update_controls(name, value, match):
    sim = simulate_under_LTM_single(
        fam_vec=["m", "s1"], h2=0.5, n_sim=10, pop_prev=0.1, seed=1)
    kwargs = {name: value, "n_iter": 10, "burn_in": 6}
    with pytest.raises(ValueError, match=match):
        fit_heritability(sim.families, **kwargs)
    with pytest.raises(ValueError, match=match):
        fit_variance_components(sim.families, ("A",), **kwargs)


def test_moment_fitters_make_population_sampling_contract_explicit():
    import warnings

    sim = simulate_under_LTM_single(fam_vec=["m", "s1"], h2=0.5, n_sim=30,
                                    pop_prev=0.1, seed=1)
    with pytest.warns(RuntimeWarning, match="unascertained"):
        fit_heritability(sim.families, n_iter=10, burn_in=6,
                         inner_sweeps=1, seed=1)
    match = r"sampling='population' or sampling='ipw'.*cannot be reweighted at all"
    with pytest.raises(ValueError, match=match):
        fit_heritability(sim.families, sampling="case-control",
                         n_iter=10, burn_in=6)
    with pytest.raises(ValueError, match=match):
        fit_variance_components(sim.families, ("A",),
                                sampling="family-history",
                                n_iter=10, burn_in=6)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        fit_heritability(sim.families, sampling="population",
                         n_iter=10, burn_in=6, inner_sweeps=1, seed=1)
    assert not recorded


def test_moment_fitters_reject_coherent_person_specific_rectangles(coherent_bounds):
    # Personalised/pinned bounds are outside this implementation's validated
    # fitting scope. Their geometry alone triggers the guard; this test does
    # not establish bias or invalidate the total-expectation moment identity.
    fams = coherent_bounds(mixed_geometry=True)
    assert any(m.lower == m.upper for f in fams for m in f.members)
    assert any(np.isfinite(m.lower) and np.isfinite(m.upper) and m.lower < m.upper
               for f in fams for m in f.members)

    with pytest.raises(ValueError, match="single case/control threshold"):
        fit_heritability(fams, n_iter=20, burn_in=8, inner_sweeps=1, seed=1,
                         sampling="population")
    with pytest.raises(ValueError, match="single case/control threshold"):
        fit_variance_components(fams, ("A", "C"), n_iter=20, burn_in=8,
                                inner_sweeps=1, seed=1, sampling="population")


def test_general_rectangles_still_receive_standard_bounds_validation(coherent_bounds):
    fams = coherent_bounds()
    fams[0].members[0].lower = 1.0
    fams[0].members[0].upper = 0.0
    with pytest.raises(ValueError, match="reversed bounds"):
        fit_heritability(
            fams, n_iter=20, burn_in=8, seed=1, sampling="population")


def test_common_threshold_accepts_mixed_float32_float64_endpoints():
    sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1"], h2=0.5,
                                    pop_prev=0.1, n_sim=30, seed=1)
    threshold = next(float(endpoint)
                     for member in sim.families[0].members
                     for endpoint in (member.lower, member.upper)
                     if np.isfinite(endpoint))
    assert float(np.float32(threshold)) != float(np.float64(threshold))
    for i, family in enumerate(sim.families):
        endpoint = np.float32(threshold) if i % 2 else np.float64(threshold)
        for member in family.members:
            if np.isfinite(member.lower):
                member.lower = endpoint
            if np.isfinite(member.upper):
                member.upper = endpoint

    result = fit_heritability(
        sim.families, n_iter=20, burn_in=8, inner_sweeps=1, seed=1,
        sampling="population")
    assert np.isfinite(result.h2)


def _cc_family(fid, roles, statuses, threshold):
    """One family with common-threshold case/control bounds."""
    return Family(fid, [Member(r, threshold if st else -np.inf,
                               np.inf if st else threshold)
                        for r, st in zip(roles, statuses)])


def test_population_case_rate_guard_catches_proband_ascertainment():
    # `sampling="population"` used to be an honour system: it checked a string,
    # not the data, so a case/control cohort fitted straight through to a fixed
    # point at the clamp. The thresholds themselves assert the prevalence, so
    # the claim is checkable -- and must be checked, because the failure is
    # severe and silent (on ascertained data with true h2=0 the fitter returns
    # h2=1.0).
    from ltpred.thresholds import liability_threshold
    t = float(liability_threshold(0.05))
    roles = ["o", "m", "f", "s1"]
    rng = np.random.default_rng(0)

    # every proband affected; relatives at the population rate
    fams = [_cc_family(i, roles, [True] + list(rng.random(3) < 0.05), t)
            for i in range(800)]
    with pytest.raises(ValueError, match="not consistent with sampling='population'") as error:
        fit_heritability(fams, n_iter=50, burn_in=10, sampling="population")
    assert "Role 'o'" in str(error.value)


def test_population_case_rate_guard_flags_relatives_not_just_the_proband():
    # Selection on family history leaves the proband at the population rate and
    # enriches the RELATIVES, so a guard that only looked at `o` would miss it.
    from ltpred.thresholds import liability_threshold
    t = float(liability_threshold(0.05))
    roles = ["o", "m", "f", "s1"]
    rng = np.random.default_rng(1)
    fams = [_cc_family(i, roles,
                       [rng.random() < 0.05, True] + list(rng.random(2) < 0.05), t)
            for i in range(800)]
    with pytest.raises(ValueError, match=r"Role 'm'"):
        fit_heritability(fams, n_iter=50, burn_in=10, sampling="population")


def test_population_case_rate_guard_passes_genuine_population_samples():
    # Specificity is the property that matters most: a false positive refuses a
    # legitimate analysis. Nothing here may raise.
    for n_fam, prev, seed in [(400, 0.05, 3), (1200, 0.10, 4), (1200, 0.20, 5)]:
        sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1", "s2"], h2=0.5,
                                        n_sim=n_fam, pop_prev=prev, seed=seed)
        res = fit_heritability(sim.families, n_iter=120, burn_in=40, seed=1,
                               sampling="population")
        assert 0.0 < res.h2 < 1.0


@pytest.mark.slow
def test_population_case_rate_guard_survives_bootstrap_resampling():
    # bootstrap_fit re-runs the estimator on resamples centred on the COHORT's
    # rate rather than on K, so their z carries the cohort's own sampling error
    # as an offset. At a z bar of 4 this fired on a legitimate 1500-family
    # cohort; the bar is 6 so that the bootstrap stays usable.
    from ltpred import bootstrap_fit
    sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1", "s2"], h2=0.5,
                                    n_sim=1500, pop_prev=0.1, seed=5)
    bs = bootstrap_fit(sim.families,
                       lambda f: fit_heritability(f, n_iter=120, burn_in=40,
                                                  seed=1,
                                                  sampling="population").h2,
                       n_boot=12, seed=0)
    assert bs.samples.shape == (12,)


def test_population_case_rate_guard_covers_variance_components():
    from ltpred import fit_variance_components
    from ltpred.thresholds import liability_threshold
    t = float(liability_threshold(0.05))
    roles = ["o", "m", "f", "s1", "s2", "s3"]
    rng = np.random.default_rng(2)
    fams = [_cc_family(i, roles, [True] + list(rng.random(5) < 0.05), t)
            for i in range(800)]
    with pytest.raises(ValueError, match="not consistent with sampling='population'"):
        fit_variance_components(fams, ("A", "C"), n_iter=50, burn_in=10,
                                sampling="population")


@pytest.mark.slow
def test_ipw_recovers_h2_under_case_control_ascertainment():
    # The augmentation for a GIVEN family with GIVEN statuses is already the
    # right conditional distribution; selection breaks the *mix* of families,
    # which is exactly what inverse-probability weighting repairs.
    import ltpred.fit as fit_mod
    from ltpred.thresholds import liability_threshold
    K, q, n = 0.05, 0.5, 3000
    t = float(liability_threshold(K))
    roles = ["o", "m", "f", "s1"]
    rng = np.random.default_rng(4)
    from ltpred.covariance import correct_positive_definite
    from ltpred.fit import _component_matrix
    Sig, _ = correct_positive_definite(
        0.5 * _component_matrix(roles, "A") + 0.5 * np.eye(4))

    keep_p = K * (1 - q) / (q * (1 - K))
    fams, w = [], []
    while len(fams) < n:
        liab = rng.multivariate_normal(np.zeros(4), Sig, size=40_000)
        st = liab > t
        keep = st[:, 0] | (rng.random(st.shape[0]) < keep_p)
        for row in st[keep]:
            if len(fams) >= n:
                break
            fams.append(_cc_family(len(fams), roles, row, t))
            w.append(1.0 if row[0] else 1.0 / keep_p)
    w = np.asarray(w)

    # unguarded, this cohort pins at the clamp -- that is the thing being fixed
    original = fit_mod._assert_population_case_rate
    fit_mod._assert_population_case_rate = lambda *a, **k: None
    try:
        naive = fit_heritability(fams, n_iter=600, burn_in=200, seed=2,
                                 sampling="population").h2
    finally:
        fit_mod._assert_population_case_rate = original
    assert naive > 0.9

    ipw = fit_heritability(fams, n_iter=600, burn_in=200, seed=2,
                           sampling="ipw", weights=w).h2
    assert 0.35 < ipw < 0.65, ipw            # truth 0.5
    assert ipw < naive - 0.3


def test_ipw_marginal_check_warns_on_gross_weighted_mismatch():
    # Ascertainment through an affected proband makes even the proband marginal
    # impossible to recalibrate in this constructed design. The fitter sees
    # only sampled families, so its diagnostic cannot establish that design.
    from ltpred.thresholds import liability_threshold
    t = float(liability_threshold(0.05))
    roles = ["o", "m", "f", "s1"]
    rng = np.random.default_rng(6)
    fams = [_cc_family(i, roles, [True] + list(rng.random(3) < 0.05), t)
            for i in range(800)]
    with pytest.warns(RuntimeWarning, match="descriptive IPW case-rate discrepancy"):
        fit_heritability(fams, n_iter=50, burn_in=10, sampling="ipw",
                         weights=np.ones(len(fams)))


@pytest.mark.parametrize("fitter", [fit_heritability, fit_variance_components])
def test_valid_ipw_design_can_have_no_sampled_cases(fitter):
    from scipy.stats import binom
    from ltpred.thresholds import liability_threshold

    # Cases are included with probability .01, controls with probability 1.
    # Independent selected families have this exact case probability; observing
    # zero cases is common, although population prevalence and positivity hold.
    n, prevalence, case_inclusion = 2000, .05, .01
    selected_prevalence = prevalence * case_inclusion / (
        1 - prevalence + prevalence * case_inclusion)
    assert binom.pmf(0, n, selected_prevalence) > .3
    threshold = float(liability_threshold(prevalence))
    families = [_cc_family(i, ["o", "m"], [False, i < 100], threshold)
                for i in range(n)]
    # Every sampled proband is a control, so every correct reciprocal
    # inclusion probability is 1. Unseen cases would have weight 100.
    kwargs = {"components": ("A",)} if fitter is fit_variance_components else {}
    with pytest.warns(RuntimeWarning, match="descriptive IPW") as caught:
        result = fitter(families, sampling="ipw", weights=np.ones(n),
                        n_iter=10, burn_in=4, inner_sweeps=1, seed=1, **kwargs)
    assert any("uncalibrated" in str(w.message) for w in caught)
    value = result.h2 if fitter is fit_heritability else result.components["A"]
    assert np.isfinite(value)


@pytest.mark.parametrize("fitter", [fit_heritability, fit_variance_components])
def test_moment_fitters_accept_single_column_bounds(fitter):
    from ltpred import families_from_columns

    # The public column converter preserves an explicit one-trait axis.
    # Both accepted representations must feed the same latent chain.
    states = np.array([[bool(i & (1 << j)) for j in range(3)] for i in range(40)])
    lower = np.where(states, 0., -np.inf).ravel()
    upper = np.where(states, np.inf, 0.).ravel()
    columns = dict(fam_id=np.repeat(np.arange(40), 3),
                   role=np.tile(["o", "m", "s1"], 40))
    scalar = families_from_columns(**columns, lower=lower, upper=upper)
    column = families_from_columns(**columns, lower=lower[:, None], upper=upper[:, None])
    kwargs = dict(n_iter=10, burn_in=4, inner_sweeps=1, seed=1, sampling="population")
    expected, actual = fitter(scalar, **kwargs), fitter(column, **kwargs)
    if fitter is fit_heritability:
        np.testing.assert_array_equal(actual.trace, expected.trace)
    else:
        for component in expected.traces:
            np.testing.assert_array_equal(actual.traces[component], expected.traces[component])


def test_ipw_marginal_check_does_not_claim_joint_positivity():
    import ltpred.fit as fit_mod
    from ltpred.thresholds import liability_threshold

    # Both role marginals equal K exactly, but the observed sample has no
    # discordant families. A marginal check cannot certify this joint design.
    threshold = float(liability_threshold(0.1))
    families = [
        _cc_family(i, ["o", "m"], [i < 100, i < 100], threshold)
        for i in range(1000)
    ]
    fit_mod._assert_population_case_rate(
        families, 1, context="test", weights=np.ones(len(families)))


def test_ipw_sampling_and_weights_must_agree():
    from ltpred.thresholds import liability_threshold
    t = float(liability_threshold(0.1))
    roles = ["o", "m", "f", "s1"]
    rng = np.random.default_rng(7)
    fams = [_cc_family(i, roles, rng.random(4) < 0.1, t) for i in range(200)]
    w = np.ones(len(fams))
    with pytest.raises(ValueError, match="requires weights"):
        fit_heritability(fams, n_iter=50, burn_in=10, sampling="ipw")
    with pytest.raises(ValueError, match="weights are not accepted"):
        fit_heritability(fams, n_iter=50, burn_in=10, sampling="population",
                         weights=w)
    with pytest.raises(ValueError, match="only meaningful with sampling='ipw'"):
        fit_heritability(fams, n_iter=50, burn_in=10, weights=w)
    for bad, msg in [(np.zeros(len(fams)), "strictly positive"),
                     (np.ones(5), "one entry per family"),
                     (np.full(len(fams), np.nan), "finite")]:
        with pytest.raises(ValueError, match=msg):
            fit_heritability(fams, n_iter=50, burn_in=10, sampling="ipw",
                             weights=bad)


def test_ipw_weights_pass_through_variance_components():
    from ltpred import fit_variance_components
    from ltpred.thresholds import liability_threshold
    t = float(liability_threshold(0.1))
    roles = ["o", "m", "f", "s1", "s2", "s3"]
    rng = np.random.default_rng(8)
    fams = [_cc_family(i, roles, rng.random(6) < 0.1, t) for i in range(600)]
    kw = dict(n_iter=120, burn_in=40, seed=1)
    # `0 <= A <= 1` would be a tautology: the engine clips every iterate into
    # [eps, 1-eps] and averages, so the bound holds for any result that returns
    # at all. Assert the two things that actually characterise the IPW path.
    #
    # 1. Uniform weights must reproduce population sampling exactly -- the
    #    reweighting is the identity when every family carries equal weight.
    pop = fit_variance_components(fams, ("A", "C"), sampling="population", **kw)
    uni = fit_variance_components(fams, ("A", "C"), sampling="ipw",
                                  weights=np.ones(len(fams)), **kw)
    for comp in ("A", "C"):
        assert uni.components[comp] == pytest.approx(pop.components[comp],
                                                     abs=1e-12)
    # 2. ...and non-uniform weights must actually reach the estimator. Without
    #    this, an implementation that accepted `weights` and dropped it would
    #    satisfy every other assertion here.
    skew = np.where(np.arange(len(fams)) % 2 == 0, 3.0, 0.25)
    res = fit_variance_components(fams, ("A", "C"), sampling="ipw",
                                  weights=skew, **kw)
    assert abs(res.components["C"] - uni.components["C"]) > 1e-3


def test_case_rate_guard_ignores_uninformative_members():
    # (-inf, inf) is how the prediction path unbinds a proband; such a member is
    # neither a case nor a control. Counting it as a control deflated the role's
    # observed rate and raised on legitimate population data.
    sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1"], h2=0.5,
                                    n_sim=6000, pop_prev=0.05, seed=1)
    rng = np.random.default_rng(0)
    for fam in sim.families:
        if rng.random() < 0.3:
            for mem in fam.members:
                if mem.role == "m":
                    mem.lower, mem.upper = -np.inf, np.inf
    res = fit_heritability(sim.families, n_iter=120, burn_in=40, seed=1,
                           sampling="population")
    assert 0.0 < res.h2 < 1.0


def test_reused_fam_id_over_different_people_still_overlaps():
    t = 1.64
    fams = [Family(0, [Member("o", -np.inf, t, pid="p0"), Member("m", t, np.inf, pid="mom")]),
            Family(0, [Member("o", t, np.inf, pid="p1"), Member("m", -np.inf, t, pid="mom")])]
    with pytest.raises(ValueError, match="appears in families"):
        fit_heritability(fams, n_iter=10, burn_in=4, sampling="population")


def test_wholly_unobserved_families_do_not_change_the_fit():
    sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1"], h2=0.5, n_sim=400,
                                    pop_prev=0.1, seed=5)
    fams = list(sim.families)
    empty = [Family(10_000 + i, [Member("o", -np.inf, np.inf), Member("m", -np.inf, np.inf),
                                 Member("s1", -np.inf, np.inf)]) for i in range(2000)]
    kw = dict(n_iter=60, burn_in=20, seed=1, sampling="population")
    base = fit_variance_components(fams, ("A",), **kw)
    more = fit_variance_components(fams + empty, ("A",), **kw)
    assert more.components["A"] == pytest.approx(base.components["A"], abs=1e-12)


def test_unseeded_fit_reseeds_the_persistent_chain_stream():
    # review 2026-10-07: a seeded fit replaced the thread-local advance
    # generator and a later seed=None fit reused it, replaying its stream
    # exactly in every fresh process. The engine now reseeds unconditionally
    # (seed=None from OS entropy), so the generator a fit starts from is never
    # the one a previous seeded call left behind.
    from ltpred.gibbs import _advance_rng, _seed_rng
    _seed_rng(5)
    seeded = _advance_rng()
    _seed_rng(None)                     # what fit_heritability(seed=None) does
    fresh = _advance_rng()
    assert fresh is not seeded
    assert (fresh.bit_generator.state["state"]
            != seeded.bit_generator.state["state"])


def test_bootstrap_resamples_skip_the_population_case_rate_screen():
    # The full cohort passes. Seed 0 produces a resample with 135 of 1500
    # affected in one role, an exact lower tail of 2.64e-12 at K=.15.
    from ltpred import bootstrap_fit, fit_pairwise
    sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1", "s2"], h2=0.5,
                                    n_sim=1500, pop_prev=0.15, seed=516)
    estimator = lambda fams: fit_pairwise(fams, sampling="population").components["A"]
    result = bootstrap_fit(sim.families, estimator, n_boot=20, seed=0)
    assert np.all(np.isfinite(result.samples))
    # The full data is still screened.
    wrong = [Family(f.fam_id, [Member(m.role, .2 if np.isfinite(m.lower) else -np.inf,
                                      np.inf if np.isfinite(m.lower) else .2)
                               for m in f.members]) for f in sim.families]
    with pytest.raises(ValueError, match="not consistent"):
        bootstrap_fit(wrong, estimator, n_boot=2, seed=0)


def test_fitters_accept_scalar_bounds_beside_one_by_one_arrays():
    from ltpred import fit_pairwise
    sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1", "s2"], h2=0.5,
                                    n_sim=300, pop_prev=0.2, seed=2)
    mixed = [Family(f.fam_id, [Member(m.role,
                                      np.array([[m.lower]]) if j % 2 else m.lower,
                                      np.array([[m.upper]]) if j % 2 else m.upper)
                               for j, m in enumerate(f.members)])
             for f in sim.families]
    assert (fit_pairwise(mixed, sampling="population").components["A"]
            == fit_pairwise(sim.families, sampling="population").components["A"])


@pytest.mark.parametrize("multi", [False, True])
def test_partially_observed_he_update(monkeypatch, multi):
    # A mother's status may be observed more often for affected children.
    # Dropping her from one family changes both sums of the HE update.
    fams = [_cc_family(i, ("o", "m"), (1, 1), 0.) for i in range(2)]
    fams[1].members[1].lower = -np.inf

    def draw(precision, sd, lower, upper, fixed, x, sweeps):
        x[:] = .5
        x[np.isneginf(lower) & np.isposinf(upper)] = .8

    monkeypatch.setattr("ltpred.fit._gibbs_advance_chain", draw)
    opts = dict(n_iter=6, burn_in=2, damp=1., sampling="ipw", weights=[1., 3.])
    with pytest.warns(RuntimeWarning, match="partially observed.*fit_pairwise"):
        if multi:
            result = fit_variance_components(fams, ("A",), **opts).components["A"]
        else:
            result = fit_heritability(fams, **opts).h2
    assert result == pytest.approx(2 * (.25 + 3 * .4) / 4)


def test_missing_members_preserve_role_validation():
    fams = [_cc_family(i, ("o", "m"), (i // 2, i % 2), 0.) for i in range(4)]
    fams.append(Family(4, [Member("m", -np.inf, np.inf), Member("BAD", -np.inf, 0.)]))
    with pytest.raises(ValueError, match="relative abbreviation"):
        fit_heritability(fams, n_iter=10, burn_in=3, sampling="population")


def test_ipw_rank_is_scale_invariant():
    fams = [_cc_family(i, ("o", "s1"), (i // 2, i % 2), 0.) for i in range(4)]
    with pytest.raises(ValueError, match="not identified"):
        fit_variance_components(fams, sampling="ipw", weights=[1e8]*4, n_iter=10, burn_in=3)
