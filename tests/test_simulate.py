"""Simulation under the LTM, and the estimate-recovers-truth end-to-end check."""

import hashlib
import warnings

import numpy as np
import pytest

from _helpers import requires_phensim

from ltpred.covariance import construct_covmat_single
from ltpred.simulate import simulate_under_LTM_single, _stable_factor
from ltpred.estimate import estimate_liability


def test_simulated_prevalence_matches():
    sim = simulate_under_LTM_single(fam_vec=["m", "f"], h2=0.5, n_sim=20_000,
                                    pop_prev=0.1, seed=0)
    assert sim.status["o"].mean() == pytest.approx(0.1, abs=0.01)
    assert sim.genetic.var() == pytest.approx(0.5, abs=0.05)   # var(g) = h2
    assert sim.full.var() == pytest.approx(1.0, abs=0.05)      # var(o) = 1


def test_seeded_draws_use_a_canonical_factorisation():
    """A seed has to reproduce on every machine, not just this one.

    ``Generator.multivariate_normal`` factors the covariance with an SVD, and
    an SVD has no canonical sign: the same seed drew different families on
    different LAPACK builds, which silently invalidated every figure quoted
    from a seeded run (docs/validation.md). The draws must come from the unique
    Cholesky factor instead -- pinned here so a refactor cannot quietly go
    back to the platform-dependent path.
    """
    roles = ["m", "f", "s1"]
    cov = construct_covmat_single(fam_vec=roles, h2=0.5)
    sim = simulate_under_LTM_single(fam_vec=roles, h2=0.5, n_sim=64,
                                    pop_prev=0.05, seed=3)
    draws = np.random.default_rng(3).standard_normal((64, len(cov.roles)))
    expected = draws @ np.linalg.cholesky(cov.matrix).T
    np.testing.assert_array_equal(sim.liabilities, expected)


@pytest.mark.parametrize("h2", [0.2, 0.5, 1.0])   # h2=1 is exactly singular
@pytest.mark.parametrize("fam_vec", [["m", "f", "s1"],
                                     ["m", "f", "s1", "mgm", "mgf",
                                      "pgm", "pgf"]])
def test_stable_factor_reproduces_the_covariance(h2, fam_vec):
    cov = construct_covmat_single(fam_vec=fam_vec, h2=h2)
    L = _stable_factor(cov.matrix)
    # h2=1 is factored after lifting the spectrum by ~1e-12 of the mean
    # variance, so the reconstruction carries that ridge and no more.
    np.testing.assert_allclose(L @ L.T, cov.matrix, atol=1e-9)


def test_stable_factor_rejects_a_materially_indefinite_covariance():
    singular = construct_covmat_single(fam_vec=["m", "f"], h2=1.0).matrix
    with warnings.catch_warnings():
        warnings.simplefilter("error")          # a rounding-level negative
        _stable_factor(singular)                # eigenvalue must stay silent
    with pytest.raises(np.linalg.LinAlgError, match="not positive-semidefinite"):
        _stable_factor(np.array([[1.0, 0.9], [0.9, 0.5]]))


@pytest.mark.parametrize("fam_vec", [["m", "f"],
                                     ["m", "f", "s1", "mgm", "mgf",
                                      "pgm", "pgf"]])
def test_singular_covariance_still_gets_the_canonical_cholesky_form(fam_vec):
    """h2=1 has no Cholesky factor, and eigenvectors are no way out.

    LAPACK picks an arbitrary basis inside a repeated eigenvalue's eigenspace,
    which is the same platform dependence `_stable_factor` exists to remove --
    and the default seven-relative pedigree at h2=1 has such a repetition. The
    factor must therefore still be a Cholesky factor: lower triangular with a
    non-negative diagonal is exactly the form that is unique.
    """
    cov = construct_covmat_single(fam_vec=fam_vec, h2=1.0).matrix
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.cholesky(cov)                     # genuinely singular
    L = _stable_factor(cov)
    np.testing.assert_array_equal(L, np.tril(L))    # lower triangular
    assert np.all(np.diag(L) >= 0.0)                # positive diagonal
    np.testing.assert_allclose(L @ L.T, cov, atol=1e-9)




def test_simulation_family_structure():
    sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1"], n_sim=5, seed=1)
    assert len(sim.families) == 5
    roles = [m.role for m in sim.families[0].members]
    assert roles == ["o", "m", "f", "s1"]   # g omitted (estimator adds it)


def test_estimate_recovers_true_genetic_liability():
    # posterior mean genetic liability should correlate with the simulated truth
    sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1"], h2=0.5,
                                    n_sim=400, pop_prev=0.1, seed=7)
    res = estimate_liability(sim.families, h2=0.5, out=("genetic",))
    r = np.corrcoef(res.est["genetic"], sim.genetic)[0, 1]
    assert r > 0.4


def test_estimate_beats_raw_status():
    # Classic LT-FH posterior mean should track true genetic liability at least as
    # well as the raw case/control label of the proband.
    sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1"], h2=0.5,
                                    n_sim=400, pop_prev=0.1, seed=9)
    res = estimate_liability(sim.families, h2=0.5, out=("genetic",))
    r_ltfh = np.corrcoef(res.est["genetic"], sim.genetic)[0, 1]
    r_status = np.corrcoef(sim.status["o"].astype(float), sim.genetic)[0, 1]
    assert r_ltfh > r_status


def test_cases_have_higher_estimates_than_controls():
    sim = simulate_under_LTM_single(fam_vec=["m", "f"], h2=0.5, n_sim=300,
                                    pop_prev=0.1, seed=11)
    res = estimate_liability(sim.families, h2=0.5, out=("genetic",))
    g = res.est["genetic"]
    case = sim.status["o"]
    assert g[case].mean() > g[~case].mean() + 0.3


def test_age_flavour_runs_and_is_finite():
    sim = simulate_under_LTM_single(fam_vec=["m", "f"], h2=0.5, n_sim=50,
                                    pop_prev=0.1, use_age=True, seed=13)
    res = estimate_liability(sim.families, h2=0.5, out=("genetic",))
    assert np.all(np.isfinite(res.est["genetic"]))


def test_age_flavour_is_generation_consistent_and_followup_coherent():
    sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1"], h2=0.5, n_sim=400,
                                    pop_prev=0.1, use_age=True, seed=13)
    assert np.all(sim.ages["m"] > sim.ages["o"])
    assert np.all(sim.ages["f"] > sim.ages["o"])
    for role in ("o", "m", "f", "s1"):
        is_case = sim.status[role]
        assert np.all(sim.onset[role][is_case] <= sim.ages[role][is_case])
        # a lifetime-affected person who is still too young is a control
        future = np.isfinite(sim.onset[role]) & ~is_case
        assert np.all(sim.onset[role][future] > sim.ages[role][future])


def test_stochastic_onset_does_not_pin_cases_at_true_liability():
    sim = simulate_under_LTM_single(
        fam_vec=["m"], h2=0.5, n_sim=800, pop_prev=0.2, use_age=True,
        onset_model="stochastic", case_encoding="lifetime", seed=17,
    )
    o = sim.roles.index("o")
    case = sim.status["o"]
    assert case.any()
    # lifetime encoding: every case shares the population threshold, not l_o
    t = next(m.lower for m in sim.families[int(np.flatnonzero(case)[0])].members
             if m.role == "o")
    pins = np.array([
        next(m.lower for m in fam.members if m.role == "o")
        for fam, is_case in zip(sim.families, case) if is_case
    ])
    assert np.allclose(pins, t)
    assert not np.allclose(sim.liabilities[case, o], t, atol=0.05)


def _proband_case_pins(sim):
    case = sim.status["o"]
    pins = np.array([next(m.lower for m in fam.members if m.role == "o")
                     for fam in sim.families])
    return case, pins, sim.liabilities[:, sim.roles.index("o")]


def test_onset_resolution_controls_pin_fidelity():
    # Under threshold_crossing the onset age is the CIP inverse of the true
    # liability at positive ages. A finite recording grid instead supplies an
    # interval containing that liability; its lower edge approaches the exact
    # pin as the grid narrows. Age-zero crossings are tested separately below.
    def run(resolution):
        sim = simulate_under_LTM_single(
            fam_vec=["m", "f"], h2=0.5, n_sim=1500, pop_prev=0.1,
            use_age=True, seed=1, onset_resolution=resolution)
        case, pins, true_l = _proband_case_pins(sim)
        assert case.any()
        return np.abs(pins[case] - true_l[case])

    assert np.max(run(None)) < 1e-9
    coarse = np.max(run(1.0))
    assert 1e-3 < coarse < 0.1
    assert np.max(run(0.25)) < coarse


def test_onset_resolution_applies_to_interval_cases_too():
    # pin and interval must describe the same observation process: both derive
    # the case bound from the recorded onset age.
    kwargs = dict(fam_vec=["m"], h2=0.5, n_sim=600, pop_prev=0.1, use_age=True,
                  seed=3, onset_model="threshold_crossing")
    pinned = simulate_under_LTM_single(case_encoding="pin", **kwargs)
    interval = simulate_under_LTM_single(case_encoding="interval", **kwargs)
    case, pin_lo, _ = _proband_case_pins(pinned)
    _, int_lo, _ = _proband_case_pins(interval)
    assert case.any()
    assert np.allclose(pin_lo[case], int_lo[case])


@pytest.mark.parametrize("case_encoding", ["pin", "interval"])
def test_rounded_threshold_crossing_bounds_contain_generating_liability(
        case_encoding):
    sim = simulate_under_LTM_single(
        fam_vec=["m", "f"], h2=0.5, n_sim=3000, pop_prev=0.1,
        use_age=True, seed=31, onset_model="threshold_crossing",
        case_encoding=case_encoding, onset_resolution=1.0,
    )
    for i, family in enumerate(sim.families):
        for member in family.members:
            liability = sim.liabilities[i, sim.roles.index(member.role)]
            assert member.lower <= liability + 1e-12
            assert liability <= member.upper + 1e-12


def test_exact_threshold_crossing_case_encoding_is_preserved():
    kwargs = dict(
        fam_vec=["m"], h2=0.5, n_sim=1000, pop_prev=0.1,
        use_age=True, seed=32, onset_model="threshold_crossing",
        onset_resolution=None,
    )
    pinned = simulate_under_LTM_single(case_encoding="pin", **kwargs)
    interval = simulate_under_LTM_single(case_encoding="interval", **kwargs)
    case = pinned.status["o"]
    assert case.any()
    for i in np.flatnonzero(case):
        pin = next(m for m in pinned.families[i].members if m.role == "o")
        one_sided = next(m for m in interval.families[i].members if m.role == "o")
        true_liability = pinned.liabilities[i, pinned.roles.index("o")]
        assert pin.lower == pytest.approx(true_liability, abs=1e-9)
        assert pin.upper == pytest.approx(true_liability, abs=1e-9)
        assert one_sided.lower == pytest.approx(true_liability, abs=1e-9)
        assert one_sided.upper == np.inf


def test_exact_birth_onsets_retain_the_generating_liability_tail():
    from ltpred.thresholds import liability_threshold

    # At midpoint zero, CIP(0) = K/2. All liabilities above T(0) map to the
    # same recorded birth onset, so even exact recording cannot pin them.
    sim = simulate_under_LTM_single(
        fam_vec=[], n_sim=200, h2=0.5, pop_prev=0.1, use_age=True,
        mid_point=0.0, onset_resolution=None, seed=1)
    birth_cases = np.flatnonzero(sim.onset["o"] == 0.0)
    assert birth_cases.size > 0
    for i in birth_cases:
        member = sim.families[i].members[0]
        assert member.lower == pytest.approx(liability_threshold(0.05))
        assert member.upper == np.inf
        assert member.lower < sim.full[i] < member.upper


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, True])
def test_onset_resolution_is_validated(bad):
    with pytest.raises((ValueError, TypeError), match="onset_resolution"):
        simulate_under_LTM_single(n_sim=2, use_age=True, onset_resolution=bad)


def test_age_options_rejected_without_use_age():
    with pytest.raises(ValueError, match="use_age"):
        simulate_under_LTM_single(use_age=False, onset_model="stochastic")


def test_liability_dependent_rho_one_matches_crossing():
    kwargs = dict(fam_vec=["m", "f"], h2=0.5, n_sim=2000, pop_prev=0.2,
                  use_age=True, seed=21, onset_resolution=None)
    crossing = simulate_under_LTM_single(onset_model="threshold_crossing",
                                         **kwargs)
    dependent = simulate_under_LTM_single(
        onset_model="liability_dependent", onset_rho=1.0, **kwargs)
    # Same liabilities (same seed) so lifetime cases match; rho=1 recovers
    # the crossing onset among those cases.
    assert np.allclose(crossing.liabilities, dependent.liabilities)
    for role in ("o", "m", "f"):
        lifetime = np.isfinite(crossing.onset[role])
        assert lifetime.any()
        assert np.allclose(crossing.onset[role][lifetime],
                           dependent.onset[role][lifetime], atol=1e-6)


def test_liability_dependent_rho_zero_matches_stochastic():
    kwargs = dict(fam_vec=["m"], h2=0.5, n_sim=1500, pop_prev=0.2,
                  use_age=True, seed=22, onset_resolution=None)
    stochastic = simulate_under_LTM_single(onset_model="stochastic", **kwargs)
    independent = simulate_under_LTM_single(
        onset_model="liability_dependent", onset_rho=0.0, **kwargs)
    assert np.allclose(stochastic.liabilities, independent.liabilities)
    for role in ("o", "m"):
        assert np.allclose(stochastic.onset[role], independent.onset[role],
                           equal_nan=True)


def test_liability_dependent_advances_onset_with_liability():
    sim = simulate_under_LTM_single(
        fam_vec=["m"], h2=0.5, n_sim=4000, pop_prev=0.25, use_age=True,
        onset_model="liability_dependent", onset_rho=0.6, seed=23,
        onset_resolution=None)
    o = sim.roles.index("o")
    lifetime = np.isfinite(sim.onset["o"])
    assert lifetime.sum() > 50
    corr = np.corrcoef(sim.liabilities[lifetime, o], sim.onset["o"][lifetime])[0, 1]
    # Higher liability -> earlier onset, but not the crossing identity.
    assert corr < -0.3
    case, pins, _ = _proband_case_pins(sim)
    assert case.any()
    # Default encoding is lifetime, so observed cases share the population T.
    assert np.allclose(pins[case], pins[case][0])


@pytest.mark.parametrize("bad", [-0.1, 1.1, np.nan, True])
def test_onset_rho_is_validated(bad):
    with pytest.raises((ValueError, TypeError), match="onset_rho"):
        simulate_under_LTM_single(n_sim=2, use_age=True,
                                  onset_model="liability_dependent",
                                  onset_rho=bad)


def test_onset_rho_rejected_on_other_models():
    with pytest.raises(ValueError, match="onset_rho"):
        simulate_under_LTM_single(n_sim=2, use_age=True,
                                  onset_model="stochastic", onset_rho=0.5)


def test_role_stem_maps_child_roles_to_c():
    # "c1.2".rstrip("0123456789") stops at the dot and yields "c1.", so the
    # "c" entry was unreachable and children drew adult ages. The range table
    # lives here (the package no longer ships the unused lookup); the
    # production behaviour is pinned through _role_stem, which _draw_ages uses.
    from ltpred.simulate import _role_stem
    _AGE_RANGES = {
        "o": (10, 60), "s": (10, 60), "mhs": (10, 60), "phs": (10, 60),
        "m": (40, 80), "f": (40, 80), "mau": (40, 80), "pau": (40, 80),
        "mgm": (65, 95), "mgf": (65, 95), "pgm": (65, 95), "pgf": (65, 95),
        "c": (0, 30),
    }
    age_range = lambda role: _AGE_RANGES.get(_role_stem(role), (10, 60))
    assert age_range("c1.1") == (0, 30)
    assert age_range("c2.10") == (0, 30)
    assert age_range("o") == (10, 60)
    assert age_range("s12") == (10, 60)
    assert age_range("mgm") == (65, 95)
    assert age_range("mau3") == (40, 80)


def test_pin_encoding_warns_without_threshold_crossing():
    # under stochastic/liability-dependent onset, T(onset) is not the case's
    # liability, so the pin fabricates information (review 2026-08, F21)
    with pytest.warns(UserWarning, match="pin"):
        simulate_under_LTM_single(fam_vec=["m"], n_sim=5, use_age=True,
                                  onset_model="stochastic",
                                  case_encoding="pin", seed=1)


# ---------------------------------------------------------------------------
# Promoted population-register, follow-up and multi-trait generators
# (review 09d T1-1/T2-2; ledger in docs/MAINTAINING.md). These were benchmark-private;
# the guards below are what make them safe to teach from.
# ---------------------------------------------------------------------------

from ltpred.simulate import (pedigree_birth_times,  # noqa: E402
                             simulate_followup_records, simulate_pedigree,
                             simulate_register_liabilities,
                             simulate_under_LTM_multi)
from ltpred.covariance import kinship_from_pedigree  # noqa: E402

_CIP_AGES = np.arange(0, 121, 1.0)
_CIP_K, _CIP_MID, _CIP_SLOPE = 0.10, 60.0, 1.0 / 8.0
_CIP_VALUES = _CIP_K / (1.0 + np.exp((_CIP_MID - _CIP_AGES) * _CIP_SLOPE))
_CIP_VALUES[0] = 0.0                  # zero-incidence anchor at birth


@requires_phensim
def test_simulate_pedigree_is_a_valid_trio_table():
    ids, father, mother = simulate_pedigree(np.random.default_rng(3),
                                            n_founder_pairs=12, gens=3)
    assert len(ids) == len(father) == len(mother)
    assert len(set(ids)) == len(ids), "person ids must be unique"
    known = set(ids)
    for column in (father, mother):
        assert all(p is None or p in known for p in column), \
            "a recorded parent must be a person in the pedigree"
    assert any(p is None for p in father), "founders must remain"
    assert any(p is not None for p in father), "and so must their descendants"


@requires_phensim
def test_register_draws_are_frozen_across_the_phensim_move():
    # Digests of the original in-module code's draws: a phensim change to the
    # pedigree RNG order or the Mendelian visiting order must fail here.
    ped = simulate_pedigree(np.random.default_rng(11), 25, 3, 0.15)
    assert len(ped[0]) == 500
    assert hashlib.sha256(repr(ped).encode()).hexdigest()[:16] == "27390326dc87ff51"
    sim = simulate_register_liabilities(
        np.random.default_rng(11), *ped, h2=0.5, cip_ages=_CIP_AGES,
        cip_values=_CIP_VALUES, eval_age=70.0, method="mendelian")
    # genetic is exact IEEE arithmetic on the RNG stream, so its bytes are
    # portable. onset goes through SciPy's ndtr, whose last bits differ by
    # platform and SciPy build, so hash it at 1e-6 years: an RNG-order or
    # visiting-order change moves onsets by years, not ulps.
    onset = np.where(np.isfinite(sim.onset), np.round(sim.onset, 6), -1.0)
    digest = hashlib.sha256(sim.genetic.tobytes() + onset.tobytes()).hexdigest()
    assert digest[:16] == "0572ce1d57f42ca9"


@requires_phensim
def test_pedigree_birth_times_put_coparents_together_and_children_later():
    ids, father, mother = simulate_pedigree(np.random.default_rng(3),
                                            n_founder_pairs=8, gens=3)
    birth = pedigree_birth_times(ids, father, mother)
    pos = {p: i for i, p in enumerate(ids)}
    unique = np.unique(birth)
    # founders plus one generation per `gens` step, evenly spaced
    np.testing.assert_array_equal(unique, 1920.0 + 30.0 * np.arange(len(unique)))
    assert len(unique) == 4, "three child generations on top of the founders"
    for child, (fa, mo) in enumerate(zip(father, mother)):
        if fa in pos and mo in pos:
            assert birth[pos[fa]] == birth[pos[mo]], "co-parents share a generation"
            assert birth[child] > birth[pos[fa]], "children are a later generation"


def test_pedigree_birth_times_honours_the_calendar_arguments():
    ids = ["a", "b", "c"]
    birth = pedigree_birth_times(ids, [None, None, "a"], [None, None, "b"],
                                 base_birth_year=1900.0, generation_years=25.0)
    np.testing.assert_array_equal(birth, [1900.0, 1900.0, 1925.0])


@pytest.mark.parametrize("reverse", [False, True])
def test_pedigree_birth_times_preserves_valid_uncle_niece_placement(reverse):
    ids = ["gm", "gf", "p", "u", "other", "n", "c"]
    father = [None, None, "gf", "gf", None, "other", "u"]
    mother = [None, None, "gm", "gm", None, "p", "n"]
    expected = [1920.0, 1920.0, 1950.0, 1980.0, 1950.0, 1980.0, 2010.0]
    if reverse:
        ids, father, mother, expected = (
            ids[::-1], father[::-1], mother[::-1], expected[::-1])
    birth = pedigree_birth_times(ids, father, mother)
    np.testing.assert_array_equal(birth, expected)
    pos = {pid: i for i, pid in enumerate(ids)}
    for child, parents in enumerate(zip(father, mother)):
        for parent in parents:
            if parent is not None:
                assert birth[child] > birth[pos[parent]]


@pytest.mark.parametrize("ids,father,mother,match", [
    (["a", "b", "c", "d"], [None, None, "a", "a"],
     [None, None, "b", "c"], "generational cycle"),
    (["a", "b"], ["b", "a"], [None, None], "generational cycle"),
    (["a"], ["a"], [None], "own parent"),
    (["a", "a"], [None, None], [None, None], "unique"),
    (["a", None], [None, None], [None, None], "missing"),
    (["a", "b"], [None], [None, None], "share length"),
])
def test_pedigree_birth_times_rejects_invalid_constraints(ids, father, mother, match):
    with pytest.raises(ValueError, match=match):
        pedigree_birth_times(ids, father, mother)


def test_pedigree_birth_times_uses_the_shared_missing_parent_contract():
    birth = pedigree_birth_times(
        [0, 1, 2, 3], [None, np.nan, "NA", 0], [None, None, None, 1])
    np.testing.assert_array_equal(birth, [1920.0, 1920.0, 1920.0, 1950.0])


@requires_phensim
def test_simulate_register_liabilities_recovers_the_generating_parameters():
    ids, father, mother = simulate_pedigree(np.random.default_rng(11),
                                            n_founder_pairs=60, gens=2)
    sim = simulate_register_liabilities(np.random.default_rng(11), ids, father,
                                        mother, h2=0.5, cip_ages=_CIP_AGES,
                                        cip_values=_CIP_VALUES, eval_age=70.0)
    n = len(ids)
    assert sim.status.shape == sim.age.shape == sim.genetic.shape == (n,)
    # var(g) = h2 on the standardised liability scale
    assert sim.genetic.var() == pytest.approx(0.5, abs=0.08)
    # observed cases are exactly those diagnosed by the evaluation age, and the
    # rate is the CIP at that age
    np.testing.assert_array_equal(sim.status, sim.onset <= 70.0)
    np.testing.assert_allclose(sim.age, np.where(sim.status, sim.onset, 70.0))
    assert sim.status.mean() == pytest.approx(float(np.interp(70.0, _CIP_AGES,
                                                              _CIP_VALUES)),
                                              abs=0.02)
    # a case is diagnosed by the evaluation age; a non-case may still carry a
    # finite onset, meaning a lifetime case diagnosed *after* eval_age
    assert np.all(np.isfinite(sim.onset[sim.status]))
    assert np.all(sim.onset[sim.status] <= 70.0)
    assert np.all(sim.onset[~sim.status] > 70.0)
    assert np.all(sim.residual_var > 0.0)


@requires_phensim
def test_register_simulation_feeds_the_public_register_driver():
    """The point of promoting it: a tutorial can reach estimate_liabilities."""
    from ltpred.pipeline import estimate_liabilities

    ids, father, mother = simulate_pedigree(np.random.default_rng(5),
                                            n_founder_pairs=40, gens=2)
    sim = simulate_register_liabilities(np.random.default_rng(5), ids, father,
                                        mother, h2=0.5, cip_ages=_CIP_AGES,
                                        cip_values=_CIP_VALUES, eval_age=70.0)
    scores = estimate_liabilities(
        sim.ids, sim.father, sim.mother, probands=sim.ids,
        status=sim.status.astype(int), age=sim.age, use="gwas",
        cip_ages=_CIP_AGES, cip_values=_CIP_VALUES, k_pop=_CIP_K, h2=0.5)
    est = np.asarray(scores.est)
    assert est.shape[0] == len(ids)
    assert np.all(np.isfinite(est))
    # a real signal, not a perfect one: the truth is the standardised g
    assert np.corrcoef(est, sim.genetic)[0, 1] > 0.3

    # Restrict the prospective cohort to probands still disease-free at their
    # index time, as the pipeline's own prevalent-case warning instructs;
    # scoring an already-diagnosed proband prospectively is leakage.
    index_time = sim.birth_time + 40.0
    at_risk = sim.onset > 40.0
    assert 0 < at_risk.sum() < len(ids)
    predicted = estimate_liabilities(
        sim.ids, sim.father, sim.mother,
        probands=[p for p, keep in zip(sim.ids, at_risk) if keep],
        status=sim.status.astype(int), age=sim.age, use="prediction",
        cip_ages=_CIP_AGES, cip_values=_CIP_VALUES, k_pop=_CIP_K, h2=0.5,
        birth_time=sim.birth_time, index_time=index_time[at_risk])
    assert np.all(np.isfinite(np.asarray(predicted.est)))


def test_simulate_followup_records_codes_the_competing_risk():
    rec = simulate_followup_records(np.random.default_rng(2), 20_000,
                                    pop_prev=_CIP_K, mid_point=_CIP_MID,
                                    slope=_CIP_SLOPE, mortality=True)
    assert set(np.unique(rec.event)) <= {0, 1, 2}
    assert (rec.event == 2).sum() > 0, "mortality arm must produce deaths"
    assert (rec.event == 1).sum() > 0, "and diagnoses"
    assert rec.age_entry.shape == rec.age_exit.shape == rec.event.shape
    assert np.all(rec.age_exit > rec.age_entry)
    assert rec.n_dropped == 20_000 - len(rec.event)
    # a death is only coded 2 when it precedes onset
    died = rec.event == 2
    assert np.all(rec.death_age[died] <= rec.age_exit[died])


def test_simulate_followup_records_without_mortality_has_no_deaths():
    rec = simulate_followup_records(np.random.default_rng(2), 5_000,
                                    pop_prev=_CIP_K, mid_point=_CIP_MID,
                                    slope=_CIP_SLOPE, mortality=False)
    assert not np.any(rec.event == 2)
    assert np.all(np.isinf(rec.death_age))


@pytest.mark.parametrize("gompertz_b", [0., 1e-20, -.085])
def test_followup_mortality_respects_the_cumulative_hazard(gompertz_b):
    seed, n, prevalence, midpoint, slope = 99, 1000, .1, 60., .1
    log_rate = -4.
    rec = simulate_followup_records(
        np.random.default_rng(seed), n, pop_prev=prevalence, mid_point=midpoint,
        slope=slope, mortality=True, gompertz_log_a=log_rate, gompertz_b=gompertz_b)
    rng = np.random.default_rng(seed)
    rng.uniform(1900., 2000., n)
    cases = rng.random(n) < prevalence
    u = rng.random(cases.sum())
    starts_after_birth = np.ones(n, dtype=bool)
    starts_after_birth[cases] = midpoint + np.log(u / (1 - u)) / slope > 0.
    # Positive mortality and administrative times cannot cause a drop when
    # entry is at birth. Draw the independent unit-exponential hazard targets.
    targets = -np.log(rng.random(n))[starts_after_birth]
    assert rec.n_dropped == n - len(targets)
    rate = np.exp(log_rate)
    if gompertz_b >= 0.:
        np.testing.assert_allclose(rec.death_age, targets / rate, rtol=1e-14)
    else:
        finite = np.isfinite(rec.death_age)
        np.testing.assert_array_equal(finite, targets < rate / -gompertz_b)
        np.testing.assert_allclose(
            rate * np.expm1(gompertz_b * rec.death_age[finite]) / gompertz_b,
            targets[finite], rtol=1e-14)


def test_simulate_followup_records_left_truncates_on_delayed_entry():
    rng_a, rng_b = np.random.default_rng(4), np.random.default_rng(4)
    full = simulate_followup_records(rng_a, 20_000, pop_prev=_CIP_K,
                                     mid_point=_CIP_MID, slope=_CIP_SLOPE,
                                     mortality=True)
    late = simulate_followup_records(rng_b, 20_000, pop_prev=_CIP_K,
                                     mid_point=_CIP_MID, slope=_CIP_SLOPE,
                                     mortality=True, register_start_year=1995)
    assert len(late.event) < len(full.event), "delayed entry drops records"
    assert late.n_dropped > full.n_dropped
    # entry ages are still 0 for people born after the register opens, but the
    # cohort as a whole is observed from later in life
    assert late.age_entry.mean() > full.age_entry.mean()


def test_simulate_under_LTM_multi_hits_its_target_trait_correlation():
    sim = simulate_under_LTM_multi(n_families=4_000, seed=1)
    n_traits = len(sim.pop_prev)
    assert n_traits == 2
    assert sim.liabilities.shape == (4_000, len(sim.roles), n_traits)
    assert sim.status.shape == (4_000 * len(sim.roles), n_traits)
    # unit liability variance per trait, and the documented cross-correlation
    for p in range(n_traits):
        assert sim.liabilities[:, :, p].var() == pytest.approx(1.0, abs=0.05)
        assert sim.status[:, p].mean() == pytest.approx(float(sim.pop_prev[p]),
                                                        abs=0.02)
    empirical = np.corrcoef(sim.liabilities[:, :, 0].ravel(),
                            sim.liabilities[:, :, 1].ravel())[0, 1]
    assert empirical == pytest.approx(sim.truth["target_trait_corr"], abs=0.02)
    # one bound interval per trait, so fit_pairwise_multi can consume it
    member = sim.families[0].members[0]
    assert len(member.lower) == len(member.upper) == n_traits


def test_simulate_under_LTM_multi_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="two traits"):
        simulate_under_LTM_multi(n_families=4, seed=1, h2=(0.3,))
    with pytest.raises(ValueError, match="one prevalence per trait"):
        simulate_under_LTM_multi(n_families=4, seed=1, pop_prev=(0.1,))
    with pytest.raises(ValueError, match="sib_shared"):
        simulate_under_LTM_multi(n_families=4, seed=1,
                                 sib_shared=((0.15, 0.075),))


def test_register_liabilities_rejects_a_non_invertible_cip():
    ids, father, mother = ["a", "b"], [None, "a"], [None, None]
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        simulate_register_liabilities(np.random.default_rng(0), ids, father,
                                      mother, h2=1.5, cip_ages=[0.0, 1.0],
                                      cip_values=[0.0, 0.1], eval_age=70.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        simulate_register_liabilities(np.random.default_rng(0), ids, father,
                                      mother, h2=0.5, cip_ages=[0.0, 1.0],
                                      cip_values=[0.1, 0.1], eval_age=70.0)
    with pytest.raises(ValueError, match="equal length"):
        simulate_register_liabilities(np.random.default_rng(0), ids, father,
                                      mother, h2=0.5, cip_ages=[0.0, 1.0],
                                      cip_values=[0.1], eval_age=70.0)


@pytest.mark.parametrize("override,match", [
    ({"cip_ages": [100.0, 0.0]}, "strictly increasing"),
    ({"cip_ages": [-1.0, 100.0]}, "nonnegative"),
    ({"cip_ages": [0.0, np.nan]}, "finite"),
    ({"cip_values": [0.01, np.nan]}, "finite"),
    ({"cip_values": [-0.01, 0.2]}, r"\[0, 1\)"),
    ({"cip_values": [0.01, 1.0]}, r"\[0, 1\)"),
    ({"cip_values": [0.01, 1.1]}, r"\[0, 1\)"),
    ({"eval_age": np.nan}, "finite and nonnegative"),
    ({"eval_age": np.inf}, "finite and nonnegative"),
    ({"eval_age": -1.0}, "finite and nonnegative"),
])
@pytest.mark.parametrize("method", ["dense", "mendelian"])
def test_register_simulation_rejects_invalid_curve_and_horizon_before_drawing(
        override, match, method):
    kwargs = dict(ids=["a", "b"], father=[None, "a"], mother=[None, None],
                  h2=0.5, cip_ages=[0.0, 100.0], cip_values=[0.0, 0.2],
                  eval_age=70.0, method=method)
    kwargs.update(override)
    rng = np.random.default_rng(7)
    untouched = np.random.default_rng(7)
    with pytest.raises(ValueError, match=match):
        simulate_register_liabilities(rng, **kwargs)
    np.testing.assert_array_equal(rng.random(4), untouched.random(4))


@pytest.mark.parametrize("cip_ages", [[20.0, 80.0], [0.0, 80.0]])
def test_register_simulation_requires_a_zero_incidence_anchor(cip_ages):
    # Inverting a curve that starts at 0.1 recorded every earlier onset at
    # the first age, where scoring pins it although only L >= t is known.
    rng, untouched = np.random.default_rng(7), np.random.default_rng(7)
    with pytest.raises(ValueError, match="zero-incidence anchor"):
        simulate_register_liabilities(
            rng, ["a", "b"], [None, "a"], [None, None], h2=0.5,
            cip_ages=cip_ages, cip_values=[0.1, 0.2], eval_age=20.0)
    np.testing.assert_array_equal(rng.random(4), untouched.random(4))


@requires_phensim
def test_anchored_register_onsets_recover_the_affected_genetic_mean():
    # Independent founders: cases by age 20 are L >= t0 with K(20) = 0.1, so
    # mean pinned E[g | L] = h2 * mean(t(onset)) estimates h2 * phi(t0) / 0.1
    # (0.877492). The clamped first knot gave h2 * t0 = 0.641 instead.
    from scipy.stats import norm
    n, h2, k0 = 6000, 0.5, 0.1
    sim = simulate_register_liabilities(
        np.random.default_rng(42), list(range(n)), [None] * n, [None] * n,
        h2=h2, cip_ages=[0.0, 20.0, 80.0], cip_values=[0.0, k0, 0.2],
        eval_age=20.0, method="mendelian")
    pinned = h2 * norm.isf(np.interp(sim.age[sim.status], [0.0, 20.0, 80.0], [0.0, k0, 0.2]))
    target = h2 * norm.pdf(norm.isf(k0)) / k0
    assert abs(pinned.mean() - target) < 4 * pinned.std(ddof=1) / np.sqrt(pinned.size)


def test_register_simulation_accepts_rare_cip_and_birth_evaluation():
    # The shared scoring validator must not impose its default 1e-5 clipping
    # floor on a simulator that only inverts the supplied curve.
    sim = simulate_register_liabilities(
        np.random.default_rng(1), ["a", "b"], [None, "a"], [None, None],
        h2=0.5, cip_ages=[0.0, 100.0], cip_values=[0.0, 1e-8], eval_age=0.0)
    assert not np.any(sim.status)
    np.testing.assert_array_equal(sim.age, [0.0, 0.0])


@requires_phensim
@pytest.mark.parametrize("reverse", [False, True])
def test_kinship_core_matches_phensim_with_inbreeding_and_unknown_parents(reverse):
    from ltpred.covariance import _kinship_A, _parent_links
    from phensim import kinship_from_pedigree as sim_kinship
    ids = ['x', 'a', 'grandchild', 'b', 'gm', 'gf']
    father = ['a', 'gf', 'x', 'gf', None, None]
    mother = ['b', 'gm', None, 'gm', None, None]
    if reverse:
        ids, father, mother = ids[::-1], father[::-1], mother[::-1]
    _, expected = kinship_from_pedigree(ids, father, mother)
    actual = sim_kinship(ids, father, mother)
    np.testing.assert_array_equal(actual, expected)
    _, _, sire, dam, children, _ = _parent_links(ids, father, mother)
    np.testing.assert_array_equal(_kinship_A(sire, dam), expected)
    np.testing.assert_array_equal(_kinship_A(sire, dam, children), expected)
    assert expected[ids.index('x'), ids.index('x')] == 1.25


@requires_phensim
def test_mendelian_covariance_is_exact_with_inbreeding_missing_parents_and_shuffled_rows():
    # Two siblings mate; their inbred child then has a child with one unknown parent.
    ids = ['x', 'a', 'grandchild', 'b', 'gm', 'gf']
    father = ['a', 'gf', 'x', 'gf', None, None]
    mother = ['b', 'gm', None, 'gm', None, None]
    _, relationship = kinship_from_pedigree(ids, father, mother)
    # phensim's recursion against ltpred's own relationship matrix
    from phensim import mendelian_draw
    factor = np.column_stack([mendelian_draw(ids, father, mother, innovations=e)[0]
                              for e in np.eye(len(ids))])
    _, diagonal = mendelian_draw(ids, father, mother, innovations=np.zeros(len(ids)))
    np.testing.assert_allclose(factor @ factor.T, relationship, rtol=0, atol=3e-16)
    np.testing.assert_array_equal(diagonal, np.diag(relationship))
    assert diagonal[0] == 1.25
    kwargs = dict(ids=ids, father=father, mother=mother, h2=.5,
                  cip_ages=[0., 100.], cip_values=[0., .1], eval_age=70.)
    result = simulate_register_liabilities(np.random.default_rng(12), method='mendelian', **kwargs)
    replay = simulate_register_liabilities(np.random.default_rng(12), method='mendelian', **kwargs)
    np.testing.assert_array_equal(result.genetic, replay.genetic)
    np.testing.assert_allclose(result.residual_var, .5 / (.5 * diagonal + .5))
    with pytest.raises(ValueError, match='method must be'):
        simulate_register_liabilities(np.random.default_rng(12), method='invalid', **kwargs)


@pytest.mark.parametrize("kwargs", [
    dict(h2=(.5, .8)),            # with the default C and M: 0.8 + .15 + .10 > 1
    dict(h2=(.5, 1.)), dict(h2=(-.1, .4)), dict(rg=1.5), dict(residual_re=-2.),
    dict(pop_prev=(.1, 1.2)), dict(sib_shared=((.15, .3), (.3, .15))),
])
def test_multi_trait_simulator_refuses_impossible_variance_parameters(kwargs):
    # A negative residual variance made trait 2 all NaN, with no cases and
    # all-control bounds, while the returned truth still reported h2.
    from ltpred.simulate import simulate_under_LTM_multi
    with pytest.raises(ValueError):
        simulate_under_LTM_multi(20, seed=1, **kwargs)


@pytest.mark.parametrize("roles,father,mother", [
    (("o", "s1"), ("f", "f"), ("m", "m")),                   # parents not listed
    (("o", "m", "f", "s1"), ("f", None, None, "x"), ("m", None, None, "m")),
    (("o", "m", "f"), (None, None, None), (None, None, None)),  # no parent links
])
def test_multi_trait_simulator_rejects_a_pedigree_the_role_grammar_contradicts(
        roles, father, mother):
    # The fitters read relationships from role names. A pedigree implying
    # others generated siblings without genetic covariance and biased h2.
    from ltpred.simulate import simulate_under_LTM_multi
    with pytest.raises(ValueError, match="role grammar"):
        simulate_under_LTM_multi(20, seed=1, roles=roles, father=father, mother=mother)


def test_multi_trait_simulator_gives_listed_siblings_half_the_genetic_variance():
    from ltpred.simulate import simulate_under_LTM_multi
    zero = np.zeros((2, 2))
    sim = simulate_under_LTM_multi(
        20, seed=1, roles=("o", "s1", "f", "m"), father=("f", "f", None, None),
        mother=("m", "m", None, None), sib_shared=zero, couple_shared=zero)
    d = len(sim.roles)
    assert sim.covmat[0, 1] == pytest.approx(0.35 / 2, abs=1e-15)
    assert sim.covmat[d, d + 1] == pytest.approx(0.40 / 2, abs=1e-15)


def test_interval_case_bounds_cover_the_recorded_bin_for_liability_dependent_onset():
    # onset_rho=1 is threshold crossing; its interval lower edge must sit at the
    # end of the recorded age bin, as the crossing branch already did.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = simulate_under_LTM_single(
            ["m", "f", "s1"], h2=0.8, n_sim=2000, pop_prev=0.3, use_age=True,
            mid_point=40, slope=0.25, seed=3, onset_model="liability_dependent",
            onset_rho=1.0, case_encoding="interval", onset_resolution=1.0)
    cases = 0
    for i, family in enumerate(sim.families):
        for member in family.members:
            if sim.status[member.role][i]:
                cases += 1
                liability = sim.liabilities[i, sim.roles.index(member.role)]
                assert member.lower - 1e-9 <= liability <= member.upper
    assert cases > 500


@pytest.mark.parametrize("bad", [dict(slope=float("nan")), dict(slope=0.0),
                                 dict(slope=-.1), dict(mid_point=float("inf"))])
def test_simulators_refuse_an_invalid_incidence_curve(bad):
    from ltpred.simulate import simulate_followup_records
    with pytest.raises(ValueError):
        simulate_under_LTM_single(["m"], n_sim=10, use_age=True, seed=1, **bad)
    curve = dict(pop_prev=.1, mid_point=60., slope=.1)
    curve.update(bad)
    with pytest.raises(ValueError):
        simulate_followup_records(np.random.default_rng(0), 10, **curve)


@pytest.mark.parametrize("pop_prev", [1.5, -.1, 0.])
def test_followup_records_refuse_an_invalid_prevalence(pop_prev):
    from ltpred.simulate import simulate_followup_records
    with pytest.raises(ValueError, match="pop_prev"):
        simulate_followup_records(np.random.default_rng(0), 10, pop_prev=pop_prev,
                                  mid_point=60., slope=.1)


def test_unmatched_parent_join_warns():
    with pytest.warns(UserWarning, match="parent"):
        pedigree_birth_times([1, 2, 3], [None, None, "1"], [None, None, "2"])


def test_undefined_residual_correlation():
    a, b = [simulate_under_LTM_multi(3, h2=(.75, .4), residual_re=r, seed=7)
            for r in (-.9, .9)]
    np.testing.assert_array_equal(a.liabilities, b.liabilities)
    assert np.isnan(a.truth["residual_re"]) and np.isnan(b.truth["residual_re"])


def test_two_trait_labels_and_prevalences():
    prev = np.array([.1, .2])
    sim = simulate_under_LTM_multi(3, seed=1, pop_prev=prev)
    prev[0] = .8
    np.testing.assert_array_equal(sim.pop_prev, [.1, .2])
    for names in (["A"], ["A", "A"], ["A", 2], "AB"):
        with pytest.raises(ValueError, match="phen_names"):
            simulate_under_LTM_multi(3, phen_names=names)
    for key in ("h2", "pop_prev"):
        with pytest.raises(ValueError, match=key):
            simulate_under_LTM_multi(3, **{key: np.array([[.2], [.4]])})
