"""Supported trio-register pipeline: observation-set and calendar contracts."""

import warnings

import numpy as np
import pytest

from ltpred import (build_parent_graph, estimate_liabilities,
                    estimate_liability_from_kinship, extract_pedigree,
                    kinship_from_pedigree, thresholds_from_cip)
from ltpred import Family, Member, estimate_liability, families_from_columns
from ltpred.quadrature import estimate_liability_quadrature_arrays


IDS = ["o", "m", "f", "mgm", "mgf", "pgm", "pgf"]
FATHER = ["f", "mgf", "pgf", None, None, None, None]
MOTHER = ["m", "mgm", "pgm", None, None, None, None]
STATUS = np.array([1, 0, 0, 1, 0, 0, 0])
AGE = np.array([45.0, 70.0, 70.0, 65.0, 75.0, 80.0, 78.0])
BIRTH = np.array([1980.0, 1950.0, 1950.0, 1925.0, 1925.0, 1925.0, 1925.0])
CIP_AGES = np.arange(0.0, 121.0)
K_POP = 0.10
CIP_VALUES = K_POP / (1.0 + np.exp((60.0 - CIP_AGES) / 8.0))


def pipeline_kwargs(**updates):
    kwargs = dict(
        ids=IDS,
        father=FATHER,
        mother=MOTHER,
        probands=["o"],
        status=STATUS,
        age=AGE,
        use="gwas",
        cip_ages=CIP_AGES,
        cip_values=CIP_VALUES,
        k_pop=K_POP,
        h2=0.5,
        max_degree=1,
    )
    kwargs.update(updates)
    return kwargs


def test_gwas_matches_manual_public_pieces_and_reports_observation_counts():
    out = estimate_liabilities(**pipeline_kwargs())

    graph = build_parent_graph(IDS, FATHER, MOTHER)
    ped = extract_pedigree(graph, "o", max_degree=1)
    member_index = np.array([graph.index[pid] for pid in ped.ids])
    lower, upper, _, _ = thresholds_from_cip(
        STATUS[member_index], AGE[member_index], CIP_AGES, CIP_VALUES,
        k_pop=K_POP, case_mode="pin")
    lower[ped.closure_only] = -np.inf
    upper[ped.closure_only] = np.inf
    _, relationship = kinship_from_pedigree(ped.ids, ped.father, ped.mother)
    expected, _, expected_var = estimate_liability_from_kinship(
        relationship, lower[None, :], upper[None, :], h2=0.5,
        method="pearson-aitken")

    np.testing.assert_allclose(out.est, expected, rtol=0, atol=0)
    np.testing.assert_allclose(out.var, expected_var, rtol=0, atol=0)
    np.testing.assert_array_equal(out.n_relatives, [2])
    np.testing.assert_array_equal(out.n_conditioned, [3])
    np.testing.assert_array_equal(out.n_closure_only, [4])
    np.testing.assert_array_equal(out.degree_max, [1])


@pytest.mark.parametrize("h2", [.5, 1., 1. - 1e-10, 1e-6])
def test_selected_pipeline_preserves_inbreeding_and_legacy_covariance_repair(h2):
    # The parents are full siblings; the grandparents are closure-only.
    ids = ["o", "a", "b", "gm", "gf"]
    father = ["a", "gf", "gf", None, None]
    mother = ["b", "gm", "gm", None, None]
    kwargs = pipeline_kwargs(ids=ids, father=father, mother=mother,
                             status=[1, 0, 1, 0, 0], age=[40., 60., 55., 85., 90.],
                             h2=h2)
    graph = build_parent_graph(ids, father, mother)
    ped = extract_pedigree(graph, "o", max_degree=1)
    rows = np.array([graph.index[i] for i in ped.ids])
    lower, upper, _, _ = thresholds_from_cip(
        np.asarray(kwargs["status"])[rows], np.asarray(kwargs["age"])[rows],
        CIP_AGES, CIP_VALUES, k_pop=K_POP)
    lower[ped.closure_only], upper[ped.closure_only] = -np.inf, np.inf
    _, full = kinship_from_pedigree(ped.ids, ped.father, ped.mother)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected, _, variance = estimate_liability_from_kinship(full, lower, upper, h2=h2)
        result = estimate_liabilities(**kwargs)
    np.testing.assert_allclose(result.est, expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(result.var, variance, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(result.n_closure_only, [2])


def test_selected_pipeline_preserves_rejection_of_unrepairable_covariance():
    # since review 2026-10-07 the h2=1e-10 case is rejected by name at the
    # constructors' strict-PD floor instead of reaching correct_positive_definite
    with pytest.raises(ValueError, match="must exceed 1e-08"):
        estimate_liabilities(**pipeline_kwargs(h2=1e-10))


def test_pipeline_selected_relationships_are_bounded_and_cache_size_independent(monkeypatch):
    import ltpred.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "_DENSE_KINSHIP_MIN_PAIR_FRACTION", 0)
    reference = estimate_liabilities(**pipeline_kwargs(probands=["o", "m", "f"]))

    # Beyond the dense cap, or with few selected members, the safely-PD path
    # must not build the closure A; ancestors still determine the selected
    # entries, whatever the cache.
    def forbidden(*args, **kwargs):
        raise AssertionError("selected-pair inference constructed full closure kinship")

    monkeypatch.setattr(pipeline_module, "_dense_relationships", forbidden)
    for cap, fraction in [(0, 2), (10**6, 10**6)]:  # too deep; too few selected
        monkeypatch.setattr(pipeline_module, "_DENSE_KINSHIP_MAX_MEMBERS", cap)
        monkeypatch.setattr(pipeline_module,
                            "_DENSE_KINSHIP_MIN_PAIR_FRACTION", fraction)
        for size in [0, 1, 5]:
            kwargs = pipeline_kwargs(probands=["o", "m", "f"], kinship_cache_size=size)
            if size == 0:   # identical scores, but reuse is off: it warns
                with pytest.warns(UserWarning, match="kinship_cache_size=0"):
                    result = estimate_liabilities(**kwargs)
            else:
                result = estimate_liabilities(**kwargs)
            np.testing.assert_array_equal(result.est, reference.est)
            np.testing.assert_array_equal(result.var, reference.var)


def test_pipeline_rejects_cycle_outside_selected_proband_component():
    with pytest.raises(ValueError, match="cycle"):
        estimate_liabilities(**pipeline_kwargs(
            ids=["o", "a", "b"], father=[None, "b", "a"],
            mother=[None, None, None], status=[0, 0, 0], age=[50., 50., 50.]))


def test_closure_diagnoses_are_ignored_by_default_and_explicitly_opted_in():
    altered_status = STATUS.copy()
    altered_age = AGE.copy()
    altered_status[3:] = 1 - altered_status[3:]
    altered_age[3:] = [35.0, 40.0, 45.0, 50.0]

    base = estimate_liabilities(**pipeline_kwargs())
    altered = estimate_liabilities(**pipeline_kwargs(
        status=altered_status, age=altered_age))
    np.testing.assert_allclose(base.est, altered.est, rtol=0, atol=0)
    np.testing.assert_allclose(base.var, altered.var, rtol=0, atol=0)

    base_conditioned = estimate_liabilities(**pipeline_kwargs(
        condition_closure=True))
    altered_conditioned = estimate_liabilities(**pipeline_kwargs(
        status=altered_status, age=altered_age, condition_closure=True))
    assert not np.isclose(base_conditioned.est[0], altered_conditioned.est[0])
    np.testing.assert_array_equal(base_conditioned.n_conditioned, [7])


def test_calendar_prediction_uses_each_relatives_attained_age_at_index():
    # At the proband's 2020 landmark (age 40), the mother was already a case
    # (2015) while the father's 2025 diagnosis was still in the future. The
    # father is therefore a control at age 70, not at the proband's age 40.
    ids = ["o", "m", "f"]
    father = ["f", None, None]
    mother = ["m", None, None]
    status = np.array([1, 1, 1])
    age = np.array([45.0, 65.0, 75.0])
    birth = np.array([1980.0, 1950.0, 1950.0])
    out = estimate_liabilities(
        ids, father, mother, probands=["o"], status=status, age=age,
        use="prediction", birth_time=birth, index_time=np.array([2020.0]),
        cip_ages=CIP_AGES, cip_values=CIP_VALUES, k_pop=K_POP,
        h2=0.5, max_degree=1)

    graph = build_parent_graph(ids, father, mother)
    ped = extract_pedigree(graph, "o", max_degree=1)
    assert ped.ids == ["o", "f", "m"]
    expected_status = np.array([0, 0, 1])
    expected_age = np.array([40.0, 70.0, 65.0])
    lower, upper, _, _ = thresholds_from_cip(
        expected_status, expected_age, CIP_AGES, CIP_VALUES,
        k_pop=K_POP, case_mode="pin")
    lower[0], upper[0] = -np.inf, np.inf
    _, relationship = kinship_from_pedigree(ped.ids, ped.father, ped.mother)
    expected, _, expected_var = estimate_liability_from_kinship(
        relationship, lower[None, :], upper[None, :], h2=0.5,
        method="pearson-aitken")

    np.testing.assert_allclose(out.est, expected, rtol=0, atol=0)
    np.testing.assert_allclose(out.var, expected_var, rtol=0, atol=0)
    np.testing.assert_array_equal(out.n_conditioned, [2])


def test_prediction_is_invariant_to_post_index_outcomes_but_not_preindex_history():
    ids = ["o", "m", "f"]
    father = ["f", None, None]
    mother = ["m", None, None]
    common = dict(
        ids=ids, father=father, mother=mother, probands=["o"],
        use="prediction", birth_time=np.array([1980.0, 1950.0, 1950.0]),
        index_time=np.array([2020.0]), cip_ages=CIP_AGES,
        cip_values=CIP_VALUES, k_pop=K_POP, h2=0.5, max_degree=1)

    # Proband and father differ only after 2020. Both versions reduce to the
    # same observation set at the landmark; the mother's 2015 case is shared.
    later_cases = estimate_liabilities(
        status=np.array([1, 1, 1]), age=np.array([45.0, 65.0, 75.0]), **common)
    later_controls = estimate_liabilities(
        status=np.array([0, 1, 0]), age=np.array([80.0, 65.0, 80.0]), **common)
    np.testing.assert_allclose(later_cases.est, later_controls.est, rtol=0, atol=0)
    np.testing.assert_allclose(later_cases.var, later_controls.var, rtol=0, atol=0)

    no_preindex_case = estimate_liabilities(
        status=np.array([0, 0, 0]), age=np.array([80.0, 65.0, 80.0]), **common)
    assert not np.isclose(later_cases.est[0], no_preindex_case.est[0])


@pytest.mark.parametrize("child_birth", [2020.0, 2025.0])
def test_prediction_leaves_newborn_and_not_yet_born_members_out(child_birth):
    # A child born at or after the landmark is no relative yet, and neither
    # the child nor the child's other parent enters the pedigree.
    ids = ["o", "c", "sp"]
    father = [None, "o", None]
    mother = [None, "sp", None]
    out = estimate_liabilities(
        ids, father, mother, probands=["o"], status=np.array([1, 1, 1]),
        age=np.array([45.0, 5.0, 50.0]), use="prediction",
        birth_time=np.array([1980.0, child_birth, 1980.0]),
        index_time=np.array([2020.0]), cip_ages=CIP_AGES,
        cip_values=CIP_VALUES, k_pop=K_POP, h2=0.5, max_degree=1)
    np.testing.assert_allclose(out.est, [0.0], rtol=0, atol=1e-15)
    np.testing.assert_array_equal(out.n_relatives, [0])
    np.testing.assert_array_equal(out.n_conditioned, [0])
    np.testing.assert_array_equal(out.n_closure_only, [0])
    np.testing.assert_array_equal(out.degree_max, [0])


# Proband o and the cousin share grandparents gf/gm, so the cousin's child
# "prior" is four steps from o. A child "future" of o and prior's mother,
# born in 2025, opens the three-step route o -> future -> partner -> prior.
_LANDMARK_IDS = ["o", "f", "a", "gf", "gm", "cousin", "partner", "prior", "future"]
_LANDMARK_FATHER = ["f", "gf", "gf", None, None, None, None, "cousin", "o"]
_LANDMARK_MOTHER = [None, "gm", "gm", None, None, "a", None, "partner", "partner"]
_LANDMARK_BIRTH = np.array([1980., 1950., 1950., 1920., 1920., 1980., 1980., 2005., 2025.])
_LANDMARK_AGE = np.array([50., 80., 80., 100., 100., 50., 50., 10., 5.])
_LANDMARK_COUNTS = ("n_relatives", "n_conditioned", "n_closure_only", "degree_max")


def _landmark_scores(index, prior_case):
    """Prediction scores of o without and with the child born in 2025."""
    status = np.array([0] * 7 + [prior_case, 0])

    def score(n):
        return estimate_liabilities(
            _LANDMARK_IDS[:n], _LANDMARK_FATHER[:n], _LANDMARK_MOTHER[:n],
            probands=["o"], status=status[:n], age=_LANDMARK_AGE[:n],
            use="prediction", birth_time=_LANDMARK_BIRTH[:n], index_time=[index],
            cip_ages=[0., 100.], cip_values=[0., .1], k_pop=.1, h2=.5, max_degree=3)
    return score(8), score(9)


@pytest.mark.parametrize("prior_case", [0, 1])
@pytest.mark.parametrize("index", [2010.0, 2020.0, 2025.0])
def test_prediction_is_invariant_to_births_after_the_landmark(index, prior_case):
    # Nobody born at or after the landmark is known then, so their parent
    # links must not route the search to earlier records.
    without, with_future = _landmark_scores(index, prior_case)
    for name in ("est", "var", *_LANDMARK_COUNTS):
        np.testing.assert_array_equal(getattr(with_future, name), getattr(without, name))


@pytest.mark.parametrize("birth", [[1980., 2020., 1920.], [1980., 1950., 2025.]])
def test_prediction_rejects_future_ancestors_even_in_closure(birth):
    with pytest.raises(ValueError, match="ancestor.*before index_time"):
        estimate_liabilities(
            ["o", "f", "gf"], ["f", "gf", None], [None] * 3, probands=["o"],
            status=[0, 0, 0], age=[55., 80., 100.], birth_time=birth, index_time=[2020.],
            use="prediction", cip_ages=CIP_AGES, cip_values=CIP_VALUES, h2=.5, max_degree=1)


def test_prediction_traverses_through_relatives_born_before_the_landmark():
    # Five years after that birth the route is known, and prior's 2015
    # diagnosis enters at three steps.
    without, with_future = _landmark_scores(2030.0, 1)
    np.testing.assert_array_equal(without.n_conditioned, [5])
    np.testing.assert_array_equal(with_future.n_conditioned, [8])
    assert with_future.est[0] > without.est[0] + 1e-3


def test_gwas_conditions_on_the_proband_status():
    common = dict(
        ids=["o"], father=[None], mother=[None], probands=["o"], age=[60.0],
        use="gwas", cip_ages=CIP_AGES, cip_values=CIP_VALUES, k_pop=K_POP,
        h2=0.5, max_degree=1)
    case = estimate_liabilities(status=[1], **common)
    control = estimate_liabilities(status=[0], **common)
    assert case.est[0] > control.est[0]
    np.testing.assert_array_equal(case.n_conditioned, [1])


def test_population_record_permutation_preserves_stratified_prediction():
    strata = np.array(["A", "B", "A", "B", "A", "B", "A"])
    curve_a = (CIP_AGES, CIP_VALUES, K_POP)
    curve_b_values = 0.15 / (1.0 + np.exp((55.0 - CIP_AGES) / 9.0))
    curve_b = (CIP_AGES, curve_b_values, 0.15)
    curves = {"A": curve_a, "B": curve_b}
    base = estimate_liabilities(
        IDS, FATHER, MOTHER, probands=["o"], status=STATUS, age=AGE,
        use="prediction", birth_time=BIRTH, index_time=[2020.0],
        strata=strata, cip_by_stratum=curves, h2=0.5, max_degree=1)

    order = np.arange(len(IDS))[::-1]
    permuted = estimate_liabilities(
        [IDS[i] for i in order], [FATHER[i] for i in order],
        [MOTHER[i] for i in order], probands=["o"], status=STATUS[order],
        age=AGE[order], use="prediction", birth_time=BIRTH[order],
        index_time=[2020.0], strata=strata[order],
        cip_by_stratum=curves, h2=0.5, max_degree=1)
    np.testing.assert_allclose(base.est, permuted.est, rtol=0, atol=0)
    np.testing.assert_allclose(base.var, permuted.var, rtol=0, atol=0)


def test_stratified_cips_route_each_record_to_its_own_curve():
    # A stratum carrying the single curve must reproduce the unstratified
    # score, and a different curve on one stratum must move it: a driver that
    # ignored cip_by_stratum would pass the first check and fail the second.
    strata = np.array(["A", "B", "A", "B", "A", "B", "A"])
    common = dict(ids=IDS, father=FATHER, mother=MOTHER, probands=["o"],
                  status=STATUS, age=AGE, use="prediction", birth_time=BIRTH,
                  index_time=[2020.0], h2=0.5, max_degree=1)
    single = estimate_liabilities(cip_ages=CIP_AGES, cip_values=CIP_VALUES,
                                  k_pop=K_POP, **common)
    curve_a = (CIP_AGES, CIP_VALUES, K_POP)
    same = estimate_liabilities(strata=strata, cip_by_stratum={
        "A": curve_a, "B": curve_a}, **common)
    np.testing.assert_array_equal(same.est, single.est)
    np.testing.assert_array_equal(same.var, single.var)

    curve_b = (CIP_AGES, 0.15 / (1.0 + np.exp((55.0 - CIP_AGES) / 9.0)), 0.15)
    moved = estimate_liabilities(strata=strata, cip_by_stratum={
        "A": curve_a, "B": curve_b}, **common)
    assert np.all(np.abs(moved.est - single.est) > 1e-6)


@pytest.mark.parametrize("keys,as_array", [
    ((1, "1"), False),
    ((("F", 1970), ("M", 1980)), False),
    ((("F", 1970), ("M", 1980)), True),
])
def test_cip_stratum_keys_preserve_types_and_tuples(keys, as_array):
    from scipy.special import ndtri

    labels = [keys[0], keys[1], keys[0]]
    if as_array:
        strata = np.empty(3, dtype=object)
        strata[:] = labels
    else:
        strata = labels
    curves = {key: ([0., 80.], [k, k], k) for key, k in zip(keys, [.01, .20])}
    result = estimate_liabilities(
        [0, 1, 2], [None] * 3, [None] * 3, probands=[0, 1, 2],
        status=[1] * 3, age=[40.] * 3, use="gwas", h2=.5,
        strata=strata, cip_by_stratum=curves)
    np.testing.assert_allclose(result.est, -.5 * ndtri([.01, .20, .01]))


def test_numpy_date_strata_accept_numpy_and_python_date_keys():
    from scipy.special import ndtri

    strata = np.array(["1970-01-01", "1980-01-01"], dtype="datetime64[D]")
    for keys in (strata, strata.tolist()):
        curves = {key: ([0., 80.], [k, k], k) for key, k in zip(keys, [.01, .20])}
        result = estimate_liabilities(
            [0, 1], [None] * 2, [None] * 2, probands=[0, 1],
            status=[1] * 2, age=[40.] * 2, use="gwas", h2=.5,
            strata=strata, cip_by_stratum=curves)
        np.testing.assert_allclose(result.est, -.5 * ndtri([.01, .20]))


def test_each_cip_curve_is_validated_once_not_per_proband(monkeypatch):
    import ltpred.pipeline as pipeline_module
    calls = []
    real = pipeline_module._validate_cip_curve

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(pipeline_module, "_validate_cip_curve", counting)
    strata = np.array(["A", "B", "A", "B", "A", "B", "A"])
    curves = {"A": (CIP_AGES, CIP_VALUES, K_POP),
              "B": (CIP_AGES, CIP_VALUES * 1.2, K_POP * 1.2)}
    for use, extra in (("gwas", {}), ("prediction", dict(
            birth_time=BIRTH, index_time=np.full(3, 2020.0)))):
        calls.clear()
        estimate_liabilities(IDS, FATHER, MOTHER, probands=["o", "m", "f"],
                             status=STATUS, age=AGE, use=use, strata=strata,
                             cip_by_stratum=curves, h2=0.5, **extra)
        assert len(calls) == 2


@pytest.mark.parametrize("bad_status", [
    [2, 0, 0, 1, 0, 0, 0],
    [np.nan, 0, 0, 1, 0, 0, 0],
])
def test_pipeline_rejects_nonbinary_status(bad_status):
    with pytest.raises(ValueError, match="boolean or 0/1"):
        estimate_liabilities(**pipeline_kwargs(status=bad_status))


def test_pipeline_rejects_invalid_use_calendar_and_closure_inputs():
    with pytest.raises(ValueError, match="use must"):
        estimate_liabilities(**pipeline_kwargs(use="risk"))
    with pytest.raises(ValueError, match="requires birth_time and index_time"):
        estimate_liabilities(**pipeline_kwargs(use="prediction"))
    with pytest.raises(ValueError, match="aligned to ids"):
        estimate_liabilities(**pipeline_kwargs(
            use="prediction", birth_time=BIRTH[:-1], index_time=[2020.0]))
    with pytest.raises(ValueError, match="aligned to probands"):
        estimate_liabilities(**pipeline_kwargs(
            use="prediction", birth_time=BIRTH, index_time=[2020.0, 2021.0]))
    with pytest.raises(ValueError, match="must not precede"):
        estimate_liabilities(**pipeline_kwargs(
            use="prediction", birth_time=BIRTH, index_time=[1979.0]))
    with pytest.raises(ValueError, match="must be omitted"):
        estimate_liabilities(**pipeline_kwargs(birth_time=BIRTH))
    with pytest.raises(TypeError, match="must be boolean"):
        estimate_liabilities(**pipeline_kwargs(condition_closure=1))
    with pytest.raises(ValueError, match="nonnegative"):
        estimate_liabilities(**pipeline_kwargs(age=[-1.0] + AGE[1:].tolist()))


def test_pipeline_rejects_mixed_or_malformed_cip_routing():
    strata = np.array(["A"] * len(IDS))
    with pytest.raises(ValueError, match="mutually exclusive"):
        estimate_liabilities(**pipeline_kwargs(
            strata=strata,
            cip_by_stratum={"A": (CIP_AGES, CIP_VALUES, K_POP)}))
    base = pipeline_kwargs()
    base.pop("cip_ages")
    base.pop("cip_values")
    base.pop("k_pop")
    with pytest.raises(
            ValueError,
            match=r"must be \(cip_ages, cip_values, k_pop\)"):
        estimate_liabilities(**base, strata=strata,
                             cip_by_stratum={"A": (CIP_AGES, CIP_VALUES)})


def test_unresolved_parents_are_surfaced_and_warned():
    # a and b carry unlisted non-null parents (2 of 3 records); c's resolve.
    ids = ["a", "b", "c"]
    father = ["x", "y", "a"]
    mother = [None, None, "b"]
    with pytest.warns(UserWarning, match="no id"):
        out = estimate_liabilities(
            ids, father, mother, probands=["c"],
            status=np.array([0, 0, 0]), age=np.array([65.0, 70.0, 45.0]),
            use="gwas", cip_ages=CIP_AGES, cip_values=CIP_VALUES,
            k_pop=K_POP, h2=0.5, max_degree=1)
    assert out.frac_records_with_unresolved_parents == pytest.approx(2.0 / 3.0)
    assert build_parent_graph(ids, father, mother).n_unresolved_parents == 2


def test_all_unresolved_parent_references_are_refused():
    # Integer ids with string parent references can never match; a register
    # boundary cannot explain zero resolved references, so this is refused.
    with pytest.raises(ValueError, match="0 matched"):
        estimate_liabilities(
            [1, 2, 3], ["3", None, None], ["2", None, None], probands=[1],
            status=np.array([0, 0, 0]), age=np.array([40.0, 65.0, 70.0]),
            use="gwas", cip_ages=CIP_AGES, cip_values=CIP_VALUES, k_pop=K_POP,
            h2=0.5)


def test_declared_unknown_founders_stay_silent():
    # The standard table's founders are all None: no diagnostic may fire.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = estimate_liabilities(**pipeline_kwargs())
        prediction = estimate_liabilities(**pipeline_kwargs(
            use="prediction", birth_time=BIRTH, index_time=[2020.0]))
    assert out.frac_records_with_unresolved_parents == 0.0
    assert prediction.frac_records_with_unresolved_parents == 0.0
    np.testing.assert_array_equal(prediction.proband_state,
                                  ["disease_free_and_followed"])


def test_proband_state_is_prediction_only():
    out = estimate_liabilities(**pipeline_kwargs())
    assert out.proband_state is None


def _trio_prediction(proband_status, proband_age, probands=None):
    ids = ["o", "m", "f"]
    common = dict(
        father=["f", None, None], mother=["m", None, None],
        probands=probands or ["o"], use="prediction",
        birth_time=np.array([1980.0, 1950.0, 1950.0]),
        index_time=np.array([2020.0] * len(probands or ["o"])),
        cip_ages=CIP_AGES, cip_values=CIP_VALUES, k_pop=K_POP, h2=0.5,
        max_degree=1)
    status = np.array([proband_status, 0, 0])
    age = np.array([proband_age, 65.0, 70.0])
    return estimate_liabilities(ids, status=status, age=age, **common)


def test_prediction_flags_prevalent_proband_without_changing_scores():
    # Proband diagnosed 2015, landmark 2020: not at risk, and now said so.
    with pytest.warns(UserWarning, match="prevalent_case"):
        prevalent = _trio_prediction(1, 35.0)
    np.testing.assert_array_equal(prevalent.proband_state, ["prevalent_case"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        clean = _trio_prediction(1, 45.0)   # onset 2025, after the landmark
    np.testing.assert_array_equal(clean.proband_state,
                                  ["disease_free_and_followed"])
    # The diagnostic changes nothing the driver computes.
    np.testing.assert_allclose(prevalent.est, clean.est, rtol=0, atol=0)
    np.testing.assert_allclose(prevalent.var, clean.var, rtol=0, atol=0)


def test_prediction_flags_proband_exited_before_index():
    # Follow-up ended 2010, landmark 2020: named, but not a prevalent case.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = _trio_prediction(0, 30.0)
    np.testing.assert_array_equal(out.proband_state, ["exited_before_index"])


@pytest.mark.parametrize("status,age,expected", [
    (1, 40.0, "prevalent_case"),            # onset exactly at the landmark
    (0, 40.0, "disease_free_and_followed"),  # follow-up ends exactly at it
])
def test_proband_state_landmark_boundary(status, age, expected):
    kwargs = dict(
        ids=["o"], father=[None], mother=[None], probands=["o"],
        status=np.array([status]), age=np.array([age]), use="prediction",
        birth_time=np.array([1980.0]), index_time=np.array([2020.0]),
        cip_ages=CIP_AGES, cip_values=CIP_VALUES, k_pop=K_POP, h2=0.5,
        max_degree=1)
    if expected == "prevalent_case":
        with pytest.warns(UserWarning, match="prevalent_case"):
            out = estimate_liabilities(**kwargs)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = estimate_liabilities(**kwargs)
    np.testing.assert_array_equal(out.proband_state, [expected])


def test_proband_state_aligns_to_probands():
    ids = ["o1", "o2"]
    with pytest.warns(UserWarning, match="1 of 2"):
        out = estimate_liabilities(
            ids, [None, None], [None, None], probands=["o1", "o2"],
            status=np.array([1, 0]), age=np.array([35.0, 60.0]),
            use="prediction", birth_time=np.array([1980.0, 1980.0]),
            index_time=np.array([2020.0, 2020.0]), cip_ages=CIP_AGES,
            cip_values=CIP_VALUES, k_pop=K_POP, h2=0.5, max_degree=1)
    np.testing.assert_array_equal(
        out.proband_state, ["prevalent_case", "disease_free_and_followed"])


def _register(**updates):
    kwargs = dict(ids=['o', 'm'], father=['0', 'NA'], mother=['m', ''],
                  probands=['o'], status=[1, 0], age=[40., 70.], h2=.5, use='gwas',
                  cip_ages=[0., 100.], cip_values=[0., .1], k_pop=.1)
    kwargs.update(updates)
    return estimate_liabilities(**kwargs)


def test_parent_markers_and_actual_zero_ids():
    result = _register()
    assert result.frac_records_with_unresolved_parents == 0.
    for zero in [0, '0']:
        _, relationship = kinship_from_pedigree([zero, 'child'], [None, zero], [None, None])
        assert relationship[0, 1] == .5
    with pytest.raises(ValueError, match='probands must be unique'):
        _register(probands=['o', 'o'])


def test_pandas_missing_ids_across_entry_points():
    pd = pytest.importorskip('pandas')
    for missing in [pd.NA, pd.NaT]:
        with pytest.raises(ValueError, match='fam_id must not contain missing'):
            families_from_columns([missing], ['o'], [1.], [np.inf])
        with pytest.raises(ValueError, match='ids must not contain missing'):
            kinship_from_pedigree([missing], [None], [None])
        assert _register(father=[missing, missing]).frac_records_with_unresolved_parents == 0.
        result = estimate_liability([Family('family', [Member('o', 1., np.inf, pid=missing)])], h2=.5)
        assert result.pids.tolist() == ['family']


def test_score_table_exports_copy_arrays_and_retain_repeated_pids():
    families = [Family(i, [Member('o', 1., np.inf, pid='shared')]) for i in [2, 1]]
    result = estimate_liability(families, h2=.5, method='quadrature')
    columns = result.to_dict()
    assert columns['pid'].tolist() == ['shared', 'shared']
    assert columns['fam_id'].tolist() == [2, 1]
    columns['genetic'][:] = -999
    assert np.all(result.genetic > 0)
    assert 'quadrature_error_genetic' in columns
    for value in [result, _register(), estimate_liability_quadrature_arrays(
            ['o'], np.array([[1.]]), np.array([[np.inf]]), .5)]:
        exported = value.to_dict()
        assert any(name == 'var' or name.startswith('var_') for name in exported)
        assert any(name == 'se' or name.startswith('se_') for name in exported)
        pd = pytest.importorskip('pandas')
        table = value.to_frame()
        assert isinstance(table, pd.DataFrame)
        assert list(table.columns) == list(exported)
        for key, array in exported.items():
            np.testing.assert_array_equal(table[key], array)


def test_population_export_preserves_tuple_person_ids():
    ids = [("cohort", 2), ("cohort", 1)]
    result = estimate_liabilities(
        ids, [None, None], [None, None], probands=ids[::-1],
        status=[0, 1], age=[50., 40.], use="gwas", h2=.5,
        cip_ages=[0., 100.], cip_values=[0., .1])
    columns = result.to_dict()
    assert columns["pid"].shape == (2,)
    assert columns["pid"].tolist() == ids[::-1]
    columns["pid"][0] = ("changed", 0)
    assert result.probands == ids[::-1]
    pytest.importorskip("pandas")
    assert result.to_frame()["pid"].tolist() == ids[::-1]


@pytest.mark.parametrize("h2", [.05, .5, .95])
def test_certified_reduction_matches_the_repair_path_bit_for_bit(h2, monkeypatch):
    # The pipeline skips correct_positive_definite when the inverse-trace bound
    # (methods report, "Marginalisation without repair") certifies the reduced
    # covariance; forcing the repair back on must change nothing.
    import ltpred.pipeline as pipeline
    ids = ["gm", "gf", "a", "b", "mate", "inbred", "half", "c1", "c2"]
    father = [None, None, "gf", "gf", None, "a", "a", "inbred", "inbred"]
    mother = [None, None, "gm", "gm", None, "b", "mate", "half", "half"]
    ages = np.arange(0., 101.)
    kwargs = dict(probands=ids[2:], status=[1, 0, 1, 0, 0, 1, 0, 1, 0],
                  age=[80., 82., 55., 52., 50., 30., 28., 10., 8.], use="gwas",
                  cip_ages=ages, cip_values=.1 / (1 + np.exp((60 - ages) / 8)),
                  h2=h2, max_degree=3)
    assert pipeline._covariance_reduction_is_safe(h2, len(ids))
    skipped = estimate_liabilities(ids, father, mother, **kwargs)
    monkeypatch.setattr(pipeline, "_PD_CERTIFIED", object())
    repaired = estimate_liabilities(ids, father, mother, **kwargs)
    np.testing.assert_array_equal(skipped.est, repaired.est)
    np.testing.assert_array_equal(skipped.var, repaired.var)


@pytest.mark.parametrize("column", ["ids", "father", "mother", "probands"])
@pytest.mark.parametrize("value", ["12", b"12", np.array(12), np.ma.array(["1", "2"], mask=[1, 0])])
def test_id_column_is_a_vector(column, value):
    inputs = dict(ids=["1", "2"], probands=["1"], father=[None]*2, mother=[None]*2)
    inputs[column] = value
    with pytest.raises((TypeError, ValueError), match=rf"^{column} (must|contains)"):
        _register(**inputs)


@pytest.mark.parametrize("column", ["ids", "father", "mother", "probands"])
def test_id_column_keys_must_be_hashable(column):
    with pytest.raises(ValueError, match="hashable"):
        _register(**{column: [["o"], "m"]})


def test_pedigree_guard_parent_younger_than_child():
    with pytest.raises(ValueError, match="ancestor.*before"):
        _register(use="prediction", birth_time=[1980, 1990], index_time=[2015])


@pytest.mark.parametrize("stratified", [False, True])
def test_register_incidence_floor_reaches_bounds_and_validation(stratified):
    from scipy.special import ndtri

    grid, values = [0, 10, 20], [0, 1e-8, 1e-6]
    curve = (dict(strata=["a", "a"], cip_by_stratum={"a": (grid, values, None)})
             if stratified else dict(cip_ages=grid, cip_values=values))
    scores = estimate_liabilities(
        ["a", "b"], [None]*2, [None]*2, probands=["a", "b"], status=[1, 1],
        age=[10, 20], use="gwas", h2=.5, min_cip=1e-9, **curve)
    np.testing.assert_allclose(scores.est, -.5 * ndtri(values[1:]), rtol=1e-14)


def test_landmark_entry_excludes_only_unobserved_histories():
    # The mother is retained in kinship even before observation begins.
    kwargs = dict(ids=["o", "m"], father=[None, None], mother=["m", None],
                  probands=["o"], status=[0, 1], age=[45, 80], use="prediction",
                  birth_time=[1980, 1950], index_time=[2015],
                  cip_ages=[0, 40, 65, 80], cip_values=[0, .05, .15, .25], h2=.5)
    prior = estimate_liabilities(**kwargs, age_entry=[40, 70])
    assert prior.n_relatives[0] == 1 and prior.n_conditioned[0] == 0
    assert prior.est[0] == 0 and prior.var[0] == pytest.approx(.5)
    assert prior.proband_state[0] == "not_yet_entered"
    observed = estimate_liabilities(**kwargs, age_entry=[35, 65])
    assert observed.n_conditioned[0] == 1 and observed.est[0] < 0
    assert observed.proband_state[0] == "disease_free_and_followed"
    np.testing.assert_array_equal(observed.est, estimate_liabilities(**kwargs).est)


def test_landmark_entry_varies_by_proband_and_overrides_condition_closure():
    # Both siblings were born but only one was followed by 2015.
    kwargs = pipeline_kwargs(
        use="prediction", probands=["s", "o"], index_time=[2021, 2015],
        ids=[*IDS, "s"], father=[*FATHER, "f"], mother=[*MOTHER, "m"],
        birth_time=[*BIRTH, 1982], status=[0]*8, age=[80, 90, 90, 110, 110, 110, 110, 70],
        age_entry=[0, 70, 70, 95, 95, 95, 95, 38], condition_closure=True)
    scores = estimate_liabilities(**kwargs)
    np.testing.assert_array_equal(scores.n_conditioned, [7, 0])
    np.testing.assert_array_equal(scores.n_relatives, [3, 3])
    np.testing.assert_array_equal(scores.n_closure_only, [4, 4])


@pytest.mark.parametrize("entry", [[0], [-1, 0], [0, 71], [0, np.nan],
                                   np.ma.array([1, 2], mask=[0, 1])])
def test_landmark_entry_must_describe_followup(entry):
    with pytest.raises(ValueError, match="age_entry"):
        _register(use="prediction", birth_time=[1980, 1950], index_time=[2015],
                  age_entry=entry)
    with pytest.raises(ValueError, match="age_entry"):
        _register(age_entry=[0, 0])


def test_deep_register_dense_path_matches_pedigree_oracle(monkeypatch):
    # Six generations, cousins sharing ancestors, record order reversed.
    # Only the proband, parents and grandparents contribute observations.
    import ltpred.pipeline as pipeline

    ids = list(range(63))[::-1]
    father = [2*i + 1 if i < 31 else None for i in ids]
    mother = [2*i + 2 if i < 31 else None for i in ids]
    mother[ids.index(29)] = 62  # two relatives share a mother
    kwargs = pipeline_kwargs(ids=ids, father=father, mother=mother, probands=[0],
                             status=[int(i in (2, 5)) for i in ids], age=[40.]*63,
                             max_degree=2)
    ped = extract_pedigree(build_parent_graph(ids, father, mother), 0, max_degree=2)
    _, expected = kinship_from_pedigree(ped.ids, ped.father, ped.mother)
    dense = pipeline._dense_relationships
    calls = []

    def check(*args):
        observed = dense(*args)
        np.testing.assert_array_equal(observed, expected)
        calls.append(True)
        return observed

    monkeypatch.setattr(pipeline, "_dense_relationships", check)
    estimate_liabilities(**kwargs)
    assert calls == [True]


def test_prediction_calendar_ties_are_unit_invariant():
    # The same entry and diagnosis, first in tenths of a year, then years.
    def score(unit, shift=0.):
        return _register(use="prediction", status=[1, 1], index_time=[20151 / unit],
                         birth_time=[19802 / unit, 19502 / unit],
                         age=[349 / unit + shift, 649 / unit + shift],
                         age_entry=[0, 649 / unit + shift], cip_ages=[0, 1000 / unit])
    with pytest.warns(UserWarning, match="already diagnosed"):
        exact = score(1)
    with pytest.warns(UserWarning, match="already diagnosed"):
        decimal = score(10)
    assert decimal.proband_state[0] == "prevalent_case"
    assert decimal.n_conditioned[0] == 1
    np.testing.assert_allclose(decimal.est, exact.est, atol=1e-14)
    later = score(10, 1 / 365.25)
    assert later.proband_state[0] == "disease_free_and_followed"
    assert later.n_conditioned[0] == 0


def test_prediction_ties_near_calendar_origin():
    # The origin lies between birth and diagnosis. Adding the first two
    # numbers rounds up for the case and down for the censored control.
    with pytest.warns(UserWarning, match="already diagnosed"):
        result = _register(ids=["o", "m"], probands=["o", "m"], use="prediction",
                           status=[1, 0], birth_time=[-34.8, -64.7],
                           age=[34.9, 64.8], index_time=[.1, .1])
    np.testing.assert_array_equal(result.proband_state,
                                  ["prevalent_case", "disease_free_and_followed"])


def test_mixed_id_types_have_stable_sibling_order():
    def score(sibs):
        return _register(ids=["o", *sibs, "f", "m"], father=["f"]*3 + [None]*2,
                         mother=["m"]*3 + [None]*2, status=[0]*5, use="prediction",
                         age=[60, *[30 if i == 21 else 40 for i in sibs], 85, 80],
                         birth_time=[1980, *[1970 if i == 21 else 1975 for i in sibs], 1945, 1950],
                         index_time=[2020], h2=.75, cip_ages=[0, 25, 40, 80],
                         cip_values=[0., .01, .22, .4], k_pop=.4)
    a, b = score([21, "21"]), score(["21", 21])
    np.testing.assert_array_equal(a.est, b.est)
    np.testing.assert_array_equal(a.var, b.var)


@pytest.mark.parametrize("bad", ["birth_time", "index_time", "units", "us", "ns"])
def test_calendar_dates_checked_before_float_conversion(bad):
    dates = dict(birth_time=np.array(["1980-01-01", "1950-01-01"], dtype="datetime64[D]"),
                 index_time=np.array(["2015-01-01"], dtype="datetime64[D]"))
    opts = dict(use="prediction", status=[0, 1], age=[18000, 26000],
                age_entry=[0, 25500], cip_ages=[0, 36525])
    assert _register(**dates, **opts).n_conditioned[0] == 0
    if bad == "units":
        dates["index_time"] = dates["index_time"].astype("datetime64[s]")
    elif bad in ("us", "ns"):
        dates = {key: value.astype(f"datetime64[{bad}]") for key, value in dates.items()}
    else:
        dates[bad][-1] = "NaT"
    with pytest.raises(ValueError, match="birth_time|index_time"):
        _register(**dates, **opts)


def test_calendar_precision():
    # Keep the precision of the supplied dates when widening to float64.
    with pytest.warns(UserWarning, match="already diagnosed"):
        out = _register(use="prediction", birth_time=np.array([1980.3, 1950.3], np.float32),
                        index_time=np.array([2015.1], np.float32), status=[1, 1],
                        age=np.array([34.8, 64.8], np.float32))
    assert out.proband_state[0] == "prevalent_case" and out.est[0] > 0


@pytest.mark.parametrize("kind", ["ticks", "duration"])
def test_calendar_rejects_ambiguous_units(kind):
    b = 2**53
    dates = dict(birth_time=[b, b-20], index_time=[b+40], age=[40, 61])
    if kind == "duration":
        dates = dict(birth_time=np.array(["1980", "1950"], dtype="datetime64[D]"),
                     index_time=np.array(["2015"], dtype="datetime64[D]"),
                     age=np.array([2000, 3700], dtype="timedelta64[W]"))
    with pytest.raises(ValueError, match="time|unit"):
        _register(use="prediction", status=[0, 1], age_entry=[0, 61], **dates)
