"""Relatedness table and covariance-matrix construction."""

import numpy as np
import pytest

from ltpred.covariance import (get_relatedness, construct_covmat_single,
                               construct_covmat_multi,
                               correct_positive_definite)


@pytest.mark.parametrize("s1,s2,expected", [
    ("g", "g", 1.0), ("g", "o", 1.0), ("o", "o", 1.0),
    ("o", "m", 0.5), ("o", "f", 0.5), ("o", "s1", 0.5),
    ("g", "s2", 0.5),
    ("o", "mgm", 0.25), ("o", "pgf", 0.25),
    ("o", "mhs1", 0.25), ("o", "mau1", 0.25),
    ("m", "f", 0.0), ("m", "pgm", 0.0), ("mgm", "pgf", 0.0),
    ("m", "s1", 0.5), ("m", "mgm", 0.5), ("m", "mau1", 0.5),
    ("s1", "s2", 0.5), ("mgm", "mhs1", 0.25),
    # rows folded from the former kind-by-kind generator: every same-side or
    # side-neutral kind pair at one representative role each (symmetry is
    # test_relatedness_symmetric_exhaustive's job, so one orientation each)
    ("c1.1", "g", 0.5), ("c1.1", "m", 0.25), ("c1.1", "mau1", 0.125),
    ("c1.1", "mgm", 0.125), ("c1.1", "mhs1", 0.125), ("c1.1", "o", 0.5),
    ("c1.1", "s1", 0.25), ("g", "m", 0.5), ("g", "mau1", 0.25),
    ("g", "mgm", 0.25), ("g", "mhs1", 0.25), ("g", "s1", 0.5),
    ("m", "mhs1", 0.5), ("mau1", "mau2", 0.5), ("mau1", "mgm", 0.5),
    ("mau1", "mhs1", 0.25), ("mau1", "s1", 0.25), ("mgm", "mgf", 0.0),
    ("mgm", "s1", 0.25), ("mhs1", "mhs2", 0.5), ("mhs1", "s1", 0.25),
])
def test_relatedness_h2_one(s1, s2, expected):
    # h2=1 gives the bare shared-DNA fraction
    assert get_relatedness(s1, s2, h2=1.0) == pytest.approx(expected)


def test_relatedness_scales_with_h2():
    assert get_relatedness("o", "m", h2=0.4) == pytest.approx(0.2)
    assert get_relatedness("g", "g", h2=0.3) == pytest.approx(0.3)


def test_single_covmat_structure():
    cov = construct_covmat_single(fam_vec=["m", "f", "s1"], h2=0.5)
    assert cov.roles == ["g", "o", "m", "f", "s1"]
    m = cov.matrix
    assert np.allclose(m, m.T)
    assert m[0, 0] == pytest.approx(0.5)   # var(g) = h2
    assert m[1, 1] == pytest.approx(1.0)   # var(o) = 1
    assert m[0, 1] == pytest.approx(0.5)   # cov(g, o) = h2
    assert m[2, 3] == pytest.approx(0.0)   # parents unrelated
    assert np.min(np.linalg.eigvalsh(m)) > 0  # PD


def test_single_covmat_default_is_pd():
    cov = construct_covmat_single(h2=0.5)  # m, f, s1, 4 grandparents
    assert np.min(np.linalg.eigvalsh(cov.matrix)) > 0








def test_add_ind_false_omits_g_o():
    cov = construct_covmat_single(fam_vec=["m", "f"], add_ind=False, h2=0.5)
    assert cov.roles == ["m", "f"]


def test_multi_covmat_blocks():
    gcorr = np.array([[1.0, 0.4], [0.4, 1.0]])
    fcorr = np.array([[1.0, 0.5], [0.5, 1.0]])
    h2 = np.array([0.5, 0.3])
    cov = construct_covmat_multi(fam_vec=["m"], genetic_corrmat=gcorr,
                                 full_corrmat=fcorr, h2_vec=h2,
                                 phen_names=["A", "B"])
    # roles per trait: g, o, m -> k=3, phenotype-major
    assert cov.roles == ["g", "o", "m", "g", "o", "m"]
    m = cov.matrix
    assert m.shape == (6, 6)
    assert np.allclose(m, m.T)
    # same-trait diagonal blocks
    assert m[0, 0] == pytest.approx(0.5)   # var g, trait A
    assert m[3, 3] == pytest.approx(0.3)   # var g, trait B
    # cross-trait, same individual: g<->g = genetic covariance
    gcov = 0.4 * np.sqrt(0.5 * 0.3)
    assert m[0, 3] == pytest.approx(gcov)
    # cross-trait, same individual: o<->o = full correlation
    assert m[1, 4] == pytest.approx(0.5)


def test_multi_covmat_rejects_incoherent_genetic_environment_split():
    # R_g and R_p are each valid correlation matrices, but together with h2 they
    # imply E = R_p - D R_g D with a negative eigenvalue.
    rg = np.array([[1.0, 0.9], [0.9, 1.0]])
    rp = np.array([[1.0, 0.1], [0.1, 1.0]])
    with pytest.raises(ValueError, match="incoherent"):
        construct_covmat_multi(fam_vec=["m"], h2_vec=[0.8, 0.8],
                               genetic_corrmat=rg, full_corrmat=rp)


@pytest.mark.parametrize(
    "name,matrix,match",
    [
        ("genetic_corrmat", np.array([[1.0, 0.2], [0.1, 1.0]]), "symmetric"),
        ("full_corrmat", np.array([[0.9, 0.0], [0.0, 1.0]]), "unit diagonal"),
        ("genetic_corrmat", np.array([[1.0, 1.2], [1.2, 1.0]]),
         "positive semi-definite"),
    ],
)
def test_multi_covmat_validates_correlation_matrices(name, matrix, match):
    kwargs = dict(h2_vec=[0.2, 0.2], genetic_corrmat=np.eye(2),
                  full_corrmat=np.eye(2))
    kwargs[name] = matrix
    with pytest.raises(ValueError, match=match):
        construct_covmat_multi(fam_vec=["m"], **kwargs)


def test_correct_positive_definite_leaves_pd_alone():
    cov = construct_covmat_single(fam_vec=["m", "f"], h2=0.5).matrix
    fixed, n = correct_positive_definite(cov)
    assert n == 0
    assert np.array_equal(fixed, cov)


def test_correct_positive_definite_fixes_non_pd():
    bad = np.array([[1.0, 0.99, 0.99], [0.99, 1.0, -0.99], [0.99, -0.99, 1.0]])
    assert np.min(np.linalg.eigvalsh(bad)) < 0
    fixed, n = correct_positive_definite(bad)
    assert n > 0
    assert np.min(np.linalg.eigvalsh(fixed)) >= 0
    assert np.allclose(np.diag(fixed), np.diag(bad))  # diagonal preserved


@pytest.mark.parametrize("bad", ["s1abc", "c1x2", "zzz", "go", "m1", "s1.2"])
def test_malformed_roles_rejected(bad):
    # fullmatch validation rejects trailing junk instead of silently accepting it
    with pytest.raises(ValueError):
        get_relatedness("o", bad, 0.5)


def _sibling_cohort(role, concordant, first=0, n=1000, cases=500):
    """Proband-sibling pairs at K = 0.5 with ``concordant`` case and control pairs."""
    from ltpred import Family, Member

    def member(r, affected):
        return Member(r, 0., np.inf) if affected else Member(r, -np.inf, 0.)
    return [Family(first + i, [member("o", i < cases),
                               member(role, i < concordant or cases <= i < 2*cases - concordant)])
            for i in range(n)]


@pytest.mark.parametrize("spelling", ["S1", "G", "O"])
@pytest.mark.parametrize("fitter", ["fit_pairwise", "fit_variance_components"])
def test_noncanonical_role_spellings_cannot_identify_components(spelling, fitter):
    # Full siblings identify only 0.5 A + C. Spelling half of them "S1" gave
    # additive relatedness without the sibship kernel, a second design row
    # and finite A and C estimates; canonical spelling is rank-deficient.
    import ltpred
    families = _sibling_cohort(spelling, 280) + _sibling_cohort("s1", 315, first=1000)
    controls = dict(n_iter=8, burn_in=4, seed=1) if fitter == "fit_variance_components" else {}
    with pytest.raises(ValueError, match="valid relative abbreviation"):
        getattr(ltpred, fitter)(families, components=("A", "C"), sampling="population", **controls)


@pytest.mark.parametrize("ok", ["g", "o", "m", "f", "s", "s1", "mgm", "c1.1", "mhs2", "pau3"])
def test_wellformed_roles_accepted(ok):
    assert not np.isnan(get_relatedness("g", ok, h2=1.0))


def test_children_same_vs_different_partner_group():
    # same partner group -> full sibs (0.5); different group -> half sibs (0.25)
    assert get_relatedness("c1.1", "c1.2", h2=1.0) == pytest.approx(0.5)
    assert get_relatedness("c1.1", "c2.1", h2=1.0) == pytest.approx(0.25)
    assert get_relatedness("c1.1", "c1.1", h2=1.0) == pytest.approx(1.0)  # self
    # a child is a half-relative (0.25*h2) of the proband's siblings
    assert get_relatedness("c1.1", "s1", h2=1.0) == pytest.approx(0.25)


def test_correct_positive_definite_is_strict():
    # a positive-*semi*definite matrix (min eig 0) is pushed strictly PD
    psd = np.array([[1.0, 1.0], [1.0, 1.0]])       # eigenvalues 2, 0
    fixed, n = correct_positive_definite(psd)
    assert n > 0
    assert np.min(np.linalg.eigvalsh(fixed)) > 0


def test_correct_positive_definite_respects_the_limit():
    # correction_limit is the number of correction attempts allowed: a limit of
    # zero rejects an unrepaired matrix instead of correcting it once
    # (review 2026-09, T3-2)
    bad = np.array([[1.0, 1.0], [1.0, 1.0]])       # eigenvalues 2, 0
    with pytest.raises(ValueError, match="positive-definite"):
        correct_positive_definite(bad, correction_limit=0)
    fixed, n = correct_positive_definite(bad, correction_limit=2)
    assert 0 < n <= 2
    assert np.min(np.linalg.eigvalsh(fixed)) > 0


# --- pedigree / kinship input -------------------------------------------------
from ltpred.covariance import kinship_from_pedigree, construct_covmat_from_kinship


def test_kinship_standard_relationships():
    # proband o, parents m/f, sibs s1/s2, maternal grandparents (founders)
    ids    = ["o", "m", "f", "s1", "s2", "mgm", "mgf"]
    father = ["f", "mgf", None, "f", "f", None, None]
    mother = ["m", "mgm", None, "m", "m", None, None]
    _, A = kinship_from_pedigree(ids, father, mother)
    idx = {p: i for i, p in enumerate(ids)}
    assert A[idx["o"], idx["o"]] == pytest.approx(1.0)          # non-inbred self
    assert A[idx["o"], idx["m"]] == pytest.approx(0.5)          # parent-offspring
    assert A[idx["o"], idx["f"]] == pytest.approx(0.5)
    assert A[idx["s1"], idx["s2"]] == pytest.approx(0.5)        # full sibs
    assert A[idx["o"], idx["mgm"]] == pytest.approx(0.25)       # grandparent
    assert A[idx["m"], idx["f"]] == pytest.approx(0.0)          # unrelated spouses
    assert np.allclose(A, A.T)


def test_kinship_halfsibs_cousins_inbreeding():
    # paternal half-sibs share only the father
    _, A = kinship_from_pedigree(["fa", "m1", "m2", "c1", "c2"],
                                 [None, None, None, "fa", "fa"],
                                 [None, None, None, "m1", "m2"])
    assert A[3, 4] == pytest.approx(0.25)
    # first cousins: children of two full sibs
    ids = ["gm", "gf", "sA", "sB", "pA", "pB", "c1", "c2"]
    fa = [None, None, "gf", "gf", None, None, "pA", "pB"]
    mo = [None, None, "gm", "gm", None, None, "sA", "sB"]
    _, A = kinship_from_pedigree(ids, fa, mo)
    assert A[6, 7] == pytest.approx(0.125)                      # first cousins
    # inbreeding: child of two full sibs has A_ii = 1 + 0.5*0.5 = 1.25
    _, A = kinship_from_pedigree(["gm", "gf", "sA", "sB", "x"],
                                 [None, None, "gf", "gf", "sA"],
                                 [None, None, "gm", "gm", "sB"])
    assert A[4, 4] == pytest.approx(1.25)


def test_covmat_from_kinship_matches_role_grammar():
    h2 = 0.6
    ids    = ["o", "m", "f", "s1", "s2", "mgm", "mgf", "pgm", "pgf"]
    father = ["f", "mgf", "pgf", "f", "f", None, None, None, None]
    mother = ["m", "mgm", "pgm", "m", "m", None, None, None, None]
    _, A = kinship_from_pedigree(ids, father, mother)
    ckin = construct_covmat_from_kinship(A, h2=h2, target=0)
    crole = construct_covmat_single(fam_vec=["m", "f", "s1", "s2", "mgm", "mgf",
                                             "pgm", "pgf"], h2=h2)
    assert np.allclose(ckin.matrix, crole.matrix)              # exact reproduction
    assert ckin.roles[:2] == ["g", "o"]
    assert construct_covmat_from_kinship(A, h2=h2, add_ind=False).matrix.shape == (9, 9)


def test_kinship_environment_kernels_match_role_grammar():
    from ltpred.fit import _component_matrix

    h2, c2, m2 = 0.4, 0.15, 0.10
    ids = ["o", "m", "f", "s1", "s2", "mgm", "mgf", "pgm", "pgf"]
    father = ["f", "mgf", "pgf", "f", "f", None, None, None, None]
    mother = ["m", "mgm", "pgm", "m", "m", None, None, None, None]
    _, A = kinship_from_pedigree(ids, father, mother)
    C = _component_matrix(ids, "C")
    M = _component_matrix(ids, "M")

    kin = construct_covmat_from_kinship(
        A, h2=h2, target=0, c2=c2, c_kernel=C, m2=m2, m_kernel=M)
    role = construct_covmat_single(
        fam_vec=ids[1:], h2=h2, c2=c2, m2=m2)
    np.testing.assert_allclose(kin.matrix, role.matrix, rtol=0, atol=1e-12)


def test_kinship_environment_kernel_validation():
    A = np.eye(2)
    I = np.eye(2)
    with pytest.raises(ValueError, match="required when c2 is nonzero"):
        construct_covmat_from_kinship(A, 0.5, c2=0.1)
    with pytest.raises(ValueError, match="supplied without c2"):
        construct_covmat_from_kinship(A, 0.5, c_kernel=I)
    with pytest.raises(ValueError, match="finite nonnegative"):
        construct_covmat_from_kinship(A, 0.5, c2=np.nan)
    with pytest.raises(ValueError, match="finite nonnegative"):
        construct_covmat_from_kinship(A, 0.5, c2=-0.1)
    with pytest.raises(ValueError, match="must not exceed 1"):
        construct_covmat_from_kinship(
            A, h2=0.8, c2=0.2, c_kernel=I, m2=0.1, m_kernel=I)
    with pytest.raises(ValueError, match=r"shape \(2, 2\)"):
        construct_covmat_from_kinship(A, 0.5, c2=0.1, c_kernel=np.eye(3))
    with pytest.raises(ValueError, match="finite values"):
        construct_covmat_from_kinship(
            A, 0.5, c2=0.1, c_kernel=np.array([[1.0, np.nan], [np.nan, 1.0]]))
    with pytest.raises(ValueError, match="symmetric"):
        construct_covmat_from_kinship(
            A, 0.5, c2=0.1, c_kernel=np.array([[1.0, 0.2], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="unit diagonal"):
        construct_covmat_from_kinship(A, 0.5, c2=0.1, c_kernel=0.5 * I)
    with pytest.raises(ValueError, match="positive semi-definite"):
        construct_covmat_from_kinship(
            A, 0.5, c2=0.1, c_kernel=np.array([[1.0, 2.0], [2.0, 1.0]]))


def test_kinship_inputs_canonicalize_accepted_numeric_asymmetry():
    # The public 1e-8 validation tolerance is wider than the PA/Gibbs symmetry
    # tolerance. Accepted numerical noise must therefore be removed here.
    A = np.array([[1.0, 5e-9], [0.0, 1.0]])
    C = np.array([[1.0, 5e-9], [0.0, 1.0]])
    cov = construct_covmat_from_kinship(
        A, h2=0.4, c2=0.2, c_kernel=C).matrix
    np.testing.assert_array_equal(cov, cov.T)


@pytest.mark.parametrize("components", [{}, {"c2": 0.2, "c_kernel": np.ones((2, 2))}])
def test_kinship_covariance_preserves_inbred_threshold_scale(components):
    A = np.array([[1.25, 0.5], [0.5, 1.0]])
    h2 = 0.5
    cov = construct_covmat_from_kinship(A, h2=h2, target=0, **components).matrix

    raw_target_var = 1.0 + h2 * (A[0, 0] - 1.0)
    assert np.array_equal(np.diag(cov)[1:], np.ones(2))
    assert cov[0, 0] == pytest.approx(h2 * A[0, 0] / raw_target_var)
    assert cov[0, 1] == pytest.approx(h2 * A[0, 0] / raw_target_var)


def test_kinship_is_independent_of_record_order():
    # The tabular method needs parents placed before their children; the
    # topological sort (Kahn's) supplies that regardless of how the records are
    # listed. Youngest-first listing is the ordering that costs the naive
    # repeated-scan sort one pass per generation, so pin it explicitly.
    ids    = ["o", "m", "f", "s1", "mgm", "mgf", "pgm", "pgf"]
    father = ["f", "mgf", "pgf", "f", None, None, None, None]
    mother = ["m", "mgm", "pgm", "m", None, None, None, None]
    _, A = kinship_from_pedigree(ids, father, mother)

    rng = np.random.default_rng(11)
    for _ in range(20):
        perm = rng.permutation(len(ids))
        p_ids = [ids[i] for i in perm]
        p_fa = [father[i] for i in perm]
        p_mo = [mother[i] for i in perm]
        _, A_p = kinship_from_pedigree(p_ids, p_fa, p_mo)
        # A_p is in permuted order; map it back and require an exact match
        back = np.empty_like(A_p)
        pos = {pid: k for k, pid in enumerate(p_ids)}
        for a, ia in enumerate(ids):
            for b, ib in enumerate(ids):
                back[a, b] = A_p[pos[ia], pos[ib]]
        assert np.array_equal(back, A)


def test_covmat_from_kinship_scales_inbred_target_genetic_variance():
    ids = ["gm", "gf", "sA", "sB", "x"]
    father = [None, None, "gf", "gf", "sA"]
    mother = [None, None, "gm", "gm", "sB"]
    _, A = kinship_from_pedigree(ids, father, mother)
    target = ids.index("x")
    h2 = 0.8

    cov = construct_covmat_from_kinship(A, h2=h2, target=target).matrix

    raw_genetic_var = h2 * A[target, target]
    raw_liability_var = 1.0 + h2 * (A[target, target] - 1.0)
    expected = raw_genetic_var / raw_liability_var
    assert cov[0, 0] == pytest.approx(expected)
    assert cov[0, 1 + target] == pytest.approx(expected)
    assert np.allclose(np.diag(cov)[1:], 1.0)
    assert np.min(np.linalg.eigvalsh(cov)) > 0.0


def test_kinship_input_validation():
    with pytest.raises(ValueError, match="unique"):
        kinship_from_pedigree(["a", "a"], [None, None], [None, None])
    with pytest.raises(ValueError, match="share length"):
        kinship_from_pedigree(["a", "b"], [None], [None, None])
    with pytest.raises(ValueError, match="own parent"):
        kinship_from_pedigree(["a"], ["a"], [None])
    with pytest.raises(ValueError, match="cycle"):
        kinship_from_pedigree(["a", "b"], ["b", "a"], [None, None])
    _, A = kinship_from_pedigree(["a"], [None], [None])
    with pytest.raises(ValueError, match="h2"):
        construct_covmat_from_kinship(A, h2=1.5)
    with pytest.raises(ValueError, match="target"):
        construct_covmat_from_kinship(A, 0.5, target=5)


def test_multi_covmat_add_ind_false_same_person_cross_trait_uses_full_corr():
    # add_ind=False strips g/o, so row 0 is a *relative*: its same-person
    # cross-trait covariance is the full correlation, not the genetic one
    # (regression: the code keyed on row index 0 instead of the "g" role label)
    gcorr = np.array([[1.0, 0.4], [0.4, 1.0]])
    fcorr = np.array([[1.0, 0.7], [0.7, 1.0]])
    h2 = np.array([0.5, 0.3])
    cov = construct_covmat_multi(fam_vec=["m", "f"], add_ind=False,
                                 genetic_corrmat=gcorr, full_corrmat=fcorr,
                                 h2_vec=h2)
    assert cov.roles == ["m", "f", "m", "f"]
    k = 2
    for a in range(k):
        assert cov.matrix[a, k + a] == pytest.approx(0.7)
        assert cov.matrix[k + a, a] == pytest.approx(0.7)


def test_zero_h2_is_rejected_with_an_explanation():
    # h2 = 0 makes the `g` row identically zero, so the covariance is singular
    # in a way correct_positive_definite cannot repair. It used to be accepted
    # here and then failed downstream with an opaque "unable to enforce a
    # positive-definite covariance matrix".
    from ltpred.covariance import construct_covmat_from_kinship
    with pytest.raises(ValueError, match=r"h2 must be in \(0, 1\]"):
        construct_covmat_single(fam_vec=["m", "f"], h2=0.0)
    with pytest.raises(ValueError, match=r"all h2 must be in \(1e-08, 1\]"):
        construct_covmat_multi(fam_vec=["m"], h2_vec=[0.5, 0.0],
                               genetic_corrmat=np.eye(2),
                               full_corrmat=np.eye(2))
    with pytest.raises(ValueError, match=r"h2 must be in \(0, 1\]"):
        construct_covmat_from_kinship(np.eye(2), h2=0.0)
    # h2 = 1 and a small h2 above the 1e-8 floor still build
    construct_covmat_single(fam_vec=["m", "f"], h2=1.0)
    construct_covmat_single(fam_vec=["m", "f"], h2=1e-6)




def test_same_side_half_sibs_share_a_second_parent_by_convention():
    # the inherited LTFHPlus convention (see the get_relatedness docstring): two
    # same-side half-sibs are related 0.5*h2 *to each other* — an implied shared
    # second parent — while cross-side half-sibs are unrelated
    assert get_relatedness("mhs1", "mhs2", h2=0.4) == pytest.approx(0.5 * 0.4)
    assert get_relatedness("phs1", "phs2", h2=0.4) == pytest.approx(0.5 * 0.4)
    assert get_relatedness("mhs1", "phs1", h2=0.4) == pytest.approx(0.0)


def test_relatedness_self():
    """Every role has self-relatedness 1.0; g has variance h²."""
    assert get_relatedness("g", "g", h2=0.5) == pytest.approx(0.5)
    for role in ["o", "s1", "s2", "c1.1", "c1.2", "c2.1", "m", "f", "mgm", "mgf",
                 "pgm", "pgf", "mhs1", "mhs2", "phs1", "phs2", "mau1", "mau2",
                 "pau1", "pau2"]:
        assert get_relatedness(role, role, h2=0.5) == pytest.approx(1.0)


def test_relatedness_opposite_sides_are_zero():
    """Two side-specific roles on opposite sides are unrelated."""
    maternal = ["m", "mgm", "mgf", "mhs1", "mau1"]
    paternal = ["f", "pgm", "pgf", "phs1", "pau1"]
    for ma in maternal:
        for pa in paternal:
            assert get_relatedness(ma, pa, h2=1.0) == pytest.approx(0.0), \
                f"{ma!r} ↔ {pa!r} should be 0.0"


def test_relatedness_symmetric_exhaustive():
    """Every role pair is symmetric."""
    roles = [
        "g", "o", "m", "f", "s1", "s2",
        "mgm", "mgf", "pgm", "pgf",
        "mhs1", "phs1", "mau1", "pau1",
        "c1.1", "c1.2", "c2.1",
    ]
    for a in roles:
        for b in roles:
            assert get_relatedness(a, b, 0.4) == get_relatedness(b, a, 0.4), \
                f"{a!r} ↔ {b!r} not symmetric"


# --- shared-environment components on the role grammar (merged from
# --- tests/test_env_components.py)

def test_environment_components_add_to_the_right_pairs():
    m = construct_covmat_single(fam_vec=["m", "f", "s1"], h2=0.4, c2=0.15, m2=0.1)
    r = {role: i for i, role in enumerate(m.roles)}
    cov = m.matrix
    assert cov[r["o"], r["s1"]] == pytest.approx(0.2 + 0.15, abs=1e-12)   # full sibs: h2/2 + c2
    assert cov[r["m"], r["f"]] == pytest.approx(0.1, abs=1e-12)           # mates: m2
    assert cov[r["o"], r["m"]] == pytest.approx(0.2, abs=1e-12)           # parent-offspring unchanged
    non_g = [i for role, i in r.items() if role != "g"]
    np.testing.assert_allclose(np.diag(cov)[non_g], 1.0, rtol=0, atol=1e-12)
    assert cov[r["g"], r["g"]] == pytest.approx(0.4, abs=1e-12)
    # the genetic row is untouched (g shares no environment)
    np.testing.assert_allclose(cov[r["g"], :], [0.4, 0.4, 0.2, 0.2, 0.2], rtol=0, atol=1e-12)


@pytest.mark.parametrize("c2,m2", [(None, None), (0.0, None), (None, 0.0)])
def test_absent_or_zero_environment_components_reproduce_the_base_matrix(c2, m2):
    base = construct_covmat_single(fam_vec=["m", "f", "s1", "mgm"], h2=0.3)
    m = construct_covmat_single(fam_vec=["m", "f", "s1", "mgm"], h2=0.3, c2=c2, m2=m2)
    np.testing.assert_allclose(m.matrix, base.matrix, rtol=0, atol=1e-12)


@pytest.mark.parametrize("kwargs,match", [
    (dict(h2=0.5, c2=-0.1), "nonnegative"),
    (dict(h2=0.5, m2=-0.1), "nonnegative"),
    (dict(h2=0.6, c2=0.3, m2=0.2), "must not exceed 1"),
])
def test_role_grammar_builder_validates_environment_components(kwargs, match):
    # the kinship builder has its own check (test_kinship_environment_kernel_validation)
    with pytest.raises(ValueError, match=match):
        construct_covmat_single(fam_vec=["m"], **kwargs)


def test_c_covers_the_probands_children_sibship():
    # c1.1/c1.2 are full sibs in one partner group; the sibship regex used
    # to match only o/s*, so C silently skipped them and a family described
    # from the children's side got a different C structure than from the
    # parents' side.
    m = construct_covmat_single(fam_vec=["c1.1", "c1.2", "c2.1", "s1"], h2=0.4, c2=0.2)
    r = {role: i for i, role in enumerate(m.roles)}
    cov = m.matrix
    assert cov[r["c1.1"], r["c1.2"]] == pytest.approx(0.2 + 0.2, abs=1e-12)
    assert cov[r["o"], r["s1"]] == pytest.approx(0.2 + 0.2, abs=1e-12)
    # cross-group children are only half sibs -> no C, like mhs/phs
    assert cov[r["c1.1"], r["c2.1"]] == pytest.approx(0.1, abs=1e-12)
    # the kernel stays a disjoint partition, so the matrix stays PD
    assert np.linalg.eigvalsh(cov).min() > 0.0


def test_kinship_a_from_indices_matches_kinship_from_pedigree():
    from ltpred.covariance import _kinship_A
    from ltpred.pedigree import build_parent_graph, extract_pedigree
    rng = np.random.default_rng(4)
    ids = [f"p{i}" for i in range(90)]
    father = [None if i < 8 or rng.random() < .25 else ids[int(rng.integers(0, i))]
              for i in range(90)]
    mother = [None if i < 8 or rng.random() < .25 else ids[int(rng.integers(0, i))]
              for i in range(90)]
    # Independent draws can name one person as both parents, which the
    # pedigree parser rejects; leave that mother unknown (same RNG stream).
    mother = [None if m is not None and m == f else m for f, m in zip(father, mother)]
    with pytest.warns(UserWarning, match="both father and mother"):
        graph = build_parent_graph(ids, father, mother)
    for proband in ("p50", "p89"):
        ped = extract_pedigree(graph, proband, max_degree=2)
        with pytest.warns(UserWarning, match="both father and mother"):
            _, by_ids = kinship_from_pedigree(ped.ids, ped.father, ped.mother)
        by_indices = _kinship_A(ped.sire_index, ped.dam_index)
        np.testing.assert_array_equal(by_ids, by_indices)


def test_certified_psd_construct_covmat_is_bit_identical():
    from ltpred.covariance import (construct_covmat_from_kinship,
                                   kinship_from_pedigree, _PSD_CERTIFIED)
    _, A = kinship_from_pedigree(
        ["c", "f", "m", "mgm"], ["f", None, None, None], ["m", "mgm", "mgm", None])
    plain = construct_covmat_from_kinship(A, h2=.5, target=0)
    certified = construct_covmat_from_kinship(A, h2=.5, target=0,
                                              _certified_psd=_PSD_CERTIFIED)
    np.testing.assert_array_equal(plain.matrix, certified.matrix)
    assert plain.roles == certified.roles
    with pytest.raises(ValueError, match="positive semi-definite"):
        construct_covmat_from_kinship([[1., 2.], [2., 1.]], h2=.5)
    with pytest.raises(ValueError, match="positive semi-definite"):
        construct_covmat_from_kinship([[1., 2.], [2., 1.]], h2=.5,
                                      _certified_psd="not the sentinel")


def test_covmat_multi_fraction_table_matches_direct_relatedness():
    from ltpred.covariance import construct_covmat_multi, get_relatedness
    rng = np.random.default_rng(8)
    roles = ["m", "f", "s1", "mgm", "mgf", "mau1"]
    h2_vec = np.array([.4, .25])
    p = 2
    X = rng.normal(size=(p, p + 3)); s = np.sqrt(np.diag(X @ X.T))
    gc = (X @ X.T) / np.outer(s, s)
    Y = rng.normal(size=(p, p + 3)); s = np.sqrt(np.diag(Y @ Y.T))
    ec = (Y @ Y.T) / np.outer(s, s)
    D = np.sqrt(np.outer(h2_vec, h2_vec))
    full = gc * D + ec * np.sqrt(np.outer(1 - h2_vec, 1 - h2_vec))
    built = construct_covmat_multi(fam_vec=roles, add_ind=True,
                                   genetic_corrmat=gc, full_corrmat=full,
                                   h2_vec=h2_vec).matrix
    fam_roles = ["g", "o"] + roles
    k = len(fam_roles)
    genetic_cov = gc * D
    expected = np.empty((k * p, k * p))
    for p1 in range(p):
        for p2 in range(p):
            gcov = genetic_cov[p1, p2]
            for a, ra in enumerate(fam_roles):
                for b, rb in enumerate(fam_roles):
                    val = (get_relatedness(ra, rb, h2=h2_vec[p1]) if p1 == p2
                           else get_relatedness(ra, rb, h2=gcov))
                    expected[p1 * k + a, p2 * k + b] = val
            if p1 != p2:
                for a in range(k):
                    expected[p1 * k + a, p2 * k + a] = (gcov if fam_roles[a] == "g"
                                                         else full[p1, p2])
    np.testing.assert_array_equal(built, expected)


@pytest.mark.parametrize("h2", [1e-9, 1e-8])
def test_constructors_reject_h2_below_the_strict_pd_floor(h2):
    # review 2026-10-07: h2 <= 1e-8 used to pass the (0, 1] domain check and
    # die downstream in correct_positive_definite with an opaque "unable to
    # enforce" message, although the docs promised (0, 1] was valid. The
    # smallest eigenvalue of the g-o block is about h2, under that repair's
    # eps floor, so the constructors now reject it by name.
    with pytest.raises(ValueError, match="must exceed 1e-08"):
        construct_covmat_single(fam_vec=["m", "f"], h2=h2)
    with pytest.raises(ValueError, match="must exceed 1e-08"):
        construct_covmat_from_kinship(np.array([[1.0]]), h2=h2, target=0)
    with pytest.raises(ValueError, match="1e-08"):
        construct_covmat_multi(fam_vec=["m"], genetic_corrmat=[[1.0]],
                               full_corrmat=[[1.0]], h2_vec=[0.5, h2])


def test_h2_just_above_the_floor_still_builds():
    cov = construct_covmat_single(fam_vec=["m", "f"], h2=2e-8)
    corrected, n_iter = correct_positive_definite(cov.matrix)
    assert np.min(np.linalg.eigvalsh(corrected)) > 1e-8
    assert n_iter == 0


@pytest.mark.parametrize("side", ["m", "p"])
def test_same_side_half_sib_environment_matches_explicit_pedigree(side):
    from ltpred import estimate_liability_pa_arrays, estimate_liability_from_kinship
    from ltpred.fit import _component_matrix
    from ltpred.covariance import construct_covmat_from_kinship

    roles = ["o", f"{side}hs1", f"{side}hs2"]
    # These relatives share the proband's parent AND their other parent.
    A = np.array([[1., .25, .25], [.25, 1., .5], [.25, .5, 1.]])
    C = np.eye(3)
    C[1, 2] = C[2, 1] = 1.
    np.testing.assert_array_equal(_component_matrix(roles, "C"), C)
    actual = construct_covmat_single(roles, h2=.4, c2=.3)
    expected = construct_covmat_from_kinship(A, h2=.4, c2=.3, c_kernel=C)
    np.testing.assert_allclose(actual.matrix, expected.matrix, rtol=0, atol=1e-15)
    lo, hi = [[-np.inf, 2., 2.]], [[np.inf, 2., 2.]]
    mean, var = estimate_liability_pa_arrays(roles, lo, hi, h2=.4, c2=.3)
    kin_mean, _, kin_var = estimate_liability_from_kinship(
        A, lo, hi, h2=.4, c2=.3, c_kernel=C)
    assert mean[0] == pytest.approx(.4 / 1.5)
    np.testing.assert_allclose(mean, kin_mean, atol=1e-15)
    np.testing.assert_allclose(var, kin_var, atol=1e-15)


def test_parent_recorded_as_both_father_and_mother_is_rejected():
    # A join that copied the father id into the mother column made b a
    # product of selfing (inbreeding 1/2) and moved o's register score.
    from ltpred.pedigree import build_parent_graph
    ids, father, mother = ["a", "b", "o"], [None, "a", "b"], [None, "a", None]
    for parse in (kinship_from_pedigree, build_parent_graph):
        with pytest.raises(ValueError, match="both father and mother"):
            parse(ids, father, mother)


def test_removed_n_fam_mapping_passed_positionally_is_refused():
    # 0.7.x order was (fam_vec, n_fam, add_ind, h2): the mapping landed in
    # add_ind and h2=True read as 1.0, silently dropping the siblings.
    from ltpred.simulate import simulate_under_LTM_single
    with pytest.raises(TypeError, match="n_fam"):
        construct_covmat_single(None, {"s": 2}, h2=.3)
    with pytest.raises(TypeError, match="n_fam"):
        simulate_under_LTM_single(["m"], {"s": 2}, True, n_sim=3)
    with pytest.raises(TypeError, match="not bool"):
        construct_covmat_single(["m"], h2=True)
    with pytest.raises(ValueError, match="finite"):
        get_relatedness("o", "m", h2=float("nan"))


@pytest.mark.parametrize("bad, match", [
    (np.array([[1., np.nan], [np.nan, 1.]]), "finite"),
    (np.full((3, 3), np.inf), "finite"),
    (np.array([[1., .9], [-.9, 1.]]), "symmetric"),
    (np.ones((2, 3)), "square"),
])
def test_correct_positive_definite_refuses_invalid_input(bad, match):
    # eigvalsh reads one triangle and passes NaN through, so these were
    # certified positive definite with zero corrections.
    from ltpred.covariance import correct_positive_definite
    with pytest.raises(ValueError, match=match):
        correct_positive_definite(bad)


def test_covmat_multi_symmetrises_accepted_correlation_rounding():
    # Accepted at 1e-8 but kept asymmetric, the covariance then failed the
    # samplers' 1e-10 symmetry check inside estimate_liability.
    genetic = np.array([[1., .3], [.3 + 5e-9, 1.]])
    full = np.array([[1., .2], [.2, 1.]])
    cov = construct_covmat_multi(["m"], genetic_corrmat=genetic, full_corrmat=full,
                                 h2_vec=[.5, .4]).matrix
    np.testing.assert_array_equal(cov, cov.T)


@pytest.mark.parametrize("h2, c2, m2", [(.33, .56, .11), (.34, .55, .11), (.7, .2, .1)])
def test_components_summing_to_one_in_decimals_are_accepted(h2, c2, m2):
    construct_covmat_single(["m", "f", "s1"], h2=h2, c2=c2, m2=m2)
    construct_covmat_from_kinship(np.eye(2), h2=h2, c2=c2, c_kernel=np.eye(2),
                                  m2=m2, m_kernel=np.eye(2))
    with pytest.raises(ValueError, match="must not exceed 1"):
        construct_covmat_single(["m", "f", "s1"], h2=h2, c2=c2 + 1e-9, m2=m2)


@pytest.mark.parametrize("name,value", [
    ("eps", np.nan), ("eps", -1e-8), ("eps", True),
    ("correction_val", np.nan), ("correction_val", False),
    ("correction_val", -0.5), ("correction_val", 1.0),
    ("correction_limit", -1), ("correction_limit", 1.5),
    ("correction_limit", True),
])
def test_repair_control_contract(name, value):
    with pytest.raises(ValueError, match=f"^{name} must"):
        correct_positive_definite(np.ones((2, 2)), **{name: value})


def test_repair_control_rejects_empty_matrix():
    with pytest.raises(ValueError, match="non-empty"):
        correct_positive_definite(np.empty((0, 0)))


@pytest.mark.parametrize("field", ["A", "c_kernel", "m_kernel"])
def test_masked_covariance_kinship(field):
    inputs = dict(A=np.eye(2), h2=.5, c2=.1, m2=.1, c_kernel=np.eye(2), m_kernel=np.eye(2))
    inputs[field] = np.ma.array(inputs[field], mask=[[False, True], [True, False]])
    with pytest.raises(ValueError, match="masked"):
        construct_covmat_from_kinship(**inputs)


@pytest.mark.parametrize("field", ["genetic_corrmat", "full_corrmat", "h2_vec"])
def test_masked_covariance_multi(field):
    inputs = dict(genetic_corrmat=np.eye(2), full_corrmat=np.eye(2), h2_vec=[.5, .5])
    inputs[field] = np.ma.array(inputs[field], mask=True)
    with pytest.raises(ValueError, match="masked"):
        construct_covmat_multi(**inputs)


def test_masked_covariance_repair():
    with pytest.raises(ValueError, match="masked"):
        correct_positive_definite(np.ma.array(np.eye(2), mask=True))


@pytest.mark.parametrize("name", ["c2", "m2"])
def test_masked_covariance_role_components(name):
    with pytest.raises(ValueError, match="masked"):
        construct_covmat_single(h2=.5, **{name: np.ma.masked})
    with pytest.raises(ValueError, match="finite"):
        construct_covmat_single(h2=.5, **{name: np.nan})
