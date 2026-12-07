"""ltpred's kinship kernels are copies of phensim's; pin that they agree.

phensim is optional for ltpred, so ltpred keeps its own ``_kinship_A`` and
``_SelectedKinship._pair``. These tests feed both implementations the same
parent indices and require bit-identical results.
"""
import numpy as np
import pytest

phensim_pedigree = pytest.importorskip("phensim.pedigree")

from ltpred._selected_kinship import _SelectedKinship  # noqa: E402
from ltpred.covariance import _kinship_A, _parent_links  # noqa: E402
from ltpred.pedigree import build_parent_graph  # noqa: E402


def _random_pedigree(seed, n=40, n_founders=6):
    """Random-mating pedigree in shuffled record order.

    Parents are drawn from earlier members, so half-sibs through remarriage
    and matings between relatives (inbreeding) occur; some members have only
    one or no recorded parent.
    """
    rng = np.random.default_rng(seed)
    male = rng.random(n) < 0.5
    male[:2] = [True, False]
    father, mother = [None] * n_founders, [None] * n_founders
    for i in range(n_founders, n):
        dads = np.flatnonzero(male[:i])
        moms = np.flatnonzero(~male[:i])
        father.append(None if rng.random() < 0.1 else f"p{rng.choice(dads)}")
        mother.append(None if rng.random() < 0.1 else f"p{rng.choice(moms)}")
    ids = [f"p{i}" for i in range(n)]
    order = rng.permutation(n)
    return ([ids[i] for i in order], [father[i] for i in order],
            [mother[i] for i in order])


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_dense_kinship_matches_phensim(seed):
    ids, father, mother = _random_pedigree(seed)
    _, _, sire, dam, children, _ = _parent_links(ids, father, mother)
    ours = _kinship_A(sire, dam, children)
    np.testing.assert_array_equal(ours, phensim_pedigree._kinship_A(sire, dam, children))
    np.testing.assert_array_equal(ours, phensim_pedigree._kinship_A(sire, dam))
    # The random draws must actually exercise inbreeding and remarriage.
    assert np.diag(ours).max() > 1.0
    fathers = [f for f in father if f is not None]
    mates = {f: {m for f2, m in zip(father, mother) if f2 == f and m is not None}
             for f in fathers}
    assert max(len(v) for v in mates.values()) > 1


@pytest.mark.parametrize("seed,cache_size", [(0, 0), (1, 3), (2, 100_000), (3, 7)])
def test_selected_pairs_match_phensim(seed, cache_size):
    ids, father, mother = _random_pedigree(seed)
    graph = build_parent_graph(ids, father, mother)
    ours = _SelectedKinship(graph, cache_size)
    theirs = phensim_pedigree._SelectedKinship(
        graph.sire, graph.dam, graph.children, cache_size)
    n = len(graph.ids)
    for i in range(n):
        for j in range(i + 1):
            assert ours._pair(i, j) == theirs._pair(i, j), (i, j)
    np.testing.assert_array_equal(ours.matrix(np.arange(n)),
                                  _kinship_A(graph.sire, graph.dam))
