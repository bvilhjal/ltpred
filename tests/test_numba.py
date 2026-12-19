"""Optional Numba configuration behaves consistently across backends."""

import importlib

import numpy as np
import pytest

numba_mod = importlib.import_module("ltpred._numba")


@pytest.mark.parametrize("ncores,error,match", [
    *[(v, TypeError, "non-boolean integer") for v in (True, False, np.bool_(True))],
    *[(v, TypeError, "ncores must be an integer") for v in (1.0, np.float64(2), "2", None)],
    *[(v, ValueError, "ncores must be positive") for v in (0, -1, np.int64(-2))],
])
def test_set_num_threads_rejects_invalid_counts(monkeypatch, ncores, error, match):
    called = []
    monkeypatch.setattr(numba_mod, "_set_threads", called.append)

    with pytest.raises(error, match=match):
        numba_mod.set_num_threads(ncores)

    assert called == []


@pytest.mark.parametrize("ncores", [1, np.int64(3)])
def test_set_num_threads_delegates_normalized_integer(monkeypatch, ncores):
    called = []
    monkeypatch.setattr(numba_mod, "_set_threads", called.append)

    numba_mod.set_num_threads(ncores)

    assert called == [int(ncores)]


@pytest.mark.skipif(not numba_mod.HAVE_NUMBA, reason="Numba is optional")
@pytest.mark.parametrize("parallel", [False, True])
def test_cache_unavailable_keeps_jit(monkeypatch, parallel):
    # A read-only installation with no writable user directory has no locator.
    seen = []

    def njit(*, cache, parallel=False):
        def decorate(func):
            seen.append((cache, parallel))
            if cache:
                raise RuntimeError("cannot cache function 'f': no locator available for file 'f.py'")
            return func
        return decorate

    monkeypatch.setattr(numba_mod, "_njit", njit)
    decorator = numba_mod._jit_parallel if parallel else numba_mod._jit
    try:
        kernel = decorator(lambda x: x + 1)
    except RuntimeError as err:
        pytest.fail(f"missing disk cache prevented import: {err}")
    assert kernel(4) == 5
    assert seen == [(True, parallel), (False, parallel)]


@pytest.mark.skipif(not numba_mod.HAVE_NUMBA, reason="Numba is optional")
def test_unrelated_jit_error_propagates(monkeypatch):
    def njit(*, cache, **kwargs):
        assert cache
        raise RuntimeError("bad JIT configuration")
    monkeypatch.setattr(numba_mod, "_njit", njit)
    with pytest.raises(RuntimeError, match="bad JIT configuration"):
        numba_mod._jit(lambda x: x)
