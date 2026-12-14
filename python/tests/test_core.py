"""The C++ core against a line-by-line NumPy transcription of the R package's Armadillo code."""

import numpy as np
import pytest
from scipy import sparse

from spatialnnmf import _core
from spatialnnmf._utils import as_int32_csr

FLOOR, OFF = 1e-10, 1e-6


def gkl(X, M):
    y, mu = X + OFF, M + OFF
    return np.sum(y * (np.log(y) - np.log(mu)) - y + mu)


def ref_plain(X, E, S, iters):  # nmfgen() main loop
    E, S = E.copy(), S.copy()
    for _ in range(iters):
        S *= E.T @ (X / (E @ S))
        S /= S.sum(1, keepdims=True)
        S = np.maximum(S, FLOOR)
        E *= (X / (E @ S)) @ S.T
        E = np.maximum(E, FLOOR)
    return E, S


def ref_spatial(X, E, S, W, iters):  # nmfspatial() main loop
    E, S = E.copy(), S.copy()
    for _ in range(iters):
        E = np.maximum(E * ((X / (E @ S)) @ S.T), FLOOR)
        S = np.maximum(S * (E.T @ (X / (E @ S))), FLOOR)
        S /= S.sum(1, keepdims=True)
        E = E * ((X / (E @ S)) @ S.T)
        s = E.sum(1, keepdims=True)
        E = np.maximum((W @ (E / s)) * s, FLOOR)
        E /= E.sum(0, keepdims=True)
        S = np.maximum(S * (E.T @ (X / (E @ S))), FLOOR)
    r = S.sum(1)
    return E * r, S / r[:, None]


@pytest.fixture
def problem():
    rng = np.random.default_rng(1)
    X = rng.poisson(0.7, size=(80, 30)).astype(float)  # ~50% zeros, as in real counts
    X[:, 0] += 1  # no empty rows
    E0, S0 = rng.random((80, 3)), rng.random((3, 30))
    W = sparse.random(80, 80, density=0.1, random_state=1, format="csr") + sparse.eye(80, format="csr")
    W = as_int32_csr(W / W.sum(1))
    return X, E0, S0, W


def csr(X):
    return as_int32_csr(X)


def test_plain_matches_reference(problem):
    X, E0, S0, _ = problem
    E, S, err, trace, n_iter = _core.nmf_plain(csr(X), E0, S0, 25, -np.inf, 5)
    Er, Sr = ref_plain(X, E0, S0, 25)
    np.testing.assert_allclose(E, Er, rtol=1e-8)
    np.testing.assert_allclose(S, Sr, rtol=1e-8)
    assert n_iter == 25 and len(trace) == 25
    np.testing.assert_allclose(err, gkl(X, Er @ Sr), rtol=1e-10)


def test_spatial_matches_reference(problem):
    X, E0, S0, W = problem
    E, S, err, _, _ = _core.nmf_spatial(csr(X), E0, S0, W, 25, -np.inf, 5)
    Er, Sr = ref_spatial(X, E0, S0, W.toarray(), 25)
    np.testing.assert_allclose(E, Er, rtol=1e-8)
    np.testing.assert_allclose(S, Sr, rtol=1e-8)
    np.testing.assert_allclose(S.sum(1), 1)
    np.testing.assert_allclose(err, gkl(X, Er @ Sr), rtol=1e-10)


def test_convergence_stops_early(problem):
    X, E0, S0, _ = problem
    *_, trace, n_iter = _core.nmf_plain(csr(X), E0, S0, 5000, 1e-4, 10)
    assert n_iter < 5000
    assert np.all(np.diff(trace) <= 1e-9 * trace[0])  # error never increases


def test_weight_update_matches_reference(problem):
    X, E0, S0, _ = problem
    np.testing.assert_allclose(_core.weight_update(csr(X), E0, S0), E0 * ((X / (E0 @ S0)) @ S0.T), rtol=1e-10)


def test_bad_shapes(problem):
    X, E0, S0, _ = problem
    with pytest.raises(ValueError, match="Shapes"):
        _core.nmf_plain(csr(X), E0[:10], S0, 5, -np.inf, 1)
    with pytest.raises(ValueError, match="error_freq"):
        _core.nmf_plain(csr(X), E0, S0, 5, -np.inf, 0)
