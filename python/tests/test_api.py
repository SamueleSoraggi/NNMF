import matplotlib
import numpy as np
import pytest
from scipy import sparse
from scipy.spatial.distance import cdist

import spatialnnmf
from spatialnnmf._utils import default_lengthscale, gaussian_kernel

matplotlib.use("agg")


def best_abs_corr(a, b):
    c = np.corrcoef(a.T, b.T)[: a.shape[1], a.shape[1] :]
    return np.abs(c).max(1)


def test_kernel_matches_dense_r_kernel(adata):
    xy = adata.obsm["spatial"][:200]
    d2 = cdist(xy, xy, "sqeuclidean")
    ls = np.mean(np.sort(np.sqrt(d2), 1)[:, 14])  # R: sort(x)[15]
    assert default_lengthscale(xy, [np.arange(200)]) == pytest.approx(ls)
    dense = np.exp(-d2 / ls**2)
    dense[dense < 0.1] = 0
    np.testing.assert_allclose(gaussian_kernel(xy, [np.arange(200)], ls, 0.1).toarray(), dense)


def test_nnmf_spatial_recovers_domains(sim):
    adata, W_true = sim
    spatialnnmf.tl.nnmf(adata, 2)
    W = adata.obsm["X_nnmf"]
    assert W.shape == (adata.n_obs, 2)
    assert adata.varm["nnmf_signatures"].shape == (adata.n_vars, 2)
    np.testing.assert_allclose(adata.varm["nnmf_signatures"].sum(0), 1)
    assert best_abs_corr(W / W.sum(1, keepdims=True), W_true / W_true.sum(1, keepdims=True)).min() > 0.95
    info = adata.uns["nnmf"]
    assert info["lengthscale"] > 0 and info["avg_nn"] > 1 and info["n_iter"] == len(info["error_trace"])


def test_spatial_smoother_than_plain(adata):
    plain = spatialnnmf.tl.nnmf(adata, 2, spatial_key=None, copy=True)
    spatial = spatialnnmf.tl.nnmf(adata, 2, copy=True)
    assert "X_nnmf" not in adata.obsm  # copy=True leaves the input alone

    def roughness(a):
        p = a.obsm["X_nnmf"] / a.obsm["X_nnmf"].sum(1, keepdims=True)
        return np.abs(np.diff(p[:, 0].reshape(30, 30), axis=1)).mean()

    assert roughness(spatial) < roughness(plain)
    assert plain.uns["nnmf"]["avg_nn"] == 0


def test_reproducible_and_sparse_input(adata):
    a = spatialnnmf.tl.nnmf(adata, 2, max_iter=50, copy=True)
    adata.X = sparse.csr_matrix(adata.X)
    b = spatialnnmf.tl.nnmf(adata, 2, max_iter=50, copy=True)
    np.testing.assert_allclose(a.obsm["X_nnmf"], b.obsm["X_nnmf"])


def test_batches_and_options(adata):
    spatialnnmf.tl.nnmf(adata, 2, batch_key="slice", not_sc=True, max_iter=50, key_added="b")
    assert adata.obsm["X_b"].shape == (adata.n_obs, 2)
    assert adata.uns["b"]["params"]["batch_key"] == "slice"


def test_input_validation(adata):
    bad = adata.copy()
    bad.X[:, 0] = 0
    with pytest.raises(ValueError, match="genes have only zeros"):
        spatialnnmf.tl.nnmf(bad, 2)
    bad = adata.copy()
    bad.X[0, 0] = -1
    with pytest.raises(ValueError, match="non-negative"):
        spatialnnmf.tl.nnmf(bad, 2)
    with pytest.raises(KeyError, match="spatial_key=None"):
        spatialnnmf.tl.nnmf(adata, 2, spatial_key="missing")


def test_top_features(adata):
    spatialnnmf.tl.nnmf(adata, 2)
    top = spatialnnmf.tl.top_features(adata, n_top=5)
    assert top.shape == (5, 2)
    # simulated programs: g0-g29 belong to one factor, g30-g59 to the other
    halves = [{int(g[1:]) < 30 for g in top[c]} for c in top]
    assert all(len(h) == 1 for h in halves) and halves[0] != halves[1]


def test_group_on_dist(adata):
    spatialnnmf.pp.group_on_dist(adata, size=100)
    counts = adata.obs["nnmf_batch"].value_counts()
    assert len(counts) == 9 and (counts == 100).all()
    spatialnnmf.pp.group_on_dist(adata, n_groups=4, key_added="g")
    assert adata.obs["g"].nunique() == 4


def test_estimate_lengthscale(adata):
    res = spatialnnmf.tl.estimate_lengthscale(adata, max_avg_nn=8)
    assert len(res) == 10 and np.isfinite(res["test_error"]).all()
    # smoothing over a few neighbours predicts smooth simulated data better than using the mean
    assert res["test_error"].idxmin() > 0
    per_gene = spatialnnmf.tl.estimate_lengthscale(adata, max_avg_nn=8, per_gene=True, batch_key="slice")
    assert per_gene.shape == (10, adata.n_vars)


def test_plot(adata):
    spatialnnmf.tl.nnmf(adata, 2, max_iter=20)
    fig = spatialnnmf.pl.spatial_factors(adata, proportions=True)
    assert len([ax for ax in fig.axes if ax.get_visible() and ax.get_title()]) == 2
