import anndata as ad
import numpy as np
import pandas as pd
import pytest


def simulate(n_side: int = 30, n_genes: int = 60, seed: int = 0) -> tuple[ad.AnnData, np.ndarray]:
    """Grid of spots with two smooth spatial domains, each expressing its own gene program."""
    rng = np.random.default_rng(seed)
    xy = np.stack(np.meshgrid(np.arange(n_side), np.arange(n_side)), -1).reshape(-1, 2).astype(float)
    p = 1 / (1 + np.exp(-(xy[:, 0] - n_side / 2) / 3))  # left -> right domain
    W = np.stack([1 - p, p], 1) * 50
    H = rng.gamma(0.3, size=(2, n_genes))
    H[0, : n_genes // 2] *= 10
    H[1, n_genes // 2 :] *= 10
    H /= H.sum(1, keepdims=True)
    X = rng.poisson(W @ H * n_genes / 10).astype(np.float32) + 1  # +1: no all-zero rows/cols
    adata = ad.AnnData(X, obsm={"spatial": xy}, var=pd.DataFrame(index=[f"g{i}" for i in range(n_genes)]))
    adata.obs["slice"] = pd.Categorical(np.where(xy[:, 1] < n_side / 2, "a", "b"))
    return adata, W


@pytest.fixture
def sim():
    return simulate()


@pytest.fixture
def adata(sim):
    return sim[0]
