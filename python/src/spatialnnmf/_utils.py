from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse
from scipy.spatial import cKDTree


def get_counts(adata: AnnData, layer: str | None) -> sparse.csr_matrix:
    """Validated CSR float64 copy (int32 indices) of ``adata.X`` / ``adata.layers[layer]``."""
    X = adata.X if layer is None else adata.layers[layer]
    if X is None:
        raise ValueError("adata.X is empty; pass `layer=` pointing at the counts.")
    X = sparse.csr_matrix(X, dtype=np.float64, copy=True)  # type: ignore[arg-type]  # copy: callers may modify it
    X.sum_duplicates()
    if not np.isfinite(X.data).all() or (X.data < 0).any():
        raise ValueError("The data must be finite and non-negative (use raw counts, not log/scaled data).")
    if (n := int((np.asarray(X.sum(0)).ravel() == 0).sum())) > 0:
        raise ValueError(f"{n} genes have only zeros. Remove them, e.g. `sc.pp.filter_genes(adata, min_counts=1)`.")
    if (n := int((np.asarray(X.sum(1)).ravel() == 0).sum())) > 0:
        raise ValueError(
            f"{n} observations have only zeros. Remove them, e.g. `sc.pp.filter_cells(adata, min_counts=1)`."
        )
    return as_int32_csr(X)


def as_int32_csr(M: Any) -> sparse.csr_matrix:
    """CSR with int32 indices, the layout the C++ core takes without conversion."""
    X = sparse.csr_matrix(M)
    if X.nnz >= 2**31:
        raise ValueError("Matrices with >= 2^31 non-zeros are not supported; subset genes or observations.")
    X.indices = X.indices.astype(np.int32, copy=False)
    X.indptr = X.indptr.astype(np.int32, copy=False)
    return X


def get_coords(adata: AnnData, spatial_key: str) -> np.ndarray:
    """Spatial coordinates from ``adata.obsm[spatial_key]`` as float64."""
    if spatial_key not in adata.obsm:
        raise KeyError(f"`adata.obsm[{spatial_key!r}]` not found. Pass `spatial_key=None` to run plain NMF.")
    coords = np.asarray(adata.obsm[spatial_key], dtype=np.float64)
    if coords.ndim != 2 or not np.isfinite(coords).all():
        raise ValueError(f"`adata.obsm[{spatial_key!r}]` must be a finite (n_obs, n_dims) array.")
    return coords


def get_groups(adata: AnnData, batch_key: str | None) -> list[np.ndarray]:
    """Row indices per batch (slice); a single group when ``batch_key`` is None."""
    if batch_key is None:
        return [np.arange(adata.n_obs)]
    codes, _ = pd.factorize(adata.obs[batch_key], sort=False)
    if (codes < 0).any():
        raise ValueError(f"`adata.obs[{batch_key!r}]` contains missing values.")
    return [np.flatnonzero(codes == c) for c in range(codes.max() + 1)]


def default_lengthscale(coords: np.ndarray, groups: list[np.ndarray], k: int = 15) -> float:
    """Mean distance to the 14th nearest neighbour (R: ``sort(dist)[15]``, self included)."""
    dists = [cKDTree(coords[g]).query(coords[g], k=min(k, len(g)))[0] for g in groups]
    return float(np.concatenate([x.reshape(len(x), -1)[:, -1] for x in dists]).mean())


def gaussian_kernel(
    coords: np.ndarray,
    groups: list[np.ndarray],
    lengthscale: float,
    cutoff: float,
    *,
    include_self: bool = True,
) -> sparse.csr_matrix:
    """Sparse ``exp(-d^2 / l^2)`` kernel, zeroed below ``cutoff`` and block-diagonal over ``groups``.

    Equivalent to the dense kernel of the R package, but built from a KD-tree so memory scales
    with the number of neighbours instead of ``n_obs^2``.
    """
    if not 0 < cutoff < 1:
        raise ValueError("kernel_cutoff must be in (0, 1).")
    n = coords.shape[0]
    radius = lengthscale * np.sqrt(-np.log(cutoff))
    rows, cols, vals = [], [], []
    for g in groups:
        pairs = cKDTree(coords[g]).query_pairs(radius, output_type="ndarray")
        i, j = g[pairs[:, 0]], g[pairs[:, 1]]
        w = np.exp(-((coords[i] - coords[j]) ** 2).sum(1) / lengthscale**2)
        keep = w >= cutoff
        rows += [i[keep], j[keep]]
        cols += [j[keep], i[keep]]
        vals += [w[keep], w[keep]]
    if include_self:
        rows.append(np.arange(n))
        cols.append(np.arange(n))
        vals.append(np.ones(n))
    W = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n), dtype=np.float64
    )
    W.sum_duplicates()
    return W


def row_normalize(W: sparse.csr_matrix) -> sparse.csr_matrix:
    """Divide each row by its sum (rows summing to zero are left as zero)."""
    s = np.asarray(W.sum(1)).ravel()
    s[s == 0] = 1
    W = sparse.diags(1 / s) @ W
    return W.tocsr()
