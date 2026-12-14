from __future__ import annotations

import logging
from typing import Any

import numpy as np
from anndata import AnnData
from scipy import sparse

from spatialnnmf import _core
from spatialnnmf._utils import (
    as_int32_csr,
    default_lengthscale,
    gaussian_kernel,
    get_coords,
    get_counts,
    get_groups,
    row_normalize,
)

logger = logging.getLogger(__name__)


def nnmf(
    adata: AnnData,
    n_factors: int,
    *,
    spatial_key: str | None = "spatial",
    layer: str | None = None,
    batch_key: str | None = None,
    lengthscale: float | None = None,
    kernel_cutoff: float = 0.1,
    normalize: bool = True,
    not_sc: bool = False,
    max_iter: int = 1000,
    tol: float = 1e-10,
    n_init: int = 3,
    init_iter: int = 50,
    error_freq: int = 10,
    random_state: int | np.random.Generator | None = 0,
    key_added: str = "nnmf",
    copy: bool = False,
) -> AnnData | None:
    r"""Neighbourhood non-negative matrix factorization :cite:p:`Laursen2025`.

    Factorizes the count matrix :math:`X \\approx WH` under the generalized Kullback-Leibler
    divergence, while Gaussian smoothing over spatial neighbours in each multiplicative update
    makes nearby observations share similar factor weights. With ``spatial_key=None`` this is
    ordinary (Poisson/KL) NMF.

    Parameters
    ----------
    adata
        Annotated data matrix (observations × genes) with non-negative counts.
    n_factors
        Rank of the factorization (number of signatures / gene programs).
    spatial_key
        Key in :attr:`~anndata.AnnData.obsm` holding spatial coordinates.
        `None` runs regular NMF without spatial information.
    layer
        Layer to use instead of :attr:`~anndata.AnnData.X`.
    batch_key
        Column in :attr:`~anndata.AnnData.obs` with slice / batch labels. Observations only
        borrow information from neighbours in the same batch (see :func:`spatialnnmf.pp.group_on_dist`).
    lengthscale
        Lengthscale of the Gaussian kernel, in the units of the coordinates. Defaults to the mean
        distance to the 14th nearest neighbour. See :func:`spatialnnmf.tl.estimate_lengthscale`.
    kernel_cutoff
        Kernel values below this (in (0, 1)) are set to zero, which bounds the neighbourhood size.
    normalize
        Scale each observation so its counts sum to ``n_vars`` before fitting.
    not_sc
        Apply one final weight update without smoothing. Recommended for data that is
        not single-cell resolution (e.g. Visium spots).
    max_iter
        Maximum number of iterations of the final fit.
    tol
        Relative tolerance on the error for convergence.
    n_init
        Number of random initializations; each runs ``init_iter`` plain-NMF iterations and the best
        is fitted to convergence.
    init_iter
        Iterations per initialization.
    error_freq
        Compute the error (and check convergence) every ``error_freq`` iterations.
    random_state
        Seed for the random initializations.
    key_added
        Prefix for the stored results.
    copy
        Return a copy instead of writing to ``adata``.

    Returns
    -------
    Returns `None` if ``copy=False``, else a new :class:`~anndata.AnnData`. Sets:

    ``adata.obsm[f"X_{key_added}"]`` : :class:`numpy.ndarray` (n_obs, n_factors)
        Factor weights per observation.
    ``adata.varm[f"{key_added}_signatures"]`` : :class:`numpy.ndarray` (n_vars, n_factors)
        Signatures (gene programs); each column sums to one.
    ``adata.uns[key_added]`` : :class:`dict`
        ``error`` (final generalized KL), ``error_trace``, ``n_iter``, ``lengthscale``,
        ``avg_nn`` (average neighbours per observation) and ``params``.

    Examples
    --------
    >>> import spatialnnmf
    >>> spatialnnmf.tl.nnmf(adata, n_factors=8)  # doctest: +SKIP
    >>> spatialnnmf.pl.spatial_factors(adata)  # doctest: +SKIP
    """
    if n_factors < 1:
        raise ValueError("n_factors must be >= 1.")
    if n_init < 1 or init_iter < 0 or max_iter < 0 or error_freq < 1:
        raise ValueError("Need n_init >= 1, init_iter >= 0, max_iter >= 0 and error_freq >= 1.")
    adata = adata.copy() if copy else adata
    X = get_counts(adata, layer)
    n, g = X.shape
    if normalize:
        X = as_int32_csr(sparse.diags(g / np.asarray(X.sum(1)).ravel()) @ X)

    # Random restarts of short plain-NMF runs; keep the best (as in the R package).
    rng = np.random.default_rng(random_state)
    best: tuple | None = None
    for _ in range(n_init):
        fit = _core.nmf_plain(
            X, rng.random((n, n_factors)), rng.random((n_factors, g)), init_iter, -np.inf, max(init_iter, 1)
        )
        if best is None or fit[2] < best[2]:
            best = fit
    assert best is not None
    W0, H0 = best[0], best[1]

    avg_nn = 0.0
    if spatial_key is None:
        logger.info("Running regular NMF (no spatial_key).")
        W, H, err, trace, n_iter = _core.nmf_plain(X, W0, H0, max_iter, tol, error_freq)
    else:
        coords = get_coords(adata, spatial_key)
        groups = get_groups(adata, batch_key)
        if lengthscale is None:
            lengthscale = default_lengthscale(coords, groups)
            logger.info("lengthscale set to %.4g (mean distance to 14th nearest neighbour).", lengthscale)
        if not lengthscale > 0:
            raise ValueError("lengthscale must be positive (are many coordinates duplicated?).")
        K = gaussian_kernel(coords, groups, lengthscale, kernel_cutoff)
        avg_nn = float(np.diff(K.indptr).mean() - 1)
        K = as_int32_csr(row_normalize(K))
        W, H, err, trace, n_iter = _core.nmf_spatial(X, W0, H0, K, max_iter, tol, error_freq)
        if not_sc:
            W = _core.weight_update(X, W, H)

    if n_iter == max_iter and max_iter > 0:
        logger.warning("NNMF did not converge in %d iterations; consider increasing max_iter.", max_iter)

    adata.obsm[f"X_{key_added}"] = W
    adata.varm[f"{key_added}_signatures"] = np.ascontiguousarray(H.T)
    params: dict[str, Any] = {
        "n_factors": n_factors,
        "spatial_key": spatial_key,
        "layer": layer,
        "batch_key": batch_key,
        "kernel_cutoff": kernel_cutoff,
        "normalize": normalize,
        "not_sc": not_sc,
        "max_iter": max_iter,
        "tol": tol,
        "n_init": n_init,
        "init_iter": init_iter,
        "random_state": random_state if isinstance(random_state, int) else None,
    }
    adata.uns[key_added] = {
        "error": float(err),
        "error_trace": np.asarray(trace),
        "n_iter": int(n_iter),
        "lengthscale": None if lengthscale is None else float(lengthscale),
        "avg_nn": avg_nn,
        "params": {k: v for k, v in params.items() if v is not None},
    }
    return adata if copy else None


def top_features(adata: AnnData, key: str = "nnmf", n_top: int = 10):
    r"""Most characteristic genes of each signature.

    Genes are ranked by :math:`h \\log(1 + h / m)`, where :math:`h` is the gene's weight in the
    signature and :math:`m` its largest weight in any *other* signature, so genes specific to one
    signature rank above genes that are high everywhere (``topfeatures()`` in the R package).

    Parameters
    ----------
    adata
        AnnData after :func:`spatialnnmf.tl.nnmf`.
    key
        The ``key_added`` used in :func:`spatialnnmf.tl.nnmf`.
    n_top
        Number of genes per signature.

    Returns
    -------
    :class:`pandas.DataFrame` with one column of gene names per factor (``factor_1`` …), ordered by rank.
    """
    import pandas as pd

    H = np.asarray(adata.varm[f"{key}_signatures"])  # genes x factors
    n_top = min(n_top, H.shape[0])
    srt = np.sort(H, axis=1)
    top1 = srt[:, -1:]
    top2 = srt[:, -2:-1] if H.shape[1] > 1 else np.zeros_like(top1)
    other = np.where(H == top1, top2, top1)  # max over the other signatures
    score = H * np.log1p(H / (other + 1e-10))
    order = np.argsort(-score, axis=0, kind="stable")[:n_top]
    names = np.asarray(adata.var_names)
    return pd.DataFrame(
        {f"factor_{k + 1}": names[order[:, k]] for k in range(H.shape[1])},
        index=pd.RangeIndex(1, n_top + 1, name="rank"),
    )


def estimate_lengthscale(
    adata: AnnData,
    *,
    spatial_key: str = "spatial",
    layer: str | None = None,
    batch_key: str | None = None,
    max_avg_nn: int = 20,
    n_values: int = 10,
    per_gene: bool = False,
):
    """Choose a kernel lengthscale by leave-one-out neighbourhood prediction.

    For ``n_values`` lengthscales between the smallest neighbour distance and the mean distance
    to the ``max_avg_nn``-th neighbour, each observation's normalized expression is predicted as
    the kernel-weighted average of its neighbours (excluding itself), and the mean squared error
    is reported. Pick the lengthscale with the lowest error (``estimate_lengthscale()`` in R).

    Parameters
    ----------
    adata
        Annotated data matrix with counts.
    spatial_key
        Key in :attr:`~anndata.AnnData.obsm` with coordinates.
    layer
        Layer to use instead of :attr:`~anndata.AnnData.X`.
    batch_key
        Column in :attr:`~anndata.AnnData.obs`; neighbours are only taken within a batch.
    max_avg_nn
        Sets the largest lengthscale tested.
    n_values
        Number of lengthscales tested.
    per_gene
        Return the error per gene instead of the mean over genes.

    Returns
    -------
    :class:`pandas.DataFrame` indexed by ``lengthscale`` with a ``test_error`` column
    (or one column per gene if ``per_gene``).

    Examples
    --------
    >>> res = spatialnnmf.tl.estimate_lengthscale(adata)  # doctest: +SKIP
    >>> spatialnnmf.tl.nnmf(adata, 8, lengthscale=res["test_error"].idxmin())  # doctest: +SKIP
    """
    import pandas as pd
    from scipy.spatial import cKDTree

    if max_avg_nn < 1:
        raise ValueError("max_avg_nn must be a positive integer.")
    X = get_counts(adata, layer).toarray()  # dense, as in R: subset genes / observations for big data
    Xn = X / X.sum(1, keepdims=True)
    coords = get_coords(adata, spatial_key)
    groups = get_groups(adata, batch_key)
    if min(len(g) for g in groups) <= max_avg_nn:
        raise ValueError("Every batch needs more than max_avg_nn observations.")

    nn = np.concatenate([cKDTree(coords[g]).query(coords[g], k=max_avg_nn + 1)[0] for g in groups])
    lengthscales = np.linspace(nn[:, 1].min(), nn[:, max_avg_nn].mean(), n_values)

    # observations with no neighbour inside the kernel are predicted by their batch mean (as in R)
    batch_mean = np.empty_like(Xn)
    for g in groups:
        batch_mean[g] = Xn[g].mean(0)

    errors = []
    for ls in lengthscales:
        if ls > 0:
            K = row_normalize(gaussian_kernel(coords, groups, ls, 0.1, include_self=False))
        else:
            K = sparse.csr_matrix((len(Xn), len(Xn)))
        pred = np.asarray(K @ Xn)
        empty = np.diff(K.indptr) == 0
        pred[empty] = batch_mean[empty]
        sq = (Xn - pred) ** 2
        errors.append(sq.mean(0) if per_gene else sq.mean())

    index = pd.Index(lengthscales, name="lengthscale")
    if per_gene:
        return pd.DataFrame(np.vstack(errors), index=index, columns=adata.var_names)
    return pd.DataFrame({"test_error": errors}, index=index)
