from __future__ import annotations

import numpy as np
import pandas as pd
from anndata import AnnData

from spatialnnmf._utils import get_coords


def group_on_dist(
    adata: AnnData,
    *,
    size: int | None = None,
    n_groups: int | None = None,
    spatial_key: str = "spatial",
    key_added: str = "nnmf_batch",
    random_state: int | np.random.Generator | None = 0,
    copy: bool = False,
) -> AnnData | None:
    """Split observations into spatially compact batches.

    Repeatedly picks a random remaining observation and groups it with its ``size - 1`` nearest
    remaining neighbours; the leftover observations form batch ``"b0"`` (``groupondist()`` in R).
    Use the result as ``batch_key`` in :func:`spatialnnmf.tl.nnmf` to restrict smoothing to each batch.
    The Python kernel is sparse, so batching is no longer needed for memory; it remains
    useful to reproduce R results or to limit smoothing to local tiles.

    Parameters
    ----------
    adata
        Annotated data matrix.
    size
        Number of observations per batch (takes precedence over ``n_groups``).
    n_groups
        Number of batches; sets ``size = ceil(n_obs / n_groups)``.
    spatial_key
        Key in :attr:`~anndata.AnnData.obsm` with coordinates.
    key_added
        Column written to :attr:`~anndata.AnnData.obs`.
    random_state
        Seed for picking batch centres.
    copy
        Return a copy instead of writing to ``adata``.

    Returns
    -------
    Returns `None` if ``copy=False``, else a new :class:`~anndata.AnnData`. Sets
    ``adata.obs[key_added]`` (categorical batch labels).
    """
    if size is None and n_groups is None:
        raise ValueError("Specify `size` or `n_groups`.")
    adata = adata.copy() if copy else adata
    coords = get_coords(adata, spatial_key)
    n = len(coords)
    if size is None:
        assert n_groups is not None
        size = int(np.ceil(n / n_groups))
    if size < 1:
        raise ValueError("size must be >= 1.")

    rng = np.random.default_rng(random_state)
    labels = np.full(n, "b0", dtype=object)
    left = np.arange(n)
    i = 1
    while len(left) > size:
        start = coords[left[rng.integers(len(left))]]
        idx = np.argsort(((coords[left] - start) ** 2).sum(1), kind="stable")[:size]
        labels[left[idx]] = f"b{i}"
        left = np.delete(left, idx)
        i += 1
    adata.obs[key_added] = pd.Categorical(labels)
    return adata if copy else None
