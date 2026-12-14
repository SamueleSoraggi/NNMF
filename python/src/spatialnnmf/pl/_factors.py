from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from anndata import AnnData


def spatial_factors(
    adata: AnnData,
    *,
    key: str = "nnmf",
    factors: Sequence[int] | None = None,
    spatial_key: str = "spatial",
    proportions: bool = False,
    ncols: int = 4,
    size: float | None = None,
    cmap: str = "viridis",
    panel_size: float = 3.5,
):
    """Plot factor weights on the spatial coordinates.

    Parameters
    ----------
    adata
        AnnData after :func:`spatialnnmf.tl.nnmf`.
    key
        The ``key_added`` used in :func:`spatialnnmf.tl.nnmf`.
    factors
        1-based factor numbers to plot (default: all).
    spatial_key
        Key in :attr:`~anndata.AnnData.obsm` with coordinates.
    proportions
        Plot each observation's weights divided by their sum (soft cluster membership).
    ncols
        Panels per row.
    size
        Marker size (default scales with ``n_obs``).
    cmap
        Colormap.
    panel_size
        Width/height of each panel in inches.

    Returns
    -------
    The :class:`matplotlib.figure.Figure`.
    """
    import matplotlib.pyplot as plt

    W = np.asarray(adata.obsm[f"X_{key}"])
    if proportions:
        W = W / W.sum(1, keepdims=True)
    xy = np.asarray(adata.obsm[spatial_key])[:, :2]
    factors = list(range(1, W.shape[1] + 1)) if factors is None else list(factors)
    ncols = min(ncols, len(factors))
    nrows = -(-len(factors) // ncols)
    size = min(20.0, max(1.0, 30000 / adata.n_obs)) if size is None else size
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size * ncols, panel_size * nrows), squeeze=False)
    for ax, f in zip(axes.flat, factors, strict=False):
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=W[:, f - 1], s=size, cmap=cmap, linewidths=0)
        ax.set_title(f"factor {f}")
        ax.set_aspect("equal")
        ax.invert_yaxis()  # image convention, as in scanpy/squidpy spatial plots
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(sc, ax=ax, shrink=0.7)
    for ax in axes.flat[len(factors) :]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig
