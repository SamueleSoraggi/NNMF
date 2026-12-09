import numpy as np
from scipy import sparse

_Result = tuple[np.ndarray, np.ndarray, float, np.ndarray, int]

def nmf_plain(
    data: sparse.csr_matrix, weights: np.ndarray, signatures: np.ndarray, max_iter: int, tol: float, error_freq: int
) -> _Result: ...
def nmf_spatial(
    data: sparse.csr_matrix,
    weights: np.ndarray,
    signatures: np.ndarray,
    kernel: sparse.csr_matrix,
    max_iter: int,
    tol: float,
    error_freq: int,
) -> _Result: ...
def weight_update(data: sparse.csr_matrix, weights: np.ndarray, signatures: np.ndarray) -> np.ndarray: ...
def n_threads() -> int: ...
