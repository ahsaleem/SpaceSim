"""Vectorised Newtonian gravity: massive bodies are sources, every body feels them."""

import numpy as np


def accelerations(
    pos: np.ndarray, mu: np.ndarray, massive: np.ndarray, softening: float = 0.0
) -> np.ndarray:
    """(N, 3) accelerations. Cost is O(N * M) for M massive bodies."""
    acc = np.zeros_like(pos)
    if not massive.any():
        return acc
    d = pos[massive][None, :, :] - pos[:, None, :]  # (N, M, 3): from body to source
    r2 = np.einsum("nmk,nmk->nm", d, d) + softening * softening
    with np.errstate(divide="ignore"):
        inv_r3 = np.where(r2 > 0, r2 ** -1.5, 0.0)  # zero for self-pairs (and coincident bodies)
    acc += np.einsum("nm,nmk->nk", inv_r3 * mu[massive][None, :], d)
    return acc
