"""Wiener filter: ridge regression on the current and recent feature vectors."""

from __future__ import annotations

import numpy as np

from ..evaluation import score


def lag_matrix(x: np.ndarray, n_lags: int) -> np.ndarray:
    """One row per step holding x[t], x[t-1], ..., x[t-n_lags+1], with zeros before the start."""
    n, f = x.shape
    out = np.zeros((n, f * n_lags), dtype=x.dtype)
    for lag in range(n_lags):
        out[lag:, lag * f : (lag + 1) * f] = x[: n - lag]
    return out


class LaggedRidge:
    """Causal linear decoder. ``fit`` and ``predict`` take the whole feature sequence, so the first lags of a block hold
    the data before it."""

    def __init__(self, n_lags: int = 10, alpha: float = 1e3):
        self.n_lags = n_lags
        self.alpha = alpha

    def fit(self, x_seq: np.ndarray, y_seq: np.ndarray, rows: slice) -> LaggedRidge:
        a = lag_matrix(x_seq.astype(np.float32), self.n_lags)[rows]
        y = y_seq[rows].astype(np.float64)
        self.x_mean_, self.y_mean_ = a.mean(axis=0, dtype=np.float64), y.mean(axis=0)
        a -= self.x_mean_.astype(np.float32)
        gram = (a.T @ a).astype(np.float64)
        gram[np.diag_indices_from(gram)] += self.alpha
        self.coef_ = np.linalg.solve(gram, (a.T @ (y - self.y_mean_).astype(np.float32)).astype(np.float64))
        return self

    def predict(self, x_seq: np.ndarray) -> np.ndarray:
        return (lag_matrix(x_seq, self.n_lags) - self.x_mean_) @ self.coef_ + self.y_mean_


def select_ridge(
    x_seq: np.ndarray,
    y_seq: np.ndarray,
    fit_rows: slice,
    val_rows: slice,
    lag_grid: tuple[int, ...],
    alpha_grid: np.ndarray,
) -> tuple[dict, np.ndarray]:
    """The history and penalty with the best validation score, and their validation predictions.

    The Gram matrix is decomposed once per history, which makes the whole path of penalties cheap.
    """
    best, best_pred = None, None
    for n_lags in lag_grid:
        design = lag_matrix(x_seq.astype(np.float32), n_lags)
        a, y = design[fit_rows], y_seq[fit_rows].astype(np.float64)
        a_val = design[val_rows]
        del design
        x_mean, y_mean = a.mean(axis=0, dtype=np.float64), y.mean(axis=0)
        a -= x_mean.astype(np.float32)
        evals, evecs = np.linalg.eigh((a.T @ a).astype(np.float64))
        proj = evecs.T @ (a.T @ (y - y_mean).astype(np.float32)).astype(np.float64)
        del a
        a_val = a_val - x_mean
        for alpha in alpha_grid:
            pred = a_val @ (evecs @ (proj / (evals + alpha)[:, None])) + y_mean
            val = score(pred, y_seq[val_rows])
            if best is None or val > best["val_score"]:
                best = {"n_lags": int(n_lags), "alpha": float(alpha), "val_score": val}
                best_pred = pred
    return best, best_pred
