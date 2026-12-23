"""Scoring as in the competition: Pearson r per finger at 1 kHz, ring finger excluded."""

from __future__ import annotations

import numpy as np

from .data import SCORED_FINGERS


def pearson_r(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Pearson r of each column of two (n, k) arrays, or of two 1-D arrays; 0 for a constant column."""
    p = np.atleast_2d(pred.T).T.astype(np.float64)
    t = np.atleast_2d(true.T).T.astype(np.float64)
    p = p - p.mean(axis=0)
    t = t - t.mean(axis=0)
    denom = np.sqrt((p * p).sum(axis=0) * (t * t).sum(axis=0))
    return np.nan_to_num((p * t).sum(axis=0) / np.where(denom > 0, denom, np.nan))


def scored_mean(r: np.ndarray) -> float:
    """Mean over the scored fingers of an array of r values with five columns."""
    return float(np.mean(np.asarray(r)[..., list(SCORED_FINGERS)]))


def score(pred: np.ndarray, true: np.ndarray) -> float:
    """Mean Pearson r over the scored fingers."""
    return scored_mean(pearson_r(pred, true))


def to_sample_rate(step_values: np.ndarray, step_times: np.ndarray, n_samples: int) -> np.ndarray:
    """Hold each value from its sample index in ``step_times`` until the next one (causal)."""
    idx = np.searchsorted(step_times, np.arange(n_samples), side="right") - 1
    return step_values[np.clip(idx, 0, None)]


def upsample_linear(step_values: np.ndarray, step_times: np.ndarray, n_samples: int) -> np.ndarray:
    """Interpolate linearly between steps, which uses the next value (offline only)."""
    grid = np.arange(n_samples)
    return np.stack([np.interp(grid, step_times, column) for column in step_values.T], axis=1)


def score_1khz(pred: np.ndarray, true: np.ndarray) -> tuple[float, list[float]]:
    """Competition score of a 1 kHz prediction, and r per finger."""
    r = pearson_r(pred, true)
    return scored_mean(r), r.tolist()


def score_test(pred_steps: np.ndarray, step_times: np.ndarray, test_flex: np.ndarray) -> dict:
    """Competition score of step predictions, held between steps. ``pred_steps`` starts with the last training step,
    which covers the first test samples."""
    total, r = score_1khz(to_sample_rate(pred_steps, step_times, len(test_flex)), test_flex)
    return {"r": r, "score": total, "scored_fingers": list(SCORED_FINGERS)}


def over_seeds(scores: dict[str, list[float]]) -> tuple[float, float]:
    """Mean score, and the SD over seeds of the patient-averaged score, from each patient's scores (one per seed)."""
    mean = np.mean([np.mean(s) for s in scores.values()])
    return float(mean), float(np.std(np.mean(list(scores.values()), axis=0)))


def lag_profile(pred: np.ndarray, true: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """Mean r over the scored fingers with ``pred`` shifted back by each lag, in samples. The best lag is its delay."""
    n, profile = len(true), np.zeros(len(lags))
    for f in SCORED_FINGERS:
        p, t = pred[:, f] - pred[:, f].mean(), true[:, f] - true[:, f].mean()
        for i, k in enumerate(lags):
            a, b = p[max(k, 0) : n + min(k, 0)], t[max(-k, 0) : n - max(k, 0)]
            m, sa, sb = len(a), a.sum(), b.sum()
            profile[i] += (m * (a @ b) - sa * sb) / np.sqrt((m * (a @ a) - sa**2) * (m * (b @ b) - sb**2))
    return profile / len(SCORED_FINGERS)


def causal_ema(x: np.ndarray, tau_ms: float, step_ms: float = 40.0) -> np.ndarray:
    """Exponential moving average over steps, from past values only."""
    if tau_ms <= 0:
        return x
    a = 1.0 - np.exp(-step_ms / tau_ms)
    out = np.empty_like(x, dtype=np.float64)
    out[0] = x[0]
    for t in range(1, len(x)):
        out[t] = out[t - 1] + a * (x[t] - out[t - 1])
    return out


def choose_smoothing(
    val_pred: np.ndarray, val_true: np.ndarray, grid: tuple[float, ...], context: int = 0
) -> tuple[float, float]:
    """The smoothing time constant with the best validation score, and that score. The first ``context`` predictions
    warm up the smoother and are not scored."""
    scores = {tau: score(causal_ema(val_pred, tau)[context:], val_true) for tau in grid}
    best = max(scores, key=scores.get)
    return best, scores[best]
