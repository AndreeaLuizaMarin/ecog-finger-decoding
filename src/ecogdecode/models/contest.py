"""The two best entries of BCI Competition IV, data set 4, made causal. The published, offline forms are in
``offline.py``."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.linear_model import LogisticRegression

from ..evaluation import score
from .linear import lag_matrix


def shifted(x: np.ndarray, shift: int) -> np.ndarray:
    """x(t + shift): the future for a positive shift, the past for a negative one. The edges are held."""
    return x[np.clip(np.arange(len(x)) + shift, 0, len(x) - 1)]


def forward_selection(
    design: np.ndarray,
    y: np.ndarray,
    n_pairs: int,
    n_lags: int,
    cut: int,
    max_pairs: int,
    correlation: Callable[[np.ndarray, np.ndarray], float],
) -> list[list[int]]:
    """Greedy choice of electrode-band pairs for each finger, as in Liang and Bougrain (2012).

    ``design`` holds the lagged values of every pair (lag-major), then an optional intercept. Each round adds the pair
    that most increases the correlation on the rows after ``cut`` with a least-squares fit to the rows before it.
    """
    extra = list(range(n_lags * n_pairs, design.shape[1]))
    fit, val = design[:cut], design[cut:]
    gram = fit.T @ fit
    pairs = []
    for finger in y.T:
        rhs = fit.T @ finger[:cut]
        chosen, best = [], -np.inf
        while len(chosen) < max_pairs:
            trial = {}
            for p in range(n_pairs):
                if p in chosen:
                    continue
                idx = [lag * n_pairs + q for q in [*chosen, p] for lag in range(n_lags)] + extra
                w = np.linalg.lstsq(gram[np.ix_(idx, idx)], rhs[idx], rcond=None)[0]
                trial[p] = correlation(val[:, idx] @ w, finger[cut:])
            p_best = max(trial, key=trial.get)
            if not trial[p_best] > best:
                break
            chosen.append(p_best)
            best = trial[p_best]
        pairs.append(chosen)
    return pairs


class LiangBougrainDecoder:
    """The winner, live. Amplitude modulation (power in 40 ms windows) in three bands, a memory of 25 values (1 s), one
    linear model per finger and a greedy choice of at most 10 electrode-band pairs on a 3/5 - 2/5 split.

    Differences from the paper: causal Butterworth filters instead of FIR filters of unstated direction, a median
    reference with the artefact rule of the other decoders, z-scored inputs and an intercept.
    """

    def __init__(self, n_lags: int = 25, max_pairs: int = 10, selection_split: float = 0.6):
        self.n_lags, self.max_pairs, self.selection_split = n_lags, max_pairs, selection_split

    def _design(self, am: np.ndarray, pairs: list[int]) -> np.ndarray:
        cols = [lag_matrix(am[:, [p]], self.n_lags) for p in pairs]
        return np.hstack([*cols, np.ones((len(am), 1), dtype=am.dtype)])

    def select(self, am: np.ndarray, y: np.ndarray, rows: slice) -> LiangBougrainDecoder:
        """Choose the electrode-band pairs of each finger inside ``rows``."""
        lagged = lag_matrix(am, self.n_lags).astype(np.float64)[rows]
        design = np.hstack([lagged, np.ones((len(lagged), 1))])
        self.pairs_ = forward_selection(
            design,
            y[rows].astype(np.float64),
            am.shape[1],
            self.n_lags,
            int(self.selection_split * len(design)),
            self.max_pairs,
            lambda a, b: np.corrcoef(a, b)[0, 1],
        )
        return self

    def fit(self, am: np.ndarray, y: np.ndarray, rows: slice) -> LiangBougrainDecoder:
        self.coef_ = [
            np.linalg.lstsq(
                self._design(am, pairs)[rows].astype(np.float64), y[rows, f].astype(np.float64), rcond=None
            )[0]
            for f, pairs in enumerate(self.pairs_)
        ]
        return self

    def predict(self, am: np.ndarray) -> np.ndarray:
        return np.stack([self._design(am, pairs) @ w for pairs, w in zip(self.pairs_, self.coef_)], axis=1)


def finger_states(y: np.ndarray, rows: slice, threshold: float = 0.2) -> np.ndarray:
    """0 at rest, k = 1..5 while finger k - 1 moves: the most flexed finger, if above ``threshold`` of its range in
    ``rows`` (median to 95th percentile)."""
    med = np.median(y[rows], axis=0)
    span = np.percentile(y[rows], 95, axis=0) - med + 1e-9
    z = (y - med) / span
    state = np.argmax(z, axis=1) + 1
    state[z.max(axis=1) < threshold] = 0
    return state


class SwitchingLinearDecoder:
    """The second place, live. A classifier estimates the state (rest, or which finger moves) and selects one of six
    ridge models, each trained on the samples of its state.

    Differences from the paper (Flamary and Rakotomamonjy, 2012): the classifier reads band power at t and t - 200 ms
    instead of autoregressive coefficients, which gave chance-level states once causal; it is a balanced logistic
    regression with electrodes chosen by group norm instead of a mixed-norm fit; the ridge models read the local motor
    potential at t, t - 200 and t - 400 ms instead of centred, future-shifted signals; and states come from a threshold
    on the training flexion instead of manual segmentation.
    """

    def __init__(
        self, n_per_channel: int, n_keep: int | None = None, C: float = 0.01, alpha: float = 10.0, shift: int = 5
    ):
        self.n_per_channel, self.n_keep, self.C, self.alpha, self.shift = n_per_channel, n_keep, C, alpha, shift

    def _classifier(self) -> LogisticRegression:
        return LogisticRegression(C=self.C, max_iter=1000, class_weight="balanced")

    def _state_inputs(self, x: np.ndarray) -> np.ndarray:
        return np.hstack([x, shifted(x, -self.shift)])

    def _flex_inputs(self, lmp: np.ndarray) -> np.ndarray:
        ones = np.ones((len(lmp), 1))
        return np.hstack([lmp, shifted(lmp, -self.shift), shifted(lmp, -2 * self.shift), ones])

    def channel_ranking(self, x: np.ndarray, states: np.ndarray, rows: slice) -> np.ndarray:
        """Electrodes ordered by the norm of their coefficients in a classifier that reads all of them."""
        clf = self._classifier().fit(self._state_inputs(x)[rows], states[rows])
        w = clf.coef_.reshape(len(clf.classes_), 2, -1, self.n_per_channel)
        return np.argsort(-np.sqrt((w**2).sum(axis=(0, 1, 3))))

    def fit(
        self, x: np.ndarray, lmp: np.ndarray, y: np.ndarray, states: np.ndarray, rows: slice, ranking: np.ndarray
    ) -> SwitchingLinearDecoder:
        """``lmp`` is the local motor potential of each electrode; ``ranking`` orders the electrodes to keep."""
        keep = np.sort(ranking[: self.n_keep])
        one = np.concatenate([np.arange(c * self.n_per_channel, (c + 1) * self.n_per_channel) for c in keep])
        self.cols_ = np.concatenate([one, one + x.shape[1]])
        self.clf_ = self._classifier().fit(self._state_inputs(x)[rows][:, self.cols_], states[rows])
        inputs = self._flex_inputs(lmp).astype(np.float64)
        self.models_ = {}
        for s in np.unique(states[rows]):
            idx = np.arange(rows.start, rows.stop)[states[rows] == s]
            a = inputs[idx]
            self.models_[s] = np.linalg.solve(
                a.T @ a + self.alpha * np.eye(a.shape[1]), a.T @ y[idx].astype(np.float64)
            )
        return self

    def predict(self, x: np.ndarray, lmp: np.ndarray) -> np.ndarray:
        state = self.clf_.predict(self._state_inputs(x)[:, self.cols_])
        inputs = self._flex_inputs(lmp)
        out = np.zeros((len(lmp), 5))
        for s, w in self.models_.items():
            out[state == s] = inputs[state == s] @ w
        return out


def select_switching(
    x: np.ndarray,
    lmp: np.ndarray,
    y: np.ndarray,
    fit_rows: slice,
    val_rows: slice,
    n_per_channel: int,
    keep_grid=(16, 32, None),
    c_grid=(0.001, 0.003, 0.01),
    alpha_grid=(1.0, 10.0, 100.0),
) -> tuple[dict, np.ndarray]:
    """The electrode count, classifier strength and ridge penalty with the best validation score, and their validation
    predictions."""
    states = finger_states(y, fit_rows)
    best, best_pred = None, None
    for c in c_grid:
        ranking = SwitchingLinearDecoder(n_per_channel, C=c).channel_ranking(x, states, fit_rows)
        for keep in keep_grid:
            for alpha in alpha_grid:
                model = SwitchingLinearDecoder(n_per_channel, keep, c, alpha).fit(x, lmp, y, states, fit_rows, ranking)
                pred = model.predict(x[: val_rows.stop], lmp[: val_rows.stop])[val_rows]
                val = score(pred, y[val_rows])
                if best is None or val > best["val_score"]:
                    best = {"n_keep": keep, "C": c, "alpha": alpha, "val_score": val}
                    best_pred = pred
    return best, best_pred
