"""Published methods as published, which means offline: they use samples after the moment they predict.

* Liang and Bougrain (2012), Front Neurosci 6:91, winner of BCI Competition IV, data set 4 (r = 0.46).
* Flamary and Rakotomamonjy (2012), Front Neurosci 6:29, second place (r = 0.42).
* FingerFlex (Lomtev et al., 2023), arXiv:2211.01960 (r = 0.67); its network and features are in ``fingerflex.py``.

The docstrings list what each paper leaves open and the choice made here.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
from scipy import interpolate, signal
from scipy.ndimage import gaussian_filter1d

from . import fingerflex as ff
from .data import SCORED_FINGERS
from .evaluation import pearson_r, score_1khz, to_sample_rate, upsample_linear
from .models.contest import finger_states, forward_selection, shifted
from .models.linear import lag_matrix

GLOVE_STEP = 40  # samples: the glove ran at 25 Hz


def _r(a: np.ndarray, b: np.ndarray) -> float:
    return float(pearson_r(a, b)[0])


class LiangBougrainOffline:
    """The winner of the competition.

    From the paper: amplitude modulation, x(t_n) = sum of v(t)^2 over [t_n, t_n + 40 ms), in three bands; the 25 most
    recent values as memory; one linear model per finger without a bias term, solved with the pseudo-inverse; and a
    greedy choice of at most 10 electrode-band pairs on a 3/5 - 2/5 split.

    Left open by the paper:
    * the filters: "equiripple FIR" of unstated length and direction. That design diverges numerically for a 1 Hz edge
      at 1 kHz, so windowed linear-phase filters are used, zero-phase, or forward only with ``causal=True``;
    * the recording is filtered as one signal, training then test;
    * the final model is refitted on the whole training segment with the chosen pairs;
    * the 25 Hz predictions are interpolated linearly, or held with ``causal=True``.
    """

    BANDS = ((1.0, 60.0), (60.0, 100.0), (100.0, 200.0))
    TAPS = (3301, 1001, 1001)

    def __init__(
        self, n_lags: int = 25, max_pairs: int = 10, split: float = 0.6, causal: bool = False, intercept: bool = False
    ):
        self.n_lags, self.max_pairs, self.split = n_lags, max_pairs, split
        self.causal, self.intercept = causal, intercept

    def amplitude_modulation(self, ecog: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Values per step (steps, electrodes * 3), all bands of electrode 0 first, and the sample of each step."""
        n, n_ch = ecog.shape
        x = ecog.astype(np.float64)
        n_steps = n // GLOVE_STEP
        times = np.arange(n_steps) * GLOVE_STEP
        am = np.empty((n_steps, n_ch, len(self.BANDS)))
        for b, (band, taps) in enumerate(zip(self.BANDS, self.TAPS)):
            h = signal.firwin(taps, band, pass_zero=False, fs=1000.0)
            if self.causal:  # the window ends at t_n
                power = signal.lfilter(h, 1.0, x, axis=0) ** 2
                csum = np.concatenate([np.zeros((1, n_ch)), np.cumsum(power, axis=0)])
                am[:, :, b] = csum[times + 1] - csum[np.maximum(times - GLOVE_STEP + 1, 0)]
            else:  # the window starts at t_n
                power = signal.fftconvolve(x, h[:, None], mode="same", axes=0) ** 2
                am[:, :, b] = power[: n_steps * GLOVE_STEP].reshape(n_steps, GLOVE_STEP, n_ch).sum(axis=1)
        return am.reshape(n_steps, -1), times

    def _design(self, am: np.ndarray, pairs: list[int]) -> np.ndarray:
        cols = [lag_matrix(am[:, [p]], self.n_lags) for p in pairs]
        return np.hstack([*cols, np.ones((len(am), 1))] if self.intercept else cols)

    def select(self, am: np.ndarray, y: np.ndarray, rows: slice) -> LiangBougrainOffline:
        """Choose the electrode-band pairs of each finger inside ``rows``."""
        design = lag_matrix(am, self.n_lags)[rows]
        if self.intercept:
            design = np.hstack([design, np.ones((len(design), 1))])
        cut = int(self.split * len(design))
        self.pairs_ = forward_selection(design, y[rows], am.shape[1], self.n_lags, cut, self.max_pairs, _r)
        return self

    def fit(self, am: np.ndarray, y: np.ndarray, rows: slice) -> LiangBougrainOffline:
        self.coef_ = []
        for f, pairs in enumerate(self.pairs_):
            a = self._design(am, pairs)[rows]
            self.coef_.append(np.linalg.pinv(a.T @ a) @ (a.T @ y[rows, f]))
        return self

    def predict(self, am: np.ndarray) -> np.ndarray:
        return np.stack([self._design(am, pairs) @ w for pairs, w in zip(self.pairs_, self.coef_)], axis=1)


def run_liang_offline(
    train_ecog, train_flex, test_ecog, causal: bool = False, intercept: bool = False, exclude: tuple[int, ...] = ()
) -> dict:
    """Train on the training segment and predict the test segment at 1 kHz. ``exclude`` drops electrodes, for post-hoc
    diagnostics only."""
    ecog = np.delete(np.vstack([train_ecog, test_ecog]), list(exclude), axis=1)
    model = LiangBougrainOffline(causal=causal, intercept=intercept)
    am, times = model.amplitude_modulation(ecog)
    n_train = len(train_flex) // GLOVE_STEP
    am = am / np.sqrt(np.mean(am[:n_train] ** 2, axis=0))  # unit RMS, which leaves the predictions unchanged
    y = np.zeros((len(am), train_flex.shape[1]))
    y[:n_train] = train_flex[times[:n_train]]
    rows = slice(0, n_train)
    pred = model.select(am, y, rows).fit(am, y, rows).predict(am)
    upsample = to_sample_rate if causal else upsample_linear
    return {
        "pred_1khz": upsample(pred[n_train:], times[n_train:] - len(train_flex), len(test_ecog)),
        "pairs": model.pairs_,
    }


def ar_features(ecog: np.ndarray, window: int = 300, order: int = 10, step: int = 4) -> np.ndarray:
    """The first two coefficients of AR models fitted to non-overlapping windows of each electrode, joined by a cubic
    spline through the window centres and read every ``step`` samples: (samples // step, electrodes, 2)."""
    n, n_ch = ecog.shape
    n_win = n // window
    coefs = np.empty((n_win, 2, n_ch))
    for i in range(n_win):
        for c in range(n_ch):
            s = ecog[i * window : (i + 1) * window, c]
            s = s - s.mean()
            lagged = np.stack([s[order - k - 1 : len(s) - k - 1] for k in range(order)], axis=1)
            coefs[i, :, c] = np.linalg.lstsq(lagged, s[order:], rcond=None)[0][:2]
    centres = np.arange(n_win) * window + (window - 1) / 2
    grid = np.clip(np.arange(0, n, step), centres[0], centres[-1])
    return interpolate.CubicSpline(centres, coefs, axis=0)(grid).transpose(0, 2, 1)


def group_lasso_least_squares(x: np.ndarray, y: np.ndarray, lam: float, n_iter: int = 300) -> np.ndarray:
    """min ||Y - XC||^2 + lam sum_i ||C_i|| over the rows C_i of C, by accelerated proximal gradient.

    The last column of X is an intercept, which is not penalised. ``lam`` is relative to the smallest value that sets
    every row to zero.
    """
    xty, xtx = x.T @ y, x.T @ x
    step = 1.0 / (2 * np.linalg.eigvalsh(xtx)[-1])
    c = np.zeros((x.shape[1], y.shape[1]))
    z, t = c.copy(), 1.0
    lam = lam * np.max(np.linalg.norm(2 * xty[:-1], axis=1))
    for _ in range(n_iter):
        v = z - step * 2 * (xtx @ z - xty)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        c_new = v * np.maximum(0, 1 - step * lam / np.maximum(norms, 1e-12))
        c_new[-1] = v[-1]
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = c_new + (t - 1) / t_new * (c_new - c)
        c, t = c_new, t_new
    return c


def movement_periods(states: np.ndarray, max_gap: int = 200) -> np.ndarray:
    """Close rest gaps of up to ``max_gap`` samples between two movements of the same finger, so that a cue with several
    flexions becomes one period, as when movements are segmented by hand."""
    states = states.copy()
    moving = np.flatnonzero(states > 0)
    for i, j in zip(moving[:-1], moving[1:]):
        if 1 < j - i <= max_gap and states[i] == states[j]:
            states[i + 1 : j] = states[i]
    return states


def run_flamary_offline(train_ecog, train_flex, test_ecog, exclude: tuple[int, ...] = ()) -> dict:
    """The second place: a linear classifier of the state (rest, or which finger moves) selects a ridge model.

    From the paper, all at 250 Hz: ECoG delayed by 37 ms; settings tuned on a 75 % / 25 % split. The classifier reads
    the first two AR(10) coefficients of 300-sample windows, interpolated by splines, at t and t +- t_s, on the K
    electrodes ranked best by per-finger regressions, with a row-sparse penalty. The ridge models read the ECoG after a
    Savitzky-Golay filter (3rd order, 0.4 s) at t and t +- tau and keep the M features with the largest coefficients.

    Left open by the paper:
    * the training states, segmented by hand there: the most flexed finger above 20 % of its range, at each instant or
      merged into movement periods;
    * the length of the 300-sample windows: at 1 kHz (0.3 s) or at 250 Hz (1.2 s);
    * the values of t_s, tau, K, M and both penalties: the grids below. The ridge models are tuned with the true states,
      everything else by the validation correlation of the whole decoder;
    * the final models are refitted on the whole training segment, and predictions interpolated linearly to 1 kHz.
    """
    fs, step = 250, 4
    ecog = np.delete(np.vstack([train_ecog, test_ecog]).astype(np.float64), list(exclude), axis=1)
    ecog = shifted(ecog, -37)
    flex = train_flex[::step].astype(np.float64)
    n_tr = len(flex)
    cut = int(0.75 * n_tr)
    fit, val, train = slice(0, cut), slice(cut, n_tr), slice(0, n_tr)
    y_mean, y_std = flex.mean(0), flex.std(0)
    yz = (flex - y_mean) / y_std

    def zscore(x):
        return (x - x[:n_tr].mean(0)) / (x[:n_tr].std(0) + 1e-12)

    def corr(pred, true):
        return float(np.mean([_r(pred[:, k], true[:, k]) for k in SCORED_FINGERS]))

    def with_shifts(x, k):
        return np.hstack([x, shifted(x, -k), shifted(x, k), np.ones((len(x), 1))])

    def ridge(a, y, lam):
        reg = lam * np.eye(a.shape[1])
        reg[-1, -1] = 0.0
        return np.linalg.solve(a.T @ a + reg, a.T @ y)

    def fit_state_models(x, states, rows, lam, keep):
        models = []
        for k in range(6):
            idx = np.arange(rows.start, rows.stop)[states[rows] == k]
            h = ridge(x[idx], yz[idx], lam)
            if keep < 1.0:
                m = max(1, int(keep * (x.shape[1] - 1)))
                cols = np.append(np.argsort(-np.abs(h[:-1]).sum(axis=1))[:m], x.shape[1] - 1)
                h = np.zeros_like(h)
                h[cols] = ridge(x[idx][:, cols], yz[idx], lam)
            models.append(h)
        return models

    def switch(x, models, states):
        out = np.empty((len(x), 5))
        for k in range(6):
            out[states == k] = x[states == k] @ models[k]
        return out

    def state_targets(states):
        return np.where(states[:, None] == np.arange(6)[None, :], 1.0, -1.0)

    def state_inputs(ar, ts_ms, electrodes):
        return with_shifts(ar[:, electrodes, :].reshape(len(ar), -1), -ts_ms * fs // 1000)

    smooth = zscore(signal.savgol_filter(ecog, window_length=401, polyorder=3, axis=0)[::step])
    ar_sets = {
        "300 samples at 1 kHz": zscore(ar_features(ecog, step=step)[: len(smooth)]),
        "300 samples at 250 Hz": zscore(ar_features(ecog[::step], step=1)[: len(smooth)]),
    }
    instants = finger_states(flex, train)
    best = None
    for labels, states in (("instants", instants), ("movement periods", movement_periods(instants))):
        reg = None
        for tau_ms in (40, 100, 200):
            x = with_shifts(smooth, tau_ms * fs // 1000)
            for lam in (10.0, 100.0, 1000.0, 10000.0):
                for keep in (1.0, 0.5, 0.25):
                    models = fit_state_models(x, states, fit, lam, keep)
                    r = corr(switch(x[val], models, states[val]), yz[val])
                    if reg is None or r > reg["r_true_states"]:
                        reg = {"tau_ms": tau_ms, "lambda_k": lam, "keep": keep, "r_true_states": r}
        x = with_shifts(smooth, reg["tau_ms"] * fs // 1000)
        models = fit_state_models(x, states, fit, reg["lambda_k"], reg["keep"])
        targets = state_targets(states)
        for ar_window, ar in ar_sets.items():
            first = np.hstack([ar[:n_tr, :, 0], np.ones((n_tr, 1))])
            coef = np.linalg.lstsq(first[fit], targets[fit, 1:], rcond=None)[0][:-1]
            ranking = np.argsort(-np.abs(coef).sum(axis=1))
            for ts_ms in (100, 200, 300):
                for k in (10, 20, 40, ar.shape[1]):
                    xs = state_inputs(ar, ts_ms, ranking[:k])
                    for lam in (0.001, 0.01, 0.05, 0.2):
                        c = group_lasso_least_squares(xs[fit], targets[fit], lam)
                        estimated = np.argmax(xs[val] @ c, axis=1)
                        r = corr(switch(x[val], models, estimated), yz[val])
                        if best is None or r > best["val_r"]:
                            chosen = {"labels": labels, "ar_window": ar_window, "ts_ms": ts_ms, "k": int(k)}
                            accuracy = float(np.mean(estimated == states[val]))
                            best = {**chosen, "lambda_s": lam, "val_r": r, "state_acc": accuracy, **reg}
                            best_states, best_ranking = states, ranking

    xs = state_inputs(ar_sets[best["ar_window"]], best["ts_ms"], best_ranking[: best["k"]])
    c = group_lasso_least_squares(xs[:n_tr], state_targets(best_states), best["lambda_s"])
    x = with_shifts(smooth, best["tau_ms"] * fs // 1000)
    models = fit_state_models(x, best_states, train, best["lambda_k"], best["keep"])
    pred = switch(x, models, np.argmax(xs @ c, axis=1)) * y_std + y_mean
    times = np.arange(len(pred) - n_tr) * step
    return {"pred_1khz": upsample_linear(pred[n_tr:], times, len(test_ecog)), "chosen": best}


def run_fingerflex_offline(
    train_ecog: np.ndarray,
    train_flex: np.ndarray,
    test_ecog: np.ndarray,
    test_flex: np.ndarray,
    seed: int = 0,
    cfg: ff.FingerFlexConfig | None = None,
) -> dict:
    """FingerFlex as published, with two ways to choose the epoch.

    * "published": trained on all training data; the epoch with the best correlation on the test set is kept.
    * "validation_epoch": the epoch is chosen the same way, but on the last 20 % of the training data in a run on the
      first 80 %. The model trained on all data for that many epochs is then scored.

    Both runs start from the same weights. Each is scored with the notebook's metric and with the competition's.
    """
    cfg = cfg or ff.FingerFlexConfig(seed=seed)
    s = ff.SHIFT_OFFLINE
    x_train = ff.recording_features(train_ecog.astype(np.float64), offline=True)
    x_test = ff.recording_features(test_ecog.astype(np.float64), offline=True)
    y_train, y_test = ff.glove_100hz(train_flex), ff.glove_100hz(test_flex)
    n = min(len(x_train), len(y_train))
    split = int(0.8 * n)
    y_test = y_test[s : len(x_test)]  # the fingers 200 ms after each input

    def scaled(rows: slice) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        scaler = ff.RobustScaler().fit(x_train[rows])
        lo, hi = y_train[rows].min(0), y_train[rows].max(0)
        y = ((y_train[s:n] - lo) / (hi - lo)).astype(np.float32)
        return scaler.transform(x_train[: n - s]), scaler.transform(x_test[: len(x_test) - s]), y

    def metric(out: np.ndarray, true: np.ndarray, sigma: float) -> float:
        return ff.notebook_metric(gaussian_filter1d(out, sigma, axis=0), true)

    torch.manual_seed(seed)
    x, _, y = scaled(slice(0, split))
    model = ff.FingerFlexNet(x.shape[1], causal=False, dropout=cfg.dropout)
    initial = copy.deepcopy(model)
    val = slice(split - s, n - s)
    best = {"r": -np.inf, "epoch": 0}

    def on_validation(epoch: int, m) -> dict:
        r = metric(ff.predict(m, x)[val], y[val], 6)
        if r > best["r"]:
            best.update(r=r, epoch=epoch)
        return {"r": r, "stop": epoch - best["epoch"] >= cfg.patience}

    by_validation = [h["r"] for h in ff.train(model, x, y, slice(0, split - s), cfg, cfg.max_epochs, on_validation)]

    x, xt, y = scaled(slice(0, n))
    outputs = []

    def on_test(epoch: int, m) -> dict:
        outputs.append(ff.predict(m, xt))
        return {"r": metric(outputs[-1], y_test, 6)}

    by_test = [h["r"] for h in ff.train(initial, x, y, slice(0, n - s), cfg, cfg.max_epochs, on_test)]

    def result(epoch: int) -> dict:
        out = gaussian_filter1d(outputs[epoch], 1, axis=0)
        pred = upsample_linear(out, (np.arange(len(out)) + s) * ff.DECIM, len(test_flex))
        total, r = score_1khz(pred, test_flex)
        return {
            "epoch": epoch + 1,
            "notebook_metric": ff.notebook_metric(out, y_test),
            "score": total,
            "r": r,
            "pred_1khz": pred,
        }

    return {
        "published": result(int(np.argmax(by_test))),
        "validation_epoch": result(int(np.argmax(by_validation))),
        "validation_r_by_epoch": by_validation,
        "test_r_by_epoch": by_test,
    }
