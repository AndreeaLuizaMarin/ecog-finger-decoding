"""Kalman-filter decoders. Their state holds the positions and velocities of the five fingers."""

from __future__ import annotations

import numpy as np

from .linear import lag_matrix


def finger_state(positions: np.ndarray) -> np.ndarray:
    """Positions and their first differences (velocity 0 at the first step)."""
    vel = np.vstack([np.zeros((1, positions.shape[1])), np.diff(positions, axis=0)])
    return np.hstack([positions, vel])


class KalmanDecoder:
    """The linear-Gaussian filter of Wu et al. (2006).

        s_t = A s_{t-1} + w,  w ~ N(0, W)      (finger state)
        z_t = H s_t + q,      q ~ N(0, Q)      (leading principal components of the features)

    All matrices are least-squares fits on the training data.
    """

    def __init__(self, n_components: int = 32):
        self.n_components = n_components

    def _project(self, x: np.ndarray) -> np.ndarray:
        return (x - self.x_mean_) @ self.components_.T

    def fit(self, x: np.ndarray, y: np.ndarray) -> KalmanDecoder:
        """Fit on a contiguous block of features ``x`` and positions ``y``."""
        x, y = x.astype(np.float64), y.astype(np.float64)
        self.n_outputs_ = y.shape[1]
        self.x_mean_ = x.mean(axis=0)
        _, _, vt = np.linalg.svd(x - self.x_mean_, full_matrices=False)
        self.components_ = vt[: self.n_components]
        z = self._project(x)

        s = finger_state(y)
        self.s_mean_ = s.mean(axis=0)
        s = s - self.s_mean_
        self.z_mean_ = z.mean(axis=0)
        z = z - self.z_mean_

        prev, nxt = s[:-1], s[1:]
        self.A_ = np.linalg.lstsq(prev, nxt, rcond=None)[0].T
        self.W_ = np.cov((nxt - prev @ self.A_.T).T)
        self.H_ = np.linalg.lstsq(s, z, rcond=None)[0].T
        self.Q_ = np.cov((z - s @ self.H_.T).T)
        self.P0_ = np.cov(s.T)
        return self

    def predict(self, x_seq: np.ndarray) -> np.ndarray:
        """Filter a continuous feature sequence; returns the finger positions."""
        z_seq = self._project(x_seq.astype(np.float64)) - self.z_mean_
        A, W, H, Q = self.A_, self.W_, self.H_, self.Q_
        s = np.zeros(A.shape[0])
        P = self.P0_.copy()
        eye = np.eye(A.shape[0])
        out = np.empty((len(z_seq), self.n_outputs_))
        for t, z in enumerate(z_seq):
            s = A @ s
            P = A @ P @ A.T + W
            S = H @ P @ H.T + Q
            K = np.linalg.solve(S, H @ P).T  # P H^T S^-1, as S and P are symmetric
            s = s + K @ (z - H @ s)
            P = (eye - K @ H) @ P
            out[t] = s[: self.n_outputs_]
        return out + self.s_mean_[: self.n_outputs_]


class LaggedKalmanDecoder(KalmanDecoder):
    """A Kalman filter that observes the last ``n_lags`` feature vectors, since ECoG leads movement."""

    def __init__(self, n_components: int = 32, n_lags: int = 3):
        super().__init__(n_components)
        self.n_lags = n_lags

    def fit(self, x: np.ndarray, y: np.ndarray) -> LaggedKalmanDecoder:
        return super().fit(lag_matrix(x, self.n_lags)[self.n_lags :], y[self.n_lags :])

    def predict(self, x_seq: np.ndarray) -> np.ndarray:
        return super().predict(lag_matrix(x_seq, self.n_lags))


class DiscriminativeKalmanDecoder:
    """The discriminative Kalman filter of Burkhart et al. (2020), Gaussian form.

    Instead of modelling the features given the finger state, it filters the output f(x_t) of a regression, whose
    residual covariance is Q. Since p(x|s) is proportional to p(s|x) / p(s), each update adds the information of the
    regression and removes that of the stationary prior S:

        P^-1 = P_pred^-1 + H^T (Q^-1 - S^-1) H
        s    = P (P_pred^-1 s_pred + H^T Q^-1 f(x))

    ``regressor`` has a ``predict(x_seq)`` that returns positions. ``residual_cov`` should come from rows it was not
    fitted on.
    """

    def __init__(self, regressor, residual_cov: np.ndarray):
        self.regressor = regressor
        self.Q_ = residual_cov

    def fit(self, y: np.ndarray) -> DiscriminativeKalmanDecoder:
        """Fit the dynamics and the prior on training positions ``y``."""
        y = y.astype(np.float64)
        k = y.shape[1]
        s = finger_state(y)
        self.s_mean_ = s.mean(axis=0)
        s = s - self.s_mean_
        prev, nxt = s[:-1], s[1:]
        self.A_ = np.linalg.lstsq(prev, nxt, rcond=None)[0].T
        self.W_ = np.cov((nxt - prev @ self.A_.T).T)
        self.P0_ = np.cov(s.T)
        H = np.hstack([np.eye(k), np.zeros((k, k))])
        info = np.linalg.inv(self.Q_) - np.linalg.inv(np.cov(y.T))
        evals, evecs = np.linalg.eigh((info + info.T) / 2)
        self.obs_info_ = H.T @ (evecs * np.clip(evals, 0, None)) @ evecs.T @ H  # kept positive semi-definite
        self.obs_gain_ = H.T @ np.linalg.inv(self.Q_)
        self.n_outputs_ = k
        return self

    def predict(self, x_seq: np.ndarray) -> np.ndarray:
        f = self.regressor.predict(x_seq) - self.s_mean_[: self.n_outputs_]
        A, W = self.A_, self.W_
        s, P = np.zeros(A.shape[0]), self.P0_.copy()
        out = np.empty((len(f), self.n_outputs_))
        for t in range(len(f)):
            s, P = A @ s, A @ P @ A.T + W
            prior_info = np.linalg.inv(P)
            P = np.linalg.inv(prior_info + self.obs_info_)
            s = P @ (prior_info @ s + self.obs_gain_ @ f[t])
            out[t] = s[: self.n_outputs_]
        return out + self.s_mean_[: self.n_outputs_]
