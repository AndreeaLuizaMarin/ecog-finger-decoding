"""Features of a recording and the chronological split shared by every approach.

|--------------- training segment ---------------|--- test segment ---|
| warm-up |  fit (first 80 %)     | validation    |                    |
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .config import DEFAULT_FEATURES, DEFAULT_PROTOCOL, FeatureConfig, Protocol
from .data import SubjectData
from .evaluation import score_test
from .features import Standardiser, extract_features, mask_artefact_channels


@dataclass
class Prepared:
    subject: int
    cfg: FeatureConfig
    x: np.ndarray  # (steps, features), the whole recording
    y: np.ndarray  # (steps, 5), flexion at each step; NaN in the test rows
    ends: np.ndarray  # last sample of each step
    n_train_samples: int
    fit_rows: slice
    val_rows: slice
    train_rows: slice  # fit and validation
    test_rows: slice

    @property
    def test_times(self) -> np.ndarray:
        """Sample index, relative to the test start, of the last training step and of every test step."""
        return self.ends[self.test_rows.start - 1 : self.test_rows.stop] - self.n_train_samples

    def test_predictions(self, pred: np.ndarray) -> np.ndarray:
        """The predictions that belong to ``test_times``."""
        return pred[self.test_rows.start - 1 : self.test_rows.stop]


def prepare(
    data: SubjectData, cfg: FeatureConfig = DEFAULT_FEATURES, protocol: Protocol = DEFAULT_PROTOCOL
) -> Prepared:
    """Compute the features and define the split. The test labels are never copied into ``y``."""
    x, ends = extract_features(data.ecog, cfg)
    hidden = np.full((len(data.test_ecog), 5), np.nan, dtype=np.float32)
    y = np.concatenate([data.train_flex, hidden])[ends].astype(np.float32)
    n_train = int(np.searchsorted(ends, data.n_train))
    split = n_train - int(round(protocol.val_fraction * (n_train - protocol.warmup_steps)))
    return Prepared(
        data.subject,
        cfg,
        x,
        y,
        ends,
        data.n_train,
        fit_rows=slice(protocol.warmup_steps, split),
        val_rows=slice(split, n_train),
        train_rows=slice(protocol.warmup_steps, n_train),
        test_rows=slice(n_train, len(ends)),
    )


@dataclass
class Scaled:
    x: np.ndarray  # z-scored features, artefacts masked
    y: np.ndarray  # z-scored flexion
    x_scaler: Standardiser
    y_scaler: Standardiser


def standardise(prep: Prepared, rows: slice) -> Scaled:
    """Z-score features and flexion with the statistics of ``rows``, then mask artefacts."""
    xs = Standardiser().fit(prep.x[rows])
    ys = Standardiser().fit(prep.y[rows])
    x, _ = mask_artefact_channels(xs.transform(prep.x), prep.cfg.n_per_channel, prep.cfg.artefact_z)
    return Scaled(x, ys.transform(np.nan_to_num(prep.y)), xs, ys)


def with_test_labels(prep: Prepared, test_flex: np.ndarray) -> Prepared:
    """A copy of ``prep`` with the test labels filled in, to monitor the test set in a post-hoc analysis."""
    y = prep.y.copy()
    y[prep.test_rows] = test_flex[prep.ends[prep.test_rows] - prep.n_train_samples]
    return replace(prep, y=y)


def evaluate(prep: Prepared, pred_steps: np.ndarray, test_flex: np.ndarray) -> dict:
    """Competition score of a prediction for every step of the recording."""
    return score_test(prep.test_predictions(pred_steps), prep.test_times, test_flex)


def electrode_relevance(prep: Prepared, rows: slice) -> np.ndarray:
    """Per electrode, the largest absolute correlation in ``rows`` between any of its features and any finger."""
    x, y = prep.x[rows], np.nan_to_num(prep.y[rows])
    xz = (x - x.mean(0)) / (x.std(0) + 1e-9)
    yz = (y - y.mean(0)) / (y.std(0) + 1e-9)
    r = np.abs(xz.T @ yz) / len(x)
    return r.max(axis=1).reshape(-1, prep.cfg.n_per_channel).max(axis=1)


def top_electrodes(prep: Prepared, rows: slice, k: int) -> np.ndarray:
    """The ``k`` most relevant electrodes in ``rows``, in ascending order."""
    return np.sort(np.argsort(electrode_relevance(prep, rows))[::-1][:k])


def keep_electrodes(prep: Prepared, electrodes: np.ndarray) -> Prepared:
    """A copy of ``prep`` with the features of the given electrodes only."""
    npc = prep.cfg.n_per_channel
    cols = (np.asarray(electrodes)[:, None] * npc + np.arange(npc)).ravel()
    return replace(prep, x=prep.x[:, cols])
