"""BCI Competition IV, data set 4: individual finger flexion from human ECoG.

``subX_comp.mat`` holds the training ECoG and flexion (400 s) and the test ECoG (200 s), and ``subX_testlabels.mat``
the test flexion. The data are not redistributed here; see https://www.bbci.de/competition/iv/.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

FINGERS = ("thumb", "index", "middle", "ring", "little")
SCORED_FINGERS = (0, 1, 2, 4)  # the competition leaves out the ring finger
SUBJECTS = (1, 2, 3)


@dataclass
class SubjectData:
    """One patient's recording: ECoG (samples, electrodes) and flexion (samples, 5) at 1 kHz."""

    subject: int
    train_ecog: np.ndarray
    train_flex: np.ndarray
    test_ecog: np.ndarray
    test_flex: np.ndarray | None  # None if the labels were not loaded

    @property
    def n_channels(self) -> int:
        return self.train_ecog.shape[1]

    @property
    def n_train(self) -> int:
        return self.train_ecog.shape[0]

    @property
    def ecog(self) -> np.ndarray:
        """The continuous recording: training segment, then test segment."""
        return np.concatenate([self.train_ecog, self.test_ecog])


def _find(data_dir: Path, filename: str) -> Path:
    """``filename`` anywhere under ``data_dir``, extracted from a zip archive there if needed."""
    for path in sorted(data_dir.rglob(filename)):
        return path
    for archive in sorted(data_dir.rglob("*.zip")):
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                if Path(member).name == filename:
                    return Path(zf.extract(member, data_dir / "extracted"))
    raise FileNotFoundError(
        f"{filename} not found in {data_dir}: download data set 4 and its true labels from "
        "https://www.bbci.de/competition/iv/"
    )


def load_subject(data_dir: str | Path, subject: int, require_test_labels: bool = True) -> SubjectData:
    """Load one patient. With ``require_test_labels=False`` the label file is never opened."""
    data_dir = Path(data_dir)
    comp = loadmat(_find(data_dir, f"sub{subject}_comp.mat"))
    test_flex = None
    if require_test_labels:
        test_flex = loadmat(_find(data_dir, f"sub{subject}_testlabels.mat"))["test_dg"].astype(np.float32)
    return SubjectData(
        subject,
        comp["train_data"].astype(np.float32),
        comp["train_dg"].astype(np.float32),
        comp["test_data"].astype(np.float32),
        test_flex,
    )
