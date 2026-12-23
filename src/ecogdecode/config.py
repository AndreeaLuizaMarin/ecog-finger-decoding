"""Settings of the features, the training and the evaluation protocol."""

from __future__ import annotations

from dataclasses import dataclass

FS = 1000  # Hz, ECoG and finger flexion


@dataclass(frozen=True)
class FeatureConfig:
    """Features computed every ``hop`` samples over a trailing window."""

    bands: tuple[tuple[float, float], ...] = ((8, 12), (18, 24), (75, 115), (125, 159), (159, 175))
    window_ms: int = 100
    hop: int = 40  # samples (40 ms), the rate of the data glove
    line_freq: float = 60.0
    notch_harmonics: tuple[int, ...] = (1, 2, 3)
    filter_order: int = 4
    reference: str = "median"  # or "average"
    artefact_z: float = 6.0  # an electrode with a feature beyond this many training SDs is masked
    include_lmp: bool = True  # local motor potential: trailing mean of the signal
    offline: bool = False  # zero-phase filters and centred windows, which use the future and cannot run live
    fs: int = FS

    @property
    def names(self) -> tuple[str, ...]:
        return (("lmp",) if self.include_lmp else ()) + tuple(f"{lo:g}-{hi:g}Hz" for lo, hi in self.bands)

    @property
    def n_per_channel(self) -> int:
        return len(self.names)


DEFAULT_FEATURES = FeatureConfig()
LIANG_FEATURES = FeatureConfig(bands=((1, 60), (60, 100), (100, 199)), window_ms=40, include_lmp=False)


@dataclass(frozen=True)
class TrainConfig:
    """Training of the networks on random windows, with early stopping on validation."""

    seq_len: int = 256  # steps per window (about 10 s)
    burn_in: int = 50  # first steps of each window, left out of the loss
    batch_size: int = 16
    windows_per_epoch: int = 128
    max_epochs: int = 60
    patience: int = 10
    val_context: int = 750  # warm-up steps (30 s) before the validation block
    lr: float = 1e-3
    weight_decay: float = 1e-2
    channel_dropout: float = 0.0  # probability of silencing each electrode in a window
    gain_jitter: float = 0.0  # SD of a random offset per electrode and window, mimicking slow changes of gain
    feature_noise: float = 0.0  # SD of white noise added to every feature
    seed: int = 0


@dataclass(frozen=True)
class Protocol:
    """The evaluation protocol shared by every approach."""

    val_fraction: float = 0.2  # the last 20 % of the training segment
    warmup_steps: int = 25  # first second, discarded while the filters settle
    seeds: tuple[int, ...] = (0, 1, 2)
    refit: bool = True  # retrain on the whole training segment after the choices on validation
    smoothing_ms: tuple[float, ...] = (0.0, 40.0, 80.0, 120.0, 160.0, 240.0, 320.0)  # output smoothers to choose from


DEFAULT_PROTOCOL = Protocol()
