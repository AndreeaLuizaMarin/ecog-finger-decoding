"""Every approach under one protocol.

1. Scalers and the artefact rule are fitted on training rows only.
2. Settings (penalties, history, electrodes, epochs, output smoothing) are chosen on the validation block.
3. The chosen model is refitted on the whole training segment.
4. Networks are trained with several seeds, and each model is scored on its own.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import torch

from . import fingerflex as ff
from .config import DEFAULT_PROTOCOL, LIANG_FEATURES, Protocol, TrainConfig
from .data import SubjectData
from .evaluation import causal_ema, choose_smoothing, score
from .features import Standardiser, extract_features, mask_artefact_channels
from .models import (
    KalmanDecoder,
    LaggedRidge,
    LiangBougrainDecoder,
    LSTMDecoder,
    MambaDecoder,
    ODEDecoder,
    POSSMDecoder,
    S4DDecoder,
    StateGatedDecoder,
    SwitchingLinearDecoder,
    TCNDecoder,
    TransientGatedDecoder,
    build_manifold_gated,
    finger_states,
    predict_sequence,
    select_ridge,
    select_switching,
    train_sequence_model,
)
from .pipeline import Prepared, keep_electrodes, standardise, top_electrodes
from .pretrain import pretrain_contrastive, pretrain_supervised


@dataclass(frozen=True)
class Approach:
    key: str
    number: str
    label: str
    family: str  # "competition", "classical", "deep" or "new"
    trainer: str  # "closed_form", "network", "pretrained" or "fingerflex"
    train_cfg: TrainConfig = TrainConfig()
    electrodes: dict[int, int] | None = None  # number of electrodes kept per patient (all by default)
    streamable: bool = False  # replayed through ONNX by run_benchmark.py --streaming

    @property
    def name(self) -> str:
        return f"{self.number} {self.label}"


TUNED_LSTM = TrainConfig(gain_jitter=0.3, feature_noise=0.3)  # chosen on validation (scripts/explore_validation.py)
ELECTRODES_5B = {1: 32, 2: 8, 3: 32}  # chosen per patient on validation

APPROACHES: dict[str, Approach] = {
    a.key: a
    for a in [
        Approach("liang_bougrain", "1", "Liang and Bougrain, 2008 winner", "competition", "closed_form"),
        Approach("switching_linear", "2", "Flamary and Rakotomamonjy, second place", "competition", "closed_form"),
        Approach("wiener", "3", "Wiener filter", "classical", "closed_form"),
        Approach("kalman", "4", "Kalman filter", "classical", "closed_form"),
        Approach("lstm", "5", "LSTM, all electrodes", "deep", "network", TUNED_LSTM, streamable=True),
        Approach("lstm_selected", "5b", "LSTM, selected electrodes", "deep", "network", TUNED_LSTM, ELECTRODES_5B),
        Approach("s4d", "6", "S4D state-space model", "deep", "network", streamable=True),
        Approach("mamba", "7", "Mamba", "deep", "network"),
        Approach("neural_ode", "8", "Neural ODE", "deep", "network"),
        Approach("tcn", "8b", "Causal temporal convolutional network", "deep", "network"),
        Approach("gated_lfp", "9", "LFP-gated decoder", "new", "network", streamable=True),
        Approach("gated_all", "9b", "LFP-gated decoder, gate sees all bands", "new", "network"),
        Approach("gated_transient", "10", "Transient-gated decoder", "new", "network"),
        Approach("pretrained_lstm", "11", "Contrastive pretraining, fine-tuned LSTM", "new", "pretrained"),
        Approach("multipatient_lstm", "11b", "Multi-patient pretraining, fine-tuned LSTM", "new", "pretrained"),
        Approach("manifold_pca", "12", "Manifold-gated decoder, PCA", "new", "network", TUNED_LSTM),
        Approach("manifold_contrastive", "13", "Manifold-gated decoder, CEBRA-style", "new", "network", TUNED_LSTM),
        Approach("fingerflex", "14", "FingerFlex, made causal", "deep", "fingerflex"),
        Approach("possm", "15", "POSSM-style decoder", "new", "network", TUNED_LSTM, streamable=True),
    ]
}


@dataclass
class RunResult:
    pred: np.ndarray  # (steps, 5), flexion over the whole recording
    val_score: float  # on the validation block, before the refit
    selected: dict  # the settings chosen on validation
    model: object = None
    x: np.ndarray | None = None  # the inputs of the final model
    x_scaler: Standardiser | None = None


def _wiener(prep: Prepared, data: SubjectData, protocol: Protocol) -> RunResult:
    sc = standardise(prep, prep.fit_rows)
    alphas = np.logspace(2, 6.5, 10)
    best, val_pred = select_ridge(sc.x, sc.y, prep.fit_rows, prep.val_rows, (10, 15, 20, 25), alphas)
    tau, val_score = choose_smoothing(val_pred, sc.y[prep.val_rows], protocol.smoothing_ms)
    sc = standardise(prep, prep.train_rows)
    model = LaggedRidge(best["n_lags"], best["alpha"]).fit(sc.x, sc.y, prep.train_rows)
    pred = sc.y_scaler.inverse_transform(causal_ema(model.predict(sc.x), tau))
    return RunResult(pred, val_score, {**best, "smooth_ms": tau, "val_score": val_score}, model, sc.x, sc.x_scaler)


def _kalman(prep: Prepared, data: SubjectData, protocol: Protocol) -> RunResult:
    sc = standardise(prep, prep.fit_rows)
    y_val = sc.y[prep.val_rows]
    preds = {}
    for k in (8, 16, 32, 64):
        kf = KalmanDecoder(k).fit(sc.x[prep.fit_rows], sc.y[prep.fit_rows])
        preds[k] = kf.predict(sc.x[: prep.val_rows.stop])[prep.val_rows]
    k = max(preds, key=lambda k: score(preds[k], y_val))
    tau, val_score = choose_smoothing(preds[k], y_val, protocol.smoothing_ms)
    sc = standardise(prep, prep.train_rows)
    model = KalmanDecoder(k).fit(sc.x[prep.train_rows], sc.y[prep.train_rows])
    pred = sc.y_scaler.inverse_transform(causal_ema(model.predict(sc.x), tau))
    selected = {"n_components": k, "smooth_ms": tau, "val_score": val_score}
    return RunResult(pred, val_score, selected, model, sc.x, sc.x_scaler)


def _liang_features(data: SubjectData, rows: slice) -> np.ndarray:
    """Standardised power per 40 ms window; the artefact rule is applied to its logarithm, as for the other decoders."""
    log_am, _ = extract_features(data.ecog, LIANG_FEATURES)
    npc = LIANG_FEATURES.n_per_channel
    _, bad = mask_artefact_channels(Standardiser().fit(log_am[rows]).transform(log_am), npc, LIANG_FEATURES.artefact_z)
    am = np.exp(log_am)
    am = Standardiser().fit(am[rows]).transform(am).reshape(len(am), -1, npc)
    am[bad] = 0.0
    return am.reshape(len(am), -1)


def _liang_bougrain(prep: Prepared, data: SubjectData, protocol: Protocol) -> RunResult:
    def inputs(rows: slice) -> tuple[np.ndarray, np.ndarray, Standardiser]:
        ys = Standardiser().fit(prep.y[rows])
        return _liang_features(data, rows), ys.transform(np.nan_to_num(prep.y)), ys

    am, y, _ = inputs(prep.fit_rows)
    model = LiangBougrainDecoder().select(am, y, prep.fit_rows).fit(am, y, prep.fit_rows)
    val_pred = model.predict(am[: prep.val_rows.stop])[prep.val_rows]
    tau, val_score = choose_smoothing(val_pred, y[prep.val_rows], protocol.smoothing_ms)
    am, y, ys = inputs(prep.train_rows)
    model.fit(am, y, prep.train_rows)
    pred = ys.inverse_transform(causal_ema(model.predict(am), tau))
    selected = {"pairs_per_finger": [list(map(int, p)) for p in model.pairs_], "smooth_ms": tau, "val_score": val_score}
    return RunResult(pred, val_score, selected, model, am)


def _switching_linear(prep: Prepared, data: SubjectData, protocol: Protocol) -> RunResult:
    npc = prep.cfg.n_per_channel
    sc = standardise(prep, prep.fit_rows)
    lmp = sc.x[:, ::npc]  # the local motor potential is the first feature of every electrode
    best, val_pred = select_switching(sc.x, lmp, sc.y, prep.fit_rows, prep.val_rows, npc)
    tau, val_score = choose_smoothing(val_pred, sc.y[prep.val_rows], protocol.smoothing_ms)
    sc = standardise(prep, prep.train_rows)
    lmp = sc.x[:, ::npc]
    states = finger_states(sc.y, prep.train_rows)
    model = SwitchingLinearDecoder(npc, best["n_keep"], best["C"], best["alpha"])
    ranking = model.channel_ranking(sc.x, states, prep.train_rows)
    model.fit(sc.x, lmp, sc.y, states, prep.train_rows, ranking)
    pred = sc.y_scaler.inverse_transform(causal_ema(model.predict(sc.x, lmp), tau))
    return RunResult(pred, val_score, {**best, "smooth_ms": tau, "val_score": val_score}, model, sc.x, sc.x_scaler)


CLOSED_FORM: dict[str, Callable[[Prepared, SubjectData, Protocol], RunResult]] = {
    "liang_bougrain": _liang_bougrain,
    "switching_linear": _switching_linear,
    "wiener": _wiener,
    "kalman": _kalman,
}

# Each builder gets the training features and flexion, the number of features per electrode and the seed.
NETWORKS: dict[str, Callable[[np.ndarray, np.ndarray, int, int], torch.nn.Module]] = {
    "lstm": lambda x, y, npc, seed: LSTMDecoder(x.shape[1], hidden=256, dropout=0.4),
    "lstm_selected": lambda x, y, npc, seed: LSTMDecoder(x.shape[1], hidden=256, dropout=0.4),
    "s4d": lambda x, y, npc, seed: S4DDecoder(x.shape[1]),
    "mamba": lambda x, y, npc, seed: MambaDecoder(x.shape[1]),
    "neural_ode": lambda x, y, npc, seed: ODEDecoder(x.shape[1]),
    "tcn": lambda x, y, npc, seed: TCNDecoder(x.shape[1]),
    "gated_lfp": lambda x, y, npc, seed: StateGatedDecoder(x.shape[1], npc, gate_features="slow"),
    "gated_all": lambda x, y, npc, seed: StateGatedDecoder(x.shape[1], npc, gate_features="all"),
    "gated_transient": lambda x, y, npc, seed: TransientGatedDecoder.from_training_data(x, npc),
    "manifold_pca": lambda x, y, npc, seed: build_manifold_gated("pca", x, y, seed=seed),
    "manifold_contrastive": lambda x, y, npc, seed: build_manifold_gated("contrastive", x, y, seed=seed),
    "possm": lambda x, y, npc, seed: POSSMDecoder(x.shape[1], npc),
}


def run_network(
    prep: Prepared,
    key: str,
    seed: int,
    protocol: Protocol = DEFAULT_PROTOCOL,
    model: torch.nn.Module | None = None,
    train_cfg: TrainConfig | None = None,
    electrodes: int | None = None,
) -> RunResult:
    """Train one network: early stopping and output smoothing on validation, then a refit from the same initial weights
    for the chosen number of epochs.

    ``model``, ``train_cfg`` and ``electrodes`` (how many to keep) replace the approach's own.
    """
    approach = APPROACHES[key]
    cfg = replace(train_cfg or approach.train_cfg, seed=seed)
    n_keep = electrodes or (approach.electrodes or {}).get(prep.subject)
    full = prep
    if n_keep:
        prep = keep_electrodes(full, top_electrodes(full, full.fit_rows, n_keep))
    npc = prep.cfg.n_per_channel
    torch.manual_seed(seed)
    sc = standardise(prep, prep.fit_rows)
    if model is None:
        model = NETWORKS[key](sc.x[prep.fit_rows], sc.y[prep.fit_rows], npc, seed)
    initial = copy.deepcopy(model)
    history = train_sequence_model(model, sc.x, sc.y, prep.fit_rows, prep.val_rows, cfg, npc)
    best = max(history, key=lambda h: h["val_score"])
    start = max(prep.val_rows.start - cfg.val_context, 0)
    val_pred = predict_sequence(model, sc.x[start : prep.val_rows.stop])
    context = prep.val_rows.start - start
    tau, val_score = choose_smoothing(val_pred, sc.y[prep.val_rows], protocol.smoothing_ms, context)
    selected = {
        "epochs": best["epoch"] + 1,
        "smooth_ms": tau,
        "val_score_unsmoothed": best["val_score"],
        "val_score": val_score,
        "seed": seed,
    }
    if protocol.refit:
        if n_keep:
            kept = top_electrodes(full, full.train_rows, n_keep)
            prep = keep_electrodes(full, kept)
            selected["electrodes"] = kept.tolist()
        sc = standardise(prep, prep.train_rows)
        model = initial
        if hasattr(model, "refit_to"):  # projections fitted on the training data
            model.refit_to(sc.x[prep.train_rows], sc.y[prep.train_rows], seed=seed)
        train_sequence_model(model, sc.x, sc.y, prep.train_rows, None, cfg, npc, epochs=best["epoch"] + 1)
    pred = sc.y_scaler.inverse_transform(causal_ema(predict_sequence(model, sc.x), tau))
    return RunResult(pred, val_score, selected, model, sc.x, sc.x_scaler)


def run_pretrained(
    preps: dict[int, Prepared],
    seed: int,
    protocol: Protocol = DEFAULT_PROTOCOL,
    steps: int = 600,
    train_cfg: TrainConfig | None = None,
    supervised: bool = False,
) -> dict[int, RunResult]:
    """Pretrain on every patient's fit rows, without labels (approach 11) or with them (11b), then fine-tune on each."""
    scaled = {s: standardise(p, p.fit_rows) for s, p in preps.items()}
    rows = {s: p.fit_rows for s, p in preps.items()}
    xs, ys = {s: v.x for s, v in scaled.items()}, {s: v.y for s, v in scaled.items()}
    if supervised:
        decoders = pretrain_supervised(xs, ys, rows, seed=seed, steps=steps)
    else:
        decoders = pretrain_contrastive(xs, rows, seed=seed, steps=steps)
    cfg = train_cfg or TrainConfig()
    return {s: run_network(p, "lstm", seed, protocol, model=decoders[s], train_cfg=cfg) for s, p in preps.items()}


def run_fingerflex(
    prep: Prepared,
    data: SubjectData,
    seed: int,
    protocol: Protocol = DEFAULT_PROTOCOL,
    cfg: ff.FingerFlexConfig | None = None,
) -> RunResult:
    """Approach 14: FingerFlex made causal, with its own features and training.

    The epoch and the output smoother are chosen on validation, followed by a refit. The network runs at 100 Hz, and
    each 40 ms step reads its latest output.
    """
    cfg = replace(cfg or ff.FingerFlexConfig(), seed=seed)
    at_step = prep.ends // ff.DECIM  # the 100 Hz sample of each step
    y_100hz = ff.glove_100hz(data.train_flex)

    def inputs(rows: slice) -> tuple[np.ndarray, np.ndarray, slice, np.ndarray, np.ndarray]:
        """Features and flexion at 100 Hz, scaled with the statistics of ``rows`` (steps), and those rows at 100 Hz."""
        fast = slice(int(at_step[rows.start]), int(at_step[rows.stop - 1]) + 1)
        x = ff.recording_features(data.ecog, offline=False, stats_end=fast.stop * ff.DECIM)
        lo, hi = y_100hz[fast].min(0), y_100hz[fast].max(0)
        y = ((y_100hz - lo) / (hi - lo)).astype(np.float32)
        return ff.RobustScaler().fit(x[fast]).transform(x), y, fast, lo, hi

    def predict_steps(model: torch.nn.Module, x: np.ndarray) -> np.ndarray:
        out = ff.predict(model, x)
        return out[np.minimum(at_step, len(out) - 1)]

    x, y, fit, _, _ = inputs(prep.fit_rows)
    torch.manual_seed(seed)
    model = ff.FingerFlexNet(x.shape[1], causal=True, dropout=cfg.dropout)
    initial = copy.deepcopy(model)
    y_val = prep.y[prep.val_rows]
    best: dict = {"val_score": -np.inf}

    def on_epoch(epoch: int, model: torch.nn.Module) -> dict:
        pred = predict_steps(model, x)
        val = score(pred[prep.val_rows], y_val)
        if val > best["val_score"]:
            best.update(val_score=val, epoch=epoch, pred=pred)
        return {"val_score": val, "stop": epoch - best["epoch"] >= cfg.patience}

    history = ff.train(model, x, y, fit, cfg, cfg.max_epochs, on_epoch)
    start = max(prep.val_rows.start - TrainConfig().val_context, 0)
    context = prep.val_rows.start - start
    tau, val_score = choose_smoothing(best["pred"][start : prep.val_rows.stop], y_val, protocol.smoothing_ms, context)
    selected = {
        "epochs": best["epoch"] + 1,
        "smooth_ms": tau,
        "val_score_unsmoothed": best["val_score"],
        "val_score": val_score,
        "seed": seed,
        "val_by_epoch": [h["val_score"] for h in history],
    }
    del x, y  # about 0.6 GB
    x, y, train, lo, hi = inputs(prep.train_rows)
    ff.train(initial, x, y, train, cfg, best["epoch"] + 1)
    pred = causal_ema(predict_steps(initial, x) * (hi - lo) + lo, tau)
    return RunResult(pred, val_score, selected)


def run(
    key: str, preps: dict[int, Prepared], datas: dict[int, SubjectData], protocol: Protocol = DEFAULT_PROTOCOL
) -> dict[int, list[RunResult]]:
    """Run one approach on every patient: one result per seed for networks, a single one for closed-form models."""
    trainer = APPROACHES[key].trainer
    if trainer == "closed_form":
        return {s: [CLOSED_FORM[key](p, datas[s], protocol)] for s, p in preps.items()}
    results: dict[int, list[RunResult]] = {s: [] for s in preps}
    for seed in protocol.seeds:
        if trainer == "pretrained":
            per_subject = run_pretrained(preps, seed, protocol, supervised=key == "multipatient_lstm")
        elif trainer == "fingerflex":
            per_subject = {s: run_fingerflex(p, datas[s], seed, protocol) for s, p in preps.items()}
        else:
            per_subject = {s: run_network(p, key, seed, protocol) for s, p in preps.items()}
        for s, res in per_subject.items():
            results[s].append(res)
    return results
