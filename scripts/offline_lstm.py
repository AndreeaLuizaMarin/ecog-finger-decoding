"""What does the best live decoder gain when it may use the future? Writes results/offline/lstm_offline.json.

    python scripts/offline_lstm.py --data-dir data

Approach 5b is retrained with zero-phase filters and centred feature windows, a bidirectional LSTM over the whole
recording, a centred Gaussian smoother and linear interpolation between outputs. As for the live version, every choice
is made on validation, the model is refitted on the whole training segment, and three seeds are scored one by one.
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from torch import nn

from ecogdecode.approaches import ELECTRODES_5B, TUNED_LSTM
from ecogdecode.config import FeatureConfig
from ecogdecode.data import SUBJECTS, SubjectData, load_subject
from ecogdecode.evaluation import over_seeds, score, score_1khz, upsample_linear
from ecogdecode.models import predict_sequence, train_sequence_model
from ecogdecode.pipeline import keep_electrodes, prepare, standardise, top_electrodes
from ecogdecode.provenance import environment, record_test_look

OUT = Path("results/offline")
SEEDS = (0, 1, 2)
SIGMAS_MS = (0.0, 40.0, 80.0, 120.0)


class BiLSTMDecoder(nn.Module):
    """The network of approach 5 with an LSTM in each direction."""

    def __init__(self, n_features: int, hidden: int = 256, dropout: float = 0.4):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_features, hidden), nn.GELU())
        self.rnn = nn.LSTM(hidden, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.rnn(self.inp(x))
        return self.out(h)


def smooth(pred: np.ndarray, sigma_ms: float) -> np.ndarray:
    return gaussian_filter1d(pred, sigma_ms / 40.0, axis=0) if sigma_ms > 0 else pred


def run(data: SubjectData, seed: int) -> tuple[dict, np.ndarray]:
    """One model: its scores, and its test prediction at 1 kHz."""
    full = prepare(data, FeatureConfig(offline=True))
    n_keep = ELECTRODES_5B[data.subject]
    cfg = replace(TUNED_LSTM, seed=seed)
    prep = keep_electrodes(full, top_electrodes(full, full.fit_rows, n_keep))
    npc = prep.cfg.n_per_channel
    torch.manual_seed(seed)
    sc = standardise(prep, prep.fit_rows)
    model = BiLSTMDecoder(sc.x.shape[1])
    initial = copy.deepcopy(model)
    history = train_sequence_model(model, sc.x, sc.y, prep.fit_rows, prep.val_rows, cfg, npc)
    epochs = max(history, key=lambda h: h["val_score"])["epoch"] + 1
    val_pred = predict_sequence(model, sc.x[: prep.val_rows.stop])[prep.val_rows]
    val_scores = {sigma: score(smooth(val_pred, sigma), sc.y[prep.val_rows]) for sigma in SIGMAS_MS}
    sigma = max(val_scores, key=val_scores.get)

    prep = keep_electrodes(full, top_electrodes(full, full.train_rows, n_keep))
    sc = standardise(prep, prep.train_rows)
    train_sequence_model(initial, sc.x, sc.y, prep.train_rows, None, cfg, npc, epochs=epochs)
    pred = sc.y_scaler.inverse_transform(smooth(predict_sequence(initial, sc.x), sigma))
    pred_1khz = upsample_linear(pred[prep.test_rows], prep.test_times[1:], len(data.test_flex))
    total, r = score_1khz(pred_1khz, data.test_flex)
    result = {"seed": seed, "epochs": epochs, "sigma_ms": sigma, "val_score": val_scores[sigma], "score": total, "r": r}
    return result, pred_1khz


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    record_test_look("offline 5b (offline_lstm.py)")
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    report: dict = {"environment": environment(args.threads), "subjects": {}}
    scores = {}
    for s in SUBJECTS:
        data = load_subject(args.data_dir, s)
        runs = []
        for seed in SEEDS:
            result, pred_1khz = run(data, seed)
            runs.append(result)
            if seed == 0:
                np.save(OUT / "preds" / f"lstm_selected_offline_sub{s}.npy", pred_1khz[::40].astype(np.float32))
            print(f"S{s} seed {seed}: {result['score']:.3f}", flush=True)
        scores[str(s)] = [r["score"] for r in runs]
        report["subjects"][str(s)] = {
            "score": float(np.mean(scores[str(s)])),
            "sd": float(np.std(scores[str(s)])),
            "runs": runs,
        }
    report["score"], report["sd"] = over_seeds(scores)
    (OUT / "lstm_offline.json").write_text(json.dumps(report, indent=2))
    print(f"mean {report['score']:.3f} ± {report['sd']:.3f}")


if __name__ == "__main__":
    main()
