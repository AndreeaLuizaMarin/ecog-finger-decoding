"""How fast do the decoders degrade as electrodes fail? Post hoc; writes results/electrode_loss.json.

    python scripts/electrode_loss.py --data-dir data

The seed-0 models of approaches 5 and 5b, and of 5b trained with electrode dropout, are scored with electrodes silenced
for the whole test segment: their features are set to the training mean, as the artefact rule does. The electrodes most
related to movement fail first (0 to 8 of them), or random ones fail (20 draws of 1, 2, 4, 8 or 16).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from ecogdecode.approaches import TUNED_LSTM, RunResult, run_network
from ecogdecode.data import SUBJECTS, load_subject
from ecogdecode.evaluation import causal_ema
from ecogdecode.models import predict_sequence
from ecogdecode.pipeline import Prepared, electrode_relevance, evaluate, prepare
from ecogdecode.provenance import environment, record_test_look

VARIANTS = {
    "lstm": ("lstm", TUNED_LSTM),
    "lstm_selected": ("lstm_selected", TUNED_LSTM),
    "lstm_selected_dropout": ("lstm_selected", replace(TUNED_LSTM, channel_dropout=0.1)),
}
RANDOM = (1, 2, 4, 8, 16)
DRAWS = 20


def silenced_score(run: RunResult, prep: Prepared, test_flex: np.ndarray, used: list[int], lost: list[int]) -> float:
    """Test score with the ``lost`` electrodes silenced; those the decoder does not read make no difference."""
    npc = prep.cfg.n_per_channel
    x = run.x.copy()
    for e in set(lost) & set(used):
        col = used.index(e) * npc
        x[prep.test_rows, col : col + npc] = 0.0
    pred = causal_ema(predict_sequence(run.model, x), run.selected["smooth_ms"])
    return evaluate(prep, pred, test_flex)["score"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    record_test_look("electrode-loss curve (electrode_loss.py)")
    rng = np.random.default_rng(0)
    report: dict = {"environment": environment(args.threads), "subjects": {}}
    for s in SUBJECTS:
        data = load_subject(args.data_dir, s)
        prep = prepare(data)
        ranking = np.argsort(-electrode_relevance(prep, prep.train_rows), kind="stable").tolist()
        n = len(ranking)
        draws = {k: [rng.choice(n, size=k, replace=False).tolist() for _ in range(DRAWS)] for k in RANDOM}
        entry: dict = {"ranking": ranking[:16], "n_electrodes": n}
        for name, (key, cfg) in VARIANTS.items():
            run = run_network(prep, key, seed=0, train_cfg=cfg)
            used = run.selected.get("electrodes", list(range(n)))
            best = [silenced_score(run, prep, data.test_flex, used, ranking[:k]) for k in range(9)]
            random = {k: [silenced_score(run, prep, data.test_flex, used, d) for d in ds] for k, ds in draws.items()}
            entry[name] = {
                "electrodes_used": len(used),
                "best_first": best,
                "random_mean": {str(k): float(np.mean(v)) for k, v in random.items()},
                "random_sd": {str(k): float(np.std(v)) for k, v in random.items()},
            }
            print(f"S{s} {name:<22} intact {best[0]:.3f}   best one lost {best[1]:.3f}", flush=True)
        report["subjects"][str(s)] = entry
    Path("results/electrode_loss.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
