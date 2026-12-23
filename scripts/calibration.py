"""How much training data does a new patient need? Post hoc, on the test segment; writes results/calibration.json.

Only the last 1, 2, 4 or 6.5 minutes of a patient's training segment are used, split as everywhere (80 % to fit, 20 % to
validate, then a refit). Taking the last minutes keeps the gap to the test segment the same. Decoders:

* wiener, lstm, lstm_selected: approaches 3, 5 and 5b, with the electrodes of 5b ranked on the same minutes;
* lstm_others: an LSTM pretrained with labels on the other two patients, then fine-tuned on these minutes.

One process per patient and seed, joined once every patient has the same seeds:

    python scripts/calibration.py --data-dir data --subject 1 --seed 0
    python scripts/calibration.py --merge
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from ecogdecode.approaches import CLOSED_FORM, run_network
from ecogdecode.config import DEFAULT_PROTOCOL, TrainConfig
from ecogdecode.data import SUBJECTS, load_subject
from ecogdecode.evaluation import over_seeds
from ecogdecode.models import LSTMDecoder
from ecogdecode.pipeline import Prepared, evaluate, prepare, standardise
from ecogdecode.pretrain import pretrain_supervised
from ecogdecode.provenance import environment, record_test_look

PARTS = Path("results/parts")
MINUTES = (1.0, 2.0, 4.0, "all")
STEPS_PER_MINUTE = 60 * 25


def last_minutes(prep: Prepared, minutes: float | str) -> Prepared:
    """``prep`` with the last ``minutes`` of the training segment only, split 80 / 20 into fit and validation rows."""
    start, end = prep.train_rows.start, prep.train_rows.stop
    if minutes != "all":
        start = max(end - round(minutes * STEPS_PER_MINUTE), start)
    split = end - round(0.2 * (end - start))
    return replace(prep, fit_rows=slice(start, split), val_rows=slice(split, end), train_rows=slice(start, end))


def pretrained_on_others(preps: dict[int, Prepared], target: int, seed: int) -> LSTMDecoder:
    """An LSTM whose recurrent core was pretrained with labels on every other patient's training segment."""
    others = {s: standardise(p, p.train_rows) for s, p in preps.items() if s != target}
    decoders = pretrain_supervised(
        {s: v.x for s, v in others.items()},
        {s: v.y for s, v in others.items()},
        {s: preps[s].train_rows for s in others},
        seed=seed,
    )
    torch.manual_seed(seed)
    model = LSTMDecoder(preps[target].x.shape[1])
    model.rnn = copy.deepcopy(next(iter(decoders.values())).rnn)
    return model


def run(data_dir: str, subject: int, seed: int, threads: int) -> None:
    torch.set_num_threads(threads)
    preps = {}
    for s in SUBJECTS:
        data = load_subject(data_dir, s)
        preps[s] = prepare(data)
        if s == subject:
            own = replace(data, train_ecog=data.train_ecog[:0], test_ecog=data.test_ecog[:0])  # to save memory
    record_test_look("calibration curve (calibration.py)", {"subject": subject, "seed": seed})
    prep = preps[subject]
    pretrained = pretrained_on_others(preps, subject, seed)
    rows = []
    for minutes in MINUTES:
        part = last_minutes(prep, minutes)
        results = {"wiener": CLOSED_FORM["wiener"](part, own, DEFAULT_PROTOCOL)} if seed == 0 else {}
        for key in ("lstm", "lstm_selected"):
            results[key] = run_network(part, key, seed)
        model = copy.deepcopy(pretrained)
        results["lstm_others"] = run_network(part, "lstm", seed, model=model, train_cfg=TrainConfig())
        for key, res in results.items():
            test = evaluate(prep, res.pred, own.test_flex)
            row = {
                "approach": key,
                "minutes": minutes,
                "train_steps": part.train_rows.stop - part.train_rows.start,
                "subject": subject,
                "seed": seed,
                "val_score": res.val_score,
                "score": test["score"],
                "r": test["r"],
                "epochs": res.selected.get("epochs"),
            }
            rows.append(row)
            print(f"S{subject} seed {seed} {minutes!s:>4} min  {key:<14} test {row['score']:.3f}", flush=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    report = {"environment": environment(threads), "runs": rows}
    (PARTS / f"calibration__s{subject}_seed{seed}.json").write_text(json.dumps(report, indent=2))


def merge() -> None:
    """Join the parts and add, per decoder and amount of data, the mean over patients with its SD over seeds."""
    parts = [json.loads(p.read_text()) for p in sorted(PARTS.glob("calibration__*.json"))]
    runs = [row for part in parts for row in part["runs"]]
    summary: dict = {}
    for key in sorted({r["approach"] for r in runs}):
        summary[key] = {}
        for minutes in MINUTES:
            scores: dict[str, list[float]] = {}
            for r in runs:
                if r["approach"] == key and r["minutes"] == minutes:
                    scores.setdefault(str(r["subject"]), []).append(r["score"])
            mean, sd = over_seeds(scores)
            summary[key][str(minutes)] = {
                "score": mean,
                "sd": sd,
                "subjects": {s: float(np.mean(v)) for s, v in scores.items()},
                "n_seeds": len(next(iter(scores.values()))),
            }
        print(key, {m: round(v["score"], 3) for m, v in summary[key].items()})
    report = {"environment": parts[0]["environment"], "summary": summary, "runs": runs}
    Path("results/calibration.json").write_text(json.dumps(report, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--merge", action="store_true", help="join the parts and stop")
    args = ap.parse_args()
    if args.merge:
        merge()
    else:
        run(args.data_dir, args.subject, args.seed, args.threads)


if __name__ == "__main__":
    main()
