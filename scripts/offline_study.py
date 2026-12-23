"""What do decoders gain from what a live system cannot have? Each part writes one file to results/offline/.

    python scripts/offline_study.py --data-dir data --parts replicas wiener

* replicas: the two best competition entries as published, and the winner made causal. Patient 3 is also decoded without
  electrode 49, which carries an artefact in the test segment (post hoc);
* wiener: one linear model with causal features, with zero-phase centred features, and with future lags as well;
* selection: approach 5b with the stopping epoch chosen on the test set instead of on validation;
* smoothing: interpolation and a centred smoother on the live output of approach 5b;
* fingerflex: FingerFlex as published, with the epoch chosen on the test set (as published) or on validation. It takes
  hours, so it can be split over processes and joined afterwards:

    python scripts/offline_study.py --data-dir data --parts fingerflex --subjects 1 --seeds 0
    python scripts/offline_study.py --parts fingerflex --merge
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from ecogdecode.approaches import ELECTRODES_5B, TUNED_LSTM
from ecogdecode.config import DEFAULT_FEATURES, FeatureConfig
from ecogdecode.data import SUBJECTS, SubjectData, load_subject
from ecogdecode.evaluation import over_seeds, score_1khz, to_sample_rate, upsample_linear
from ecogdecode.models import LaggedRidge, LSTMDecoder, select_ridge, train_sequence_model
from ecogdecode.offline import run_fingerflex_offline, run_flamary_offline, run_liang_offline
from ecogdecode.pipeline import keep_electrodes, prepare, standardise, top_electrodes, with_test_labels
from ecogdecode.provenance import record_test_look

OUT, PARTS = Path("results/offline"), Path("results/parts")


def save(name: str, report: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(report, indent=2))


def save_prediction(name: str, s: int, pred_1khz: np.ndarray) -> None:
    """Keep every 40th sample, for the figures and videos."""
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    np.save(OUT / "preds" / f"{name}_sub{s}.npy", pred_1khz[::40].astype(np.float32))


def recordings(data_dir: str, subjects=SUBJECTS) -> Iterator[SubjectData]:
    for s in subjects:
        yield load_subject(data_dir, s)


def scored(name: str, pred_1khz: np.ndarray, data: SubjectData, **details) -> dict:
    total, r = score_1khz(pred_1khz, data.test_flex)
    print(f"S{data.subject} {name:<52} {total:.3f}", flush=True)
    return {"score": total, "r_per_finger": r, **details}


def add_means(report: dict) -> dict:
    """The mean over patients of every condition."""
    report["mean"] = {k: float(np.mean([report[str(s)][k]["score"] for s in SUBJECTS])) for k in report["1"]}
    return report


REPLICAS = {
    "liang_offline": (run_liang_offline, {}),
    "liang_offline_intercept": (run_liang_offline, {"intercept": True}),
    "liang_causal": (run_liang_offline, {"causal": True}),
    "flamary_offline": (run_flamary_offline, {}),
}


def part_replicas(data_dir: str) -> None:
    report: dict = {}
    for d in recordings(data_dir):
        rows = report[str(d.subject)] = {}
        for name, (replica, options) in REPLICAS.items():
            out = replica(d.train_ecog, d.train_flex, d.test_ecog, **options)
            pred_1khz = out.pop("pred_1khz")
            rows[name] = scored(name, pred_1khz, d, **out)
            save_prediction(name, d.subject, pred_1khz)
    add_means(report)
    d = load_subject(data_dir, 3)
    rows = report["3_without_electrode_49"] = {}
    for name in ("liang_offline", "flamary_offline"):
        out = REPLICAS[name][0](d.train_ecog, d.train_flex, d.test_ecog, exclude=(49,))
        rows[name] = scored(f"{name}, without electrode 49", out["pred_1khz"], d)
    save("replicas", report)


def wiener(name: str, data: SubjectData, cfg: FeatureConfig, past: int, future: int) -> dict:
    """The Wiener filter on ``past`` lags (the current step included) and ``future`` ones."""

    def inputs(rows: slice):
        sc = standardise(prep, rows)
        ahead = np.concatenate([sc.x[future:], np.zeros_like(sc.x[:future])])  # lag 0 is then ``future`` steps ahead
        return ahead, sc

    prep = prepare(data, cfg)
    x, sc = inputs(prep.fit_rows)
    best, _ = select_ridge(x, sc.y, prep.fit_rows, prep.val_rows, (past + future,), np.logspace(2, 6.5, 10))
    x, sc = inputs(prep.train_rows)
    model = LaggedRidge(past + future, best["alpha"]).fit(x, sc.y, prep.train_rows)
    pred = sc.y_scaler.inverse_transform(model.predict(x))[prep.test_rows]
    upsample = upsample_linear if cfg.offline else to_sample_rate
    pred_1khz = upsample(pred, prep.test_times[1:], len(data.test_flex))
    return scored(name, pred_1khz, data, alpha=best["alpha"], past=past, future=future)


def part_wiener(data_dir: str) -> None:
    centred = replace(DEFAULT_FEATURES, offline=True)
    conditions = {
        "live: causal features, past lags": (DEFAULT_FEATURES, 10, 0),
        "zero-phase centred features, past lags": (centred, 10, 0),
        "zero-phase centred features, past and future lags": (centred, 10, 10),
    }
    report = {str(d.subject): {k: wiener(k, d, *c) for k, c in conditions.items()} for d in recordings(data_dir)}
    save("wiener", add_means(report))


def part_selection(data_dir: str) -> None:
    benchmark = json.loads(Path("results/runs/lstm_selected.json").read_text())["subjects"]
    report: dict = {}
    for d in recordings(data_dir):
        full = with_test_labels(prepare(d), d.test_flex)
        prep = keep_electrodes(full, top_electrodes(full, full.train_rows, ELECTRODES_5B[d.subject]))
        sc = standardise(prep, prep.train_rows)
        rows = report[str(d.subject)] = []
        for run in benchmark[str(d.subject)]["runs"]:
            seed, epochs = run["selected"]["seed"], run["selected"]["epochs"]
            torch.manual_seed(seed)
            model = LSTMDecoder(sc.x.shape[1], hidden=256, dropout=0.4)
            cfg = replace(TUNED_LSTM, seed=seed, patience=TUNED_LSTM.max_epochs)
            npc = prep.cfg.n_per_channel
            history = train_sequence_model(model, sc.x, sc.y, prep.train_rows, prep.test_rows, cfg, npc)
            curve = [h["val_score"] for h in history]  # the score on the test set after every epoch
            row = {
                "seed": seed,
                "test_curve": curve,
                "epochs_chosen_on_validation": epochs,
                "at_validation_choice": curve[epochs - 1],
                "best_on_test": max(curve),
                "best_epoch_on_test": int(np.argmax(curve)) + 1,
            }
            rows.append(row)
            print(
                f"S{d.subject} seed {seed}: {row['at_validation_choice']:.3f} -> {row['best_on_test']:.3f}", flush=True
            )
    runs = [row for rows in report.values() for row in rows]
    report["mean"] = {k: float(np.mean([r[k] for r in runs])) for k in ("at_validation_choice", "best_on_test")}
    save("selection", report)


def part_smoothing(data_dir: str) -> None:
    report: dict = {}
    for d in recordings(data_dir):
        s, n = d.subject, len(d.test_flex)
        times = np.load(f"results/preds/times_sub{s}.npy")[1:]
        pred = np.load(f"results/preds/lstm_selected_sub{s}.npy")[1:]
        outputs = {
            "live (as scored)": to_sample_rate(pred, times, n),
            "linear interpolation only (uses the next output)": upsample_linear(pred, times, n),
        }
        for sigma in (40, 60, 120):
            smooth = gaussian_filter1d(pred, sigma / 40, axis=0)
            outputs[f"centred Gaussian, sigma {sigma} ms, interpolated"] = upsample_linear(smooth, times, n)
        report[str(s)] = {k: score_1khz(out, d.test_flex)[0] for k, out in outputs.items()}
    report["mean"] = {k: float(np.mean([report[str(s)][k] for s in SUBJECTS])) for k in report["1"]}
    print(report["mean"])
    save("smoothing", report)


def part_fingerflex(data_dir: str, subjects: list[int], seeds: list[int]) -> None:
    PARTS.mkdir(parents=True, exist_ok=True)
    for d in recordings(data_dir, subjects):
        for seed in seeds:
            run = {"seed": seed, **run_fingerflex_offline(d.train_ecog, d.train_flex, d.test_ecog, d.test_flex, seed)}
            for kind in ("published", "validation_epoch"):
                pred_1khz = run[kind].pop("pred_1khz")
                if seed == 0:
                    save_prediction(f"fingerflex_{kind}", d.subject, pred_1khz)
                print(f"S{d.subject} seed {seed} {kind}: {run[kind]['score']:.3f}", flush=True)
            (PARTS / f"fingerflex_offline__s{d.subject}_seed{seed}.json").write_text(json.dumps(run, indent=2))


def merge_fingerflex() -> None:
    """Join the runs, with means over patients and seeds of both ways to choose the epoch."""
    runs: dict[str, list[dict]] = {}
    for path in sorted(PARTS.glob("fingerflex_offline__*.json")):
        runs.setdefault(path.stem.split("__s")[1].split("_")[0], []).append(json.loads(path.read_text()))
    report: dict = {"seeds": [r["seed"] for r in next(iter(runs.values()))]}
    for kind in ("published", "validation_epoch"):
        values = {m: {s: [r[kind][m] for r in rs] for s, rs in runs.items()} for m in ("score", "notebook_metric")}
        mean, sd = over_seeds(values["score"])
        report[kind] = {
            "score": mean,
            "sd": sd,
            "notebook_metric": over_seeds(values["notebook_metric"])[0],
            "subjects": {s: {m: float(np.mean(values[m][s])) for m in values} for s in runs},
        }
        print(f"{kind}: {mean:.3f}")
    save("fingerflex", {**report, "runs": runs})


STUDIES = {
    "replicas": part_replicas,
    "wiener": part_wiener,
    "selection": part_selection,
    "smoothing": part_smoothing,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--parts", nargs="+", default=list(STUDIES), choices=[*STUDIES, "fingerflex"])
    ap.add_argument("--subjects", type=int, nargs="+", default=list(SUBJECTS), help="fingerflex only")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="fingerflex only")
    ap.add_argument("--merge", action="store_true", help="join the runs of FingerFlex and stop")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    if args.merge:
        merge_fingerflex()
        return
    torch.set_num_threads(args.threads)
    record_test_look("offline study (offline_study.py)", {"parts": args.parts})
    for name in args.parts:
        if name == "fingerflex":
            part_fingerflex(args.data_dir, args.subjects, args.seeds)
        else:
            STUDIES[name](args.data_dir)


if __name__ == "__main__":
    main()
