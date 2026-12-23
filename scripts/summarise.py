"""Collect the results: the scores of every approach in results/metrics.json, every table in results/report_tables.md.

python scripts/summarise.py
"""

from __future__ import annotations

import json
from pathlib import Path

from ecogdecode.approaches import APPROACHES

RESULTS = Path("results")
SUBJECTS = ("1", "2", "3")
NAMES = {k: a.name for k, a in APPROACHES.items()} | {
    "lstm_selected_dropout": "5b trained with electrode dropout",
    "lstm_others": "LSTM pretrained on the other two patients",
}
REPLICAS = {
    "liang_offline": "Liang and Bougrain, offline",
    "liang_offline_intercept": "The same with a bias term",
    "liang_causal": "The same filters, forward only",
    "flamary_offline": "Flamary and Rakotomamonjy, offline",
}
EPOCH_RULES = {
    "published": "Epoch chosen on the test set, as published",
    "validation_epoch": "Epoch chosen on validation",
}


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def table(header: str, rows: list[list]) -> str:
    """A markdown table; ``header`` separates its columns with commas. Numbers are written with three decimals."""
    columns = [c.strip() for c in header.split(",")]
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(f"{c:.3f}" if isinstance(c, float) else str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def plus_minus(score: float, sd: float) -> str:
    return f"{score:.3f} ± {sd:.3f}"


def benchmark(runs: dict) -> str:
    rows = []
    for key, run in sorted(runs.items(), key=lambda kv: -kv[1]["score"]):
        patients = [run["subjects"][s] for s in SUBJECTS]
        deterministic = APPROACHES[key].trainer == "closed_form"
        step = [p["streaming"]["median_ms"] for p in patients if "streaming" in p]
        rows.append(
            [NAMES[key], run["val_score"], *(p["score"] for p in patients)]
            + [f"{run['score']:.3f}" if deterministic else plus_minus(run["score"], run["sd"])]
            + [f"{mean(step):.2f}" if step else ""]
        )
    return table("Approach, Validation r, S1, S2, S3, Test r, One live step (ms)", rows)


def error_analysis() -> str:
    post = load("posthoc.json")
    rows = []
    for key, b in sorted(post["bootstrap"].items(), key=lambda kv: -kv[1]["score"]):
        patients = [post["subjects"][s]["approaches"][key] for s in SUBJECTS]
        interval = f"{b['ci95'][0]:.3f} to {b['ci95'][1]:.3f}"
        lag = f"{mean(p['best_lag_ms'] for p in patients):.0f}"
        shape = [mean(p[m] for p in patients) for m in ("envelope_r", "within_movement_r")]
        rows.append([NAMES[key], b["score"], interval, lag, *shape])
    return table("Approach, Test r (seed 0), 95 % interval, Lag (ms), r of 1 s averages, r within movements", rows)


def differences() -> str:
    rows = [
        [NAMES[d["a"]], NAMES[d["b"]], f"{d['difference']:+.3f}", f"{d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}"]
        for d in load("posthoc.json")["paired_differences"]
    ]
    return table("A, B, A minus B, 95 % interval", rows)


def artefact_rule() -> str:
    rows = []
    for s in SUBJECTS:
        m = load("posthoc.json")["subjects"][s]["masking"]
        steps, electrode_steps = m["fraction_of_steps_with_any"], m["fraction_of_electrode_steps"]
        rows.append([s, f"{100 * steps:.2f} %", f"{100 * electrode_steps:.3f} %", m["electrodes_ever_masked"]])
    return table("Patient, Steps with a masked electrode, Electrode-steps masked, Electrodes ever masked", rows)


def validation() -> str:
    study = sorted(load("validation_study.json").values(), key=lambda c: -c["mean_val"])
    parts = []
    for title, several in (("Three seeds:", True), ("One seed:", False)):
        rows = [
            [c["description"], *(c["subjects"][s]["val"] for s in SUBJECTS), c["mean_val"]]
            for c in study
            if (len(c["seeds"]) > 1) == several
        ]
        parts.append(f"{title}\n\n" + table("Configuration, S1, S2, S3, Mean", rows))
    return "\n\n".join(parts)


def offline_versus_live(runs: dict) -> str:
    lstm, fingerflex, replicas = (
        load("offline/lstm_offline.json"),
        load("offline/fingerflex.json"),
        load("offline/replicas.json"),
    )
    rows = []
    for key, offline, text in (
        ("lstm_selected", lstm["score"], plus_minus(lstm["score"], lstm["sd"])),
        ("fingerflex", fingerflex["validation_epoch"]["score"], None),
        ("liang_bougrain", replicas["mean"]["liang_offline"], None),
    ):
        live = runs[key]
        live_text = f"{live['score']:.3f}" if live["sd"] == 0 else plus_minus(live["score"], live["sd"])
        rows.append([NAMES[key], text or offline, live_text, f"{live['score'] - offline:+.3f}"])
    return table("Method, Offline, Live, Live minus offline", rows)


def replicas() -> str:
    r = load("offline/replicas.json")
    rows = [[name, *(r[s][k]["score"] for s in SUBJECTS), r["mean"][k]] for k, name in REPLICAS.items()]
    for k in ("liang_offline", "flamary_offline"):
        score = r["3_without_electrode_49"][k]["score"]
        rows.append([f"{REPLICAS[k]}, without electrode 49 of patient 3", "", "", score, ""])
    return table("Replica, S1, S2, S3, Mean", rows)


def fingerflex() -> str:
    f = load("offline/fingerflex.json")
    rows = []
    for rule, name in EPOCH_RULES.items():
        epochs = ", ".join(str(run[rule]["epoch"]) for s in SUBJECTS for run in f["runs"][s])
        rows.append([name, *(f[rule]["subjects"][s]["score"] for s in SUBJECTS)])
        rows[-1] += [f[rule]["score"], f[rule]["notebook_metric"], epochs]
    return table("FingerFlex (seed 0), S1, S2, S3, Mean, Mean by the authors' own metric, Epochs", rows)


def conditions(name: str, header: str) -> str:
    """Tables of the files that hold one score per patient and condition."""
    d = load(name)
    value = {k: [d[s][k]["score"] if isinstance(d[s][k], dict) else d[s][k] for s in SUBJECTS] for k in d["mean"]}
    keys = sorted(value, key=lambda k: -d["mean"][k]) if name == "kalman_study.json" else value
    return table(f"{header}, S1, S2, S3, Mean", [[k, *value[k], d["mean"][k]] for k in keys])


def stopping_epoch() -> str:
    d = load("offline/selection.json")
    rows = [
        [s, r["seed"], r["epochs_chosen_on_validation"], r["at_validation_choice"], r["best_epoch_on_test"]]
        + [r["best_on_test"]]
        for s in SUBJECTS
        for r in d[s]
    ]
    rows.append(["mean", "", "", d["mean"]["at_validation_choice"], "", d["mean"]["best_on_test"]])
    return table("Patient, Seed, Epochs chosen on validation, Test r there, Best epoch on test, Test r there", rows)


def electrode_loss() -> str:
    d = load("electrode_loss.json")["subjects"]
    rows = []
    for v in ("lstm", "lstm_selected", "lstm_selected_dropout"):
        best = [mean(d[s][v]["best_first"][k] for s in SUBJECTS) for k in (0, 1, 2, 4, 8)]
        rows.append([NAMES[v], *best, *(mean(d[s][v]["random_mean"][k] for s in SUBJECTS) for k in ("4", "16"))])
    return table(
        "Decoder, Intact, Best one lost, Best 2 lost, Best 4 lost, Best 8 lost, 4 random lost, 16 random lost", rows
    )


def training_data() -> str:
    rows = [
        [NAMES[key]]
        + [f"{m['score']:.3f}" if m["n_seeds"] == 1 else plus_minus(m["score"], m["sd"]) for m in by_minutes.values()]
        for key, by_minutes in load("calibration.json")["summary"].items()
    ]
    return table("Decoder, 1 min, 2 min, 4 min, 6.5 min (all)", rows)


def main() -> None:
    runs = {k: load(f"runs/{k}.json") for k in APPROACHES}
    metrics = {
        k: {
            "number": APPROACHES[k].number,
            "label": APPROACHES[k].label,
            "family": APPROACHES[k].family,
            **{m: run[m] for m in ("val_score", "score", "sd")},
            "per_subject": {s: run["subjects"][s]["score"] for s in SUBJECTS},
        }
        for k, run in runs.items()
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    sections = {
        "Benchmark": benchmark(runs),
        "Uncertainty, lag and shape": error_analysis(),
        "Differences between approaches (seed 0)": differences(),
        "Artefact rule in the test segment": artefact_rule(),
        "Settings compared on validation": validation(),
        "Offline versus live": offline_versus_live(runs),
        "Offline replicas": replicas(),
        "FingerFlex, offline": fingerflex(),
        "Wiener filter with offline features": conditions("offline/wiener.json", "Condition"),
        "Interpolating and smoothing the output of approach 5b": conditions("offline/smoothing.json", "Output"),
        "Choosing the stopping epoch of approach 5b on the test set": stopping_epoch(),
        "Kalman filter variants (validation)": conditions("kalman_study.json", "Decoder"),
        "Losing electrodes (seed 0)": electrode_loss(),
        "Minutes of training data": training_data(),
    }
    intro = (
        "# Result tables\n\nWritten by `scripts/summarise.py` from the JSON files in this folder. Scores are Pearson r "
        "averaged over the four scored fingers; S1 to S3 are the patients, and ± is the SD over three training seeds.\n"
    )
    text = "\n".join([intro, *(f"## {title}\n\n{body}\n" for title, body in sections.items())])
    (RESULTS / "report_tables.md").write_text(text, encoding="utf-8", newline="\n")
    print(sections["Benchmark"])


if __name__ == "__main__":
    main()
