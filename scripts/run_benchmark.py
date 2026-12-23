"""Train the approaches, score them on the test segment and write results/runs/<approach>.json.

    python scripts/run_benchmark.py --data-dir data
    python scripts/run_benchmark.py --data-dir data --approaches lstm wiener --streaming

Networks are trained with three seeds, and each seed is scored on its own. The test predictions of seed 0 go to
results/preds/ for the analyses and figures. They start with the last training step, so that the hold at 1 kHz is exact.

A slow approach can be split over processes and joined afterwards:

    python scripts/run_benchmark.py --data-dir data --approaches fingerflex --subjects 1 --seeds 0 --tag s1_seed0
    python scripts/run_benchmark.py --approaches fingerflex --merge
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ecogdecode.approaches import APPROACHES, run
from ecogdecode.config import Protocol
from ecogdecode.data import SUBJECTS, load_subject
from ecogdecode.evaluation import over_seeds
from ecogdecode.pipeline import evaluate, prepare
from ecogdecode.provenance import environment, record_test_look
from ecogdecode.streaming import replay_online

RUNS, PARTS = Path("results/runs"), Path("results/parts")
PREDS, ONNX = Path("results/preds"), Path("results/onnx")


def add_scores(report: dict, runs: dict[str, list[dict]]) -> dict:
    """Add every patient's runs to a report, with their means and the SD over seeds."""
    report["subjects"] = {
        s: {
            "val_score": float(np.mean([r["val_score"] for r in rows])),
            "score": float(np.mean([r["score"] for r in rows])),
            "sd": float(np.std([r["score"] for r in rows])),
            "r": np.mean([r["r"] for r in rows], axis=0).tolist(),
            "runs": rows,
        }
        for s, rows in runs.items()
    }
    report["val_score"] = float(np.mean([e["val_score"] for e in report["subjects"].values()]))
    report["score"], report["sd"] = over_seeds({s: [r["score"] for r in rows] for s, rows in runs.items()})
    return report


def merge(key: str) -> dict:
    """Join the parts of a split run, keeping the seeds that every patient has."""
    parts = [json.loads(p.read_text()) for p in sorted(PARTS.glob(f"{key}__*.json"))]
    runs: dict[str, dict[int, dict]] = {}
    for part in parts:
        for s, entry in part["subjects"].items():
            runs.setdefault(s, {}).update({r["selected"].get("seed", 0): r for r in entry["runs"]})
    seeds = sorted(set.intersection(*(set(r) for r in runs.values())))
    report = {**parts[0], "seconds": round(sum(p["seconds"] for p in parts), 1)}
    report["protocol"]["seeds"] = seeds
    return add_scores(report, {s: [runs[s][seed] for seed in seeds] for s in sorted(runs, key=int)})


def save(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    per_subject = "  ".join(f"S{s} {e['score']:.3f}" for s, e in report["subjects"].items())
    print(
        f"{report['key']:<20} validation {report['val_score']:.3f}   test {report['score']:.3f} ± {report['sd']:.3f}   "
        f"({per_subject})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--approaches", nargs="+", default=list(APPROACHES), choices=list(APPROACHES))
    ap.add_argument("--subjects", type=int, nargs="+", default=list(SUBJECTS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(Protocol().seeds))
    ap.add_argument("--streaming", action="store_true", help="export seed 0 to ONNX and replay the recording live")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tag", help="write one part of a split run")
    ap.add_argument("--merge", action="store_true", help="join the parts of split runs and stop")
    args = ap.parse_args()
    if args.merge:
        for key in args.approaches:
            save(merge(key), RUNS / f"{key}.json")
        return

    torch.set_num_threads(args.threads)
    protocol = Protocol(seeds=tuple(args.seeds))
    datas = {s: load_subject(args.data_dir, s) for s in args.subjects}
    preps = {s: prepare(d) for s, d in datas.items()}
    record_test_look(
        "blind test (run_benchmark.py)", {"approaches": args.approaches, "subjects": args.subjects, "seeds": args.seeds}
    )
    PREDS.mkdir(parents=True, exist_ok=True)
    for s, prep in preps.items():
        np.save(PREDS / f"times_sub{s}.npy", prep.test_times)
        np.save(PREDS / f"truth_sub{s}.npy", datas[s].test_flex[prep.test_times[1:]])

    for key in args.approaches:
        approach, t0 = APPROACHES[key], time.time()
        results = run(key, preps, datas, protocol)
        report = {
            "key": key,
            "number": approach.number,
            "label": approach.label,
            "family": approach.family,
            "protocol": asdict(protocol),
            "train_config": asdict(approach.train_cfg),
            "environment": environment(args.threads),
        }
        runs, streaming = {}, {}
        for s, res in results.items():
            prep, data = preps[s], datas[s]
            runs[str(s)] = [
                {"val_score": r.val_score, "selected": r.selected, **evaluate(prep, r.pred, data.test_flex)}
                for r in res
            ]
            for r in res:
                if r.selected.get("seed", 0) == 0:
                    np.save(PREDS / f"{key}_sub{s}.npy", prep.test_predictions(r.pred).astype(np.float32))
            if args.streaming and approach.streamable:
                onnx = ONNX / f"{key}_sub{s}.onnx"
                streaming[str(s)] = replay_online(res[0].model, res[0].x, res[0].x_scaler, data.ecog, prep.cfg, onnx)
        report["seconds"] = round(time.time() - t0, 1)
        add_scores(report, runs)
        for s, timing in streaming.items():
            report["subjects"][s]["streaming"] = timing
        save(report, PARTS / f"{key}__{args.tag}.json" if args.tag else RUNS / f"{key}.json")


if __name__ == "__main__":
    main()
