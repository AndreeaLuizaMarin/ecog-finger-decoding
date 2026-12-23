"""Error analysis of the saved test predictions (seed 0 of every approach). Post hoc; writes results/posthoc.json.

    python scripts/posthoc.py --data-dir data

* Uncertainty: the 4 s blocks of the test segment are resampled, the same blocks for every approach, which gives a 95 %
  interval for each score and for the difference between two approaches. The SD over seeds measures training noise only.
* Fingers: the correlation of every decoded finger with every recorded one, and between the recorded ones.
* Lag: the delay at which decoded and recorded flexion correlate best.
* Timing against shape: r of the traces averaged over 1 s, and r within movements only.
* Artefact rule: how often it silenced an electrode in the test segment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d

from ecogdecode.approaches import APPROACHES
from ecogdecode.data import SCORED_FINGERS, SUBJECTS, load_subject
from ecogdecode.evaluation import lag_profile, pearson_r, score, to_sample_rate, upsample_linear
from ecogdecode.features import Standardiser, mask_artefact_channels
from ecogdecode.pipeline import prepare
from ecogdecode.provenance import environment, record_test_look

PREDS, OFFLINE_PREDS = Path("results/preds"), Path("results/offline/preds")
BLOCK = 4000  # samples
N_BOOT = 2000
LAGS = np.arange(-400, 401, 10)  # samples, which are ms
PAIRS = (
    ("lstm_selected", "lstm"),
    ("lstm_selected", "fingerflex"),
    ("lstm_selected", "possm"),
    ("lstm", "mamba"),
    ("lstm", "tcn"),
    ("lstm", "s4d"),
    ("lstm", "wiener"),
    ("lstm", "possm"),
    ("wiener", "liang_bougrain"),
    ("wiener", "kalman"),
)


def block_sums(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """The sums from which r can be computed, per block: (blocks, 6, fingers)."""
    p, t = pred.reshape(-1, BLOCK, 5), true.reshape(-1, BLOCK, 5)
    n = np.full((len(p), 5), BLOCK, float)
    return np.stack([n, p.sum(1), t.sum(1), (p * p).sum(1), (t * t).sum(1), (p * t).sum(1)], axis=1)


def r_from_sums(s: np.ndarray) -> np.ndarray:
    n, sx, sy, sxx, syy, sxy = np.moveaxis(s, -2, 0)
    return (n * sxy - sx * sy) / np.sqrt((n * sxx - sx**2) * (n * syy - sy**2))


def within_movement_r(pred: np.ndarray, true: np.ndarray) -> float:
    """Mean r over the scored fingers, on the samples where that finger is flexed."""
    out = []
    for f in SCORED_FINGERS:
        lo, hi = np.percentile(true[:, f], [20, 99])
        moving = true[:, f] > lo + 0.25 * (hi - lo)
        out.append(pearson_r(pred[moving, f], true[moving, f])[0])
    return float(np.mean(out))


def cross_finger_r(x: np.ndarray, true: np.ndarray) -> list[list[float]]:
    """r of every finger of ``x`` (rows) with every recorded finger (columns)."""
    return np.corrcoef(x, true, rowvar=False)[:5, 5:].round(4).tolist()


def analyse(pred: np.ndarray, true: np.ndarray, profile: np.ndarray) -> dict:
    return {
        "score": score(pred, true),
        "cross_finger_r": cross_finger_r(pred, true),
        "best_lag_ms": int(LAGS[np.argmax(profile)]),
        "r_at_best_lag": float(profile.max()),
        "envelope_r": score(uniform_filter1d(pred, 1000, axis=0), uniform_filter1d(true, 1000, axis=0)),
        "within_movement_r": within_movement_r(pred, true),
    }


def masking(data) -> dict:
    prep = prepare(data)
    x = Standardiser().fit(prep.x[prep.train_rows]).transform(prep.x)
    masked = mask_artefact_channels(x, prep.cfg.n_per_channel, prep.cfg.artefact_z)[1][prep.test_rows]
    return {
        "fraction_of_electrode_steps": float(masked.mean()),
        "fraction_of_steps_with_any": float(masked.any(axis=1).mean()),
        "electrodes_ever_masked": int(masked.any(axis=0).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()
    record_test_look("post-hoc analyses of saved seed-0 predictions (posthoc.py)")
    rng = np.random.default_rng(0)
    keys = [k for k in APPROACHES if all((PREDS / f"{k}_sub{s}.npy").exists() for s in SUBJECTS)]
    stored = {k: json.loads(Path(f"results/runs/{k}.json").read_text())["subjects"] for k in keys}
    report: dict = {"environment": environment(), "subjects": {}}
    profiles: dict[str, list[np.ndarray]] = {k: [] for k in [*keys, "liang_offline"]}
    boot: dict[str, list[np.ndarray]] = {k: [] for k in keys}  # resampled scores of each patient
    for s in SUBJECTS:
        data = load_subject(args.data_dir, s)
        true, times = data.test_flex.astype(np.float64), np.load(PREDS / f"times_sub{s}.npy")
        n_blocks = len(true) // BLOCK
        counts = rng.multinomial(n_blocks, np.full(n_blocks, 1 / n_blocks), size=N_BOOT).astype(float)
        analyses = {}
        for k in keys:
            pred = to_sample_rate(np.load(PREDS / f"{k}_sub{s}.npy").astype(np.float64), times, len(true))
            profiles[k].append(lag_profile(pred, true, LAGS))
            analyses[k] = analyse(pred, true, profiles[k][-1])
            seed0 = stored[k][str(s)]["runs"][0]["score"]
            if abs(analyses[k]["score"] - seed0) > 1e-6:
                raise SystemExit(f"{k}, patient {s}: the saved predictions score {analyses[k]['score']}, not {seed0}")
            sums = np.einsum("bn,nsf->bsf", counts, block_sums(pred, true))
            boot[k].append(r_from_sums(sums)[:, list(SCORED_FINGERS)].mean(axis=1))
        winner = np.load(OFFLINE_PREDS / f"liang_offline_sub{s}.npy").astype(np.float64)
        winner = upsample_linear(winner, np.arange(len(winner)) * 40, len(true))
        profiles["liang_offline"].append(lag_profile(winner, true, LAGS))
        report["subjects"][str(s)] = {
            "approaches": analyses,
            "recorded_cross_finger_r": cross_finger_r(true, true),
            "masking": masking(data),
        }

    subjects = report["subjects"].values()
    point = {k: float(np.mean([e["approaches"][k]["score"] for e in subjects])) for k in keys}
    resampled = {k: np.mean(v, axis=0) for k, v in boot.items()}

    def interval(x: np.ndarray) -> list[float]:
        return np.percentile(x, [2.5, 97.5]).round(4).tolist()

    report["bootstrap"] = {k: {"score": point[k], "ci95": interval(resampled[k])} for k in keys}
    report["paired_differences"] = []
    for a, b in PAIRS:
        diff = resampled[a] - resampled[b]
        row = {"a": a, "b": b, "difference": point[a] - point[b], "ci95": interval(diff)}
        report["paired_differences"].append({**row, "p_not_greater": float((diff <= 0).mean())})
        print(f"{a:>16} - {b:<16} {row['difference']:+.3f}   {row['ci95'][0]:+.3f} to {row['ci95'][1]:+.3f}")
    report["lag_profiles"] = {
        "lags_ms": LAGS.tolist(),
        **{k: np.mean(profiles[k], axis=0).round(4).tolist() for k in ("lstm_selected", "wiener", "liang_offline")},
    }
    Path("results/posthoc.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
