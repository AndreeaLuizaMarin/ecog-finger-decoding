"""Would a better-specified Kalman filter decode ECoG well? Validation block only; writes results/kalman_study.json.

    python scripts/kalman_study.py --data-dir data

* the Kalman filter of Wu et al. (2006), which observes principal components of the current features;
* the same with the last 3 or 5 feature vectors;
* the Wiener filter;
* a discriminative Kalman filter (Burkhart et al., 2020) on top of that Wiener filter.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ecogdecode.data import SUBJECTS, load_subject
from ecogdecode.evaluation import score
from ecogdecode.models import DiscriminativeKalmanDecoder, KalmanDecoder, LaggedKalmanDecoder, LaggedRidge, select_ridge
from ecogdecode.pipeline import Prepared, prepare, standardise


def compare(prep: Prepared) -> dict[str, float]:
    """Validation score of every variant for one patient."""
    sc = standardise(prep, prep.fit_rows)
    fit, val = prep.fit_rows, prep.val_rows

    def val_score(model) -> float:
        return score(model.predict(sc.x[: val.stop])[val], sc.y[val])

    out = {}
    for k in (8, 16, 32, 64):
        out[f"Kalman filter, {k} components"] = val_score(KalmanDecoder(k).fit(sc.x[fit], sc.y[fit]))
        for lags in (3, 5):
            kf = LaggedKalmanDecoder(k, lags).fit(sc.x[fit], sc.y[fit])
            out[f"Kalman filter, {k} components, last {lags} feature vectors"] = val_score(kf)
    best, _ = select_ridge(sc.x, sc.y, fit, val, (10, 15, 20, 25), np.logspace(2, 6.5, 10))
    out["Wiener filter"] = best["val_score"]
    # the residual covariance of the regression comes from the last quarter of the fit rows, held out for this
    cut = fit.start + int(0.75 * (fit.stop - fit.start))
    inner = LaggedRidge(best["n_lags"], best["alpha"]).fit(sc.x, sc.y, slice(fit.start, cut))
    residual_cov = np.cov((sc.y[cut : fit.stop] - inner.predict(sc.x[: fit.stop])[cut:]).T)
    wiener = LaggedRidge(best["n_lags"], best["alpha"]).fit(sc.x, sc.y, fit)
    dkf = DiscriminativeKalmanDecoder(wiener, residual_cov).fit(sc.y[fit])
    out["Discriminative Kalman filter on the Wiener filter"] = val_score(dkf)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()
    report = {}
    for s in SUBJECTS:
        report[str(s)] = compare(prepare(load_subject(args.data_dir, s, require_test_labels=False)))
        print(s, {k: round(v, 3) for k, v in report[str(s)].items()}, flush=True)
    report["mean"] = {k: float(np.mean([r[k] for r in report.values()])) for k in report["1"]}
    Path("results/kalman_study.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
