"""Compare settings on the validation block and write results/validation_study.json. The test labels are never opened.

    python scripts/explore_validation.py --data-dir data --configs h256_drop04_aug t_top32 --seeds 0 1 2

Each configuration trains one model per patient and seed on the fit rows, with early stopping on validation. The results
file also holds configurations with options that were rejected and removed from the code; release v0.1.0 has them.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import torch

from ecogdecode.approaches import run_network, run_pretrained
from ecogdecode.config import DEFAULT_FEATURES, Protocol, TrainConfig
from ecogdecode.data import SUBJECTS, load_subject
from ecogdecode.models import LSTMDecoder, POSSMDecoder
from ecogdecode.pipeline import keep_electrodes, prepare, top_electrodes

OUT = Path("results/validation_study.json")
FINE_BANDS = ((8, 12), (18, 24), (70, 90), (90, 110), (110, 130), (130, 150), (150, 170), (170, 190))
FEATURES = {
    "base": DEFAULT_FEATURES,
    "win200": replace(DEFAULT_FEATURES, window_ms=200),
    "fine_hg": replace(DEFAULT_FEATURES, bands=FINE_BANDS),
}
AUGMENTED = {"gain_jitter": 0.3, "feature_noise": 0.3}
TUNED = {"hidden": 256, "dropout": 0.4, **AUGMENTED}  # approach 5

# name: (description, approach, options). The options are those of the network, of TrainConfig, "features" and
# "top_electrodes".
CONFIGS = {
    "lstm_mse": ("LSTM, 128 units, dropout 0.2", "lstm", {"hidden": 128}),
    "lstm_h64": ("LSTM, 64 units, dropout 0.2", "lstm", {"hidden": 64}),
    "lstm_h256": ("LSTM, 256 units, dropout 0.2", "lstm", {"hidden": 256}),
    "lstm_2layer": ("LSTM, two layers of 128 units, dropout 0.2", "lstm", {"hidden": 128, "layers": 2}),
    "lstm_dropout": (
        "LSTM, 128 units, dropout 0.2, electrode dropout 0.1",
        "lstm",
        {"hidden": 128, "channel_dropout": 0.1},
    ),
    "lstm_drop04": ("LSTM, 128 units, dropout 0.4", "lstm", {"hidden": 128, "dropout": 0.4}),
    "h256_drop04": ("LSTM, 256 units, dropout 0.4", "lstm", {"hidden": 256, "dropout": 0.4}),
    "h384_drop04": ("LSTM, 384 units, dropout 0.4", "lstm", {"hidden": 384, "dropout": 0.4}),
    "h256_drop04_win200": (
        "LSTM, 256 units, dropout 0.4, 200 ms feature window",
        "lstm",
        {"hidden": 256, "dropout": 0.4, "features": "win200"},
    ),
    "h128_drop04_aug": ("LSTM, 128 units, dropout 0.4, augmentation", "lstm", {**TUNED, "hidden": 128}),
    "h256_drop04_aug": ("LSTM, 256 units, dropout 0.4, augmentation (approach 5)", "lstm", TUNED),
    "h256_drop04_aug05": (
        "Approach 5, stronger augmentation (0.5)",
        "lstm",
        {**TUNED, "gain_jitter": 0.5, "feature_noise": 0.5},
    ),
    "t_lr5e-4": ("Approach 5, learning rate 5e-4", "lstm", {**TUNED, "lr": 5e-4, "max_epochs": 120, "patience": 20}),
    "t_lr2e-3": ("Approach 5, learning rate 2e-3", "lstm", {**TUNED, "lr": 2e-3}),
    "t_wd1e-1": ("Approach 5, weight decay 0.1", "lstm", {**TUNED, "weight_decay": 0.1}),
    "t_seq512": ("Approach 5, training windows of 20 s", "lstm", {**TUNED, "seq_len": 512}),
    "t_wpe256": ("Approach 5, 256 windows per epoch", "lstm", {**TUNED, "windows_per_epoch": 256}),
    "t_batch32": ("Approach 5, batches of 32", "lstm", {**TUNED, "batch_size": 32, "windows_per_epoch": 256}),
    "t_drop05": ("Approach 5, dropout 0.5", "lstm", {**TUNED, "dropout": 0.5}),
    "t_finehg": ("Approach 5, six narrower high-gamma bands", "lstm", {**TUNED, "features": "fine_hg"}),
    **{
        f"t_top{k}": (f"Approach 5 on {k} electrodes", "lstm", {**TUNED, "top_electrodes": k})
        for k in (4, 8, 16, 24, 32, 48)
    },
    **{
        f"t_top{k}_cd": (
            f"Approach 5 on {k} electrodes, electrode dropout 0.1",
            "lstm",
            {**TUNED, "top_electrodes": k, "channel_dropout": 0.1},
        )
        for k in (16, 32)
    },
    "tcn": ("Causal TCN (approach 8b)", "tcn", {}),
    "pretrained_contrastive": ("Contrastive pretraining (approach 11)", "pretrained_lstm", {}),
    "pretrained_multipatient": ("Multi-patient pretraining (approach 11b)", "multipatient_lstm", {}),
    "manifold_pca_aug": ("Manifold-gated, PCA (approach 12)", "manifold_pca", AUGMENTED),
    "manifold_contrastive_aug": ("Manifold-gated, CEBRA-style (approach 13)", "manifold_contrastive", AUGMENTED),
    "possm_scale1": ("POSSM-style, electrode embeddings of scale 1", "possm", {**AUGMENTED, "embedding_scale": 1.0}),
    "possm_scale1_latents8": (
        "POSSM-style, electrode embeddings of scale 1, 8 latents",
        "possm",
        {**AUGMENTED, "embedding_scale": 1.0, "n_latents": 8},
    ),
}
TRAINING = {f.name for f in fields(TrainConfig)}


def build(approach: str, n_features: int, npc: int, options: dict) -> torch.nn.Module | None:
    """The network with the given options, or None for the approach's own."""
    if approach == "lstm":
        return LSTMDecoder(n_features, **options)
    return POSSMDecoder(n_features, npc, **options) if options else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    protocol = Protocol(refit=False)
    datas = {s: load_subject(args.data_dir, s, require_test_labels=False) for s in SUBJECTS}
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    preps: dict[str, dict] = {}
    for name in args.configs:
        description, approach, options = CONFIGS[name]
        features = options.get("features", "base")
        if features not in preps:
            preps[features] = {s: prepare(d, FEATURES[features]) for s, d in datas.items()}
        cfg = replace(TrainConfig(), **{k: v for k, v in options.items() if k in TRAINING})
        network = {k: v for k, v in options.items() if k not in TRAINING | {"features", "top_electrodes"}}
        runs: dict[int, list] = {s: [] for s in SUBJECTS}
        for seed in args.seeds:
            if approach in ("pretrained_lstm", "multipatient_lstm"):
                supervised = approach == "multipatient_lstm"
                out = run_pretrained(preps[features], seed, protocol, train_cfg=cfg, supervised=supervised)
                for s, res in out.items():
                    runs[s].append(res)
                continue
            for s, prep in preps[features].items():
                if "top_electrodes" in options:
                    prep = keep_electrodes(prep, top_electrodes(prep, prep.fit_rows, options["top_electrodes"]))
                torch.manual_seed(seed)
                model = build(approach, prep.x.shape[1], prep.cfg.n_per_channel, network)
                runs[s].append(run_network(prep, approach, seed, protocol, model=model, train_cfg=cfg))
        subjects = {
            str(s): {
                "val_unsmoothed": float(np.mean([r.selected["val_score_unsmoothed"] for r in rows])),
                "val": float(np.mean([r.val_score for r in rows])),
                "val_per_seed": [r.val_score for r in rows],
                "smooth_ms": float(np.median([r.selected["smooth_ms"] for r in rows])),
                "epochs": [r.selected["epochs"] for r in rows],
            }
            for s, rows in runs.items()
        }
        results[name] = {
            "description": description,
            "approach": approach,
            "options": options,
            "seeds": args.seeds,
            "mean_val": float(np.mean([r["val"] for r in subjects.values()])),
            "subjects": subjects,
        }
        OUT.write_text(json.dumps(results, indent=2))
        per_subject = "  ".join(f"S{s} {r['val']:.3f}" for s, r in subjects.items())
        print(f"{name:<24} {results[name]['mean_val']:.3f}   {per_subject}", flush=True)


if __name__ == "__main__":
    main()
