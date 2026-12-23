# Methods

How each number in the [README](README.md) was obtained. Every table is in
[results/report_tables.md](results/report_tables.md), which `scripts/summarise.py` writes from the JSON files in
`results/`.

Author: Andreea Luiza Marin. LLM coding agents were used to write the code, under her direction.

1. [Data](#1-data) · 2. [Protocol](#2-protocol) · 3. [Approaches](#3-approaches) · 4. [Uncertainty](#4-uncertainty-and-error-analysis) ·
5. [Electrode selection](#5-electrode-selection) · 6. [Offline versus live](#6-offline-versus-live) ·
7. [Kalman filter](#7-why-the-kalman-filter-scores-low-here) · 8. [Robustness and calibration](#8-robustness-and-calibration-data) ·
9. [FingerFlex](#9-fingerflex-re-implemented) · 10. [Test-set looks](#10-every-look-at-the-test-set) ·
11. [Limitations](#11-limitations) · 12. [Commands](#12-commands) · 13. [References](#13-references)

## 1. Data

BCI Competition IV, data set 4 (Schalk et al., 2007; [description](https://bbci.de/competition/iv/desc_4.pdf)): three
epilepsy patients with subdural grids of 62, 48 and 64 electrodes. ECoG at 1 kHz, band-passed 0.15-200 Hz; finger flexion
from a data glove at 25 Hz, supplied at 1 kHz. A finger is cued for 2 s, followed by 2 s of rest, 30 cues per finger.
Kubánek et al. (2009) had shown that the flexion of single fingers can be decoded from ECoG.

* **Split, fixed by the competition:** the first 400 s for training, the last 200 s for testing.
* **Metric, fixed by the competition:** Pearson r between predicted and recorded flexion at 1 kHz, averaged over thumb,
  index, middle and little finger and over patients. The ring finger is left out because it moves with its neighbours.
* **Competition results:** Liang and Bougrain 0.46, Flamary and Rakotomamonjy 0.42, then 0.27, 0.10 and 0.05.

The description gives a 37 ms lag between glove and amplifier without its direction. The live pipeline shifts neither
stream; each decoder learns the lag from the training data.

## 2. Protocol

**Replay.** "Live" means pseudo-online: recorded data are replayed as a live system would receive them, with one output
every 40 ms from samples up to that moment only. Tests change future samples and check that no earlier output moves
(`tests/test_features.py`, `tests/test_models.py`). Outputs are held between steps when scored at 1 kHz.

**Model selection.** The training segment is split in time: 1 s discarded, 80 % to fit, the last
20 % (80 s) to validate. Every setting is chosen on the validation block, the model is refitted on the whole training
segment, and the test segment is used to score it. A random split would leak information between neighbouring samples.

**Features** (all approaches except 14), per electrode, every 40 ms over the last 100 ms:

* median re-reference across electrodes, so that one bad electrode cannot shift the reference;
* causal notch filters at 60, 120 and 180 Hz;
* the local motor potential (mean signal) and log power in 8-12, 18-24, 75-115, 125-159 and 159-175 Hz; the high-gamma
  bands avoid the 120 and 180 Hz harmonics;
* z-scoring with training statistics. An electrode with any feature beyond ±6 training SDs is set to its training mean for
  that step.

**Training.** Random windows of 256 steps (about 10 s, the first 50 excluded from the loss), AdamW, mean squared error,
early stopping on validation (patience 10, at most 60 epochs). The refit uses the chosen number of epochs.

**Seeds.** Networks are trained with three seeds and scored one by one; tables give the mean and SD over seeds. Outputs
are never averaged. Figures and videos show seed 0, fixed in advance.

**Output smoothing.** A causal exponential smoother (0 to 320 ms) is chosen on validation; most networks chose none.

**Streaming.** `OnlineDecoder` runs the same steps chunk by chunk. Its output equals the batch prediction
(`tests/test_online.py`), and one step takes 0.7-0.9 ms on one CPU thread through ONNX Runtime.

**Videos.** Decoder outputs are drawn unsmoothed. Each trace is drawn relative to its own slowly drifting resting level
(trailing window for decoders, centred for the glove); scores use the raw traces. The hand is a kinematic model driven by
the five flexion values, not by measured joint angles.

## 3. Approaches

| # | Approach | What it is |
|---|---|---|
| 1 | Liang and Bougrain, live | The 2008 winner made causal: power in 1-60, 60-100 and 100-200 Hz, 1 s of memory, per-finger least squares, greedy selection of at most 10 electrode-band pairs. |
| 2 | Flamary and Rakotomamonjy, live | Second place made causal: a classifier of the moving finger switches between ridge models. The paper's autoregressive features gave chance-level states once causal, so band power replaces them. |
| 3 | Wiener filter | Ridge regression on the current and previous features; history (10-25 steps) and penalty chosen on validation. |
| 4 | Kalman filter | State: finger positions and velocities. Observations: principal components of the features (Wu et al., 2006). |
| 5 | LSTM | 256 units, input dropout 0.4, augmentation with random per-electrode offsets and noise. |
| 5b | LSTM on selected electrodes | Approach 5 on the k electrodes most correlated with movement in the training data; k chosen per patient (section 5). |
| 6 | S4D | Diagonal state-space model (Gu et al., 2022), trained as a convolution and run as a recurrence. |
| 7 | Mamba | Selective state-space model (Gu and Dao, 2023) in plain PyTorch. |
| 8 | Neural ODE | dh/dt = -h/tau + tanh(W[h, u]), one Runge-Kutta step per 40 ms. |
| 8b | Causal TCN | Dilated causal convolutions (Bai et al., 2018), 2.5 s receptive field. |
| 9, 9b | LFP-gated decoder | A gate reads the slow features (local motor potential, mu, beta) and weights six experts that read high gamma through leaky integrators. 9b: the gate sees every band. |
| 10 | Transient-gated decoder | As 9, with onset and offset transients of high gamma in the gate, after Dekleva et al. (2021). |
| 11, 11b | Pretrained LSTM | A recurrent core shared by the three patients, pretrained contrastively (11) or with labels (11b), then fine-tuned per patient. |
| 12, 13 | Manifold-gated decoder | A gate follows an 8-dimensional manifold of the features and weights six read-outs of a 128-unit LSTM. The manifold is PCA (12) or learned contrastively with finger kinematics, as in CEBRA (13; Schneider et al., 2023). |
| 14 | FingerFlex, causal | Section 9, with causal filters, left-padded convolutions and no ECoG-to-glove shift. |
| 15 | POSSM-style decoder | One token per electrode, cross-attention to four latents, a GRU (after Ryoo et al., 2025). It did not learn (validation 0.13, test 0.09), and two validation-only variants did not help. POSSM itself is pretrained on many sessions. |

## 4. Uncertainty and error analysis

The SD over seeds measures training randomness only. To measure test-data uncertainty, the 50 four-second blocks of each
patient's test segment are resampled 2,000 times, with the same blocks for every approach (seed-0 models,
`scripts/posthoc.py`).

![Differences between approaches with 95 % intervals](results/figures/uncertainty.png)

Approach 5b with seed 0 scores 0.541, with an interval of 0.507 to 0.571.

**Lag.** Its output is about 70 ms late. Shifted back by that delay it would score about 0.58.

![Test r when the decoded trace is shifted in time](results/figures/lag.png)

**Timing and shape.** r is 0.62 for the traces averaged over 1 s and 0.43 within movements, so the decoder is better at
when a finger moves than at how.

**Which finger.** A decoded finger correlates with the other recorded fingers about as much as the recorded fingers
correlate with each other.

![Correlation between fingers, recorded and decoded](results/figures/fingers_sub3.png)

**Artefact rule.** It masked an electrode in 0.5 %, 1.8 % and 8.5 % of the test steps of patients 1, 2 and 3.

## 5. Electrode selection

Electrodes are ranked on training rows by the largest absolute correlation between any of their features and any finger.
Validation r, mean of three seeds:

| Electrodes kept | S1 | S2 | S3 | Mean |
|---|---|---|---|---|
| all (approach 5) | 0.542 | 0.428 | 0.731 | 0.567 |
| 48 | 0.569 | 0.406 | 0.765 | 0.580 |
| 32 | **0.624** | 0.462 | **0.767** | 0.618 |
| 24 | 0.589 | 0.550 | 0.728 | 0.622 |
| 16 | 0.598 | 0.542 | 0.725 | 0.622 |
| 8 | 0.544 | **0.693** | 0.755 | 0.664 |
| 4 | 0.588 | 0.586 | 0.732 | 0.635 |

The counts used are 32, 8 and 32. Taking the best of seven counts per patient flatters the validation score: 0.68 there,
0.55 on the test segment. The other settings tried on validation (network size, learning rate, augmentation, window
length and others) are in the [tables](results/report_tables.md#settings-compared-on-validation). Weight averaging, a
correlation loss, a cosine schedule, time warping and online re-normalisation were rejected and removed from the code;
[v0.1.0](https://github.com/AndreeaLuizaMarin/ecog-finger-decoding/tree/v0.1.0) still has them.

## 6. Offline versus live

**Published methods.** Their scores are offline scores. Competitors received the whole test recording. The winner's
features reach 40 ms into the future, the second place uses positive time shifts and centred filters, and FingerFlex uses
zero-phase filters and symmetric 2.56 s windows. Its [notebooks](https://github.com/Irautak/FingerFlex) also pass the test
recording as the validation set and keep the checkpoint that scores best on it.

**Replicas** (`src/ecogdecode/offline.py`; each point a paper leaves open is listed in the docstrings):

| Method | S1 | S2 | S3 | Mean | Published |
|---|---|---|---|---|---|
| Liang and Bougrain, offline | 0.443 | 0.313 | 0.594 | 0.450 | 0.46 |
| The same filters, forward only | 0.299 | 0.211 | 0.430 | 0.313 | |
| Flamary and Rakotomamonjy, offline | 0.407 | 0.275 | 0.315 | 0.333 | 0.42 |
| FingerFlex, epoch chosen on test (seed 0) | 0.676 | 0.549 | 0.656 | 0.627 | 0.67 |
| FingerFlex, epoch chosen on validation (seed 0) | 0.646 | 0.540 | 0.603 | 0.596 | |

* The winner replicates. Its long filters delay the signal by 0.5-1.65 s when run forward only, so a live version needs
  different filters (approach 1).
* The second place does not replicate. It depends on hand-segmented labels and parameters the paper does not report. On
  patient 3 it is also hurt by electrode 49, which carries an artefact in the test segment; without it (post hoc) the
  score rises from 0.315 to 0.523.

**What single liberties are worth** on the test segment, with everything else fixed:

| Liberty | Model | Gain in r |
|---|---|---|
| Zero-phase, centred features | Wiener filter | +0.014 |
| The same, with 400 ms of future lags | Wiener filter | +0.046 |
| Interpolating between outputs | 5b | +0.019 |
| The same, with a centred 60 ms smoother | 5b | +0.029 |
| Choosing the stopping epoch on the test set (scored at 25 Hz) | 5b | +0.042 |

**The reverse comparison** gives approach 5b every liberty: centred features, a bidirectional LSTM over the whole
recording, centred smoothing and interpolation. It scores 0.617 ± 0.014 offline against 0.554 ± 0.010 live.

None of these analyses changed a live decoder or a reported live score.

## 7. Why the Kalman filter scores low here

A Kalman filter assumes that the state evolves linearly and that the features are a linear function of the state. High
gamma rises when a finger moves in either direction and falls when it stops, so it does not follow position. Fingers also
rest most of the time and move in bursts, which linear dynamics smooth and delay.

On validation, more principal components helped but stayed below the Wiener filter (0.349 against 0.424). Stacking past
features (0.346) and a discriminative Kalman filter (Burkhart et al., 2020) on top of the Wiener filter (0.328) did not
help. No variant was adopted, so none was scored on the test segment (`scripts/kalman_study.py`).

## 8. Robustness and calibration data

These are post-hoc analyses on the test segment; nothing was fed back into a decoder.

**Losing electrodes** for the whole test segment (`scripts/electrode_loss.py`). Silencing the most informative electrode
costs approach 5b 0.14 (0.544 to 0.402), more than silencing 16 random ones (0.445). Trained with electrode dropout it
keeps 0.449 without that electrode. Dropout lowered the validation score, so it is not in the headline decoder, but it
would be the better default for an implant.

![Test r as electrodes are lost](results/figures/electrode_loss.png)

**Minutes of training data** before the test segment (`scripts/calibration.py`; mean ± SD over seeds):

| Decoder | 1 min | 2 min | 4 min | 6.5 min |
|---|---|---|---|---|
| LSTM | 0.290 ± 0.009 | 0.309 ± 0.030 | 0.412 ± 0.013 | 0.493 ± 0.018 |
| LSTM pretrained on the other two patients | 0.216 ± 0.023 | 0.281 ± 0.019 | 0.371 ± 0.010 | 0.444 ± 0.009 |
| 5b | 0.345 ± 0.016 | 0.409 ± 0.017 | 0.504 ± 0.024 | 0.546 ± 0.014 |
| Wiener filter | 0.276 | 0.311 | 0.371 | 0.415 |

No decoder has levelled off at 6.5 minutes. Pretraining on two other patients with different grids lowers the score at
every amount of data.

## 9. FingerFlex, re-implemented

`src/ecogdecode/fingerflex.py` follows the paper (Lomtev et al., 2023) and its notebooks; they carry no licence, so no code
was copied. Zero-phase 40-300 Hz filter, notches at 50 Hz harmonics (kept as published, although the recordings are from
the USA), 40 Morlet wavelets, robust scaling, a 200 ms shift between ECoG and glove, and the published encoder-decoder
trained for 20 epochs.

Deviations: fixed seeds; dropout switched off at test time; runs that choose an epoch stop after 5 without improvement.
Offline, one seed was run (four to six hours per run). It scores 0.627 with the published procedure, against 0.67
reported.

## 10. Every look at the test set

The test labels were read in several rounds. Choices within a round were made on validation data, but repeated looks at
one test set can still make the final numbers slightly optimistic.

1. **First benchmark.** Patient 3 collapsed because of the artefact on electrode 49. The median reference and the ±6 SD
   rule were added after seeing this; the threshold was set once.
2. **Second benchmark**, with refitting on the whole training segment, seed averaging and an ensemble (both later dropped).
3. **Competition entries** made live, and every approach rerun.
4. **One model per number.** Averaging was dropped, 22 configurations were compared on validation, and all 16 approaches
   were scored once.
5. **Approach 5b**, chosen on validation, was scored once. Approaches 5 and 5b were then scored with one electrode
   silenced (post hoc).
6. **Offline replicas.** The second-place replica was revised after its first test score (0.22) to tune its classifier as
   the paper describes; the revised version scores 0.33, so that number is not untouched. The winner's replica was not
   changed.
7. **Approaches 14 and 15**, each fixed before it was scored, and the post-hoc analyses of sections 4, 6 and 8.

Since step 7, every script that reads the test labels adds a line to
[results/test_looks.jsonl](results/test_looks.jsonl) with its purpose and commit. Those commits predate publication, when
the history was rewritten without changing code, data or results; [results/commit_map.txt](results/commit_map.txt) maps
them to the published ones.

## 11. Limitations

* Three patients with 6.5 minutes of training data each. Differences of a few hundredths are within seed variability.
* Open loop: no patient saw the decoder's output.
* Validation scores are optimistic, because the epoch, the smoother and the electrode count are all chosen on the same 80 s.
* The bootstrap intervals describe fixed seed-0 models. They do not cover the choice of approach across rounds.
* The replicas depend on details their papers leave open.
* Electrode positions are not in the data set, so electrode maps are by index.
* Retraining on another machine changes the networks slightly: approach 5b scores 0.546 ± 0.014 on a Windows laptop and
  0.554 ± 0.010 on the Linux machine that produced the headline. The Wiener filter reproduces exactly.

## 12. Commands

| Task | Command | Time |
|---|---|---|
| Tests, no download needed | `pytest` | about 10 min |
| Benchmark | `python scripts/run_benchmark.py --data-dir data --streaming` | about 5 h on one core, plus 25 h for FingerFlex on four threads |
| Validation study | `python scripts/explore_validation.py --data-dir data --seeds 0 1 2` | hours |
| Kalman filter variants | `python scripts/kalman_study.py --data-dir data` | minutes |
| Offline replicas | `python scripts/offline_study.py --data-dir data` | hours |
| Offline version of 5b | `python scripts/offline_lstm.py --data-dir data` | hours |
| Error analysis | `python scripts/posthoc.py --data-dir data` | minutes |
| Electrode loss | `python scripts/electrode_loss.py --data-dir data` | about 30 min |
| Training data | `python scripts/calibration.py --data-dir data --subject S --seed N`, then `--merge` | about 40 min each |
| Tables | `python scripts/summarise.py` | seconds |
| Figures | `python scripts/make_figures.py --data-dir data` | about a minute |
| Videos (need `ffmpeg`) | `python scripts/make_video.py --data-dir data`, or with `--offline` | minutes each |

Slow scripts can be split over processes; their docstrings show how. Use at most about six PyTorch threads per process;
on hybrid CPUs one thread per logical core is several times slower.

## 13. References

* Bai S, Kolter JZ, Koltun V (2018). An empirical evaluation of generic convolutional and recurrent networks for sequence modeling. arXiv:1803.01271.
* Burkhart MC, Brandman DM, Franco B, Hochberg LR, Harrison MT (2020). The discriminative Kalman filter for Bayesian filtering with nonlinear and nongaussian observation models. *Neural Comput* 32:969–1017.
* Dekleva BM, Weiss JM, Boninger ML, Collinger JL (2021). Generalizable cursor click decoding using grasp-related neural transients. *J Neural Eng* 18:0460e9.
* Flamary R, Rakotomamonjy A (2012). Decoding finger movements from ECoG signals using switching linear models. *Front Neurosci* 6:29.
* Gu A, Dao T (2023). Mamba: linear-time sequence modeling with selective state spaces. arXiv:2312.00752.
* Gu A, Gupta A, Goel K, Ré C (2022). On the parameterization and initialization of diagonal state space models. *NeurIPS*.
* Kubánek J, Miller KJ, Ojemann JG, Wolpaw JR, Schalk G (2009). Decoding flexion of individual fingers using electrocorticographic signals in humans. *J Neural Eng* 6:066001.
* Liang N, Bougrain L (2012). Decoding finger flexion from band-specific ECoG signals in humans. *Front Neurosci* 6:91.
* Lomtev V, Kovalev A, Timchenko A (2023). FingerFlex: inferring finger trajectories from ECoG signals. arXiv:2211.01960.
* Ryoo AH, Krishna NH, Mao X, Azabou M, Dyer EL, Perich MG, Lajoie G (2025). Generalizable, real-time neural decoding with hybrid state-space models. *NeurIPS*. arXiv:2506.05320.
* Schalk G, et al. (2007). Decoding two-dimensional movement trajectories using electrocorticographic signals in humans. *J Neural Eng* 4:264–275.
* Schneider S, Lee JH, Mathis MW (2023). Learnable latent embeddings for joint behavioural and neural analysis. *Nature* 617:360–368.
* Wu W, Gao Y, Bienenstock E, Donoghue JP, Black MJ (2006). Bayesian population decoding of motor cortical activity using a Kalman filter. *Neural Comput* 18:80–118.
