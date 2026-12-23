# Causal decoding of individual finger movements from human ECoG

[![tests](https://github.com/AndreeaLuizaMarin/ecog-finger-decoding/actions/workflows/tests.yml/badge.svg)](https://github.com/AndreeaLuizaMarin/ecog-finger-decoding/actions/workflows/tests.yml)

How well can five-finger flexion be decoded from the brain's surface when the decoder may only use the past, as an implant
must? This repository compares 19 decoders under one live protocol, on the three patients of
[BCI Competition IV, data set 4](https://www.bbci.de/competition/iv/), and measures what running live costs the published
offline methods.

![The same movements decoded live and offline](results/figures/lstm_live_vs_offline_sub3.gif)

*Test data from patient 3, in real time. Left: data glove. Middle: the best live decoder (r = 0.64). Right: the same LSTM
allowed to see the whole recording (r = 0.71). Raw output every 40 ms. Full test segment:
[live and offline](https://github.com/AndreeaLuizaMarin/ecog-finger-decoding/releases/download/v0.1.0/lstm_live_vs_offline_sub3.mp4),
[live with brain activity](https://github.com/AndreeaLuizaMarin/ecog-finger-decoding/releases/download/v0.1.0/hand_live_sub3.mp4),
[live and the 2008 winner](https://github.com/AndreeaLuizaMarin/ecog-finger-decoding/releases/download/v0.1.0/live_vs_offline_sub3.mp4).*

## Results

| Method | Offline | Live | Cost of running live |
|---|---|---|---|
| **LSTM on selected electrodes** (this project) | 0.62 ± 0.01 | **0.55 ± 0.01** | -0.06 |
| FingerFlex (Lomtev et al., 2023; 0.67 reported) | 0.60 | 0.39 ± 0.01 | -0.20 |
| Liang and Bougrain, 2008 competition winner (0.46 awarded) | 0.45 | 0.36 | -0.09 |

*Test r: Pearson correlation with the recorded flexion, mean of three patients; ± SD over three training seeds.*

1. Selecting electrodes helped most. Keeping only those most related to movement raises the LSTM from 0.49 to 0.55
   (+0.06, 95 % interval +0.03 to +0.09). Patients 1 and 2 gain 0.09 each, patient 3 only 0.01. With all electrodes, the
   LSTM, Mamba and a causal convolutional network cannot be told apart.
2. Offline scores do not carry over to live use. Both methods designed offline lose more than the LSTM when they have to
   be causal.
3. The published FingerFlex code selects its epoch on the test set. Retrained that way it scores 0.63; with the epoch
   chosen on validation data, 0.60.
4. The best live decoder is about 70 ms late, and it is better at when a finger moves (r = 0.62) than at the shape of the
   movement (r = 0.43).
5. It depends on a few electrodes: losing the most informative one costs 0.14.

![Test r of the 19 decoders](results/figures/approaches.png)

*The 19 decoders under the same protocol. Scores per patient, validation scores and every other table:
[results/report_tables.md](results/report_tables.md).*

![High gamma around every movement onset](results/figures/onsets_sub3.png)

*High-gamma power (75-115 Hz) on the electrode most related to each finger, one row per movement. It starts to rise
before the glove registers the movement.*

![Test r against minutes of training data](results/figures/calibration.png)

*No decoder has levelled off at 6.5 minutes of training data, and pretraining on the other two patients does not help.*

## Protocol

* The decoders are causal. Tests change future samples and check that no earlier output moves, for the features and for
  every network.
* Every setting is chosen on validation data, the last 80 s of the training segment. The model is then refitted on the
  whole training segment and scored on the test segment.
* Each number is the score of single models: three seeds are scored one by one, and their outputs are never averaged.
* The test set was consulted in several rounds while the project grew, which can make the final numbers slightly
  optimistic. [METHODS.md](METHODS.md#10-every-look-at-the-test-set) lists every round.

Limitations: three patients with 6.5 minutes of training data each, and recorded data replayed as if live, so no patient
saw the decoder's output. The gap between validation and test (0.68 against 0.55) partly reflects choosing the electrode
count on validation and may also reflect drift within the session. More in [METHODS.md](METHODS.md#11-limitations).

## Use it

```python
import numpy as np
from ecogdecode import OnlineDecoder
from ecogdecode.synthetic import make_synthetic_subject

data = make_synthetic_subject()  # or your own: raw ECoG (samples x electrodes) and flexion at 1 kHz
decoder = OnlineDecoder.fit(data.train_ecog, data.train_flex, approach="lstm", n_electrodes=5)

decoder.reset()
for chunk in np.split(data.test_ecog, len(data.test_ecog) // 40):  # 40 new samples = 40 ms
    flexion = decoder.step(chunk)  # five finger values, from past signal only
```

One step takes 0.7-0.9 ms on one CPU thread through ONNX Runtime (`decoder.use_onnx("decoder.onnx")`).

## Reproduce

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install -e ".[dev]"
pytest                                                    # synthetic data, no download needed

# put data set 4 and true_labels.zip from https://www.bbci.de/competition/iv/ into data/, then:
python scripts/run_benchmark.py --data-dir data --streaming    # about 5 h on one core, plus a day for FingerFlex
python scripts/summarise.py && python scripts/make_figures.py  # these two also run on the stored results, without data
```

| Path | Contents |
|---|---|
| `src/ecogdecode/` | features, decoders, training, streaming (`online.py`), offline replicas |
| `scripts/` | one script per experiment, listed in [METHODS.md](METHODS.md#12-commands) |
| `results/` | scores per patient and seed, and the figures |
| [METHODS.md](METHODS.md) | protocol, design choices, analyses and references |

## Data and citation

Data: BCI Competition IV, data set 4 (K. J. Miller and G. Schalk), not redistributed here. Using them requires citing
Schalk et al. (2007), *J Neural Eng* 4:264–275. To cite this repository, see [CITATION.cff](CITATION.cff). All
references are in [METHODS.md](METHODS.md#13-references).

Andreea Luiza Marin · MSc Neuroengineering (TUM) · MIT licence
