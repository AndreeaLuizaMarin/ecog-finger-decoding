# Result tables

Written by `scripts/summarise.py` from the JSON files in this folder. Scores are Pearson r averaged over the four scored fingers; S1 to S3 are the patients, and ± is the SD over three training seeds.

## Benchmark

| Approach | Validation r | S1 | S2 | S3 | Test r | One live step (ms) |
|---|---|---|---|---|---|---|
| 5b LSTM, selected electrodes | 0.680 | 0.519 | 0.485 | 0.659 | 0.554 ± 0.010 |  |
| 5 LSTM, all electrodes | 0.566 | 0.431 | 0.398 | 0.651 | 0.493 ± 0.020 | 0.86 |
| 13 Manifold-gated decoder, CEBRA-style | 0.534 | 0.448 | 0.383 | 0.613 | 0.481 ± 0.014 |  |
| 11b Multi-patient pretraining, fine-tuned LSTM | 0.489 | 0.434 | 0.378 | 0.625 | 0.479 ± 0.006 |  |
| 12 Manifold-gated decoder, PCA | 0.556 | 0.448 | 0.368 | 0.616 | 0.477 ± 0.016 |  |
| 11 Contrastive pretraining, fine-tuned LSTM | 0.461 | 0.437 | 0.352 | 0.612 | 0.467 ± 0.006 |  |
| 8b Causal temporal convolutional network | 0.471 | 0.432 | 0.330 | 0.630 | 0.464 ± 0.018 |  |
| 7 Mamba | 0.442 | 0.469 | 0.284 | 0.614 | 0.456 ± 0.010 |  |
| 10 Transient-gated decoder | 0.477 | 0.495 | 0.297 | 0.564 | 0.452 ± 0.009 |  |
| 9b LFP-gated decoder, gate sees all bands | 0.425 | 0.454 | 0.273 | 0.582 | 0.436 ± 0.010 |  |
| 9 LFP-gated decoder | 0.435 | 0.435 | 0.282 | 0.582 | 0.433 ± 0.011 | 0.75 |
| 2 Flamary and Rakotomamonjy, second place | 0.451 | 0.475 | 0.261 | 0.539 | 0.425 |  |
| 3 Wiener filter | 0.424 | 0.418 | 0.296 | 0.532 | 0.415 |  |
| 6 S4D state-space model | 0.397 | 0.342 | 0.303 | 0.574 | 0.406 ± 0.013 | 0.87 |
| 14 FingerFlex, made causal | 0.484 | 0.362 | 0.315 | 0.506 | 0.394 ± 0.012 |  |
| 4 Kalman filter | 0.368 | 0.419 | 0.199 | 0.502 | 0.373 |  |
| 1 Liang and Bougrain, 2008 winner | 0.485 | 0.464 | 0.278 | 0.347 | 0.363 |  |
| 8 Neural ODE | 0.341 | 0.182 | 0.120 | 0.489 | 0.264 ± 0.014 |  |
| 15 POSSM-style decoder | 0.127 | 0.029 | 0.078 | 0.177 | 0.095 ± 0.004 |  |

## Uncertainty, lag and shape

| Approach | Test r (seed 0) | 95 % interval | Lag (ms) | r of 1 s averages | r within movements |
|---|---|---|---|---|---|
| 5b LSTM, selected electrodes | 0.541 | 0.507 to 0.571 | 77 | 0.622 | 0.435 |
| 12 Manifold-gated decoder, PCA | 0.500 | 0.461 to 0.535 | 77 | 0.570 | 0.405 |
| 13 Manifold-gated decoder, CEBRA-style | 0.490 | 0.452 to 0.525 | 67 | 0.547 | 0.405 |
| 5 LSTM, all electrodes | 0.479 | 0.446 to 0.509 | 77 | 0.544 | 0.405 |
| 8b Causal temporal convolutional network | 0.476 | 0.445 to 0.502 | 103 | 0.545 | 0.346 |
| 11 Contrastive pretraining, fine-tuned LSTM | 0.476 | 0.439 to 0.507 | 63 | 0.528 | 0.396 |
| 11b Multi-patient pretraining, fine-tuned LSTM | 0.473 | 0.432 to 0.508 | 63 | 0.534 | 0.384 |
| 10 Transient-gated decoder | 0.458 | 0.428 to 0.486 | 83 | 0.542 | 0.381 |
| 7 Mamba | 0.456 | 0.424 to 0.480 | 133 | 0.551 | 0.336 |
| 9 LFP-gated decoder | 0.447 | 0.419 to 0.470 | 117 | 0.527 | 0.361 |
| 9b LFP-gated decoder, gate sees all bands | 0.429 | 0.399 to 0.451 | 133 | 0.513 | 0.326 |
| 2 Flamary and Rakotomamonjy, second place | 0.425 | 0.394 to 0.449 | 173 | 0.544 | 0.272 |
| 3 Wiener filter | 0.415 | 0.392 to 0.434 | 90 | 0.494 | 0.377 |
| 6 S4D state-space model | 0.415 | 0.387 to 0.442 | 83 | 0.499 | 0.335 |
| 14 FingerFlex, made causal | 0.404 | 0.367 to 0.438 | 80 | 0.459 | 0.307 |
| 4 Kalman filter | 0.373 | 0.348 to 0.395 | 93 | 0.449 | 0.298 |
| 1 Liang and Bougrain, 2008 winner | 0.363 | 0.337 to 0.449 | 93 | 0.446 | 0.335 |
| 8 Neural ODE | 0.279 | 0.253 to 0.304 | 180 | 0.329 | 0.203 |
| 15 POSSM-style decoder | 0.090 | 0.058 to 0.123 | 243 | 0.120 | 0.102 |

## Differences between approaches (seed 0)

| A | B | A minus B | 95 % interval |
|---|---|---|---|
| 5b LSTM, selected electrodes | 5 LSTM, all electrodes | +0.062 | +0.029 to +0.094 |
| 5b LSTM, selected electrodes | 14 FingerFlex, made causal | +0.137 | +0.091 to +0.183 |
| 5b LSTM, selected electrodes | 15 POSSM-style decoder | +0.450 | +0.406 to +0.491 |
| 5 LSTM, all electrodes | 7 Mamba | +0.023 | -0.007 to +0.060 |
| 5 LSTM, all electrodes | 8b Causal temporal convolutional network | +0.003 | -0.027 to +0.035 |
| 5 LSTM, all electrodes | 6 S4D state-space model | +0.063 | +0.029 to +0.101 |
| 5 LSTM, all electrodes | 3 Wiener filter | +0.063 | +0.038 to +0.092 |
| 5 LSTM, all electrodes | 15 POSSM-style decoder | +0.388 | +0.345 to +0.430 |
| 3 Wiener filter | 1 Liang and Bougrain, 2008 winner | +0.052 | -0.038 to +0.069 |
| 3 Wiener filter | 4 Kalman filter | +0.042 | +0.027 to +0.056 |

## Artefact rule in the test segment

| Patient | Steps with a masked electrode | Electrode-steps masked | Electrodes ever masked |
|---|---|---|---|
| 1 | 0.46 % | 0.012 % | 21 |
| 2 | 1.76 % | 0.053 % | 19 |
| 3 | 8.50 % | 0.147 % | 22 |

## Settings compared on validation

Three seeds:

| Configuration | S1 | S2 | S3 | Mean |
|---|---|---|---|---|
| Approach 5 on 8 electrodes, time warping | 0.533 | 0.713 | 0.756 | 0.667 |
| Approach 5 on 8 electrodes | 0.544 | 0.693 | 0.755 | 0.664 |
| Approach 5 on 4 electrodes | 0.588 | 0.586 | 0.732 | 0.635 |
| Approach 5 on 24 electrodes | 0.589 | 0.550 | 0.728 | 0.622 |
| Approach 5 on 16 electrodes | 0.598 | 0.542 | 0.725 | 0.622 |
| Approach 5 on 32 electrodes | 0.624 | 0.462 | 0.767 | 0.618 |
| Approach 5 on 32 electrodes, time warping | 0.573 | 0.507 | 0.757 | 0.612 |
| Approach 5 on 16 electrodes, electrode dropout 0.1 | 0.562 | 0.536 | 0.708 | 0.602 |
| Approach 5 on 32 electrodes, electrode dropout 0.1 | 0.552 | 0.485 | 0.737 | 0.591 |
| Approach 5 on 48 electrodes | 0.569 | 0.406 | 0.765 | 0.580 |
| Approach 5, time warping (up to 20 %) | 0.552 | 0.433 | 0.749 | 0.578 |
| Approach 5, 256 windows per epoch | 0.568 | 0.400 | 0.749 | 0.572 |
| Approach 5, stronger augmentation (0.5) | 0.522 | 0.455 | 0.739 | 0.572 |
| LSTM, 256 units, dropout 0.4, augmentation (approach 5) | 0.542 | 0.428 | 0.731 | 0.567 |
| Approach 5, weight decay 0.1 | 0.557 | 0.393 | 0.742 | 0.564 |
| LSTM, 256 units, dropout 0.4 | 0.542 | 0.437 | 0.684 | 0.554 |
| Approach 5, learning rate 2e-3 | 0.530 | 0.382 | 0.751 | 0.554 |
| Approach 5, dropout 0.5 | 0.536 | 0.389 | 0.736 | 0.554 |
| Manifold-gated, PCA (approach 12) | 0.560 | 0.372 | 0.718 | 0.550 |
| LSTM, 256 units, dropout 0.4, online re-normalisation (180 s) | 0.554 | 0.380 | 0.714 | 0.549 |
| Approach 5, learning rate 5e-4 | 0.548 | 0.378 | 0.717 | 0.548 |
| LSTM, 384 units, dropout 0.4 | 0.552 | 0.346 | 0.735 | 0.544 |
| LSTM, 128 units, dropout 0.4, augmentation | 0.538 | 0.363 | 0.727 | 0.543 |
| Approach 5, cosine schedule over 40 epochs | 0.508 | 0.376 | 0.729 | 0.538 |
| Approach 5, batches of 32 | 0.540 | 0.352 | 0.718 | 0.537 |
| LSTM, 256 units, dropout 0.2 | 0.533 | 0.351 | 0.719 | 0.534 |
| Approach 5, six narrower high-gamma bands | 0.519 | 0.357 | 0.718 | 0.531 |
| Manifold-gated, CEBRA-style (approach 13) | 0.530 | 0.361 | 0.700 | 0.530 |
| LSTM, 256 units, dropout 0.4, 200 ms feature window | 0.535 | 0.363 | 0.684 | 0.528 |
| LSTM, 128 units, dropout 0.4 | 0.505 | 0.375 | 0.699 | 0.526 |
| Approach 5, training windows of 20 s | 0.487 | 0.336 | 0.738 | 0.520 |
| LSTM, 256 units, dropout 0.4, cosine schedule over 80 epochs | 0.490 | 0.382 | 0.686 | 0.519 |
| LSTM, 128 units, dropout 0.2 | 0.492 | 0.367 | 0.689 | 0.516 |
| LSTM, 128 units, dropout 0.2, weight averaging (0.99) | 0.473 | 0.374 | 0.693 | 0.513 |
| Manifold-gated, CEBRA-style, dropout 0.2, no augmentation | 0.485 | 0.341 | 0.669 | 0.498 |
| LSTM, two layers of 128 units, dropout 0.2 | 0.479 | 0.354 | 0.648 | 0.494 |
| Multi-patient pretraining (approach 11b) | 0.420 | 0.357 | 0.688 | 0.488 |
| Manifold-gated, PCA, dropout 0.2, no augmentation | 0.448 | 0.360 | 0.654 | 0.487 |
| Contrastive pretraining (approach 11) | 0.460 | 0.348 | 0.622 | 0.477 |
| Causal TCN (approach 8b) | 0.471 | 0.287 | 0.655 | 0.471 |
| LSTM, 64 units, dropout 0.2 | 0.434 | 0.282 | 0.664 | 0.460 |
| Manifold-gated, PCA, leaky-integrator experts | 0.411 | 0.231 | 0.576 | 0.406 |

One seed:

| Configuration | S1 | S2 | S3 | Mean |
|---|---|---|---|---|
| LSTM, 128 units, dropout 0.2 | 0.549 | 0.425 | 0.701 | 0.558 |
| LSTM, 128 units, dropout 0.2, correlation loss | 0.484 | 0.419 | 0.713 | 0.539 |
| LSTM, 128 units, dropout 0.2, electrode dropout 0.1 | 0.511 | 0.395 | 0.676 | 0.527 |
| LSTM, 128 units, dropout 0.2, correlation loss, electrode dropout 0.1 | 0.526 | 0.353 | 0.687 | 0.522 |
| LSTM, 128 units, dropout 0.2, correlation loss, electrode dropout 0.1, six narrower high-gamma bands | 0.492 | 0.291 | 0.644 | 0.476 |
| Manifold-gated, CEBRA-style, leaky-integrator experts, correlation loss, electrode dropout 0.1 | 0.424 | 0.229 | 0.590 | 0.414 |
| Manifold-gated, PCA, leaky-integrator experts, correlation loss, electrode dropout 0.1 | 0.426 | 0.250 | 0.564 | 0.413 |
| POSSM-style, electrode embeddings of scale 1, 8 latents | 0.086 | 0.127 | 0.180 | 0.131 |
| POSSM-style, electrode embeddings of scale 1 | 0.083 | 0.132 | 0.140 | 0.118 |

## Offline versus live

| Method | Offline | Live | Live minus offline |
|---|---|---|---|
| 5b LSTM, selected electrodes | 0.617 ± 0.014 | 0.554 ± 0.010 | -0.063 |
| 14 FingerFlex, made causal | 0.596 | 0.394 ± 0.012 | -0.202 |
| 1 Liang and Bougrain, 2008 winner | 0.450 | 0.363 | -0.087 |

## Offline replicas

| Replica | S1 | S2 | S3 | Mean |
|---|---|---|---|---|
| Liang and Bougrain, offline | 0.443 | 0.313 | 0.594 | 0.450 |
| The same with a bias term | 0.445 | 0.316 | 0.456 | 0.406 |
| The same filters, forward only | 0.299 | 0.211 | 0.430 | 0.313 |
| Flamary and Rakotomamonjy, offline | 0.407 | 0.275 | 0.315 | 0.333 |
| Liang and Bougrain, offline, without electrode 49 of patient 3 |  |  | 0.594 |  |
| Flamary and Rakotomamonjy, offline, without electrode 49 of patient 3 |  |  | 0.523 |  |

## FingerFlex, offline

| FingerFlex (seed 0) | S1 | S2 | S3 | Mean | Mean by the authors' own metric | Epochs |
|---|---|---|---|---|---|---|
| Epoch chosen on the test set, as published | 0.676 | 0.549 | 0.656 | 0.627 | 0.626 | 19, 5, 2 |
| Epoch chosen on validation | 0.646 | 0.540 | 0.603 | 0.596 | 0.593 | 11, 8, 8 |

## Wiener filter with offline features

| Condition | S1 | S2 | S3 | Mean |
|---|---|---|---|---|
| live: causal features, past lags | 0.396 | 0.282 | 0.531 | 0.403 |
| zero-phase centred features, past lags | 0.417 | 0.281 | 0.551 | 0.417 |
| zero-phase centred features, past and future lags | 0.467 | 0.307 | 0.572 | 0.449 |

## Interpolating and smoothing the output of approach 5b

| Output | S1 | S2 | S3 | Mean |
|---|---|---|---|---|
| live (as scored) | 0.511 | 0.473 | 0.638 | 0.541 |
| linear interpolation only (uses the next output) | 0.541 | 0.486 | 0.652 | 0.560 |
| centred Gaussian, sigma 40 ms, interpolated | 0.556 | 0.488 | 0.652 | 0.566 |
| centred Gaussian, sigma 60 ms, interpolated | 0.569 | 0.490 | 0.650 | 0.570 |
| centred Gaussian, sigma 120 ms, interpolated | 0.584 | 0.489 | 0.638 | 0.570 |

## Choosing the stopping epoch of approach 5b on the test set

| Patient | Seed | Epochs chosen on validation | Test r there | Best epoch on test | Test r there |
|---|---|---|---|---|---|
| 1 | 0 | 24 | 0.538 | 8 | 0.603 |
| 1 | 1 | 18 | 0.562 | 10 | 0.594 |
| 1 | 2 | 19 | 0.536 | 11 | 0.568 |
| 2 | 0 | 22 | 0.485 | 23 | 0.514 |
| 2 | 1 | 17 | 0.510 | 12 | 0.540 |
| 2 | 2 | 20 | 0.498 | 15 | 0.518 |
| 3 | 0 | 12 | 0.652 | 34 | 0.715 |
| 3 | 1 | 12 | 0.682 | 25 | 0.741 |
| 3 | 2 | 10 | 0.682 | 29 | 0.730 |
| mean |  |  | 0.572 |  | 0.614 |

## Kalman filter variants (validation)

| Decoder | S1 | S2 | S3 | Mean |
|---|---|---|---|---|
| Wiener filter | 0.423 | 0.281 | 0.567 | 0.424 |
| Kalman filter, 64 components | 0.332 | 0.223 | 0.492 | 0.349 |
| Kalman filter, 64 components, last 3 feature vectors | 0.322 | 0.232 | 0.485 | 0.346 |
| Kalman filter, 64 components, last 5 feature vectors | 0.314 | 0.224 | 0.467 | 0.335 |
| Discriminative Kalman filter on the Wiener filter | 0.382 | 0.155 | 0.446 | 0.328 |
| Kalman filter, 32 components | 0.298 | 0.243 | 0.412 | 0.318 |
| Kalman filter, 32 components, last 3 feature vectors | 0.274 | 0.238 | 0.416 | 0.309 |
| Kalman filter, 32 components, last 5 feature vectors | 0.222 | 0.211 | 0.421 | 0.285 |
| Kalman filter, 16 components | 0.216 | 0.179 | 0.393 | 0.263 |
| Kalman filter, 16 components, last 3 feature vectors | 0.152 | 0.146 | 0.310 | 0.203 |
| Kalman filter, 16 components, last 5 feature vectors | 0.163 | 0.124 | 0.261 | 0.182 |
| Kalman filter, 8 components | 0.091 | 0.152 | 0.198 | 0.147 |
| Kalman filter, 8 components, last 3 feature vectors | 0.076 | 0.150 | 0.198 | 0.141 |
| Kalman filter, 8 components, last 5 feature vectors | 0.062 | 0.134 | 0.182 | 0.126 |

## Losing electrodes (seed 0)

| Decoder | Intact | Best one lost | Best 2 lost | Best 4 lost | Best 8 lost | 4 random lost | 16 random lost |
|---|---|---|---|---|---|---|---|
| 5 LSTM, all electrodes | 0.483 | 0.378 | 0.351 | 0.181 | 0.095 | 0.452 | 0.398 |
| 5b LSTM, selected electrodes | 0.544 | 0.402 | 0.355 | 0.168 | 0.058 | 0.509 | 0.445 |
| 5b trained with electrode dropout | 0.544 | 0.449 | 0.404 | 0.211 | 0.101 | 0.517 | 0.469 |

## Minutes of training data

| Decoder | 1 min | 2 min | 4 min | 6.5 min (all) |
|---|---|---|---|---|
| 5 LSTM, all electrodes | 0.290 ± 0.009 | 0.309 ± 0.030 | 0.412 ± 0.013 | 0.493 ± 0.018 |
| LSTM pretrained on the other two patients | 0.216 ± 0.023 | 0.281 ± 0.019 | 0.371 ± 0.010 | 0.444 ± 0.009 |
| 5b LSTM, selected electrodes | 0.345 ± 0.016 | 0.409 ± 0.017 | 0.504 ± 0.024 | 0.546 ± 0.014 |
| 3 Wiener filter | 0.276 | 0.311 | 0.371 | 0.415 |
