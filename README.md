# VAE Anomaly Detection on Hourly Electricity Consumption
 
An anomaly detector for a time series, built with a variational autoencoder (VAE) in PyTorch. It uses a dense VAE over sliding windows, scored by reconstruction probability.
 
## How it works
 
1. **Data:** one client's hourly electricity consumption from the Hugging Face dataset, streamed with `datasets`.
2. **Split:** the first 80% of the series is used for training and validation, and the last 20% is held out for testing.
3. **Cleaning the training data:** a median weekly profile (168 hourly slots) is subtracted from the series, and points whose residual falls outside 1.5×IQR are flagged. Any 48-hour window containing a flagged point is dropped from training.
4. **Model:** windows are standardized with the mean and standard deviation of the clean training windows. The model is an MLP VAE. The encoder maps a 48-hour window to an 8-dimensional latent distribution, and the decoder predicts a mean and variance for every hour. It is trained for 100 epochs with Adam; validation loss levels off from about epoch 70.
5. **Scoring:** the anomaly score is the negative log-likelihood of a window under the decoder, averaged over 20 latent samples (reconstruction probability). Higher means more anomalous.
6. **Evaluation:** test windows are labeled with the same weekly-residual IQR rule, using statistics computed on the training data only. The detection threshold is the 99th percentile of clean validation scores, never tuned on the test set. A second evaluation injects synthetic anomalies of known types into the test series (see below).

## Results

| Metric | Value |
|---|---|
| Mean anomaly score, clean validation windows | 34.5 |
| Mean anomaly score, windows removed from training | 1163.8 |
| Threshold (99th percentile of clean validation scores) | 76.77 |
| Precision | 0.926 |
| Recall | 0.785 |
| F1 | 0.850 |
| ROC-AUC | 0.927 |
| PR-AUC (average precision) | 0.931 |
| Positive rate in test windows (PR-AUC random baseline) | 0.387 |

Anomaly score is the negative log-likelihood of a standardized window, so lower values mean the window looks normal.

ROC-AUC and PR-AUC don't depend on a threshold: they measure how well the scores rank anomalous windows above normal ones across every possible threshold. A random scorer gets 0.5 ROC-AUC, and PR-AUC equal to the positive rate.

## Baseline comparison

The baseline (`baselines.py`) is a single Gaussian fitted to the same clean training windows as the VAE, using a Ledoit-Wolf shrinkage covariance. Its score is the squared Mahalanobis distance, which is the Gaussian negative log-likelihood up to constants. It is thresholded the same way, at the 99th percentile of clean validation scores.

| Method | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Mahalanobis | 0.986 | 0.824 | 0.898 | 0.935 | 0.948 |
| VAE | 0.926 | 0.785 | 0.850 | 0.927 | 0.931 |

On the IQR-rule labels, the VAE slightly trails this linear Gaussian model. Those labels come from a residual rule that mostly flags large, isolated deviations, which a single Gaussian already catches well. The synthetic evaluation below tests a wider range of anomalies.

## Synthetic anomaly evaluation

To get labels that don't come from the cleaning rule, `synthetic.py` injects known anomalies into the test series. Each type is tested separately: 10 events are placed at random, non-overlapping positions in a fresh copy of the test series. Magnitudes are scaled by σ, the standard deviation of the clean training windows.

| Type | Length | What it does |
|---|---|---|
| spike | 1–3 h | adds ±2–4σ |
| dropout | 2–12 h | sets consumption to zero |
| level_shift | 24–72 h | adds ±1–2σ |
| flatline | 12–48 h | holds the value from the first hour |
| time_shift | 24–48 h | replaces the segment with the series from 12 hours later (normal values at the wrong time of day) |
| noise | 12–48 h | adds Gaussian noise with standard deviation 0.5σ |

Windows that touch an injected point are positives. Windows with no injected point and no natural IQR-rule anomaly are negatives. Windows containing only natural anomalies are left out, so they don't count as false positives. Both methods keep their thresholds from clean validation data.

| Type | Mahalanobis F1 | VAE F1 | Mahalanobis ROC-AUC | VAE ROC-AUC | Mahalanobis PR-AUC | VAE PR-AUC | Positive rate |
|---|---|---|---|---|---|---|---|
| spike | 0.338 | 0.558 | 0.856 | 0.893 | 0.551 | 0.668 | 0.146 |
| dropout | 0.451 | 0.638 | 0.803 | 0.890 | 0.519 | 0.742 | 0.163 |
| level_shift | 0.648 | 0.859 | 0.921 | 0.979 | 0.816 | 0.952 | 0.257 |
| flatline | 0.666 | 0.847 | 0.889 | 0.965 | 0.749 | 0.931 | 0.218 |
| time_shift | 0.381 | 0.855 | 0.883 | 0.964 | 0.696 | 0.933 | 0.249 |
| noise | 0.500 | 0.830 | 0.891 | 0.972 | 0.732 | 0.932 | 0.243 |
| **mean** | **0.497** | **0.765** | **0.874** | **0.944** | **0.677** | **0.860** | |

On anomalies the cleaning rule didn't define, the VAE beats Mahalanobis on every type and every threshold-free metric. The largest gap is on `time_shift`, where the values stay in a normal range but the daily shape is wrong. This is the kind of contextual anomaly a nonlinear model of window shape should catch, and a single Gaussian struggles with it. Mahalanobis has higher precision but much lower recall at its threshold, so it misses most of the subtler events.

## Limitations

- The IQR-rule test labels come from the same rule used to clean the training data, so those metrics measure agreement with that rule, not real fault detection.
- The synthetic anomalies are hand-designed, and the results depend on the chosen types and magnitudes. They show the detector's sensitivity to these patterns, not performance on real faults.
- Results are from a single client's series (the first in the dataset), a single train/test split, a single training seed and a single injection seed.
- Each flagged hour marks every 48-hour window containing it as anomalous, so the window-level labels are strongly correlated.