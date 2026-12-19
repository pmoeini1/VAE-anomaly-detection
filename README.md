# VAE Anomaly Detection on Hourly Electricity Consumption
 
An anomaly detector for a time series, built with a variational autoencoder (VAE) in PyTorch. It uses a dense VAE over sliding windows, scored by reconstruction probability.
 
## How it works
 
1. **Data:** one client's hourly electricity consumption from the Hugging Face dataset, streamed with `datasets`.
2. **Split:** the first 80% of the series is used for training and validation, and the last 20% is held out for testing.
3. **Cleaning the training data:** a median weekly profile (168 hourly slots) is subtracted from the series, and points whose residual falls outside 1.5×IQR are flagged. Any 48-hour window containing a flagged point is dropped from training.
4. **Model:** windows are standardized with the mean and standard deviation of the clean training windows. The model is an MLP VAE. The encoder maps a 48-hour window to an 8-dimensional latent distribution, and the decoder predicts a mean and variance for every hour. It is trained for 100 epochs with Adam; validation loss levels off from about epoch 70.
5. **Scoring:** the anomaly score is the negative log-likelihood of a window under the decoder, averaged over 20 latent samples (reconstruction probability). Higher means more anomalous.
6. **Evaluation:** test windows are labeled with the same weekly-residual IQR rule, using statistics computed on the training data only. The detection threshold is the 99th percentile of clean validation scores, never tuned on the test set. A second evaluation injects synthetic anomalies of known types into the test series (see below).

## Running it

`python main.py` trains and evaluates one VAE per seed in `SEEDS` (default 0–4). Each seed sets the VAE's initialization, batch order, latent sampling and the synthetic anomaly placement. All results below are mean ± standard deviation over those 5 seeds.

## Baseline

The baseline (`baselines.py`) is a single Gaussian fitted to the same clean training windows as the VAE, using a Ledoit-Wolf shrinkage covariance. Its score is the squared Mahalanobis distance, which is the Gaussian negative log-likelihood up to constants. It is thresholded the same way, at the 99th percentile of clean validation scores.

## Results on IQR-rule labels

| Method | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Mahalanobis | 0.986 | 0.824 | 0.898 | 0.935 | 0.948 |
| VAE | 0.942 ± 0.008 | 0.775 ± 0.009 | 0.850 ± 0.003 | 0.927 ± 0.001 | 0.931 ± 0.001 |

The positive rate in the test windows, which is the PR-AUC random baseline, is 0.387. Mahalanobis has no randomness on these labels, so it has no spread.

Anomaly score is the negative log-likelihood of a standardized window, so lower values mean the window looks normal. Across seeds, clean validation windows average 32–36, while windows removed from training average 1300–7200.

ROC-AUC and PR-AUC don't depend on a threshold: they measure how well the scores rank anomalous windows above normal ones across every possible threshold. A random scorer gets 0.5 ROC-AUC, and PR-AUC equal to the positive rate.

On the IQR-rule labels, the VAE slightly but consistently trails this linear Gaussian model. Those labels come from a residual rule that mostly flags large, isolated deviations, which a single Gaussian already catches well. The synthetic evaluation below tests a wider range of anomalies.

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

| Type | Method | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| spike | Mahalanobis | 0.810 ± 0.055 | 0.230 ± 0.075 | 0.354 ± 0.096 | 0.791 ± 0.037 | 0.485 ± 0.051 |
| | VAE | 0.681 ± 0.060 | 0.382 ± 0.045 | 0.488 ± 0.042 | 0.851 ± 0.029 | 0.613 ± 0.036 |
| dropout | Mahalanobis | 0.894 ± 0.021 | 0.387 ± 0.083 | 0.536 ± 0.086 | 0.848 ± 0.035 | 0.606 ± 0.078 |
| | VAE | 0.787 ± 0.043 | 0.618 ± 0.070 | 0.691 ± 0.055 | 0.915 ± 0.023 | 0.790 ± 0.044 |
| level_shift | Mahalanobis | 0.953 ± 0.025 | 0.428 ± 0.072 | 0.587 ± 0.074 | 0.894 ± 0.029 | 0.767 ± 0.057 |
| | VAE | 0.893 ± 0.021 | 0.739 ± 0.060 | 0.808 ± 0.042 | 0.959 ± 0.017 | 0.916 ± 0.028 |
| flatline | Mahalanobis | 0.897 ± 0.077 | 0.372 ± 0.150 | 0.511 ± 0.181 | 0.878 ± 0.019 | 0.692 ± 0.084 |
| | VAE | 0.875 ± 0.020 | 0.774 ± 0.058 | 0.820 ± 0.031 | 0.962 ± 0.007 | 0.914 ± 0.018 |
| time_shift | Mahalanobis | 0.946 ± 0.042 | 0.271 ± 0.039 | 0.418 ± 0.044 | 0.886 ± 0.015 | 0.706 ± 0.027 |
| | VAE | 0.894 ± 0.017 | 0.755 ± 0.043 | 0.818 ± 0.030 | 0.960 ± 0.007 | 0.916 ± 0.016 |
| noise | Mahalanobis | 0.912 ± 0.053 | 0.299 ± 0.073 | 0.446 ± 0.093 | 0.867 ± 0.033 | 0.663 ± 0.087 |
| | VAE | 0.866 ± 0.007 | 0.706 ± 0.063 | 0.776 ± 0.040 | 0.946 ± 0.018 | 0.881 ± 0.033 |
| **mean over types** | Mahalanobis | 0.902 ± 0.023 | 0.331 ± 0.042 | 0.476 ± 0.050 | 0.861 ± 0.007 | 0.653 ± 0.025 |
| | **VAE** | 0.833 ± 0.022 | **0.662 ± 0.026** | **0.733 ± 0.017** | **0.932 ± 0.007** | **0.838 ± 0.014** |

On anomalies the cleaning rule didn't define, the VAE beats Mahalanobis on every type for F1, ROC-AUC and PR-AUC. Averaged over types, the gaps (0.26 in F1, 0.07 in ROC-AUC, 0.19 in PR-AUC) are many times larger than the seed-to-seed spread. Spikes are the hardest type for both methods, and the closest contest. The largest gap is on `time_shift`, where the values stay in a normal range but the daily shape is wrong. This is the kind of contextual anomaly a nonlinear model of window shape should catch, and a single Gaussian struggles with it. Mahalanobis has higher precision but much lower recall at its threshold, so it misses most of the subtler events.

## Limitations

- The IQR-rule test labels come from the same rule used to clean the training data, so those metrics measure agreement with that rule, not real fault detection.
- The synthetic anomalies are hand-designed, and the results depend on the chosen types and magnitudes. They show the detector's sensitivity to these patterns, not performance on real faults.
- Results are from a single client's series (the first in the dataset) and a single train/test split. They are averaged over 5 seeds, which covers training and injection randomness but not variation between clients.
- Each flagged hour marks every 48-hour window containing it as anomalous, so the window-level labels are strongly correlated.