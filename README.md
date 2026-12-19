# VAE Anomaly Detection on Hourly Electricity Consumption
 
An anomaly detector for a time series, built with a variational autoencoder (VAE) in PyTorch. It uses a dense VAE over sliding windows, scored by reconstruction probability.
 
## How it works
 
1. **Data:** one client's hourly electricity consumption from the Hugging Face dataset, streamed with `datasets`.
2. **Split:** the first 80% of the series is used for training and validation, and the last 20% is held out for testing.
3. **Cleaning the training data:** a median weekly profile (168 hourly slots) is subtracted from the series, and points whose residual falls outside 1.5×IQR are flagged. Any 48-hour window containing a flagged point is dropped from training.
4. **Model:** windows are standardized with the mean and standard deviation of the clean training windows. The model is an MLP VAE. The encoder maps a 48-hour window to an 8-dimensional latent distribution, and the decoder predicts a mean and variance for every hour. It is trained for 100 epochs with Adam; validation loss levels off from about epoch 70.
5. **Scoring:** the anomaly score is the negative log-likelihood of a window under the decoder, averaged over 20 latent samples (reconstruction probability). Higher means more anomalous.
6. **Evaluation:** test windows are labeled with the same weekly-residual IQR rule, using statistics computed on the training data only. The detection threshold is the 99th percentile of clean validation scores, never tuned on the test set.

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

The VAE still slightly trails this linear Gaussian model. On this series and these labels, its nonlinear latent model does not yet earn its extra complexity. A fairer test would use labels that don't come from the residual rule, such as injected synthetic anomalies.

## Limitations

- The test labels come from the same weekly-residual IQR rule used to clean the training data, so these metrics measure how closely the VAE agrees with that rule, not how well it detects real faults.
- Results are from a single client's series (the first in the dataset) and a single train/test split.
- Each flagged hour marks every 48-hour window containing it as anomalous, so the window-level labels are strongly correlated.