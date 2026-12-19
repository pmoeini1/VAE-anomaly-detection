from datasets import load_dataset
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from torch.utils.data import DataLoader, TensorDataset
from VAE import VAE
from loss_functions import neg_elbo
import torch
from anomaly_score import anomaly_score
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score
from baselines import MahalanobisBaseline
from synthetic import ANOMALY_TYPES, inject_anomalies


# threshold = 99th percentile of clean validation scores, then threshold-based and threshold-free metrics
def evaluate(val_scores, test_scores, y_test):
    thr = np.percentile(val_scores, 99)
    preds = test_scores > thr
    p, r, f1, _ = precision_recall_fscore_support(y_test, preds, average="binary", zero_division=0)
    return {
        "precision": p, "recall": r, "F1": f1,
        "ROC-AUC": roc_auc_score(y_test, test_scores),
        "PR-AUC": average_precision_score(y_test, test_scores),
    }


def main():
    torch.manual_seed(42)
    # import 1 client's hourly electricity consumption
    ds = load_dataset("LeoTungAnh/electricity_hourly", split="train", streaming=True)
    row = next(iter(ds))
    series = np.array(row["target"], dtype=np.float32)

    WINDOW = 48
    PERIOD = 168
    EPOCHS = 100
    N_EVENTS = 10  # synthetic anomalies injected per type

    # last 20% reserved for testing
    split = int(0.8 * len(series))
    train_raw, test_raw = series[:split].copy(), series[split:].copy()

    profile = np.array([np.median(train_raw[i::PERIOD]) for i in range(PERIOD)])
    # get difference between raw data point and median for that hour of the week
    residual = train_raw - profile[np.arange(len(train_raw)) % PERIOD]

    q1, q3 = np.percentile(residual, [25, 75])
    iqr = q3-q1
    outlier = (residual < q1 - 1.5 * iqr) | (residual > q3 + 1.5 * iqr)

    # get 48 hour sliding windows and remove outliers from training
    training_windows = sliding_window_view(train_raw, WINDOW)
    outlier_window = sliding_window_view(outlier, WINDOW).any(axis=1)
    x_train = training_windows[~outlier_window]

    test_slots = (np.arange(len(test_raw)) + split) % PERIOD
    test_residuals = test_raw - profile[test_slots]
    test_outliers = (test_residuals < q1 - 1.5*iqr) | (test_residuals > q3 + 1.5*iqr)
    test_windows = sliding_window_view(test_raw, WINDOW)
    y_test = sliding_window_view(test_outliers, WINDOW).any(axis=1)

    # split into training and validation sets
    X = torch.from_numpy(np.ascontiguousarray(x_train, dtype=np.float32))
    n_val = int(0.1*len(X))
    X_tr, X_val = X[:len(X) - n_val - WINDOW], X[len(X) - n_val:]

    # standardize every window with statistics from the clean training windows only
    mean, std = X_tr.mean(), X_tr.std()
    def normalize(x):
        return (x - mean) / std
    X_tr, X_val = normalize(X_tr), normalize(X_val)

    loader = DataLoader(TensorDataset(X_tr), batch_size=256, shuffle=True)
    model = VAE(window=WINDOW)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # training
    for epoch in range(EPOCHS):
        model.train()
        total, n = 0.0, 0
        # go over each minibatch
        for (xb,) in loader:
            # clear out old gradients
            opt.zero_grad()
            # forward pass + calculate loss
            loss = neg_elbo(xb, *model(xb))
            # backpropagate + step
            loss.backward()
            opt.step()

            total += loss.item() * len(xb)
            n += len(xb)
        train_loss = total / n

        model.eval()
        with torch.no_grad():
            val_loss = neg_elbo(X_val, *model(X_val)).item()
        print(f"epoch {epoch+1:02d}  train {train_loss:.2f}  val {val_loss:.2f}")

    # sanity check that outliers have higher anomaly scores than non-outliers
    removed = normalize(torch.from_numpy(np.ascontiguousarray(training_windows[outlier_window], dtype=np.float32)))
    clean = anomaly_score(model, X_val)
    removed = anomaly_score(model, removed)
    print("Clean val mean score: ", clean.mean().item())
    print("Removed window mean score: ", removed.mean().item())

    # get scores for test windows
    X_test = normalize(torch.from_numpy(np.ascontiguousarray(test_windows, dtype=np.float32)))
    test_scores = anomaly_score(model, X_test).numpy()

    val_scores = clean.numpy()
    print(f"VAE threshold (99th pct of clean val scores): {np.percentile(val_scores, 99):.2f}")

    # baseline: Gaussian on the same clean training windows the VAE was trained on
    maha = MahalanobisBaseline().fit(X_tr.numpy())
    maha_val = maha.score(X_val.numpy())

    cols = ["precision", "recall", "F1", "ROC-AUC", "PR-AUC"]
    def print_table(results):
        print(f"{'method':<14}" + "".join(f"{c:>11}" for c in cols))
        for name, m in results.items():
            print(f"{name:<14}" + "".join(f"{m[c]:>11.3f}" for c in cols))

    # evaluation 1: test windows labeled by the weekly-residual IQR rule
    print("\n== IQR-rule labels ==")
    if y_test.sum() == 0:
        print("no anomalous test windows, skipping metrics")
    else:
        print_table({
            "Mahalanobis": evaluate(maha_val, maha.score(X_test.numpy()), y_test),
            "VAE": evaluate(val_scores, test_scores, y_test),
        })
        print(f"(PR-AUC random baseline = positive rate {y_test.mean():.3f})")

    # evaluation 2: inject known anomalies of one type at a time into the test series
    # positives = windows touching an injected point; negatives = windows with no injected
    # and no natural (IQR-rule) anomaly; windows with only natural anomalies are left out
    print("\n== Synthetic anomalies ==")
    rng = np.random.default_rng(0)
    summary = {"Mahalanobis": [], "VAE": []}
    for kind in ANOMALY_TYPES:
        injected_raw, injected = inject_anomalies(test_raw, kind, N_EVENTS, WINDOW, rng, float(std))
        y_inj = sliding_window_view(injected, WINDOW).any(axis=1)
        keep = y_inj | ~y_test
        windows = np.ascontiguousarray(sliding_window_view(injected_raw, WINDOW)[keep], dtype=np.float32)
        X_inj = normalize(torch.from_numpy(windows))
        y = y_inj[keep]

        results = {
            "Mahalanobis": evaluate(maha_val, maha.score(X_inj.numpy()), y),
            "VAE": evaluate(val_scores, anomaly_score(model, X_inj).numpy(), y),
        }
        for name, m in results.items():
            summary[name].append(m)
        print(f"\n-- {kind}  ({N_EVENTS} events, positive rate {y.mean():.3f})")
        print_table(results)

    print("\n-- mean over anomaly types")
    print_table({name: {c: np.mean([m[c] for m in ms]) for c in cols} for name, ms in summary.items()})

if __name__=="__main__":
    main()