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

WINDOW = 48
PERIOD = 168
EPOCHS = 100
N_EVENTS = 10  # synthetic anomalies injected per type
SEEDS = [0, 1, 2, 3, 4]  # each seed sets VAE initialization, batch order, latent sampling and anomaly injection
METHODS = ["Mahalanobis", "VAE"]
COLS = ["precision", "recall", "F1", "ROC-AUC", "PR-AUC"]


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


# everything that doesn't depend on the seed: split, cleaning, IQR labels, windows, normalization
def prepare_data(series):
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

    return {
        "X_tr": normalize(X_tr), "X_val": normalize(X_val),
        "removed": normalize(torch.from_numpy(np.ascontiguousarray(training_windows[outlier_window], dtype=np.float32))),
        "X_test": normalize(torch.from_numpy(np.ascontiguousarray(test_windows, dtype=np.float32))),
        "y_test": y_test, "test_raw": test_raw, "std": float(std), "normalize": normalize,
    }


def train_vae(X_tr, X_val):
    loader = DataLoader(TensorDataset(X_tr), batch_size=256, shuffle=True)
    model = VAE(window=WINDOW)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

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

    model.eval()
    with torch.no_grad():
        val_loss = neg_elbo(X_val, *model(X_val)).item()
    print(f"  final epoch: train {total / n:.2f}  val {val_loss:.2f}")
    return model


# trains one VAE and runs both evaluations for a single seed
def run(seed, d, maha, maha_val):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = train_vae(d["X_tr"], d["X_val"])

    # sanity check that outliers have higher anomaly scores than non-outliers
    val_scores = anomaly_score(model, d["X_val"]).numpy()
    removed = anomaly_score(model, d["removed"]).numpy()
    print(f"  mean score: clean val {val_scores.mean():.1f}  removed {removed.mean():.1f}  "
          f"threshold {np.percentile(val_scores, 99):.2f}")

    # evaluation 1: test windows labeled by the weekly-residual IQR rule
    y_test = d["y_test"]
    iqr = {
        "Mahalanobis": evaluate(maha_val, maha.score(d["X_test"].numpy()), y_test),
        "VAE": evaluate(val_scores, anomaly_score(model, d["X_test"]).numpy(), y_test),
    }

    # evaluation 2: inject known anomalies of one type at a time into the test series
    # positives = windows touching an injected point; negatives = windows with no injected
    # and no natural (IQR-rule) anomaly; windows with only natural anomalies are left out
    synthetic = {}
    for kind in ANOMALY_TYPES:
        injected_raw, injected = inject_anomalies(d["test_raw"], kind, N_EVENTS, WINDOW, rng, d["std"])
        y_inj = sliding_window_view(injected, WINDOW).any(axis=1)
        keep = y_inj | ~y_test
        windows = np.ascontiguousarray(sliding_window_view(injected_raw, WINDOW)[keep], dtype=np.float32)
        X_inj = d["normalize"](torch.from_numpy(windows))
        y = y_inj[keep]
        synthetic[kind] = {
            "Mahalanobis": evaluate(maha_val, maha.score(X_inj.numpy()), y),
            "VAE": evaluate(val_scores, anomaly_score(model, X_inj).numpy(), y),
        }
    synthetic["mean over types"] = {
        m: {c: np.mean([synthetic[k][m][c] for k in ANOMALY_TYPES]) for c in COLS} for m in METHODS
    }
    return iqr, synthetic


# prints mean ± std across seeds for a list of {method: metrics} dicts
def print_table(per_seed):
    print(f"{'method':<14}" + "".join(f"{c:>16}" for c in COLS))
    for m in METHODS:
        cells = []
        for c in COLS:
            vals = [r[m][c] for r in per_seed]
            cells.append(f"{np.mean(vals):.3f} ± {np.std(vals):.3f}")
        print(f"{m:<14}" + "".join(f"{s:>16}" for s in cells))


def main():
    # import 1 client's hourly electricity consumption
    ds = load_dataset("LeoTungAnh/electricity_hourly", split="train", streaming=True)
    row = next(iter(ds))
    series = np.array(row["target"], dtype=np.float32)
    d = prepare_data(series)

    # baseline: Gaussian on the same clean training windows the VAE was trained on (no randomness)
    maha = MahalanobisBaseline().fit(d["X_tr"].numpy())
    maha_val = maha.score(d["X_val"].numpy())

    iqr_runs, synth_runs = [], []
    for seed in SEEDS:
        print(f"seed {seed}")
        iqr, synthetic = run(seed, d, maha, maha_val)
        iqr_runs.append(iqr)
        synth_runs.append(synthetic)

    print(f"\nResults: mean ± std over {len(SEEDS)} seeds")
    print("\n== IQR-rule labels ==")
    print_table(iqr_runs)
    print(f"(PR-AUC random baseline = positive rate {d['y_test'].mean():.3f}; "
          "Mahalanobis has no randomness here, so its std is 0)")

    print(f"\n== Synthetic anomalies ({N_EVENTS} events per type) ==")
    for kind in list(ANOMALY_TYPES) + ["mean over types"]:
        print(f"\n-- {kind}")
        print_table([s[kind] for s in synth_runs])


if __name__=="__main__":
    main()
