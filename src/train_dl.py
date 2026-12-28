"""Day 3: deep learning model (1D CNN + bidirectional GRU) over windows of neighboring epochs.

Why: the classical models see each epoch through hand-made summaries. This model sees the raw
sequence of the surrounding ~10 minutes and can learn sleep's transition patterns itself,
which the dataset author names as a gap in the original work.

Run:  python -m src.train_dl                                    (+-10 epochs, ~10 min context)
      python -m src.train_dl --half-window 30 --name cnn_gru_w30  (+-30 epochs, ~30 min context)
"""
import argparse
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import cohen_kappa_score
from torch.utils.data import DataLoader, TensorDataset

from .config import CLASS_NAMES, N_FOLDS, PROCESSED_DIR, SEED
from .evaluate import save_results
from .features import add_features
from .utils import assign_folds

SEQ_COLS = ["log_act", "log_enmo", "log_diff", "hr_norm", "hr_std_norm", "night_frac"]
HALF_WINDOW = 10        # epochs each side -> 21 epochs = 10.5 minutes of context
BATCH_SIZE = 256
MAX_EPOCHS = 60
PATIENCE = 8
LR = 1e-3

torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class SleepNet(nn.Module):
    def __init__(self, in_ch, n_classes, conv_ch=32, hidden=32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, conv_ch, kernel_size=5, padding=2),
            nn.BatchNorm1d(conv_ch), nn.ReLU(), nn.Dropout(0.2),
            nn.Conv1d(conv_ch, conv_ch, kernel_size=5, padding=2),
            nn.BatchNorm1d(conv_ch), nn.ReLU(),
        )
        self.gru = nn.GRU(conv_ch, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * hidden, n_classes))

    def forward(self, x):                    # x: (batch, channels, window)
        h = self.conv(x).transpose(1, 2)     # (batch, window, conv_ch)
        out, _ = self.gru(h)
        return self.head(out[:, out.size(1) // 2])   # predict the center epoch


def make_windows(df, mean, std):
    """One window per epoch: standardized features + a mask channel marking padding."""
    X_all, y_all = [], []
    for _, g in df.groupby("subject", sort=False):
        x = ((g[SEQ_COLS].to_numpy() - mean) / std).astype(np.float32)
        x = np.concatenate([x, np.ones((len(x), 1), np.float32)], axis=1)  # mask = 1
        x = np.pad(x, ((HALF_WINDOW, HALF_WINDOW), (0, 0)))                 # pad = 0
        w = np.lib.stride_tricks.sliding_window_view(x, 2 * HALF_WINDOW + 1, axis=0)
        X_all.append(w)                      # (T, channels, window)
        y_all.append(g["label"].to_numpy())
    return torch.tensor(np.concatenate(X_all)), torch.tensor(np.concatenate(y_all))


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(X[i:i + 2048].to(DEVICE)).argmax(1).cpu()
                          for i in range(0, len(X), 2048)]).numpy()


def train_fold(train_df, val_df):
    mean = train_df[SEQ_COLS].mean().to_numpy()
    std = train_df[SEQ_COLS].std().replace(0, 1).to_numpy()
    Xtr, ytr = make_windows(train_df, mean, std)
    Xva, yva = make_windows(val_df, mean, std)

    counts = np.bincount(ytr.numpy(), minlength=len(CLASS_NAMES))
    weights = torch.tensor(len(ytr) / (len(counts) * np.clip(counts, 1, None)), dtype=torch.float32)

    model = SleepNet(Xtr.shape[1], len(CLASS_NAMES)).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(DEVICE))
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=BATCH_SIZE, shuffle=True)

    best_kappa, best_state, wait = -1.0, None, 0
    for ep in range(MAX_EPOCHS):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb.to(DEVICE)), yb.to(DEVICE))
            loss.backward()
            opt.step()
        kappa = cohen_kappa_score(yva.numpy(), predict(model, Xva))
        if kappa > best_kappa:
            best_kappa, best_state, wait = kappa, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    print(f"    stopped after {ep + 1} epochs, best validation kappa {best_kappa:.3f}")
    return model, mean, std


def main():
    global HALF_WINDOW
    parser = argparse.ArgumentParser()
    parser.add_argument("--half-window", type=int, default=HALF_WINDOW,
                        help="epochs of context on each side of the scored epoch")
    parser.add_argument("--name", default="cnn_gru", help="name for the saved results")
    args = parser.parse_args()
    HALF_WINDOW = args.half_window

    df = pd.read_parquet(PROCESSED_DIR / "epochs.parquet")
    df, _ = add_features(df)
    df = df.sort_values(["subject", "epoch"]).reset_index(drop=True)
    df["fold"] = assign_folds(df["subject"])

    n_params = sum(p.numel() for p in SleepNet(len(SEQ_COLS) + 1, len(CLASS_NAMES)).parameters())
    print(f"Device: {DEVICE}. Model has {n_params:,} parameters. "
          f"Context: +-{HALF_WINDOW} epochs.\n")

    rng = np.random.default_rng(SEED)
    preds = []
    for k in range(N_FOLDS):
        test_df = df[df["fold"] == k]
        train_subj = df.loc[df["fold"] != k, "subject"].unique()
        # Hold out ~20% of training subjects for early stopping (never the test subjects)
        val_subj = rng.choice(train_subj, size=max(1, len(train_subj) // 5), replace=False)
        val_df = df[df["subject"].isin(val_subj)]
        train_df = df[(df["fold"] != k) & ~df["subject"].isin(val_subj)]
        print(f"  fold {k + 1}/{N_FOLDS}: {train_df['subject'].nunique()} train / "
              f"{len(val_subj)} val / {test_df['subject'].nunique()} test subjects")

        model, mean, std = train_fold(train_df, val_df)
        Xte, _ = make_windows(test_df, mean, std)
        preds.append(test_df[["subject", "epoch", "label", "fold"]].assign(pred=predict(model, Xte)))

    save_results(args.name, pd.concat(preds, ignore_index=True))


if __name__ == "__main__":
    main()
