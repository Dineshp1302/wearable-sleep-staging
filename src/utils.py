import numpy as np
import pandas as pd

from .config import N_FOLDS, SEED


def read_numeric_txt(path, names):
    """Read a raw data file. Some files are comma-separated, others space-separated."""
    with open(path) as f:
        first = f.readline()
    sep = "," if "," in first else r"\s+"
    df = pd.read_csv(path, sep=sep, header=None, names=names)
    return df.apply(pd.to_numeric, errors="coerce").dropna()


def assign_folds(subjects):
    """Map each subject to a fold. Every model uses the same folds, so the comparison is fair.
    All epochs from one person stay in the same fold: no leakage between train and test."""
    uniq = np.array(sorted(pd.unique(subjects)))
    rng = np.random.default_rng(SEED)
    rng.shuffle(uniq)
    fold_of = {s: i % N_FOLDS for i, s in enumerate(uniq)}
    return pd.Series(subjects).map(fold_of).to_numpy()
