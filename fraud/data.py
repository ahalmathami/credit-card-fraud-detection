"""Load, clean and split the credit card transactions."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/creditcard.csv")
TARGET = "Class"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
SEED = 42


def load_transactions(path=DATA_PATH):
    """Read the dataset and remove exact duplicate rows.

    Duplicates have to go before splitting. Otherwise the same transaction can
    land in both the training and the test set and inflate the results.
    """
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} not found. See 'Run it yourself' in README.md.")
    return pd.read_csv(path).drop_duplicates(ignore_index=True)


def split(df):
    """Return X_train, X_test, y_train, y_test with the same fraud rate in both.

    Time is left out: it counts seconds since the first row of this file, so it
    means nothing for a new transaction.
    """
    return train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, stratify=df[TARGET], random_state=SEED
    )
