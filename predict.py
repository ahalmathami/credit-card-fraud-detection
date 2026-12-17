"""Score new transactions with the trained model.

Usage: python predict.py transactions.csv [predictions.csv]
"""

import argparse

import joblib
import pandas as pd

from fraud.data import FEATURES


def main():
    parser = argparse.ArgumentParser(description="Score credit card transactions.")
    parser.add_argument("input", help="CSV file with columns V1-V28 and Amount")
    parser.add_argument("output", nargs="?", default="predictions.csv")
    args = parser.parse_args()

    saved = joblib.load("models/fraud_model.joblib")
    df = pd.read_csv(args.input)
    missing = [column for column in FEATURES if column not in df.columns]
    if missing:
        parser.error(f"missing columns: {', '.join(missing)}")

    scores = saved["model"].predict_proba(df[FEATURES])[:, 1]
    df["fraud_probability"] = scores.round(4)
    df["is_fraud"] = scores >= saved["threshold"]
    df.to_csv(args.output, index=False)
    print(f"{df['is_fraud'].sum()} of {len(df)} transactions flagged -> {args.output}")


if __name__ == "__main__":
    main()
