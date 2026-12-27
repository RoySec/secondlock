import sys

import numpy as np
import pandas as pd

# Balance columns leak the fraud label in PaySim, so they are NOT used as features.
LEAKY = ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFlaggedFraud"]


def load(path):
    df = pd.read_csv(path)
    print(f"Rows: {len(df):,} | fraud cases: {int(df.isFraud.sum()):,} "
          f"({df.isFraud.mean():.4%})")
    print("Fraud by type:\n", df[df.isFraud == 1].type.value_counts().to_string(), "\n")
    return df.drop(columns=LEAKY)


def time_split(df, train_frac=0.7):
    cut = df.step.quantile(train_frac)
    train, test = df[df.step <= cut], df[df.step > cut]
    print(f"Train: steps <= {cut:.0f} ({len(train):,} rows, {int(train.isFraud.sum())} fraud)")
    print(f"Test : steps >  {cut:.0f} ({len(test):,} rows, {int(test.isFraud.sum())} fraud)\n")
    return train, test


def rule(df, amount_cut):
    return (df.type.isin(["TRANSFER", "CASH_OUT"]) & (df.amount >= amount_cut)).astype(int)


def evaluate(name, df, pred):
    y = df.isFraud.values
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    stopped = df.amount[(pred == 1) & (y == 1)].sum() / max(df.amount[y == 1].sum(), 1)
    honest_held = fp / max(int((y == 0).sum()), 1)
    print(f"{name:<22} precision={precision:.3f} recall={recall:.3f} "
          f"fraud_money_stopped={stopped:.1%} honest_held={honest_held:.4%}")


def main(path):
    df = load(path)
    train, test = time_split(df)
    best_cut, best_f1 = None, -1
    for q in np.linspace(0.5, 0.99, 50):
        cut = train.amount.quantile(q)
        p = rule(train, cut)
        tp = int(((p == 1) & (train.isFraud == 1)).sum())
        fp = int(((p == 1) & (train.isFraud == 0)).sum())
        fn = int(((p == 0) & (train.isFraud == 1)).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best_cut, best_f1 = cut, f1
    print(f"Chosen amount cut (from train): {best_cut:,.0f}\n")
    evaluate("Rule baseline (train)", train, rule(train, best_cut))
    evaluate("Rule baseline (test)", test, rule(test, best_cut))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python baseline.py paysim.csv")
    main(sys.argv[1])