import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

LEAKY = ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFlaggedFraud"]
FEATURES = ["type_code", "amount", "log_amount", "hour", "orig_prev_count",
            "dest_prev_count", "dest_prev_mean", "amount_vs_dest_mean"]
MAX_HONEST_HELD = 0.001  # hold at most 0.1% of honest transfers


def build(path):
    df = pd.read_csv(path).drop(columns=LEAKY)
    df = df.sort_values("step", kind="stable").reset_index(drop=True)
    df = df[df.type.isin(["TRANSFER", "CASH_OUT"])].reset_index(drop=True)
    df["type_code"] = (df.type == "TRANSFER").astype(int)
    df["log_amount"] = np.log1p(df.amount)
    df["hour"] = df.step % 24
    df["orig_prev_count"] = df.groupby("nameOrig").cumcount()
    g = df.groupby("nameDest")
    df["dest_prev_count"] = g.cumcount()
    prev_sum = g.amount.cumsum() - df.amount
    df["dest_prev_mean"] = np.where(df.dest_prev_count > 0,
                                    prev_sum / df.dest_prev_count.clip(lower=1), 0.0)
    df["amount_vs_dest_mean"] = np.where(df.dest_prev_mean > 0, df.amount / df.dest_prev_mean, 0.0)
    return df


def metrics(name, d, pred):
    y = d.isFraud.values
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    stopped = d.amount[(pred == 1) & (y == 1)].sum() / max(d.amount[y == 1].sum(), 1)
    print(f"{name:<24} precision={prec:.3f} recall={rec:.3f} "
          f"fraud_money_stopped={stopped:.1%} honest_held={fp / max(int((y == 0).sum()), 1):.4%}")


def main(path):
    df = build(path)
    t_train, t_val = df.step.quantile(0.55), df.step.quantile(0.7)
    train, val, test = (df[df.step <= t_train],
                        df[(df.step > t_train) & (df.step <= t_val)],
                        df[df.step > t_val])
    print(f"train {len(train):,} | val {len(val):,} | test {len(test):,} (split by time)\n")

    model = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31,
                           scale_pos_weight=5, min_child_samples=200, subsample=0.8,
                           colsample_bytree=0.8, random_state=0, verbose=-1)
    model.fit(train[FEATURES], train.isFraud)

    vs = model.predict(val[FEATURES], raw_score=True)
    honest = np.sort(vs[val.isFraud.values == 0])
    thr = honest[int(len(honest) * (1 - MAX_HONEST_HELD))]
    print(f"Threshold {thr:.4f} (honest-held budget {MAX_HONEST_HELD:.2%} on validation)\n")

    ts = model.predict(test[FEATURES], raw_score=True)
    metrics("LightGBM (test)", test, (ts >= thr).astype(int))

    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print("\nFeature importance:\n", imp.to_string())
    model.booster_.save_model("secondlock_model.txt")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python train.py paysim.csv")
    main(sys.argv[1])