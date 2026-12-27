
import lightgbm as lgb
import numpy as np
import pandas as pd

from simulator import BASE_FEATURES, DAY, NETWORK_FEATURES, make_dataset

HONEST_BUDGET = 0.003   # hold at most 0.3% of honest transfers
TRAIN_END, VAL_END = 8 * DAY, 10 * DAY


def fit(train, feats):
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15,
                           min_child_samples=20, scale_pos_weight=5, subsample=0.8,
                           colsample_bytree=0.8, random_state=0, verbose=-1)
    m.fit(train[feats], train.is_attack)
    return m


def threshold(model, val, feats):
    s = model.predict(val[feats], raw_score=True)
    honest = np.sort(s[val.is_attack.values == 0])
    return honest[int(len(honest) * (1 - HONEST_BUDGET))]


def rule_hold(d):
    return ((d.new_device == 1) & ((d.bal_frac > 0.5) | (d.amount_ratio > 15))).astype(int).values


def report(name, test, hold):
    honest = test.is_attack.values == 0
    print(f"\n== {name} ==  honest transfers held: {hold[honest].mean():.2%}")
    for kind in ["fast_drain", "many_victims", "mule_chain", "low_and_slow"]:
        m = (test.attack == kind).values
        if m.sum() == 0:
            continue
        sub = test[m].assign(hold=hold[m])
        events = sub.hold.mean()
        money = sub.amount[sub.hold == 1].sum() / sub.amount.sum()
        caught = sub.groupby("attack_id").hold.max().mean()
        tag = "  (UNSEEN in training)" if kind == "low_and_slow" else ""
        print(f"  {kind:<14} attacks caught {caught:>5.0%} | fraud events held {events:>5.0%} "
              f"| fraud money held {money:>5.0%}{tag}")


def main():
    df = make_dataset()
    train, val, test = df[df.t < TRAIN_END], df[(df.t >= TRAIN_END) & (df.t < VAL_END)], df[df.t >= VAL_END]
    assert "low_and_slow" not in set(train.attack) | set(val.attack)
    print(f"train {len(train):,} | val {len(val):,} | test {len(test):,} "
          f"| test attack events {int(test.is_attack.sum())}")

    report("Rules only", test, rule_hold(test))
    for name, feats in [("LightGBM, single-account features", BASE_FEATURES),
                        ("LightGBM + cross-account network features", BASE_FEATURES + NETWORK_FEATURES)]:
        model = fit(train, feats)
        thr = threshold(model, val, feats)
        hold = (model.predict(test[feats], raw_score=True) >= thr).astype(int)
        report(name, test, hold)
        if "network" in name:
            imp = pd.Series(model.feature_importances_, index=feats).sort_values(ascending=False)
            print("\nTop features:\n" + imp.head(8).to_string())


if __name__ == "__main__":
    main()