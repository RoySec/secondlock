import sys

import numpy as np

from evaluate_sim import TRAIN_END, VAL_END, fit, threshold
from simulator import BASE_FEATURES, LONG_FEATURES, NETWORK_FEATURES, make_dataset

QUICK = "--quick" in sys.argv
SEEDS = [0, 1] if QUICK else [0, 1, 2, 3, 4, 5]
SWEEP_SEEDS = [11] if QUICK else [11, 12]
STEALTH = [0.0, 1.0] if QUICK else [0.0, 0.5, 1.0]
FEATS = BASE_FEATURES + NETWORK_FEATURES + LONG_FEATURES
SEEN = ["fast_drain", "many_victims", "mule_chain"]


def split(df):
    return df[df.t < TRAIN_END], df[(df.t >= TRAIN_END) & (df.t < VAL_END)], df[df.t >= VAL_END]


def money_held(test, hold, kinds):
    m = test.attack.isin(kinds).values
    return float(test.amount[m & (hold == 1)].sum() / max(test.amount[m].sum(), 1))


def honest_held(test, hold):
    return float(hold[test.is_attack.values == 0].mean())


def saved_with_freeze(test, hold, kinds, freeze_receiver):
    """First held transfer -> call-back -> customer says 'not me' -> freeze. A bank can always freeze
    its own customer (the sender). Freezing the RECEIVER's account needs cross-bank cooperation."""
    m = test.attack.isin(kinds).values
    d = test[m].assign(h=hold[m]).sort_values("t")
    kept = 0.0
    for _, g in d.groupby("attack_id"):
        frozen = set()
        for r in g.itertuples():
            if r.sender in frozen or (freeze_receiver and r.receiver in frozen):
                kept += r.amount
            elif r.h == 1:
                kept += r.amount
                frozen.add(r.sender)
                if freeze_receiver:
                    frozen.add(r.receiver)
    return float(kept / max(d.amount.sum(), 1))


def pm(x):
    x = np.array(x, dtype=float)
    return f"{x.mean():.0%} +/- {x.std():.0%}"


def main():
    worlds = {"Each bank alone": "local", "Banks sharing receiver signals": "shared"}
    rows = {w: dict(seen=[], mass=[], slow=[], freeze=[], honest=[]) for w in worlds}
    models = {}
    for seed in SEEDS:
        for w, scope in worlds.items():
            print(f"seed {seed} | {w}", flush=True)
            df = make_dataset(seed, scope=scope)
            train, val, test = split(df)
            m = fit(train, FEATS)
            thr = threshold(m, val, FEATS)
            h = (m.predict(test[FEATS], raw_score=True) >= thr).astype(int)
            r = rows[w]
            r["seen"].append(money_held(test, h, SEEN))
            r["mass"].append(money_held(test, h, ["many_victims"]))
            r["slow"].append(money_held(test, h, ["low_and_slow"]))
            r["freeze"].append(saved_with_freeze(test, h, ["low_and_slow"], scope == "shared"))
            r["honest"].append(honest_held(test, h))
            if seed == SEEDS[0]:
                models[w] = (m, thr, scope)

    out = [f"## Cross-bank sharing, {len(SEEDS)} random simulated banking systems (6 banks each, mean +/- std)\n",
           "Test days only. Thresholds are set so honest transfers held stay near 0.3% in both worlds.\n",
           "| | Seen attacks: money held | Mass attack alone: money held | Unseen low-and-slow: money saved with freeze | Honest transfers held |",
           "| --- | --- | --- | --- | --- |"]
    for w, r in rows.items():
        out.append(f"| {w} | {pm(r['seen'])} | {pm(r['mass'])} | {pm(r['freeze'])} | {np.mean(r['honest']):.2%} |")

    sweep = {w: {s: [] for s in STEALTH} for w in worlds}
    for w, (m, thr, scope) in models.items():
        for s in STEALTH:
            for seed in SWEEP_SEEDS:
                print(f"adaptive attacker | {w} | stealth {s} | seed {seed}", flush=True)
                te = make_dataset(seed, stealth=s, scope=scope)
                te = te[te.t >= VAL_END]
                h = (m.predict(te[FEATS], raw_score=True) >= thr).astype(int)
                sweep[w][s].append(money_held(te, h, SEEN))
    out += ["\n## When attackers adapt (spread over more mules, use aged accounts)\n",
            "Models trained once on default attackers, then tested on stealthier ones. Fraud money held, seen attack types.\n",
            "| Attacker stealth | Each bank alone | Banks sharing receiver signals |", "| --- | --- | --- |"]
    for s in STEALTH:
        out.append(f"| {s:.1f} | {pm(sweep['Each bank alone'][s])} | {pm(sweep['Banks sharing receiver signals'][s])} |")
    out.append("\nAll data is simulated. What is shared: hashed receiver ID, distinct-payer counts and first-seen time only.")
    text = "\n".join(out)
    print("\n" + text)
    open("crossbank_results.md", "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()