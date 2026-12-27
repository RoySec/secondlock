import sys

import numpy as np

from evaluate_sim import TRAIN_END, VAL_END, fit, rule_hold, threshold
from simulator import BASE_FEATURES, LONG_FEATURES, NETWORK_FEATURES, make_dataset

QUICK = "--quick" in sys.argv
N_SEEDS = 3 if QUICK else 8
SWEEP_SEEDS = [1] if QUICK else [1, 2, 3]
STEALTH_LEVELS = [0.0, 0.5, 1.0] if QUICK else [0.0, 0.25, 0.5, 0.75, 1.0]
SEEN = ["fast_drain", "many_victims", "mule_chain"]

AMOUNT = ["amount", "amount_ratio", "bal_frac", "hour"]
DEVICE = ["new_device", "device_age_min", "device_prior_txns", "new_receiver"]
VELOCITY = ["sender_txn_10m", "sender_out_1h_frac", "new_recv_72h"]
GROUPS = {
    "Amount and time only": AMOUNT,
    "+ device signals": AMOUNT + DEVICE,
    "+ velocity signals": AMOUNT + DEVICE + VELOCITY,
    "+ cross-account network": AMOUNT + DEVICE + VELOCITY + NETWORK_FEATURES,
    "+ multi-day signals (full SecondLock)": AMOUNT + DEVICE + VELOCITY + NETWORK_FEATURES + LONG_FEATURES,
}
assert set(GROUPS["+ velocity signals"]) == set(BASE_FEATURES)


def split(df):
    return (df[df.t < TRAIN_END], df[(df.t >= TRAIN_END) & (df.t < VAL_END)], df[df.t >= VAL_END])


def money_held(test, hold, kinds):
    m = test.attack.isin(kinds).values
    return float(test.amount[m & (hold == 1)].sum() / max(test.amount[m].sum(), 1))


def saved_with_lock(test, hold, kinds):
    """Money kept if the FIRST held transfer of an attack leads to a call-back, the real customer
    says 'not me', and both accounts on that transfer are frozen. Assumes the call-back reaches
    the real customer, not the attacker."""
    m = test.attack.isin(kinds).values
    d = test[m].assign(h=hold[m]).sort_values("t")
    kept = 0.0
    for _, g in d.groupby("attack_id"):
        frozen = set()
        for r in g.itertuples():
            if r.sender in frozen or r.receiver in frozen:
                kept += r.amount
            elif r.h == 1:
                kept += r.amount
                frozen |= {r.sender, r.receiver}
    return float(kept / max(d.amount.sum(), 1))


def honest_held(test, hold):
    h = test.is_attack.values == 0
    return float(hold[h].mean())


def pm(x):
    x = np.array(x, dtype=float)
    return f"{x.mean():.0%} +/- {x.std():.0%}"


def main():
    out = []

    # ---------- 1 + 2: seeds and ablation ----------
    rows = {name: dict(seen=[], slow=[], lock=[], honest=[]) for name in list(GROUPS) + ["Rules only"]}
    models = {}
    for seed in range(N_SEEDS):
        print(f"seed {seed + 1}/{N_SEEDS}", flush=True)
        df = make_dataset(seed)
        train, val, test = split(df)
        h = rule_hold(test)
        rows["Rules only"]["seen"].append(money_held(test, h, SEEN))
        rows["Rules only"]["slow"].append(money_held(test, h, ["low_and_slow"]))
        rows["Rules only"]["lock"].append(saved_with_lock(test, h, ["low_and_slow"]))
        rows["Rules only"]["honest"].append(honest_held(test, h))
        for name, feats in GROUPS.items():
            m = fit(train, feats)
            thr = threshold(m, val, feats)
            h = (m.predict(test[feats], raw_score=True) >= thr).astype(int)
            rows[name]["seen"].append(money_held(test, h, SEEN))
            rows[name]["slow"].append(money_held(test, h, ["low_and_slow"]))
            rows[name]["lock"].append(saved_with_lock(test, h, ["low_and_slow"]))
            rows[name]["honest"].append(honest_held(test, h))
            if seed == 0 and name.startswith("+ multi"):
                models["full"] = (m, thr, feats)

    out.append(f"## Results over {N_SEEDS} random simulated banks (mean +/- std)\n")
    out.append("Fraud money held, test days only; each model's threshold is set so honest transfers held stay near 0.3%.\n")
    out.append("| Method | Seen attacks: fraud money held | Unseen low-and-slow: money held, transfer by transfer | Unseen low-and-slow: money saved if the account is locked after the first confirmed hold | Honest transfers held |")
    out.append("| --- | --- | --- | --- | --- |")
    for name, r in rows.items():
        out.append(f"| {name} | {pm(r['seen'])} | {pm(r['slow'])} | {pm(r['lock'])} | {np.mean(r['honest']):.2%} |")

    # ---------- 3: adaptive attacker ----------
    m, thr, feats = models["full"]
    sweep = {s: dict(full=[], rules=[], honest=[]) for s in STEALTH_LEVELS}
    for s in STEALTH_LEVELS:
        for seed in SWEEP_SEEDS:
            print(f"adaptive attacker: stealth {s} seed {seed}", flush=True)
            test = make_dataset(seed, stealth=s)
            test = test[test.t >= VAL_END]
            h = (m.predict(test[feats], raw_score=True) >= thr).astype(int)
            sweep[s]["full"].append(money_held(test, h, SEEN))
            sweep[s]["honest"].append(honest_held(test, h))
            sweep[s]["rules"].append(money_held(test, rule_hold(test), SEEN))
    out.append("\n## Attackers adapt after deployment\n")
    out.append("The model is trained once on the default attackers, then tested against attackers that "
               "increasingly use the victim's own device, small slower transfers, spread the money across many more mule accounts, and use aged, normal-looking accounts as mules "
               "(stealth 0 = obvious, 1 = always stealthy).\n")
    out.append("| Attacker stealth | Rules only | SecondLock | Honest transfers held |")
    out.append("| --- | --- | --- | --- |")
    for s, r in sweep.items():
        out.append(f"| {s:.2f} | {pm(r['rules'])} | {pm(r['full'])} | {np.mean(r['honest']):.2%} |")
    out.append("\nAll data is simulated. Numbers show relative behaviour, not performance on a real bank.")

    text = "\n".join(out)
    print("\n" + text)
    open("results.md", "w", encoding="utf-8").write(text + "\n")
    print("\nSaved results.md")


if __name__ == "__main__":
    main()