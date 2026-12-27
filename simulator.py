import zlib
from collections import defaultdict, deque

import numpy as np
import pandas as pd

DAY = 1440
SEEN_ATTACKS = ["fast_drain", "many_victims", "mule_chain"]
UNSEEN_ATTACKS = ["low_and_slow"]


def generate(seed=0, n_accounts=5000, days=14, plan=None, stealth=None):
    """plan = list of (attack_type, start_minute). Returns raw events + initial state."""
    rng = np.random.default_rng(seed)
    plan = plan or []
    home_p, stealth_p = (0.4, 0.6) if stealth is None else (stealth, stealth)
    acc = [f"A{i}" for i in range(n_accounts)]
    init_bal = {a: float(rng.lognormal(11.5, 0.7)) for a in acc}  # median ~100k
    typical = {a: float(rng.lognormal(7.8, 0.6)) for a in acc}    # median ~2.4k
    contacts = {a: set(rng.choice(acc, size=int(rng.integers(3, 9)), replace=False)) for a in acc}
    centre = {a: int(rng.integers(9, 19)) for a in acc}
    ev = []

    # ---- honest traffic ----
    for a in acc:
        n = rng.poisson(0.9 * days)
        new_dev = None
        for _ in range(n):
            hour = int(np.clip(rng.normal(centre[a], 2), 0, 23))
            t = int(rng.integers(0, days)) * DAY + hour * 60 + int(rng.integers(0, 60))
            if rng.random() < 0.85:
                r = rng.choice(sorted(contacts[a]))
            else:
                r = rng.choice(acc)
            if r == a:
                continue
            if new_dev is None and rng.random() < 0.03:  # honest phone upgrade
                new_dev = f"N{a}"
            dev = new_dev if (new_dev and t > 0 and rng.random() < 0.7) else f"D{a}"
            amt = float(typical[a] * rng.lognormal(0, 0.45))
            if rng.random() < 0.03:  # honest one-off big payment (rent, emergency) to someone new
                amt = float(typical[a] * rng.uniform(8, 25)); r = rng.choice(acc)
                if r == a: continue
            ev.append(dict(t=t, sender=a, receiver=r, amount=amt, device=dev, attack="", attack_id=-1))

    # ---- attacks ----
    mules = 0

    def new_mule():
        nonlocal mules
        if stealth is not None and rng.random() < stealth:  # adaptive: recruit an aged, normal-looking account
            return str(rng.choice(acc))
        mules += 1
        return f"M{mules}"

    for aid, (kind, t0) in enumerate(plan):
        if kind == "fast_drain":
            v = rng.choice(acc); bal = init_bal[v]; dev = f"D{v}" if rng.random() < home_p else f"X{aid}"
            rec = [new_mule() for _ in range(int(rng.integers(1, 3)) + (int(stealth * rng.integers(3, 8)) if stealth is not None else 0))]
            careful = stealth is not None and rng.random() < stealth  # adaptive: small, slow transfers
            for k in range(int(rng.integers(4, 9)) if careful else int(rng.integers(3, 7))):
                amt = min(typical[v] * rng.uniform(3, 8), bal * 0.2) if careful else bal * rng.uniform(0.3, 0.5)
                bal -= amt
                ev.append(dict(t=t0 + int(rng.integers(0, 150 if careful else 9)), sender=v, receiver=rng.choice(rec),
                               amount=float(amt), device=dev, attack=kind, attack_id=aid))
        elif kind == "many_victims":
            rec = [new_mule() for _ in range(int(rng.integers(3, 6)) + (int(stealth * rng.integers(15, 40)) if stealth is not None else 0))]
            stealth_atk = rng.random() < stealth_p  # stealthy: victim's own device, normal-looking amounts
            for v in rng.choice(acc, size=int(rng.integers(30, 70)), replace=False):
                amt = min(typical[v] * rng.uniform(2, 5), init_bal[v] * 0.5) if stealth_atk \
                    else min(50000.0, init_bal[v] * 0.9)
                ev.append(dict(t=t0 + int(rng.integers(0, 60)), sender=v, receiver=rng.choice(rec),
                               amount=float(amt), device=f"D{v}" if stealth_atk else f"X{aid}_{v}",
                               attack=kind, attack_id=aid))
        elif kind == "mule_chain":
            v = rng.choice(acc); amt = init_bal[v] * rng.uniform(0.4, 0.9); t = t0
            home = rng.random() < home_p
            chain = [v] + [new_mule() for _ in range(int(rng.integers(3, 5)))]
            for i in range(len(chain) - 1):
                ev.append(dict(t=t, sender=chain[i], receiver=chain[i + 1], amount=float(amt),
                               device=(f"D{v}" if home else f"X{aid}") if i == 0 else f"X{aid}_{i}", attack=kind, attack_id=aid))
                amt *= 0.97; t += int(rng.integers(3, 11))
        elif kind == "low_and_slow":  # UNSEEN in training
            v = rng.choice(acc); dev = f"X{aid}"; rec = [new_mule(), new_mule()]
            for k in range(int(rng.integers(6, 11))):
                hour = int(rng.integers(9, 20))
                t = t0 + int(rng.integers(0, 3)) * DAY + hour * 60 + int(rng.integers(0, 60))
                ev.append(dict(t=t, sender=v, receiver=rec[k % 2],
                               amount=float(init_bal[v] * rng.uniform(0.02, 0.05)),
                               device=dev, attack=kind, attack_id=aid))
    df = pd.DataFrame(ev).sort_values("t", kind="stable").reset_index(drop=True)
    return df, init_bal, typical, contacts


N_BANKS = 6


def bank_of(account, n_banks=N_BANKS):
    """Deterministic pseudo-random bank for every account (simulated)."""
    return zlib.crc32(account.encode()) % n_banks


def featurize(df, init_bal, typical, contacts, scope="shared", n_banks=N_BANKS):
    """Compute features using ONLY events before each transaction.

    scope="shared": receiver-level signals (distinct payers, age, count) pool ALL banks' transfers,
                    as if banks exchanged hashed receiver IDs and aggregate counts only.
    scope="local" : each sending bank sees only transfers sent by its own customers.
    """
    local = scope == "local"
    bal = defaultdict(float, init_bal)
    seen_dev = defaultdict(set)         # sender -> {device}
    dev_first = {}                      # (sender, device) -> first seen minute
    dev_count = defaultdict(int)
    paid = defaultdict(set, {a: set(c) for a, c in contacts.items()})
    n_prior = defaultdict(int); sum_prior = defaultdict(float)
    out_hist = defaultdict(deque)       # sender -> (t, amount)
    fan60 = defaultdict(deque)          # receiver key -> (t, amount, sender), fan-in view
    acct_in = defaultdict(deque)        # account -> inflow it received (its own bank always sees this)
    newrecv_hist = defaultdict(deque)   # sender -> t of transfers to new receivers
    recv_total = defaultdict(int)
    dev_newrecv = defaultdict(int)       # (sender, device) -> prior payments to NEW receivers
    out72 = defaultdict(deque)           # sender -> (t, amount) over 72h
    in72 = defaultdict(deque)            # receiver -> (t, sender) over 72h
    first_in = {}                        # receiver -> first inflow minute
    rows = []
    for e in df.itertuples(index=False):
        t, s, r, amt, dev = e.t, e.sender, e.receiver, e.amount, e.device
        rk = (bank_of(s, n_banks), r) if local else r   # whose view of the receiver is used
        for d in (out_hist[s],):
            while d and d[0][0] < t - 60: d.popleft()
        out_1h_prev = sum(x[1] for x in out_hist[s])
        cnt_10m = sum(1 for x in out_hist[s] if x[0] >= t - 10)
        ih = fan60[rk]
        while ih and ih[0][0] < t - 60: ih.popleft()
        recv_senders_60m = len({x[2] for x in ih})
        sh = acct_in[s]
        while sh and sh[0][0] < t - 60: sh.popleft()
        in_30m = sum(x[1] for x in sh if x[0] >= t - 30)
        nr = newrecv_hist[s]
        while nr and nr[0] < t - 3 * DAY: nr.popleft()
        o72 = out72[s]
        while o72 and o72[0][0] < t - 3 * DAY: o72.popleft()
        o72_prev = sum(x[1] for x in o72)
        i72 = in72[rk]
        while i72 and i72[0][0] < t - 3 * DAY: i72.popleft()
        b = max(bal[s], amt)
        first = dev_first.get((s, dev))
        is_new_dev = dev not in seen_dev[s] and not dev.startswith("D")
        if dev.startswith("D") and dev == f"D{s}":
            dev_age = 10 ** 6
        else:
            dev_age = 0 if first is None else t - first
        typ = (typical.get(s, 2000.0) * 3 + sum_prior[s]) / (3 + n_prior[s])
        rows.append(dict(
            hour=(t // 60) % 24,
            new_device=int(is_new_dev),
            device_age_min=min(dev_age, 10 ** 6),
            device_prior_txns=dev_count[(s, dev)],
            new_receiver=int(r not in paid[s]),
            amount=amt,
            amount_ratio=amt / typ,
            bal_frac=amt / b,
            sender_txn_10m=cnt_10m,
            sender_out_1h_frac=(out_1h_prev + amt) / (b + out_1h_prev),
            new_recv_72h=len(nr),
            recv_senders_60m=recv_senders_60m,
            recv_prior_count=recv_total[rk],
            passthru=(amt / in_30m) if in_30m > 0 else 0.0,
            dev_newrecv_prior=dev_newrecv[(s, dev)],
            out_72h_frac=(o72_prev + amt) / (b + o72_prev),
            recv_senders_72h=len({x[1] for x in i72}),
            recv_age_min=(t - first_in[rk]) if rk in first_in else 0,
        ))
        # update state AFTER computing features
        bal[s] = max(b - amt, 0.0); bal[r] += amt
        seen_dev[s].add(dev); dev_first.setdefault((s, dev), t); dev_count[(s, dev)] += 1
        if r not in paid[s]: nr.append(t); dev_newrecv[(s, dev)] += 1
        o72.append((t, amt)); i72.append((t, s)); first_in.setdefault(rk, t)
        paid[s].add(r)
        n_prior[s] += 1; sum_prior[s] += amt
        out_hist[s].append((t, amt)); fan60[rk].append((t, amt, s)); acct_in[r].append((t, amt, s)); recv_total[rk] += 1
    feat = pd.DataFrame(rows)
    out = pd.concat([df.reset_index(drop=True), feat.drop(columns=["amount"])], axis=1)
    out["is_attack"] = (out.attack != "").astype(int)
    return out


BASE_FEATURES = ["hour", "new_device", "device_age_min", "device_prior_txns", "new_receiver",
                 "amount", "amount_ratio", "bal_frac", "sender_txn_10m", "sender_out_1h_frac",
                 "new_recv_72h"]
NETWORK_FEATURES = ["recv_senders_60m", "recv_prior_count", "passthru"]
LONG_FEATURES = ["dev_newrecv_prior", "out_72h_frac", "recv_senders_72h", "recv_age_min"]


def make_dataset(seed=0, days=14, n_accounts=5000, stealth=None, scope="shared"):
    """Seen attacks spread over the whole period; the unseen one only in the last 4 days."""
    rng = np.random.default_rng(seed + 100)
    plan = []
    for kind, n in [("fast_drain", 60), ("many_victims", 10), ("mule_chain", 45)]:
        for _ in range(n):
            plan.append((kind, int(rng.integers(0, days - 1)) * DAY + int(rng.integers(8 * 60, 20 * 60))))
    for _ in range(30):
        plan.append(("low_and_slow", 10 * DAY + int(rng.integers(0, DAY))))  # test period only
    df, ib, ty, co = generate(seed, n_accounts, days, plan, stealth)
    return featurize(df, ib, ty, co, scope)


if __name__ == "__main__":
    d = make_dataset()
    print(d.shape, "| attack events:", int(d.is_attack.sum()))
    print(d.attack.replace("", "honest").value_counts().to_string())
