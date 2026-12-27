# SecondLock

**When the OTP fails, this is the second lock.**

SecondLock is an AI fraud check that scores every bank transfer *before* the money moves and holds the risky ones for a call-back on a separate channel, even if the attacker has already beaten login and OTP checks. If the customer says "not me", both accounts involved are frozen.

> **All data in this project is simulated.** Results show direction, not performance at a real bank. SecondLock is not claimed to have prevented, or to be able to explain, any real incident. How real attacks worked is not public.

Built solo for ForgeHacks December 2026. AI coding tools (Claude) were used during development, which the rules allow.

## Why

In December 2026 news reports said many Bangladeshi banks restricted digital services after customers reported money leaving accounts with no OTP. If authentication can be bypassed, the next question is: *does the transfer itself look wrong?* SecondLock answers that question.

## What it does

1. Scores each transfer using only information available at that moment (no future data).
2. Holds risky transfers and asks the real customer for a call-back confirmation.
3. On "not me", freezes the sender and receiver so the rest of an attack is blocked.
4. Shows a plain-language reason for every hold, so an analyst can check it.

### Signals used
- **Basic:** hour, new device, device age, new receiver, amount vs. the customer's usual amount, balance fraction, recent velocity.
- **Network:** how many different customers paid the same receiver in the last hour, receiver age, pass-through behaviour (money in, money straight out).
- **Long horizon:** behaviour over 72 hours, so slow attacks are visible.
- **Cross-bank (optional):** banks share only hashed receiver IDs, distinct-payer counts and first-seen time. No customer data.

Model: LightGBM, with the alert threshold set on a validation window so that about 0.3% of honest transfers are held.

## Results (simulated banks, test days only, mean of several random seeds)

| | Money held / saved |
|---|---|
| Rules only (amount threshold style) | 57% |
| Amount only | 46% |
| + device signals | 76% |
| + velocity | 79% |
| + network signals (full SecondLock) | 100% on the attack types seen in training |

Honest transfers wrongly held: about 0.2%.

**Cross-bank sharing (6 seeds):**

| | Seen attacks | Mass attack | Slow drip, saved with freeze | Honest held |
|---|---|---|---|---|
| Each bank alone | 92% ± 5 | 84% ± 11 | 17% ± 16 | 0.18% |
| Banks sharing | 100% | 100% | 96% ± 5 | 0.22% |

**Adaptive attacker** (uses the victim's own device, small slow transfers, many mules, aged honest accounts as mules). Share of money held, by stealth level:

| Stealth | 0.0 | 0.5 | 1.0 |
|---|---|---|---|
| Each bank alone | 100% | 67% | 29% |
| Banks sharing | 100% | 91% | 56% |

Full tables: `results.md`, `crossbank_results.md`.

## Honest limits

- **Simulated data.** The simulator is ours, so the results show direction only.
- **The slow-drip attack guided feature design.** It was held out of *training*, but it is not a truly unseen attack.
- **The freeze assumes the call-back reaches the real customer**, not the attacker.
- **The stealthiest attackers still get through** about half the time, even with sharing.
- **Sharing costs slightly more false alarms** (0.22% vs 0.18%).
- **PaySim's `hour` feature** is likely a simulation artifact. It is reported but not relied on.
- The demo replays one attack; use the tables above for averages.

## Threat model and deployment notes

- **Fail-safe:** if the scorer is down, fall back to step-up verification rather than allowing silently.
- **Scoring API** would be authenticated and rate-limited; shared signals use pseudonymous (hashed) IDs.
- **Human review and an audit log** for every hold and freeze.
- **Evasion and poisoning** are real risks. Attackers adapt (see the stealth sweep), and training data must be protected.
- **Shadow-mode trial:** score only, block nothing, compare against confirmed fraud reports, then enable gradually.

## Datasets

- **PaySim** (Kaggle) for a baseline on real-style mobile-money data (`baseline.py`, `train.py`). Balance columns that leak the label are dropped and the split is by time.
- **Custom simulator** (`simulator.py`): 5,000 accounts, 14 days, honest traffic plus four attack types.

## Run it

```bash
pip install -r requirements.txt   # streamlit, lightgbm, pandas, numpy, scikit-learn, matplotlib, networkx
python baseline.py paysim.csv     # optional: needs paysim.csv from Kaggle
python train.py paysim.csv        # optional
python evaluate_sim.py
python robustness.py --quick      # drop --quick for the full 8-seed run
python crossbank.py --quick
streamlit run app.py              # live demo (first load trains two models, ~45 s)
```

Demo URL options: `?attack=many_victims|low_and_slow|fast_drain|mule_chain&autostart=1&share=0`.

## Files

`simulator.py` · `evaluate_sim.py` · `robustness.py` · `crossbank.py` · `app.py` · `baseline.py` · `train.py` · `results.md` · `crossbank_results.md`
