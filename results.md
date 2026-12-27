## Results over 8 random simulated banks (mean +/- std)

Fraud money held, test days only; each model's threshold is set so honest transfers held stay near 0.3%.

| Method | Seen attacks: fraud money held | Unseen low-and-slow: fraud money held | Honest transfers held |
| --- | --- | --- | --- |
| Amount and time only | 46% +/- 16% | 1% +/- 1% | 0.33% |
| + device signals | 76% +/- 9% | 2% +/- 1% | 0.28% |
| + velocity signals | 79% +/- 9% | 1% +/- 1% | 0.22% |
| + cross-account network (full SecondLock) | 100% +/- 0% | 19% +/- 3% | 0.20% |
| Rules only | 57% +/- 14% | 1% +/- 0% | 0.03% |

## Attackers adapt after deployment

The model is trained once on the default attackers, then tested against attackers that increasingly use the victim's own device, small slower transfers, spread the money across many more mule accounts, and use aged, normal-looking accounts as mules (stealth 0 = obvious, 1 = always stealthy).

| Attacker stealth | Rules only | SecondLock | Honest transfers held |
| --- | --- | --- | --- |
| 0.00 | 73% +/- 2% | 100% +/- 0% | 0.15% |
| 0.25 | 66% +/- 4% | 94% +/- 2% | 0.14% |
| 0.50 | 59% +/- 4% | 84% +/- 5% | 0.14% |
| 0.75 | 45% +/- 7% | 70% +/- 6% | 0.14% |
| 1.00 | 35% +/- 9% | 49% +/- 5% | 0.14% |

All data is simulated. Numbers show relative behaviour, not performance on a real bank.
