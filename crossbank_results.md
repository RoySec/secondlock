## Cross-bank sharing, 6 random simulated banking systems (6 banks each, mean +/- std)

Test days only. Thresholds are set so honest transfers held stay near 0.3% in both worlds.

| | Seen attacks: money held | Mass attack alone: money held | Unseen low-and-slow: money saved with freeze | Honest transfers held |
| --- | --- | --- | --- | --- |
| Each bank alone | 92% +/- 5% | 84% +/- 11% | 17% +/- 16% | 0.18% |
| Banks sharing receiver signals | 100% +/- 0% | 100% +/- 0% | 96% +/- 5% | 0.22% |

## When attackers adapt (spread over more mules, use aged accounts)

Models trained once on default attackers, then tested on stealthier ones. Fraud money held, seen attack types.

| Attacker stealth | Each bank alone | Banks sharing receiver signals |
| --- | --- | --- |
| 0.0 | 100% +/- 0% | 100% +/- 0% |
| 0.5 | 67% +/- 4% | 91% +/- 3% |
| 1.0 | 29% +/- 2% | 56% +/- 5% |

All data is simulated. What is shared: hashed receiver ID, distinct-payer counts and first-seen time only.
