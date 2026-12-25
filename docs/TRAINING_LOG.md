# Training log

Every run is PPO (rsl_rl 6.1) with 4,096 robots on one RTX 2080 Ti. "Attempts" are finished episodes, i.e. kicks.

## Run 1: `sanity` (v2)

| | |
|---|---|
| Purpose | Find bugs and reward exploits before a long run |
| Setup | From scratch, no randomised physics, curriculum from 2-2.5 m and ±8° up to 2-8 m and ±60° |
| Length | 19.8 min (time cap), 545,051 attempts, 60.1 M environment steps |
| Result | 97.4% goals, 0.0% falls over 9,800 evaluation kicks on the full grid (`docs/data/eval_sanity.json`) |
| Weakest | 8 m from -60°: 77% |

How learning went: standing within about 2.5 minutes, touching the ball every time by 6, first goals at about 6, 63% of close
shots by 8, and the full range unlocked by about 13 minutes.

What was learned:

- **Body touches were a phase, not a stable exploit.** Up to half the episodes around minute 7 had the ball touched by
  something other than a foot. Goals like that never counted and each one costs 5 points; the rate fell to about 2%.
- **Physical plausibility** (`scripts/check_kick.py`): foot 7.2 m/s, ball 6.5 m/s, contact 0.28 s after the start.
  Two problems: the ankles used all of their 50 Nm, but Unitree's rev 1.0 URDF rates them at 35 Nm, and the
  kicking knee touched its 20 rad/s limit. Both are changed for the next run.
