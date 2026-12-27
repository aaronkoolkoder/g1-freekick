# Where the power of a kick comes from

What studies and coaching videos say about hitting a ball hard, how the robot compares, and what was changed in its training because of it.
The videos were read as transcripts. Two of the papers were read in full or in large part [1, 4], one short paper in full [3], one as its abstract [2].

## Why speed matters

A ball without spin has to leave the boot at about this speed and angle to reach the goal line through the air and low (own calculation with drag):

| Distance | 16 m/s | 18 m/s | 20 m/s |
|---|---|---|---|
| 11 m | 14°, peaks at 0.9 m | | 10°, 0.7 m |
| 18 m | 27°, 2.8 m, 1.45 s | 20°, 2.0 m, 1.18 s | 16°, 1.7 m, 1.03 s |
| 20 m | does not get there | 23°, 2.6 m, 1.36 s | 18°, 2.1 m, 1.18 s |

The robot of v39 shoots at about 16 m/s from there. Its low shots rise to 3.0 to 3.6 m and drop into the bottom corner after about 1.5 s. People shoot low and hard,
or high with an arch into the top corner. A slow ball that loops into the bottom corner is easy to save. So more ball speed comes first.

## What makes the ball fast

1. **Foot speed.** Ball speed is foot speed times (1 + restitution) times M / (M + m), with M the mass of the leg that takes part in the hit and m that of the ball [1].
   Two professionals hit the ball with the foot at 22 to 24 m/s (laces) or 18 to 22 m/s (inside of the foot). The ball left 1.4 times as fast in both cases,
   so the inside of the foot loses speed only because it moves slower [3].
2. **Order.** The thigh swings first and slows down while the lower leg whips through. The foot is fastest last [1].
3. **The standing leg.** It gives way on landing and then pushes up. That lifts the hip of the kicking leg and speeds up the lower leg. Nine skilled players who were
   taught this shot 26.3 instead of 25.1 m/s, and their hip rose 4.1 instead of 2.8 cm [2].
4. **The whole body.** Energy flows from the standing leg and the trunk through the pelvis into the kicking leg. How much arrives there goes along with foot speed (r = 0.76, 15 players) [4].
   The opposite arm and the trunk stretch away from the kicking hip and are released into the shot [4, 5].
5. **A firm foot, hit near the ankle** rather than near the toes [1].
6. **Run-up.** Two to five steps at an angle of 30 to 45 degrees [5].

Coaches describe the low-driven shot like this [6, 7]: standing foot beside the ball and pointing at the target, a big backswing, a locked ankle, contact with the laces or the bone between
laces and inside, through the middle of the ball and not under it, and the chest over the ball. They disagree about the follow-through: one stops it early, the other swings on towards the target.

## The robot of v39 against that

Medians of 512 kicks in the simulator:

| | Robot | People |
|---|---|---|
| Boot speed at contact | 13.4 m/s | 18 to 24 m/s [3] |
| Ball speed over boot speed | 1.10 | 1.4 [3] |
| Hip of the kicking leg rises during the swing | 0.3 cm | 2.8 to 4.1 cm [2] |
| Pelvis still moving at contact | 0.11 m/s, from 1.3 m/s in the run-up | not looked up |
| Fastest joints, share of their top speed | hip turn 67%, hip sideways 57%, knee 55% | |

- **It stops before it hits.** The run-up is lost instead of going into the ball, and the standing leg does not push.
- **It copies a soft kick.** In the recording it learned from, the foot moves at only 6.6 m/s. The training paid for staying close to that.
- **The reward did not want more.** Full pay for ball speed was reached at 10 m/s, and above 14 m/s along the ground it fell.
- **There is room in the motors.** No joint of the kicking leg gets past about two thirds of its top speed.
- **The robot's foot is light** (0.6 kg, lower leg 1.9 kg), which probably explains much of the weaker hit. Training cannot change that. Where on the boot the ball is hit made no
  difference between 3 and 12 cm in front of the ankle.

## What was changed

- Full pay for ball speed now at 18 m/s, falling only above 24 m/s.
- From the backswing to the follow-through (about 0.3 s before to 0.15 s after contact) copying the recording counts for only 20%, so the leg may swing harder. Run-up and landing still follow it.
- Pay at contact for foot speed, for the hip moving up, and for the pelvis moving on through the ball ([`g1fk/power.py`](../g1fk/power.py)).
- Two kinds of shots: arched into a top corner, now asked for from every distance, or low-driven into a bottom corner. A low shot earns less the higher it rises above the flattest path that still gets there.
- Contact stays on the inside of the boot. It is as efficient as the laces, and the finesse style was asked for by the project's owner.

## What came of it

| | v39 | Final policy |
|---|---|---|
| Boot speed at contact | 13.4 m/s | 17.8 m/s |
| Ball speed, free kicks from 17 to 20 m | 16.3 m/s | 19.6 m/s |
| Pelvis still moving at contact | 0.11 m/s | about 0.75 m/s (average in training) |
| Ball speed over boot speed | 1.10 | 1.08 |
| Time to the goal line from 18.5 m | 1.5 to 1.6 s | 1.1 to 1.2 s |

The boot now reaches the lower end of what professionals do with the inside of the foot. The hit itself did not get more efficient, as expected from the light foot. The knee is now at the top speed of its motor, so there
is little left to gain this way. The runs are described in the [training log](TRAINING_LOG.md).

## Sources

1. E. Kellis, A. Katis: Biomechanical characteristics and determinants of instep soccer kick, 2007. [PMC3786235](https://pmc.ncbi.nlm.nih.gov/articles/PMC3786235/)
2. S. Augustus, P. Mundy, N. Smith: Support leg action can contribute to maximal instep soccer kick performance, 2016. [Abstract](https://pubmed.ncbi.nlm.nih.gov/26954358/)
3. H. Shinkai and others: Comparison of ball impact characteristics between side-foot and instep kicking in soccer. [PDF](https://ojs.ub.uni-konstanz.de/cpa/article/view/1999/1867)
4. S. Augustus and others: Whole-body energy transfer strategies during football instep kicking, 2021. [University of Chichester](https://eprints.chi.ac.uk/id/eprint/5925/)
5. N. Smith: Soccer Kicking Biomechanics, lecture, 2020. [Video](https://www.youtube.com/watch?v=cWLLiAxjioM)
6. 7mlc: Long Range Shooting Tutorial, The Low Driven Shot, 2017. [Video](https://www.youtube.com/watch?v=U3RVQt9MW5k)
7. 7mlc: Low Driven Shooting Tutorial, 2022. [Video](https://www.youtube.com/watch?v=3u0FfNEWCgc)
