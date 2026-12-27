# Training log

Every run is PPO on one RTX 2080 Ti. Runs 1-7 use rsl_rl 6.1 with 4,096 robots. "Attempts" are finished episodes, i.e. kicks.

## Run 1: `sanity` (v2)

| | |
|---|---|
| Purpose | Find bugs and reward exploits before a long run |
| Setup | From scratch, no randomised physics, curriculum from 2-2.5 m and ±8° up to 2-8 m and ±60° |
| Length | 19.8 min (time cap), 545,051 attempts, 60.1 M environment steps |
| Result | 97.4% goals, 0.0% falls over 9,800 evaluation kicks on the full grid (`docs/data/eval_sanity.json`) |
| Weakest | 8 m from -60°: 77% |

How learning went: standing within about 2.5 minutes, touching the ball every time by 6, first goals at about 6, 63% of close
shots by 8, and the full range unlocked by about 12 minutes.

What was learned:

- **Body touches were a phase, not a stable exploit.** Up to half the episodes around minute 7 had the ball touched by
  something other than a foot. Goals like that never counted and each one costs 5 points; the rate fell to about 2%.
- **Physical plausibility** (`scripts/check_kick.py`): foot 7.2 m/s, ball 6.5 m/s, contact 0.28 s after the start.
  Two problems: the ankles used all of their 50 Nm, but Unitree's rev 1.0 URDF rates them at 35 Nm, and the
  kicking knee touched its 20 rad/s limit. Both are changed for the next run.

## Run 2: `full` (stopped)

| | |
|---|---|
| Setup | As run 1 with 35 Nm ankles, joint speed penalty, stricter aim, and random physics, delay and noise from the first step |
| Length | Stopped by hand after 11.0 min, 223,155 attempts, 29.4 M steps |
| Result | Still tapping the ball at about 1 m/s with 2% goals; run 1 was at about 80% by then |

Stopped because the goal changed to side-footed, curling shots at the corners. Learned on the way: hard conditions from
the first step slow down the discovery of a real kick, so randomisation now switches on at curriculum level 0.3.

## Run 3: `finesse` (stopped)

| | |
|---|---|
| Setup | Curling flight, rewards for side-footing, sidespin and hitting corners, random physics only from level 0.3 |
| Length | Stopped by hand after 9.7 min, 228,256 attempts, 28.8 M steps |
| Result | 8% goals, ball at 0.9-1.4 m/s, "inside" score down to -0.89: it poked the ball with the outside of the foot |

Stopped for two reasons. The body started square to the target, which makes a side-foot kick awkward, so the robot now
starts turned 34° away from the shot. And the ball was not a real football, see "Ball physics" in DECISIONS.md.

## Run 4: `curl`

| | |
|---|---|
| Setup | From scratch with the realistic ball and the side-on stance, stronger swing and shot-speed rewards |
| Length | 53.4 min, 978,167 attempts, 100.9 M steps, stopped by hand to add new goals. From minute 25 the GPU was shared with a game, 2-3x slower |
| Result | Full range reached at 21 min. 320 recorded kicks: 94-95% goals at 2.5-4.5 m, 69% at 7 m, no falls. About 28 rad/s of sidespin; the median bend was 2 to 47 cm depending on distance |

What was learned:

- **The inside-of-the-boot score went from -0.89 to 0.87.** The side-on stance is the likely main cause, but the ball physics and two
  reward weights changed in the same run, so this is not a clean comparison.
- **Scoring came first, curl followed.** Sidespin stayed near zero until about minute 15, then rose to 28 rad/s by minute 20.
- **What looked wrong** (`scripts/check_motion.py`, 40 kicks): the ball was struck 0.22 s after the start, without a wind-up, and the
  standing foot slid 18 cm. Shots also stayed low, peaking near 0.3 m. The next run targets all three.

## Run 5: `top` (stopped)

| | |
|---|---|
| Setup | Continued from run 4, with rewards for backswing, a planted foot and top-corner targets |
| Length | 17.1 min, 92,536 attempts, 10.1 M steps, stopped by hand. The GPU was shared with a game, about 5x slower |
| Result | No top corners, still kicking at 0.22 s |

Two causes. A bug: at the first curriculum height the top targets counted as low ones, so the height could never rise.
And habit: continuing from a policy that already snaps its kick did not unlearn the snap. Run 6 starts from scratch.

## Run 6: `topcorner`

| | |
|---|---|
| Setup | From scratch. Technique only counts for kicks after 0.2 s and fully after 0.6 s, backswing rewarded, foot sliding costs 4x more, top-corner targets |
| Length | 38.6 min, 831,572 attempts, 94.3 M steps, stopped by hand. The first 8 minutes shared the GPU with a game |
| Result | 320 recorded kicks: 88-98% goals including 88% at 7 m, one fall. Kick at about 0.56 s after a 0.8 m backswing |

What was learned:

- **Starting over worked where fine-tuning had not.** Run 5 did not add a wind-up in 17 minutes. Here the kick came at about 0.6 s as
  soon as the robot kicked reliably, although the foot was only drawn far back (over 0.6 m) from minute 31 on. Run 5 was also slower and had the target bug, and its wind-up rule was gentler, so the comparison is not clean either.
- **More goals from far out.** 7 m went from 69% to 88%, with a faster ball (about 10 m/s at its peak, from 8). The wind-up is the likely
  reason for both, but the rewards changed as well.
- **The foot-slide number was misleading.** It rose to 33 cm, but tracing one kick showed the standing foot within about 5 cm
  through the strike and trailing forward only afterwards.
- **Top targets were ignored.** At 0.6 m they were too close to the low ones (up to 0.5 m), and shots asked to go to
  1.2-1.45 m crossed at 0.39 m. Run 7 continues with the top targets starting higher.

## Run 7: `loft`

| | |
|---|---|
| Setup | Continued from run 6 with top targets starting at about 0.85 m and rising once 30% of them are hit |
| Length | 22.7 min, 602,272 attempts, 67.8 M steps, paused by hand for profiling |
| Result | Top targets rose to about 1.0 m, roughly 30% of them hit; about 75-85% goals overall during training |

## Run 8: `natural`

| | |
|---|---|
| Setup | Continued from run 7 with rewards for feet back together, relaxed arms and smooth joints, exploration noise reset to 0.4. 8,192 robots and the CUDA Graph learner in FP32 |
| Length | 50.6 min, 1,470,446 attempts, 196.8 M steps, stopped by hand |
| Result | Top targets reached their full height (1.45 m) after about 12 min. About 84% goals during training, and about 55% of the top-corner kicks scored near the aimed height |

What was learned:

- **The robot stands up properly after the kick.** The distance between the feet at the end of an episode fell from about 0.5 m to 0.24 m.
- **Exploration noise got in the way.** Its standard deviation grew from 0.40 to 1.18 during the run, because PPO's entropy bonus pays for randomness. The goal
  rate stayed flat for the last 35 minutes.

## Run 9: `smooth`

| | |
|---|---|
| Setup | Continued from run 8 with the entropy bonus cut from 0.004 to 0.0003, noise reset to 0.35, and twice the penalty for foot sliding and joint acceleration |
| Length | 43.5 min, 892,109 attempts, 119.0 M steps, stopped by hand to correct the boot friction |
| Result | About 95% goals during training, and about 87% of the top-corner kicks scored near the aimed height |

What was learned:

- **Less noise, more goals.** The noise shrank to 0.26. Goal rates during training include that noise, so part of the gain over run 8 is steadier kicks and not
  a better policy.
- **The boot had too much grip.** Friction between boot and ball had been 1.0 and not 0.6 in every run so far (see "Boot friction" in
  [DECISIONS.md](DECISIONS.md)). The results of runs 1 to 9 belong to that easier ball contact.

## Run 10: `grip` and `ground`

| | |
|---|---|
| Setup | Continued from run 9 with the corrected boot friction (`grip`), then also with the corrected ground contacts (`ground`, continued as `ground2` after a shutdown). Noise reset to 0.35, otherwise as run 9 |
| Length | `grip` 11.8 min, 253,667 attempts, 34.6 M steps. `ground` 9.6 min, 267,047 attempts, 36.1 M steps. Both stopped by hand. `ground2` 45.0 min, 1,526,023 attempts, 202.1 M steps, time limit |
| Result | `ground` was back at 96% goals and 80% of the top-corner kicks during training when it was stopped. `ground2` scored 99.2% of 9,800 evaluation kicks, 98.1% with randomised physics |

What was learned:

- **Less grip first cost spin.** Sidespin fell to about 12 rad/s when the friction was corrected and was back at about 22 rad/s within ten minutes.
- **The feet had been standing on the ball's ground too** (see "Ground under feet and ball" in [DECISIONS.md](DECISIONS.md)). On the corrected ground the run 9
  policy scored 74% of 192 kicks, against 92% before.

## Run 11: `human` and `human_smooth`

| | |
|---|---|
| Setup | From scratch, with a reward for moving like a recorded human kick. Then a smoothing stage with little noise and the continuous-kick rewards |
| Length | `human` 120.0 min, 4,182,702 attempts, 596.1 M steps, time limit. `human_smooth` 25.2 min, 829,579 attempts, 123.5 M steps, stopped after 25 min without progress |
| Result | 58.0% of 9,800 evaluation kicks scored, 12.8% falls. From 2 m 94%, from 8 m 24%. Not used further |

What was learned:

- **It moves its arms and body more, but it kicks worse.** The ball leaves at about 4 m/s, against about 10 m/s in the other runs, and the targets never rose off the ground.
- **It hops and slides.** The planted foot moves 0.82 m on average, against 0.20 m in run 12. High rewards for a continuous kick did not show this, the recorded motion did.

## Run 12: `flow`

| | |
|---|---|
| Setup | Continued from `ground2` with three rewards for one continuous kick (see "One continuous kick" in [DECISIONS.md](DECISIONS.md)), noise reset to 0.4 |
| Length | 25.0 min, 877,855 attempts, 116.4 M steps, stopped after 25 min without progress. With all runs it builds on: 6,720,991 attempts, 867.1 M steps, 4.1 h |
| Result | 98.7% of 9,800 evaluation kicks scored, 97.2% with randomised physics, 0.05% falls |

What was learned:

- **The hesitation is gone.** Over 12 top-corner kicks the foot now speeds up all the way to the ball (0.6 to 5.7 m/s). Before, it went from 2.6 down to 0.9 and up to 5.4 m/s.
- **The leg follows through.** It reaches 52 cm past the ball, before 27 cm, and is set down 37 cm past it, before 12 cm.
- **It cost about half a percent of goals:** 98.7% against 99.2%. The weakest spot is 8 m from the far right (60°) at 85%, before 89%.
- **A wall still stops it.** With two players in the way 35% go in, and 5% when the wall stands in the line of the shot. No run was trained against a wall.

## Run 13: `mimic` and `mimic2` (stopped)

| | |
|---|---|
| Setup | From scratch on the corrected physics (see "Realistic kicks and motors" in [DECISIONS.md](DECISIONS.md)): learn a recorded human run-up and kick, with little reward for scoring. `mimic2` continued from `mimic` |
| Length | `mimic` 27.8 min, 543,900 attempts, 76.5 M steps. `mimic2` 17.6 min, 220,708 attempts, 46.7 M steps. Both stopped by hand |
| Result | No goals. The robot walks up to the ball like the recording, but does not kick it |

What was learned:

- **`mimic` froze beside the ball for a second and then tapped it at 0.7 m/s.** The recording waited at the moment of contact until the ball was touched, so standing in that
  pose kept earning style rewards. With a run-up the recording now never waits.
- **`mimic2` left out the swing.** It walked up, set its foot down and nudged the ball at 0.6 m/s. A robot that holds its kicking leg still keeps about 90% of the style
  rewards, because the swing is short and is averaged with all other joints. The kicking foot now has its own reward for place and velocity, and an attempt ends when it is
  too far from the recorded swing.

## Run 14: `mimic3`, `mimic4` and `strike`

| | |
|---|---|
| Setup | Continued from `mimic2` over the full range of positions, with a reward for the recorded swing of the kicking foot (`mimic3`). Then with the swing lifted clear of the ground (`mimic4`), and then with attempts ending when the ball is not hit and more reward for the shot (`strike`) |
| Length | `mimic3` 11.6 min, 415,608 attempts, 33.3 M steps. `mimic4` 13.6 min, 286,138 attempts, 38.1 M steps. `strike` 36.4 min, 794,687 attempts, 105.3 M steps. All stopped by hand |
| Result | The first natural kick: run-up, swing with a lean, high follow-through. At the end of `strike` 76% of the training kicks were goals. 22 of 36 recorded kicks were goals, and 29 of the 36 ended in a fall 2.3 to 3.4 s after the kick |

What was learned:

- **The recording itself blocked the swing.** Its toe went 5 mm into the ground just before contact, which the robot could not copy. In `mimic3` 41% of attempts touched the ball at
  most. With the foot lifted, `mimic4` learned the whole swing in about 10 minutes.
- **The full swing first went past the ball.** All 36 recorded kicks of `mimic4` missed it and fell. Ending an attempt that does not send the ball off fixed that within 5 minutes.
- **The strike is realistic.** After 15 minutes of `strike`, over 512 kicks: 10 ms contact, ball 7.1 m/s from a boot at 7.9 m/s, motors within their torque and speed limits.
- **It fell once the training attempts would have ended.** They stopped 2 s after the kick, so standing longer was never practised. The next run goes on to the end of the episode.

## Run 15: `aim`

| | |
|---|---|
| Setup | Continued from `strike`: attempts last until 3.6 s after the kick, full reward for aiming, targets raised step by step towards the top corners, randomised physics |
| Length | 56.0 min, 632,301 attempts, 146.7 M steps. Stopped by hand to move to a full-size goal |
| Result | After 25 min 36 of 36 recorded kicks were goals without a fall, at about 9 m/s. At the end 88% of the training kicks were goals, 45% of those aimed at a high corner, with the height at 100% of the top corner |

What was learned:

- **Practising the whole time after the kick fixed the falls.** 29 of 36 kicks ended in a fall before, none after 25 minutes.
- **The movement stayed human while it learned to aim.** The rewards for following the recording rose during the run.

## Run 16: `real`

| | |
|---|---|
| Setup | Continued from `aim` at a full-size goal, from 5 m outwards to 16.5 m as it improved |
| Length | 21.2 min, 212,090 attempts, 55.4 M steps. Stopped by hand to go on to 20 m |
| Result | 86% goals in training at the full range. After 15 minutes 31 of 36 recorded kicks were goals and none fell, but only 3 of 6 from 16 m |

What was learned:

- **It learned to kick harder by itself.** The ball went from about 10 to 11.8 m/s. The result is the same with 8 and 16 physics substeps (64.3% and 63.5% goals over the full range), so it is not a step-size error.
- **The knee is now the limit.** It reaches 95% of its top speed (median), and in a quarter of the kicks a joint briefly goes past its top speed. All motors together peak at about 3 kW for a moment. The simulation has no battery limit, so whether the real robot can supply that is not known.
- **Aim is the weak point at long range.** Goals from 16 m crossed the line 1.2 m from the target (median), against 0.1 m from 8 m.

## Run 17: `far`

| | |
|---|---|
| Setup | Continued from `real`, from 5 up to 20 m |
| Length | 47.1 min, 489,195 attempts, 125.8 M steps. Stopped by hand to train goals without a bounce |
| Result | 84% goals in training at the full range. After 40 minutes 34 of 36 recorded kicks were goals and none fell; from 18 m 4 of 6 |

What was learned:

- **Shots at the top corner stay too low.** They crossed the line at 1.3 m when aimed at 2.0 m. The kick has to get steeper, and the reward gave little reason for that.
- **The reward asked for bouncing goals.** Beyond 9 m the targets were on the ground, and power above 5 m/s earned nothing.
- **The robot fell off the edge of the ground.** A test over all distances found 100% falls straight on from 20 m and none from 30 degrees. The ground ended 20 m from the goal, right under the run-up. Runs 17 and 18 trained with this fault. Their long kicks near 20 m were lost, the rest is not affected.

## Run 18: `air`

| | |
|---|---|
| Setup | Continued from `far` with rewards for goals that fly in, 80% of kicks from 5 to 11.5 m and 65% at a top corner |
| Length | 6.2 min, 51,517 attempts, 14.1 M steps. Stopped by hand to fix the ground |
| Starting point | Before this run almost all goals from 5 and 6 m flew in, 60 to 85% from 8 m, 0 to 15% from 11 m and none from further away (20 kicks per spot) |

## Run 19: `fly`

| | |
|---|---|
| Setup | Continued from `air` on ground that reaches under every run-up |
| Length | 13.5 min, 129,050 attempts, 34.1 M steps. Stopped by hand to add the shooting technique |
| Result | 89% goals in training. In the last batch 73% of all kicks were goals that flew in without a bounce, and the ball left at 13.7 m/s, up from about 12 |

What was learned:

- **Paying for power gave power.** With full reward up to 10 m/s instead of 5, the ball got about 1.7 m/s faster within 15 minutes.

## Run 20: `form`

| | |
|---|---|
| Setup | Continued from `fly` with the reward for shooting technique |
| Length | 44.3 min, 398,029 attempts, 103.2 M steps. Stopped by hand to practise longer flights |
| Technique | Lean back at contact from 21 to 12 degrees, chest 27 cm behind the ball instead of 38, standing ankle 10 cm behind it instead of 17 (36 recorded kicks each, against run 17) |
| Result after 32 min | 88% goals over all distances and angles (1,120 kicks), 68% without a bounce, no falls. From 11 m 95 to 100% flew in, from 14 m 60 to 95%, from 20 m 0 to 20% |

What was learned:

- **Better technique went with more power, not less.** The ball leaves at 14.5 m/s, up from 14.2. It is 1.11 times as fast as the boot. The numbers are the same with 8 and 16 physics substeps, and no joint passes its top speed.
- **From straight in front and far away it misses most.** From 18 m it scored 45 to 75% on one side and 95% on the other.

## Run 21: `power`

| | |
|---|---|
| Setup | Continued from `form`, 80% of the kicks from 5 to 16.5 m, sliding feet cost twice as much |
| Length | 45.1 min, 440,901 attempts, 114.4 M steps. Stopped by itself after 45 min without progress |
| Result | 84% goals over all distances and angles (1,120 kicks), 69% without a bounce, no falls. From 5 to 8 m 99 to 100%, but from 14 m only 81% (97% before) |

What was learned:

- **Exploration noise was the limit.** The small bonus for randomness had let it grow from 0.34 to 0.46. Sideways the shots followed the target almost exactly. In height they moved only half as far as the target did.

## Run 22: `precise` (final policy until v42)

| | |
|---|---|
| Setup | Continued from `power` with exploration noise reset from 0.46 to 0.12 and no bonus for it, sensor errors of 0.005 instead of 0.02, top corners at most 2.0 m high |
| Length | 119.9 min, 1,089,102 attempts, 284.3 M steps. Stopped by itself after 45 min without progress |
| Result | 97.8% goals, 85.1% without a bounce, 0.07% falls over 11,200 test kicks from 5 to 20 m and up to 45 degrees to either side |
| With random physics and delays | 93.8% goals, 76.8% without a bounce, 0.28% falls over 11,200 kicks |
| Weakest | 14 m (95.3%). From 20 m only 57% fly in without a bounce |
| Physics check | Boot 13.4 m/s, ball 14.7 m/s, contact 10 ms. No joint passes its top speed. The numbers are almost the same with 8 and 16 physics steps |

Together with all the runs it builds on, the policy practised 5,703,226 kicks and 1.18 billion steps in 7.7 hours of training.

What was learned:

- **Lowering the noise helped more than more training.** Goals went from 84 to 97% within 40 minutes, and shots without a bounce from 18 m from 29 to 74%. Part of this may come from the slightly lower top corners. The learner had stopped improving because its own randomness hid the effect of
  small corrections.
- **The physics check had a mistake.** It stopped 2 s after the kick, before the longest shots arrived, and reported 86 to 88% goals. With whole episodes it agrees with the main test.
- **Still not solved:** the standing foot slides 5 cm before contact and about 12 cm in total afterwards, and the chest stays about 31 cm behind the ball.

## Runs 23 to 26: `polish`, `driven`, `driven2`, `driven2b`

| Run | Setup | Length | Result |
|---|---|---|---|
| `polish` | From `precise`, sliding feet cost ten times as much, more reward for curl | 21 min, cut off by a shutdown | Never tested, not used |
| `driven` | From `precise` with the rewards for power and for low-driven shots, copying the recording counts for 20% around the strike, noise 0.25 | 57.0 min, 461,986 attempts | Ball at 18.1 m/s. 84.1% of free kicks from outside the box, 95.0% of penalties |
| `driven2` | From `driven`, double reward for power, noise 0.22 | 9 min, stopped by hand | Continued as `driven2b` |
| `driven2b` | From `driven2`, same settings | 36.0 min, 312,431 attempts | Ball at 19.6 m/s, but only 65.9% of free kicks and 73.2% of penalties |

What was learned:

- **Asking for power gave power again.** The ball went from 16.3 to 19.6 m/s, and the goal rate paid for it.

## Run 27: `driven3`

| | |
|---|---|
| Setup | From `driven2b`, single reward for power, noise 0.10, no bonus for it |
| Length | 66.0 min, 567,330 attempts, 149.6 M steps |
| Result | 81.2% of free kicks, 91.8% of penalties, ball at 19.4 m/s |

What was learned:

- **A rule for slow shots was wrong for fast ones.** The run seemed stuck at 75% goals, and a first test gave 59% of free kicks. At 19 m/s the ball is 0.4 m from the boot at the end of the control step in which it
  is hit, and touches further than 0.3 m from a foot counted as body touches, which void the goal. The contact forces showed that the boot had hit it. Runs 24 to 27 trained with this fault, and it cost them more the harder they shot. All numbers here are measured with the corrected rule.

## Run 28: `aimed`

| | |
|---|---|
| Setup | From `driven3` with the corrected rule. More reward for aim (25 and 30 instead of 10 and 12) and goals (16 instead of 8), less for speed and power, 40% instead of 20% of the kicks from beyond 16.5 m, noise 0.15 |
| Why | Low shots crossed the line about 0.35 m too far outside, at the post or past it. The predicted flight that the aim reward uses was checked and is exact, so the aim itself was off |
| Length | 42.1 min, 387,179 attempts, 102.4 M steps |
| Result | 88% goals in training, almost all of the gain within the first 5 minutes. In the test 80.2% of free kicks and 89.6% of penalties, no better than `driven3` |

## Run 29: `aimed2` (final policy)

| | |
|---|---|
| Setup | From `aimed` with noise 0.08 and no bonus for it |
| Length | 24.0 min, 219,617 attempts, 58.6 M steps |
| Result | 97.7% goals, 81.2% without a bounce, 0.04% falls over 11,200 test kicks from 5 to 20 m and up to 45 degrees to either side |
| With random physics and delays | 88.4% goals, 70.7% without a bounce, 1.00% falls over 11,200 kicks |
| Weakest | 18 m, 15 degrees to the right (82%) |
| Physics check | Boot 17.8 m/s, ball 19.0 m/s, contact 10 ms. In 81% of the kicks a joint goes over its top speed, the knee to about 102% of it |

Together with all the runs it builds on, the policy practised 7,720,717 kicks and 1.71 billion steps in 11.6 hours of training.

Against `precise`, both measured with the same test and rules:

| | `precise` | `aimed2` |
|---|---:|---:|
| Free kicks from outside the box (8,000) | 90.1% | 92.6% |
| of them without a bounce | 77.8% | 55.5% |
| Penalties (2,000) | 92.8% | 97.0% |
| All positions (11,200) | 96.2% | 97.7% |
| All positions, random physics (11,200) | 91.8% | 88.4% |
| Ball speed, free kicks | 16.3 m/s | 19.6 m/s |
| Asked for a top corner, goal above 1.6 m, from 17 / 18.5 / 20 m | 35 / 26 / 22% | 59 / 50 / 40% |
| The same from 11 m | 78% | 23% |

The rates given for `precise` under run 22 and in the README until v42 are higher (96.0% of free kicks, 97.8% of all positions). That test asked for top corners only where a ball at 12.5 m/s could reach them. Since v40 it asks
for them from everywhere, which is harder.

What was learned:

- **Low noise decided it again,** as in run 22. The same rewards with more noise brought nothing in the test.
- **The goal rate hides a shortcut.** From 11 m the robot answers most requests for a top corner with a low shot, which scores more safely. That was only found by looking at the height at which the ball crosses the line.
- **Still not solved:** low shots from far away mostly bounce, high penalties, and the knee is at the limit of its motor.
