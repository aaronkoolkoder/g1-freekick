# Environment

One episode is one free kick: the robot stands behind a still ball and has 4 s to score without falling.

| File | Content |
|---|---|
| `g1fk/scene.py` | field, goal, ball, robot and motors |
| `g1fk/env.py` | start positions, contacts and goals, curriculum, randomisation (all settings are in `DEFAULTS`) |
| `g1fk/core.py` | observations, rewards and flight prediction |

## Field and scaling

- The goal line is x = 0 and shots travel towards +x. The goal is 2.6 m wide and 1.8 m high inside the frame.
- 1.8 m is a full-size 2.44 m goal scaled by robot height (1.32 m robot, 1.8 m player). The width is narrower than scale
  (5.4 m) so that aiming matters.
- Shots are from 2 to 8 m, up to 60° to either side.

## Ball

Size 5: 0.43 kg and 0.22 m across. It is modelled as a hollow shell, so it spins up like a football and not like a solid ball.

| Property | Model | Check |
|---|---|---|
| Bounce | contact time constant 0.05 s, damping ratio 0.18 | a 2 m drop rebounds 0.77 m (FIFA turf test: 0.60-0.85 m) |
| Rolling | rolling friction 0.0187 m, sliding friction on the ground 0.6 | rolls 7.3 m in FIFA's ramp test (4-8 m allowed) |
| Air drag | coefficient 0.45 for slow shots, falling to 0.2 around 12 m/s | shape and values from wind-tunnel studies |
| Curl | sideways force from spin; lift coefficient equals spin ratio (surface speed / ball speed), at most 0.35 | simplified from published measurements |

Bounce and roll are measured in `scripts/calibrate_ball.py`. Air forces are updated 50 times a second. The ball has its own
invisible ground plane, so that it can bounce without making the ground under the robot's feet springy.

**The kick itself is not calibrated.** The ball was tuned on drops and rolling, not on being struck. The boot is a few rigid capsules, and contact time, spin and
ball speed were never compared with a real kick.

## Friction

Genesis uses the larger friction value of the two things that touch.

| Contact | Friction |
|---|---|
| Boot on ball | 0.6 |
| Foot on ground | 1.0, randomised 0.7-1.3 |
| Ball on ground | 0.6 |

**Runs 1 to 9 had the wrong boot friction.** The robot's own value had stayed at 1.0 without being noticed, so the boot gripped the ball with 1.0 (0.75-1.19 with
randomisation) and not with 0.6. A grippier boot makes it easier to spin and steer the ball, so goal rates, spin and bend from those runs
do not carry over to the corrected simulation. Training continued from run 10 on with the right value.

## Robot and actions

Unitree G1 with 23 joints. Physics runs at 200 Hz (four 5 ms steps per control step) and the policy at 50 Hz. The policy outputs 23 joint
targets, `default pose + 0.25 rad x action`, which PD controllers follow within the torque limits of the motors:

| Joints | Stiffness (Nm/rad) | Damping (Nm s/rad) | Torque limit (Nm) | Speed limit (rad/s) |
|---|---:|---:|---:|---:|
| hip pitch, hip yaw, waist | 100 | 2.5 | 88 | 32 |
| hip roll | 100 | 2.5 | 88 | 20 |
| knee | 150 | 4 | 139 | 20 |
| ankle pitch and roll | 40 | 2 | 35 | 30 |
| shoulder, elbow | 40 | 1.5 | 25 | 37 |
| wrist roll | 20 | 1 | 25 | 37 |

Training simulates 8,192 robots at once from run 8 on (4,096 before), with up to 10 iterations of the contact solver per physics step.

The torque limit is enforced by the simulator. The speed limit is not: going over 90% of it costs reward.

## Start of an episode

- **Position:** distance and angle are drawn from the range the curriculum allows.
- **Aim point:** 0.70-1.05 m to the left or right of the goal centre, near a post (the inside of the post is at 1.3 m), and
  never down the middle. See "Top corners" for the height.
- **Stance:** the ball lies 42 cm ahead of the pelvis along the line to the aim point and 11 cm to the right, in line with the right foot.
  The body is turned 0.6 rad (34°) to the right of the shot, so that the inside of the right boot faces the target.
- **Variation:** ± 4 cm in both directions, ± 0.12 rad (7°) in heading and ± 0.06 rad in every joint.

## End of an episode

A fall (pelvis below 0.45 m or tilted more than 60°), 4 s, or the ball being finished (crossed the line, out, or stopped) once
2 s have passed since the kick, so that late falls count and the robot has time to stand up straight again.

A goal counts if the ball crosses between the posts and under the bar without having touched any part of the robot except a foot.
Contacts are inferred: a sudden change in ball speed near the robot is a foot touch if a foot is within 30 cm and a body touch otherwise.

## Observations

The policy sees 90 numbers, in the robot's own frame:

| Index | Content |
|---|---|
| 0-5 | angular velocity, gravity direction |
| 6-74 | joint positions, joint velocities, previous action (23 each) |
| 75-83 | ball position relative to the pelvis, ball velocity, ball position relative to the right foot |
| 84-87 | direction and distance from the ball to the aim point |
| 88-89 | time left, whether the ball has been kicked |

The ball position comes straight from the simulator. There is no camera.

During training a second network, the critic, judges how well things are going. It gets 17 more numbers that a real robot could not
measure: pelvis velocity and height, foot velocities and heights, whether the shot has been judged, and the randomised physics
values. It is not needed after training.

## Rewards

The rewards describe the kick that is wanted, and not only the result. Use of the inside of the boot, curl, wind-up and the relaxed posture each have their own
term, and the side-on stance is given by the starting position. How to move the joints to get there is learned.

`close(e) = 0.4 exp(-e²) + 0.6 exp(-(e / 0.25 m)²)` is 1 on target, with a wide part to guide and a narrow part for precision.

The tables are generated from `core.REWARDS` by `python scripts/reward_table.py`. The CUDA kernel has to be changed by hand with `core.py`, and
`tests/test_kernels.py` fails if they disagree.

<!-- rewards: written by scripts/reward_table.py -->

**Every step** (weights are per second)

| Term | Weight | What it measures |
|---|---:|---|
| `alive` | 1 | constant |
| `upright` | 1 | body not tilted |
| `height` | -20 | (pelvis height below 0.77 m)² |
| `approach` | 1 | before the kick: right foot within 20 cm of the ball, fading beyond that |
| `swing` | 4 | before the kick: `approach` x right foot speed towards the target, full at 4 m/s |
| `dawdle` | -2 | ball not kicked after 1.6 s |
| `stance` | 1.5 | after the kick: both feet on the ground and the body still |
| `pose` | 1 | joints close to the default pose; only 30% counts before the kick |
| `action_rate` | -0.08 | mean squared change in action |
| `joint_vel` | -0.0005 | sum of squared joint speeds |
| `torque` | -0.000004 | sum of squared torques |
| `joint_limit` | -5 | past 95% of a joint's range, or over 90% of its speed limit |
| `foot_slip` | -1.6 | squared sliding speed of a foot that is on the ground |
| `recover` | 3 | after the kick: feet back together, full when they are within 0.3 m of each other, nothing from 0.8 m |
| `arms` | -0.3 | sum of squared distances of the 10 arm joints from the relaxed pose |
| `joint_acc` | -0.004 | sum of squared changes in joint speed from one step to the next |

**Once per kick**

| Term | Weight | What it measures |
|---|---:|---|
| `shot_speed` | 8 | ball speed towards the target, full at 5 m/s, falling again above 11.5 m/s (technique over power) |
| `shot_aim` | 10 | predicted crossing point: average of `close` for the sideways and the height error |
| `inside` | 6 | struck with the inside of the right boot, full at a cosine of 0.7 |
| `curl` | 5 | sidespin that bends the ball to the left, full where more spin would add no more bend at that speed |
| `backswing` | 5 | how far the right foot was drawn back behind the ball: nothing at 0.46 m, full at 0.71 m |
| `goal` | 8 | scored |
| `accuracy` | 12 | scored: `close` for the distance between crossing point and aim point |
| `body_touch` | -5 | ball touched by anything but a foot |
| `fall` | -15 | fell |

<!-- end of rewards -->

**Natural motion.** `recover`, `arms` and `joint_acc` were added in run 8 because the earlier policies scored well but looked unnatural. In run 9 the
weights of `foot_slip` and `joint_acc` were doubled.

**Wind-up.** The five terms from `shot_speed` to `backswing` are multiplied by a factor that is 0 for a kick in the first 0.2 s
and rises to 1 at 0.6 s. Without it the robot snaps at the ball immediately.

**Judging a shot.** Five control steps (0.1 s) after first contact, a simple flight model predicts where the ball will cross the line. This
rewards the kick close to the moment that caused it. The model is on average 15 cm off for randomly spinning balls. `goal` and `accuracy`
use the simulated ball, not the prediction.

## Curriculum

Two difficulties run from 0 to 1 and are adjusted as episodes finish.

| | At 0 | At 1 | Goes up when | Goes down when |
|---|---|---|---|---|
| `level`: distance and angle | 2-2.5 m, ± 8° | 2-8 m, ± 60° | over 65% of kicks score | under 35% score |
| `loft`: height of top-corner targets | 0.6 m | 1.45 m | over 30% of top-corner kicks score within 0.3 m of the aimed height | under 10% do |

`level` moves by 0.02 per 2,000 kicks. `loft` moves at that rate scaled by the share of kicks aimed high.

## Top corners

Half of the kicks aim low (0.15-0.5 m). The other half aim high, up to 10 cm below the `loft` height. 1.45 m puts the centre of the
ball 0.35 m under the bar.

A high target is only asked for where a ball at 8.2 m/s could get there: its height is limited to the highest point that speed can reach at
that distance, ignoring drag. The full 1.45 m is possible up to about 5.3 m, and beyond about 6.4 m every target is low.

## Randomisation

Off at first, because learning to kick at all is slower with it. It switches on at `level` 0.3.

| Quantity | Range |
|---|---|
| Ball mass | 0.40-0.46 kg |
| Friction under the feet | 0.7-1.3 |
| Motor strength (stiffness of the PD controllers) | 90-110% |
| Action delay | 20 ms in half of the episodes |
| Observation noise | standard deviation 0.02 on every (scaled) input, with `--obs-noise 0.02` |

## Goalkeeper and wall

`scripts/evaluate.py` and `scripts/record_kicks.py` can add opponents. The policy does not see them and was not trained against them.

- `--keeper easy|medium|hard` (or `DELAY,SPEED`) adds a scripted goalkeeper that slides along the line and stretches its gloves to where it predicts the ball will
  pass. It sees the ball with a delay of 0.30, 0.22 or 0.15 s and moves at up to 1.2, 2 or 3 m/s. It does not know the aim point.
- `--wall N` places N players, 1.32 m tall like the robot, side by side in front of the near-post side of the goal. They stand 37% of the way to the goal, as for a 25 m free
  kick, but at least 1.2 m from the ball. There is no wall for shots under 3 m.

Goals of a policy from run 8 (`natural`, **with the old boot friction**), 450 kicks each from three distances and three angles (-30°, 0°, 30°):

| Opponent | All | 3 m | 4.5 m | 6 m |
|---|---:|---:|---:|---:|
| none | 92% | 99% | 89% | 88% |
| easy keeper | 87% | 99% | 90% | 72% |
| medium keeper | 64% | 99% | 76% | 18% |
| hard keeper | 50% | 98% | 50% | 1% |
| wall of 2 | 32% | 46% | 31% | 21% |
| wall of 2 and medium keeper | 27% | 47% | 29% | 5% |

- The keeper beats it from far out: the longer the ball flies, the more time there is to react.
- The policy does not play around the wall. With the wall between ball and aim point, 5% of 263 kicks scored; otherwise 71% of 187.

The data is in [opponents.json](data/opponents.json). TODO_FINAL: the same with the final policy.

## How much the ball bends

Sideways distance between where the ball crossed the line and where it was heading when it left the boot. These are goals in two recordings of 384 kicks each,
made during run 8, also **with the old boot friction**:

| Distance | Goals | Sidespin, rad/s | Bend, cm |
|---|---:|---:|---:|
| under 4 m | 64 and 63 | 29 and 27 | 2 and 2 |
| 4-6 m | 248 and 250 | 28 and 26 | 11 and 12 |
| 6 m and more | 61 and 60 | 30 and 30 | 36 and 38 |

The bend depends mostly on distance, because the ball needs time to curve. The data is in [bend.json](data/bend.json). TODO_FINAL: the same with the final policy.

## Known simplifications

- Kicks are right-footed and start from standing next to the ball. There is no run-up.
- The ball is exactly where the robot thinks it is, apart from the noise above.
- Training has no goalkeeper, wall or wind. The net does not affect it.
- The contact between boot and ball has not been checked against a real one (see "Ball").
