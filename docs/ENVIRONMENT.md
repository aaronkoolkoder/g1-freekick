# Environment

One episode is one free kick: the robot runs up to a still ball, shoots at a point near a post and has to stay on its feet.

| File | Content |
|---|---|
| `g1fk/scene.py` | field, goal, ball, robot and motors |
| `g1fk/env.py` | start positions, contacts and goals, curriculum, randomisation (all settings are in `DEFAULTS`) |
| `g1fk/core.py` | observations, rewards and flight prediction |
| `g1fk/style.py` | the recorded run-up and kick, and the rewards for moving like it |
| `g1fk/blockers.py` | goalkeeper and wall for the tests |

This page describes runs 19 and later. Runs 1 to 15 used a small goal (2.6 x 1.8 m) and shorter shots, runs 1 to 9 also the wrong boot friction.
What changed when is in the [training log](TRAINING_LOG.md).

## Field

- The goal line is x = 0 and shots travel towards +x. The goal has the size in the rules of football: 7.32 m wide and 2.44 m high inside the frame.
- Shots are from 5 to 20 m, up to 45° to either side. The robot is 1.32 m tall, about three quarters of a player.

## Ball

Size 5: 0.43 kg and 0.22 m across. It is modelled as a hollow shell, so it spins up like a football and not like a solid ball.

| Property | Model | Check |
|---|---|---|
| Bounce and impact | contact time constant 0.023 s, damping ratio 0.16 | a 2 m drop rebounds 0.76 m on average (FIFA turf test: 0.60-0.85 m); the boot touches the ball for about 10 ms (about 9 ms in high-speed footage) |
| Rolling | rolling friction 0.0187 m, sliding friction on the ground 0.6 | rolls 7.3 m in FIFA's ramp test (4-8 m allowed) |
| Sidespin on the ground | slowed by about 7 rad/s every second | from friction and an assumed contact patch of 1.5 cm, not measured |
| Air drag | coefficient 0.45 for slow shots, falling to 0.2 around 12 m/s | shape and values from wind-tunnel studies |
| Curl | sideways force from spin; lift coefficient equals spin ratio (surface speed / ball speed), at most 0.35 | simplified from published measurements |

Bounce and roll are measured in `scripts/calibrate_ball.py`. Single bounces scatter between 0.63 and 1.0 m, depending on where in a physics step the ball lands. Air forces are updated 50 times a second. The ball has its own
invisible ground plane, so that it can bounce without making the ground under the robot's feet springy.

`scripts/check_physics.py` looks at the kick itself: speed of boot and ball, contact time, motor limits and sliding feet, with 8 and with 16 physics steps per control step.

## Friction

Genesis uses the larger friction value of the two things that touch.

| Contact | Friction |
|---|---|
| Boot on ball | 0.6 |
| Foot on ground | 1.0, randomised 0.7-1.3 |
| Ball on ground | 0.6 |

## Robot and actions

Unitree G1 with 23 joints. Physics runs at 400 Hz (eight 2.5 ms steps per control step) and the policy at 50 Hz. The policy outputs 23 joint
targets, `default pose + 0.25 rad x action`, which PD controllers follow within the limits of the motors:

| Joints | Stiffness (Nm/rad) | Damping (Nm s/rad) | Torque limit (Nm) | Top speed (rad/s) |
|---|---:|---:|---:|---:|
| hip pitch, hip yaw, waist | 100 | 2.5 | 88 | 32 |
| hip roll | 100 | 2.5 | 88 | 20 |
| knee | 150 | 4 | 139 | 20 |
| ankle pitch and roll | 40 | 2 | 35 | 30 |
| shoulder, elbow | 40 | 1.5 | 25 | 37 |
| wrist roll | 20 | 1 | 25 | 37 |

A real motor gets weaker as it turns faster. Here it gives full torque up to half of its top speed, and from there the torque falls to zero at top speed. The limits
are updated 200 times a second. The inertia of the spinning motor parts is included. There is no battery model: the peak of about 5.5 kW during a kick was never checked against
what the real battery can deliver.

Training simulates 8,192 robots at once, with up to 10 iterations of the contact solver per physics step.

## Start of an episode

- **Position of the ball:** distance and angle are drawn at random. 80% of the kicks are from 5 to 16.5 m, 20% from further away (60% and 40% in the last two runs).
- **Aim point:** 2.5-3.3 m to the left or right of the goal centre, near a post (the inside of the post is at 3.66 m), and
  never down the middle. See "Aim height".
- **Run-up:** the robot starts 1.2 m behind the ball, in the pose and with the speed of the recording. It meets the ball 2.2 s later.
- **Practice starts:** in training only 35% of the episodes begin at the start of the run-up. The others begin at a random later moment of the recording, so that the kick itself is
  practised more often. Tests always use the whole run-up.

## End of an episode

A fall (pelvis below 0.45 m or tilted more than 60°), the end of the time (6.8 s), or the ball being finished (crossed the line, out, or stopped) once
the robot has kept its balance for a while after the kick (3.6 s in the last runs). In training an episode also ends early when the robot strays more than 0.6 m from the recorded path, when its foot is
more than 0.9 m from the recorded swing, or when it has not hit the ball at 3 m/s or more shortly after contact was due.

A goal counts if the ball crosses between the posts and under the bar without having touched any part of the robot except a foot.
Contacts are inferred: a sudden change in ball speed near the robot is a foot touch if a foot is within 30 cm and a body touch otherwise. **A goal without a bounce** ("air goal") is
one where the ball never touched the ground on its way.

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

During training a second network, the critic, judges how well things are going. It gets extra numbers that a real robot could not
measure, such as pelvis velocity and height, foot velocities, and the randomised physics values. It is not needed after training.

## Moving like a person

The style of the kick comes from a recorded human free kick (source and licence are in the [README](../README.md)). `scripts/make_reference.py` turns it into joint angles for the G1.
The robot is rewarded for staying close to it, and a separate group of rewards asks for the goal. The recording has no ball and knows nothing about aiming, so where the ball goes is learned.

| Reward per second | Weight | Full when |
|---|---:|---|
| `track_joints` | 2 | joint angles match (the kicking leg counts less around contact, to leave room for aiming) |
| `track_feet` | 1.5 | feet are in the same place relative to the pelvis |
| `track_tilt`, `track_heading` | 0.5 each | the body leans and turns the same way |
| path | 2 | the pelvis is on the recorded path to the ball |
| swing | 4 + 4 | the kicking foot is at the recorded place, with the recorded velocity |

**Technique.** The recording leans back 14° at contact, and the learned kick at first leaned back 21°, with the chest 38 cm behind the ball. Coaches teach to keep the chest over the ball for power, so
two more rewards act within 0.08 s of contact:

| Reward per second | Weight | Full when |
|---|---:|---|
| trunk | 50 | it leans back 3° for low shots and 12° for top corners |
| standing foot | 20 | its ankle is 10 cm behind the centre of the ball, so that the toes are level with it |

The targets are my choice. Skilled players were measured leaning back 13° for low and 17° for high shots (Prassas et al. 1990).

## Rewards for the shot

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
| `shot_speed` | 8 | ball speed towards the target, full at 18 m/s, falling again above 24.0 m/s |
| `shot_aim` | 10 | predicted crossing point: average of `close` for the sideways and the height error |
| `inside` | 6 | struck with the inside of the right boot, full at a cosine of 0.7 |
| `curl` | 5 | sidespin that bends the ball to the left, full where more spin would add no more bend at that speed |
| `backswing` | 5 | how far the right foot was drawn back behind the ball: nothing at 0.46 m, full at 0.71 m |
| `goal` | 8 | scored |
| `accuracy` | 12 | scored: `close` for the distance between crossing point and aim point |
| `body_touch` | -5 | ball touched by anything but a foot |
| `fall` | -15 | fell |

<!-- end of rewards -->

**With the run-up some weights are different.** `pose` and `arms` are off, because the recording takes their place. The last runs also used `upright` 0.2, `swing` 1, `joint_acc` -0.0005 and
`foot_slip` -3, and multiplied the rewards for moving like the recording by 3 and the one for the swing by 2.

**No bounce.** A bouncing ball gives a goalkeeper more time. Two more rewards are paid once per kick: 10 for a shot predicted to reach the goal line through the air, fading to nothing 3 m short of it,
and 10 for a goal that did not touch the ground.

**Judging a shot.** Five control steps (0.1 s) after first contact, a flight model predicts where the ball will cross the line. This
rewards the kick close to the moment that caused it. A test compares the model with the simulator: without a bounce it has to be within 5 cm. After a bounce it is less exact. `goal` and `accuracy`
use the simulated ball, not the prediction.

## Aim height

Half of the kicks (65% until run 22) aim at a top corner where the ball can get there, up to 2.0 m high for the centre of the ball, so that its upper edge is 0.33 m under the bar. The others aim low, at 0.2-0.7 m.

A high target is only asked for where a ball at 16.5 m/s (12.5 until run 22) could reach it: its height is limited to the highest point that speed can reach at
that distance. That now covers every distance up to 20 m. From 16.5 m on the low targets lie at 0.11-0.3 m, because the ball may arrive along the ground.

## Curriculum

The early runs started close to the goal and moved further away as the goal rate rose (`level` for distance and angle, `loft` for the height of the top corners). The last runs
continued from those and used the full range from the start.

## Randomisation

| Quantity | Range |
|---|---|
| Ball mass | 0.40-0.46 kg |
| Friction under the feet | 0.7-1.3 |
| Motor strength (stiffness of the PD controllers) | 90-110% |
| Action delay | 20 ms in half of the episodes |
| Observation noise | standard deviation 0.02 on every (scaled) input, 0.005 since run 22 |

## Goalkeeper and wall

`scripts/evaluate.py` and `scripts/record_kicks.py` can add opponents. The policy does not see them and was not trained against them.

- `--keeper easy|medium|hard` (or `DELAY,SPEED`) adds a scripted goalkeeper, 1.88 m tall. It starts on the bisector of the shooting angle, slides along the line and stretches its gloves up to 0.9 m
  from the shoulder to where it predicts the ball will pass. Tests check that it can reach every corner. It does not know the aim point.
- `--wall N` places N players, 1.32 m tall like the robot, side by side in front of the near-post side of the goal. They stand 37% of the way to the goal, as for a 25 m free
  kick, but at least 1.2 m from the ball.

| Keeper | Reaction | Top speed |
|---|---:|---:|
| easy | 0.35 s | 2.5 m/s |
| medium | 0.25 s | 3.5 m/s |
| hard | 0.18 s | 4.5 m/s |

These values are my own estimates for people, not measurements. The medium keeper needs about 1 s from the middle of the goal to a ball in a corner.

Goals of the final policy, 900 kicks against each ([data](data/opponents_final.json)):

| Opponent | All | 6 m | 9 m | 12 m | High shots | Low shots |
|---|---:|---:|---:|---:|---:|---:|
| none | 100% | 100% | 100% | 99% | | |
| easy keeper | 99% | 100% | 100% | 99% | 99% | 99% |
| medium keeper | 100% | 100% | 100% | 99% | 100% | 99% |
| hard keeper | 95% | 100% | 100% | 84% | 94% | 95% |
| wall of 2 | 53% | 53% | 56% | 49% | | |

With the wall between ball and aim point 5% of 442 kicks scored, otherwise 99% of 458. Its shots are too flat to go over the wall, and in 12% of all
kicks against it the robot fell, most likely because the ball came back at it. The previous policy (until v42) shot at 13 to 15 m/s from there. It scored 83% against the medium and 70% against the hard keeper, and 44% with the wall in the way.

## How much the ball bends

Little. Median of the goals in a recording of 512 kicks ([data](data/bend.json)):

| Distance | Goals | Sidespin | Bend | Largest 10% |
|---|---:|---:|---:|---:|
| 11 m | 127 | 7 rad/s | 11 cm | over 21 cm |
| 17 to 20 m | 361 | 6 rad/s | 32 cm | over 55 cm |

Bend is how far the ball crosses the goal line from where its first direction pointed. At long range that includes bounces. The earlier standing kicks had about 28 rad/s of sidespin
and bent up to 38 cm from 6 m, but with too much grip on the boot and a contact that was too soft. Power and height came first for the final policy, and spin has only a small reward.

## Known simplifications

- Kicks are right-footed and always use the same run-up.
- The ball is exactly where the robot thinks it is, apart from the noise above.
- Training has no goalkeeper, wall or wind.
- The boot is a few rigid shapes. Its contact time with the ball is realistic, but spin and ball speed were never compared with a real kick by this robot.
- The standing foot slides a few centimetres before contact, which a studded boot on grass would not do.
