# Environment

One episode is one free kick: the robot stands behind a still ball and has 4 s to score without falling.
Code: `g1fk/scene.py` (field and robot), `g1fk/env.py` (episode logic), `g1fk/core.py` (observations, rewards, flight).

## Field and scaling

- The goal line is x = 0 and shots travel towards +x. Goal 2.6 m wide and 1.8 m high.
- 1.8 m is a full-size 2.44 m goal scaled by robot height (1.32 m robot / 1.8 m player). The width is narrower than
  scale (5.4 m) so that aiming matters. Shots are from 2-8 m, up to 60 degrees to either side.
- Ball: 0.43 kg, 0.22 m across, restitution 0.5, rolling deceleration about 0.38 m/s², quadratic air drag.

## Start of an episode

Randomised every time: distance, angle, aim point (up to 0.8 m either side of the goal centre), standing position
(± 4 cm in both directions), heading (± 7°) and every joint angle (± 0.06 rad). The ball starts about 36 cm in front
of the pelvis, in line with the right foot.

## End of an episode

A fall (pelvis below 0.45 m or tilted more than 60°), 4 s, or the ball being finished (crossed the line, out, or
stopped) once at least 1.5 s have passed since the kick, so that late falls count.

## Actions

23 joint targets at 50 Hz: `default pose + 0.25 rad x action`, tracked by PD controllers with the real motors' torque limits.

## Observations (90 numbers, in the robot's own frame)

| Range | Content |
|---|---|
| 0-5 | angular velocity, gravity direction |
| 6-74 | joint positions, joint velocities, previous action (23 each) |
| 75-83 | ball position relative to pelvis, ball velocity, ball position relative to right foot |
| 84-87 | direction and distance from ball to aim point |
| 88-89 | time left, whether the ball has been kicked |

The critic also sees pelvis velocity and height, foot velocities and heights, and the randomised physics values.
