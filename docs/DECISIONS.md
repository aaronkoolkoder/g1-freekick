# Decisions

One line each: decision, then reason.

## Setup
- WSL2 with Ubuntu 24.04, stored on D: - C: had 18 GB free; D: is a hard disk, so installs and first loads are slow but GPU work is unaffected.
- The Ubuntu system is driven from Windows through `wsl.exe` - nothing extra to install inside it.
- CUDA 12.6 compiler with PyTorch 2.14.1+cu126 - versions must match, and this build still ships native sm_75 code.
- Genesis 1.7.0, rsl_rl 6.1.0 - current releases; rsl_rl is what the Genesis locomotion examples use.

## Robot
- Unitree's `g1_23dof.xml` from `unitree_mujoco` (commit 1eb6642, BSD 3-Clause, licence copied to `assets/g1`) - official model; 23 DoF has every leg joint plus waist yaw and arms for balance, without six wrist and waist joints that a kick does not need.
- Collision meshes replaced by capsules (`scripts/build_robot.py`) - Unitree's foot collides only through four 5 mm spheres, which cannot strike a ball sensibly; capsules sized from the foot mesh can, and are cheap.
- Collision masks allow only foot-ground, ball-anything and left leg-right leg - stops the legs passing through each other without paying for every self-collision pair.

## Field
- Goal 2.6 x 1.8 m, shots from 2-8 m - 1.8 m is a full-size goal scaled by robot height (1.32 / 1.8 m); the width is narrower than scale (5.4 m) so that aiming matters.
- Ball 0.43 kg, 0.11 m radius, friction 0.6 - size 5; bounce, roll, drag and curl are under "Ball physics".
- The ball has its own ground plane - it can bounce without making the contact under the feet springy.

## Episode
- An episode also runs until 2 s after the kick - ending at the goal line would hide falls that happen just after contact.
- A goal does not count if anything but a foot touched the ball.

## Simulation speed
- 4 physics substeps (5 ms) per 50 Hz control step - 2 substeps is 1.7x faster, but a foot at 8 m/s would move 8 cm between contact checks.
- Genesis's "decomposed" contact solver is forced (`env.sh`) - its autotuner decides from two samples; across runs at 4,096 robots it landed anywhere from 26k to 68k steps/s, against a steady 75k when forced. The other solver manages 19-21k.
- 4,096 parallel robots - 75k steps/s in 3.9 GB. In the simulator alone 8,192 gives only 18% more, but the full training loop gains 41% (73k against 52k steps/s), so from run 8 on it is 8,192. 12,288 collapses to 17k (total GPU memory use was 9.5 of 11 GB; cause not investigated).
- 10 solver iterations - 5 is about 7% faster, but the goal rate in that profile was 73% against 80-87% in most others. This is a hint and not proof: the profiles are short, keep training, and one with 10 iterations (6,144 robots) also gave 71%. The gain was too small to risk it.

## Training
- rsl_rl PPO - proven on legged robots and used by Genesis's own examples.
- The shot is rewarded shortly after contact from its predicted crossing point - rewarding ball speed over time would pay more for slow balls that stay in play longer.
- Early stop: no gain of 0.02 in (curriculum level + goal rate) for 60 minutes - the sum never drops just because shots get harder.
- Curriculum moves up when the running goal rate is above 65% and down below 35%.
- Kicks are right-footed - one ball position relative to the robot keeps v1 simple.

## Ball physics
- Hollow-shell inertia (2/3 m r^2) through `assets/ball/ball.xml` - Genesis's sphere is solid (2/5) and refuses a new inertia.
- Contact (0.05, 0.18) instead of (0.02, 0.2) - the old one was too stiff for 5 ms steps and returned up to 1.07x the impact speed at some drop heights. Now 0.52-0.66 over 19 heights from 0.2 to 2 m.
- Bounce and roll follow FIFA's Quality Pro turf tests: a 2 m drop rebounds 0.77 m (allowed 0.60-0.85) and the ramp roll is 7.3 m (allowed 4-8). Before, the ball rolled about twice too far.
- Drag coefficient 0.45 below and 0.2 above the drag crisis at about 12 m/s - wind-tunnel studies put it at 12-15 m/s and these shots are slower. Before: 0.25 throughout.
- Curl: lift coefficient equal to the spin ratio, capped at 0.35 - a simplification of published measurements.
- Known gap: the aiming hint uses a simple flight model that lands 15 cm off on average for randomly spinning balls, because Genesis's friction is slightly soft. Goals are judged on the simulated ball, not on this model.

## Video look
- Dark grey gridded room, black-and-white panelled ball, one orange accent for the aim ring and "GOAL" - keeps attention on the kick, and the panels make spin visible. The aim ring marks the point the policy was asked to hit.
- The set is visual only. The physics is the same as in training.

## Boot friction
- Boot on ball is 0.6 and feet on ground 1.0 - Genesis uses the larger friction of a pair, and the robot's own value had silently stayed at 1.0, so in runs 1-9 the boot gripped the ball harder than documented (0.75-1.19 with randomisation). Ground friction is now randomised through the ground, so it no longer changes the boot.

## Ground under feet and ball
- The collision bits of the robot and ball models are applied across the whole scene - by default Genesis applies them only inside each loaded model, so until run 10 the feet also stood on the ball's springy ground and the ball also hit the hard one. `tests/test_env.py` checks the real contacts now. On the fixed physics the run 9 policy fell from 92% to 74% goals (192 kicks without randomisation), so it was trained again.

## Learning from a human kick
- One recorded kick serves as a reference for the movement, not for the shot - rewards alone gave good goals but movement that looked made up. The kicking leg is released shortly before contact, because the recorded boot is turned out by 27 degrees only and would push the ball straight.
- The recording is not in this repository, only the script that converts it - it belongs to RoboNaldo (OpenDriveLab, MIT licence), and its source video is not named there.
- Curl is rewarded up to the spin where more would not bend the ball further at that speed, and no longer up to a fixed 30 rad/s - the lift of a spinning ball levels off.
- The soft speed limit went from 9.5 to 11.5 m/s and long shots are drawn more often - the curl needs distance to show.

## One continuous kick
- Two one-off rewards per kick, for a forward swing that never slows down before contact and for a leg that carries on 45 cm past the ball - after run 10 the foot hesitated on the way to the ball (2.6, then 1.0, then 5.4 m/s) and stopped 0.1 s after contact. They are paid once per kick, so swinging twice or holding the leg out earns nothing more.
- A third one-off reward, for where the kicking foot comes to rest after the kick, full at 20 cm past the ball's first position - slow-motion footage of a Messi free kick (Barcelona v Atletico) shows one sweep from the raised heel to the ball, a short low follow-through across the body, and the foot set down in front. The robot was only paid for feet close together afterwards, which made pulling the leg back the easy answer. The footage was only watched, nothing from it is used as training data.
- Not copied from the footage: the strong lean away from the ball - the reward does not ask for it, and it is unknown whether the G1 can hold it.

## Realistic kicks and motors
- The contact between boot and ball now lasts about 10 ms instead of 50 - high-speed footage of kicks shows 8 to 10 ms (Nunome et al., https://ojs.ub.uni-konstanz.de/cpa/article/view/5153/4730). With the soft contact the foot carried the ball: it left at 1.66 times the speed of the boot, now at 1.15 times (scripts/check_physics.py).
- 8 physics substeps instead of 4 - a contact this short gains energy at 4. At 16 the same policy gives nearly the same result (48% against 51% goals), so 8 is fine enough.
- Motors lose torque above half of their top speed and give none at top speed - before, only the torque was capped, and the knee swung at 160% of its top speed. Where the fall begins is an assumption, not a measured motor curve.
- Rotor inertia per motor type instead of 0.01 for every joint - 0.025 for knee and hip roll, 0.010 for the other hip joints and the waist, 0.007 for the ankles, 0.004 for the arms. Values as used in published G1 tracking work, not checked against a motor.
- **All results up to run 12 belong to the old, too generous physics.** The policy of run 12 drops from about 99% to about 50% goals with the corrected physics. It is not the final policy.

## A natural kick
- Learn the recorded human run-up and kick first, and only then to score - in run 11 both were learned at once and the result was neither a good kick nor a natural one. The likely reason is that a shot was worth far more than the movement.
- The kicking foot is rewarded on its own from 0.35 s before to 0.45 s after contact, and an attempt ends when the foot is 0.45 m from the recorded swing - a policy that skipped the swing kept about 90% of the other style rewards.
- The recording does not wait for the ball when there is a run-up - waiting paid the robot for freezing beside the ball.
- The recorded swing is lifted so that the boot passes about 4 cm above the ground - the robot's leg is not that of the person, and copied exactly its toe went 5 mm into the ground 0.04 s before contact and stopped the swing. With that fixed and the body held on the recorded path, the leg's motors reach 6 to 7 m/s at the foot, about the speed of the recording (6.6 m/s), within their limits.
- A run-up attempt ends when the swing has not sent the ball off at a set speed 0.14 s after contact was due - once the full swing was learned, the foot went past the ball, probably because hitting it pushes the foot off the recorded path.

## Full-size goal
- The goal is now 7.32 x 2.44 m, a real one, instead of 2.6 x 1.8 m - asked for by the project's owner. All results up to run 15 belong to the small goal.
- Kicks from 5 to 20 m, first only to 16.5 m - the limit was set for a ball at 9.7 m/s, which only just rolls in from 16.5 to 18 m. After 15 minutes at the big goal the ball left at 11.8 m/s, and at that speed it still rolls in from 20 to 22 m (core.predict_crossing). From beyond about 10 m it bounces or rolls in. A shot over a wall 9.15 m away stays out of reach.
- Beyond 9 m the aim points lie low - no shot this robot can take arrives high from there.
- Sidespin fades on the ground by about 7 rad/s each second - it never faded before, because the solver's torsional friction hardly acts on a rolling ball. The rate rests on an assumed contact radius of 1.5 cm.
- The shot prediction follows the simulator's rolling ball more closely - its curl on the ground was 0.6 times that of the simulator, which put long shots 26 cm off on average.

## Goals without a bounce
- A goal that never touches the ground earns 10 more, and a shot earns up to 10 for how close to the goal line it comes down - asked for by the project's owner: a bouncing ball gives the goalkeeper too much time.
- 80% of the kicks now start from 5 to 11.5 m, 20% from further away - without a bounce a ball at 11.8 m/s gets at most 11.5 m far, at 12.5 m/s 12.7 m. A free kick from 20 m would have to leave at about 16 m/s to fly all the way.
- Full reward for speed up to 10 m/s along the ground (was 5), less only above 14 m/s (was 11.5) - the old values gave nothing for more power and punished it above 11.5 m/s.
- 65% of the kicks aim at a top corner (was half), up to 9 m away - from there the ball has to leave at 33 to 41 degrees at 11.8 m/s.
- A bounce is an upward jump of the ball's vertical speed below 0.5 m, or a ball at ground height, between the kick and the goal line. Checked against the recorded paths of 32 shots.
- The ground is now 80 x 80 m instead of 40 x 40 m - it ended 20 m from the goal, and the run-up for the longest kicks starts behind that, so the robot dropped into nothing. Genesis documents `plane_size` as the drawn size only, but feet find no ground beyond it.

## Shooting technique
- A reward for the chest over the ball and the standing foot beside it, within 0.08 s of contact (`--technique`) - asked for by the project's owner. The robot leaned back 21 degrees at contact and its standing ankle was 17 cm behind the ball. The recording it learned from leans back 14 degrees at that moment.
- Wanted lean: 3 degrees back for low shots, 12 for top corners - skilled players lean back 13 degrees for low and 17 for high shots (Prassas et al. 1990, quoted in the review by Lees et al. 2010), and leaning back is said to cost ball speed (Orloff et al. 2008). A ball for the top corner has to rise, so there the chest cannot be fully over it.
- Standing ankle 10 cm behind the ball's centre - that puts the toes about level with the ball. The research does not name a best distance, only "beside and behind", so this number is my choice.

## Full-size goalkeeper
- The test goalkeeper is now 1.88 m tall, reaches 2.4 m high, dives low and covers the whole goal - the old one had the robot's 1.32 m and could move 1.2 m to each side, which says nothing in a goal 7.32 m wide.
- Easy, medium and hard react after 0.35, 0.25 and 0.18 s and move at up to 2.5, 3.5 and 4.5 m/s, reached after 0.3 s - my own estimates for people, not measured ones. Medium needs about 1 s from the middle to a ball in a corner.
- It still is not part of the training. The robot never saw it and does not know where it stands.

## More power, longer flights
- 80% of the kicks now start from 5 to 16.5 m (was 11.5), and top corners are asked for as far as a ball at 12.5 m/s can lift (was 10.5) - the ball now leaves at 14.5 m/s, which carries about 16.5 m through the air.
- Sliding feet cost about twice as much (`foot_slip` -3, was -1.6) - the standing foot still slid 5 cm before contact.

## Precision
- A last phase with little exploration noise (0.12 instead of 0.46), no bonus for it, and sensor errors of 0.005 instead of 0.02 - height was the weak part of the aim. The ball missed by 6 to 12 cm sideways but by 20 to 37 cm in height (up to 12 m), and an error of 1 cm in where the boot meets the ball turns the shot by about 5 degrees. Smaller sensor errors make the policy less ready for a real robot.
- Top-corner targets are now at most 2.0 m high instead of 2.15 - at 2.15 m the scatter put many balls over the bar, so the policy aimed lower than asked. Goal rates measured before and after this change are not strictly comparable.

## Final measurements
- The speed of the training loop was measured again with the settings of the last run (`--config`), 8,192 robots and 8 physics substeps - the older profile (4,096 robots, 4 substeps, no run-up) flattered the kernels, because cheaper physics makes their share larger.
- The policy in `policies/` holds only the actor and its input scaling (0.9 MB instead of 5.2) - that is all it needs to play. Continuing the training needs a checkpoint of your own.
- The highlight reel shows a well-aimed goal per spot and two misses picked at random, and its last card gives the measured goal rates - so the picked kicks are not mistaken for the average.
- Rings of equal width in the goal map - drawn to scale, the numbers at 5 and 6 m overlapped.

## Videos on a real pitch
- The pitch has its markings: goal area 5.5 m, penalty area 16.5 m, spot at 11 m, arc with 9.15 m radius, touchlines 68 m apart, lines 12 cm wide - asked for by the project's owner. They are drawn only and do not touch the physics.
- All free kicks in the videos start outside the penalty area (17 to 20 m), and there are two penalties - closer free kicks inside the box do not exist in football. The policy itself is unchanged and was trained from 5 to 20 m.
- For each spot the video shows a goal without a bounce if there is one, from the faster half, closest to its aim point. Only 65% of the free kicks from there score without a bounce, so the README gives both rates.
- No goalkeeper in the videos or the README any more - asked for by the project's owner. The tests against one stay in the environment notes.

## Two kinds of shots, and power
- The robot is to learn an arched shot into the top corner and a low-driven one into the bottom corner - asked for by the project's owner. Until v39 its low shots from 18 to 20 m rose above 3 m and dropped into the bottom corner, which gives a goalkeeper about 1.5 s.
- Power is rewarded the way studies of players describe it: foot speed, a push of the standing leg, the body moving on through the ball. Sources, numbers and comparison are in [KICK_POWER.md](KICK_POWER.md).
- Full reward for ball speed at 18 m/s along the ground, less only above 24 (was 10 and 14) - the old limits were set for finesse and held the robot exactly where it is, at about 14 m/s along the ground.
- Copying the recorded kick counts for only 20% around the strike - the recorded foot moves at 6.6 m/s, half as fast as the robot's already does.
- Top corners are asked for as far as a ball at 16.5 m/s can lift, which covers all 20 m (was 12.5).
- The interrupted run `polish` (sliding foot, more curl) was never evaluated. Its harder price for sliding (-30) is part of the new run.

## Hard shots off the boot were taken for body touches
- A touch counts as the boot's when the ball is within 0.30 m of it at the start or the end of the control step, not only at the end - at 19 m/s the ball is 0.4 m away by then. In run `driven3` this wrongly voided about 30 to 40% of the shots at the top corners from 14 m and further, and the training was punished for them as well.
- Checked with the contact forces of 1,500 kicks: the boot gives practically the whole push. The shin brushes the ball in every kick, with the current policy too.
- The policy of v37 hits softer and was hardly affected (0.2% of kicks).

## The harder shot is the final policy
- `aimed2` replaces `precise` - chosen by the project's owner after seeing both side by side. It scores more, shoots at 19.6 instead of 16.3 m/s and finds the top corner more often from free-kick range.
- What that costs is stated in the README: fewer goals without a bounce, few high penalties, a lower rate with random physics, and a knee that goes about 2% over its motor's top speed.
- `scripts/shot_types.py` also reports goals above 1.6 m - a goal rate alone does not show whether a shot at the top corner was a high one.
