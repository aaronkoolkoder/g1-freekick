# g1-freekick

![The robot runs up and shoots into the top corner](media/freekick.gif)

**A simulated Unitree G1 humanoid that learned to take football free kicks**, trained in
[Genesis](https://github.com/Genesis-Embodied-AI/genesis-world) on one desktop GPU, with custom CUDA kernels in the training loop.

The robot runs up to a still ball, 5 to 20 m from a full-size goal and up to 45° to either side. It is given a point near a post, low or in the
top corner, and has to hit it and stay on its feet.

**How it learned:** the run-up and the swing follow a recording of a human kick. Aiming, power, balance and hitting the ball were learned from 7.7 million simulated attempts.
The recording comes from [RoboNaldo](https://github.com/OpenDriveLab/RoboNaldo) (OpenDriveLab, MIT licence) and is not part of this repository.

**Hardware:** RTX 2080 Ti (11 GB), Ryzen 9 3950X, 64 GB RAM, Windows 11 with WSL2 (Ubuntu 24.04).

## Free kicks from the corner of the box

| | |
|:---:|:---:|
| ![Left corner of the box, seen from behind the robot](media/corner_left_behind.gif) | ![Right corner of the box, seen from behind the robot](media/corner_right_behind.gif) |
| Left corner of the box, 25 m | Right corner of the box, 25 m |
| ![The shot seen from the goal](media/corner_right_keeper.gif) | ![The kick in slow motion](media/corner_left_slow.gif) |
| The same kick from the right, seen from the goal | The kick from the left in slow motion |
| ![The whole flight seen from the side](media/corner_left_side.gif) | ![Wide left, 20 m](media/wide_behind.gif) |
| The whole flight from the left | Wide left, 20 m |

The ball lies just outside the penalty area, 1.6 m from its corner. That is further out than the robot was trained for (20 m), yet 99.9% of 2,000 test kicks from the
two corners went into the empty goal. Only 47% got there without a bounce, and the ball crossed the line about 1 m from the aim point on average. The GIFs show picked kicks that flew straight in.

## Results

![Goals by position](docs/img/goal_heatmap.png)

| Distance | Goals | Goals without a bounce | Distance from aim point | Ball speed | Falls |
|---|---:|---:|---:|---:|---:|
| 5 m | 99.9% | 94% | 23 cm | 18.2 m/s | 0.1% |
| 6 m | 100.0% | 94% | 23 cm | 18.4 m/s | 0.0% |
| 8 m | 99.9% | 93% | 38 cm | 18.7 m/s | 0.0% |
| 11 m | 99.2% | 90% | 61 cm | 19.1 m/s | 0.1% |
| 14 m | 96.8% | 83% | 55 cm | 19.4 m/s | 0.0% |
| 16.5 m | 96.2% | 77% | 53 cm | 19.5 m/s | 0.0% |
| 18 m | 95.0% | 66% | 58 cm | 19.6 m/s | 0.0% |
| 20 m | 94.6% | 52% | 72 cm | 19.7 m/s | 0.1% |
| **All** | **97.7%** | **81%** | | | **0.04%** |

| | |
|---|---|
| Test kicks | 11,200 (200 from each of 56 positions), into an empty goal |
| Kicks in training | 7,720,717 over all runs that led to this policy, 219,617 of them in the last run |
| Training time | 11.6 hours in total, 24 minutes for the last run |
| With random ball mass, friction, motor strength, delays and sensor noise | 88.4% goals, 70.7% without a bounce, 1.00% falls |

"Distance from aim point" is the average over goals.

![Learning curves](docs/img/learning_curves.png)

These are the runs since the goal has its real size. The rates include the random noise used for exploration. The longest shots were added in `far`, the reward for shots without a bounce in `air`, and
the rewards for power in `driven`, where top corners were also asked for from further away. So the curves do not measure the same task all the way through. From `driven` to `driven3` a faulty rule also
voided some hard shots. Every run is described in the [training log](docs/TRAINING_LOG.md).

**From the places in the videos.** All free kicks there are taken from outside the penalty area, 17 to 20 m from goal and up to 28° to either side:

| | Test kicks | Goals | Goals without a bounce | Falls |
|---|---:|---:|---:|---:|
| Free kicks from outside the box | 8,000 | 92.6% | 56% | 0.01% |
| Penalties, 11 m | 2,000 | 97.0% | 85% | 0.40% |

**Does it hit the corner it is asked for?** A goal is not always the shot that was asked for, so this is counted separately ([data](docs/data/shot_types.json), about 400 kicks each):

| Distance | Asked for a top corner: goals | of all kicks, goals above 1.6 m | Asked for a low corner: goals | Time to the goal line |
|---|---:|---:|---:|---:|
| 11 m | 99% | 23% | 93% | 0.66 s |
| 14 m | 97% | 67% | 92% | 0.84 s |
| 17 m | 94% | 59% | 85% | 1.04 s |
| 18.5 m | 91% | 50% | 90% | 1.1 to 1.2 s |
| 20 m | 94% | 40% | 92% | 1.2 to 1.3 s |

From the penalty spot the robot mostly shoots low, even when it is asked for the top corner.

**Curl.** Shots bend sideways by 11 cm from the penalty spot and 32 cm from 17 to 20 m (median). That is little: the ball turns about two to three times per second, and only about once around the upright axis. The robot places the ball with the inside of the foot, but power and height paid more than spin.

**Is the kick physically possible?** Almost. The boot moves at about 18 m/s and the ball leaves at about 19 m/s after 10 ms of contact. The motors lose torque at speed as real ones do. In 81% of the kicks a joint still goes over its top speed for a moment, the knee to about 102% of it. Halving the physics step
changes these numbers by 1% or less.

**Limits**

- It has never run on a real robot. It is told exactly where the ball is, and it always uses the same run-up and the right foot.
- From 20 m only 52% of the shots reach the goal without a bounce. The weakest spots are 18 and 20 m, 15° to the right, with 82 and 83% goals.
- It always shoots at an empty goal and has not been trained against opponents. [Tests with some](docs/ENVIRONMENT.md#goalkeeper-and-wall) are in the notes.
- High penalties are rare (23%, see above), and only 11% of the low shots from 20 m get there without a bounce.
- The standing foot slides about 5 cm before the ball is hit, and the body leans back about 11°, further than a coach would like.
- The motors need about 5.5 kW for a moment. I did not check whether the battery can deliver that.

## Videos

| | |
|---|---|
| **[Highlight reel](media/highlights.mp4)** (82 s) | free kicks from outside the box, two penalties, slow motion and two misses |
| Free kicks | [centre, 18 m](media/center.mp4) · [from the left, 19 m](media/left_angle.mp4) · [from the right, 19 m](media/right_angle.mp4) · [wide left, 20 m](media/wide.mp4) · [centre, 20 m](media/long_range.mp4) · [top corner, 17 m](media/top_corner.mp4) · [left corner of the box, 25 m](media/corner_left.mp4) · [right corner of the box, 25 m](media/corner_right.mp4) |
| Penalties | [left](media/penalty_left.mp4) · [right](media/penalty_right.mp4) |
| Misses | [off the post from 20 m](media/miss_1.mp4) · [off the corner of the frame from 18 m](media/miss_2.mp4) |

Each shows the kick from several sides and in slow motion. The pitch has the markings of the Laws of the Game at full size. The goals shown were picked for good aim and for flying in without a bounce. All ten went into a top corner, which is better than the average in the table above, above all for the penalties. The misses were picked at random.

## CUDA kernels

Four parts of the training loop are written in CUDA C++ and tested against PyTorch versions of the same maths.

![Where the training time goes](docs/img/loop_profile.png)

| Kernel, 8,192 robots | PyTorch | Own kernel | Speedup alone | In the training loop |
|---|---:|---:|---:|---:|
| Ball flight prediction | 923 ms | 0.51 ms | 1,806× | 2,196× |
| Reward | 1.72 ms | 0.027 ms | 64× | 14× |
| Observation | 0.65 ms | 0.037 ms | 18× | 5.4× |
| Policy network, FP32 | 0.64 ms | 0.49 ms | 1.3× | not used |
| Policy network, FP16 on tensor cores | 0.64 ms (FP32), 0.19 ms (FP16) | 0.23 ms | 2.8×, 0.8× | not used |

**The whole training loop is 2.2 times faster**, from 19,600 to 43,600 robot steps per second, and 44,200 with a PPO update recorded as a CUDA Graph. More is not possible this way: the three kernels already take almost no time, and three
quarters of what is left is the physics simulation.

The ball flight number is this large mostly because of the comparison. The PyTorch version always computes all 550 steps with about 130 small GPU launches each, and the kernel stops when the ball has arrived.

How the kernels work, all measurements and the Amdahl's law calculation are in [docs/KERNELS.md](docs/KERNELS.md).

## What I learned

1. **Check the physics the simulator really uses.** Genesis takes the larger friction value of two touching parts, so the boot had more grip than I had set. Its ground plane also ends at a size that is documented as visual only.
   From 20 m the robot started beyond that edge and fell into nothing.
2. **Movement first, goals second.** Learning both at once gave a robot that poked the ball and froze next to it. It worked after it had learned to copy the whole run-up and swing before goals counted.
3. **Exploration noise can hide the progress.** The goal rate stuck at 84% while a small bonus for randomness kept growing the noise. With less noise it reached 97% within 40 minutes.
4. **Measure where it misses.** Sideways the shots were 6 to 12 cm off, but in height 20 to 37 cm. That showed which part to work on.
5. **A stuck score can be the scoring.** When the robot learned to shoot harder, its goal rate stuck at 75%. The rule for body touches was written for slower shots and voided good goals at 19 m/s.
6. **A goal rate can hide a shortcut.** Asked for a top corner from the penalty spot, the robot mostly shoots low, because that scores more safely. Only the height at the goal line shows it.
7. **Profile first.** One stage, the prediction of the ball's flight, took 56% of the training time. Speeding it up mattered, and a much faster reward kernel did not.

The full history, including the runs that failed, is in [docs/TRAINING_LOG.md](docs/TRAINING_LOG.md).

## Run it

Installation is described in [docs/SETUP.md](docs/SETUP.md). Then, from the repository folder:

```bash
source env.sh
python setup.py build_ext --inplace        # CUDA kernels
python -m pytest tests
```

**Get the human kick.** This downloads the recording and turns it into a run-up for this robot. Everything below needs it:

```bash
mkdir -p assets/motion && curl -L -o assets/motion/right_kick.npz https://raw.githubusercontent.com/OpenDriveLab/RoboNaldo/b689531e0d0dea6574750557a5edf2a4705fdc22/motions/right_kick.npz
python scripts/make_reference.py assets/motion/right_kick.npz --runup 0.35 --out assets/motion/runup.npz
```

**Evaluate** the trained policy on the grid, then draw the charts and print the tables:

```bash
python scripts/evaluate.py policies/free_kick.pt --runup assets/motion/runup.npz --out docs/data/eval.json
python scripts/evaluate.py policies/free_kick.pt --runup assets/motion/runup.npz --out docs/data/eval_set_pieces.json --per-cell 400 --set-pieces    # free kicks outside the box, penalties
python scripts/shot_types.py policies/free_kick.pt --runup assets/motion/runup.npz --out docs/data/shot_types.json    # top corners and low shots
python scripts/make_charts.py --runs
python scripts/check_physics.py policies/free_kick.pt --runup assets/motion/runup.npz --substeps 16    # is the kick plausible?
```

**Render** the videos:

```bash
RUNUP=assets/motion/runup.npz EVAL=docs/data/eval_set_pieces.json scripts/make_media.sh policies/free_kick.pt    # clips, highlight reel and GIF, into media/
```

**Train further** (inside `tmux`; checkpoints and `progress.jsonl` go to `logs/my_run/`). These are the settings of the last run:

```bash
python scripts/train.py --name my_run --resume logs/aimed/final.pt --reset-std 0.08 --entropy 0 --num-envs 8192 --kernels --randomize --obs-noise 0.005 \
    --style assets/motion/runup.npz --runup --technique 1 --style-weight 3 --swing-weight 2 --leg-free 0.3 --latest-start 0.12 --max-drift 0.6 --max-swing-gap 0.9 \
    --must-hit 3 --settle 3.6 --level 1 --env power=0.5 strike_free=0.8 low_driven=12 top_share=0.5 long_share=0.4 \
    --set upright=0.2 swing=1 joint_acc=-3e-4 foot_slip=-30 curl=10 shot_speed=10 shot_aim=25 accuracy=30 goal=16 --hours 0.4
```

`--resume` needs a full checkpoint from a run of your own, because the policy in this repository contains only the network that is needed for playing. The policy was not trained in one go: the
[training log](docs/TRAINING_LOG.md) lists the runs and what changed between them.

**Watch a training run** at http://localhost:8765, with its numbers and a fresh clip every few minutes:

```bash
python scripts/live.py --runs my_run
```

**Measure speed** (with nothing else using the GPU):

```bash
python scripts/bench_kernels.py
python scripts/profile_loop.py logs/my_run/final.pt --config logs/my_run/config.json --num-envs 8192 --ops torch --out docs/data/loop_profile_final.jsonl
python scripts/profile_loop.py logs/my_run/final.pt --config logs/my_run/config.json --num-envs 8192 --ops cuda --out docs/data/loop_profile_final.jsonl
```

## Documentation

- [Environment](docs/ENVIRONMENT.md): observations, actions, rewards, randomisation, ball physics, tests with opponents
- [Kernels](docs/KERNELS.md): how each one works, tests, benchmarks
- [Training log](docs/TRAINING_LOG.md): every run and what came of it
- [Power](docs/KICK_POWER.md): what studies say about hitting a ball hard, and what the robot does
- [Decisions](docs/DECISIONS.md): choices and reasons
- [Setup](docs/SETUP.md): installation and the problems I hit

The robot model is Unitree's `g1_23dof.xml` from [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco), BSD 3-Clause
([licence](assets/g1/LICENSE)), with simplified collision shapes.
