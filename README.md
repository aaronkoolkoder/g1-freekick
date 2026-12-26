# g1-freekick

![The robot runs up and shoots into the top corner](media/freekick.gif)

**A simulated Unitree G1 humanoid that learned to take football free kicks**, trained in
[Genesis](https://github.com/Genesis-Embodied-AI/genesis-world) on one desktop GPU, with custom CUDA kernels in the training loop.

The robot runs up to a still ball, 5 to 20 m from a full-size goal and up to 45° to either side. It is given a point near a post, low or in the
top corner, and has to hit it and stay on its feet.

**How it learned:** the run-up and the swing follow a recording of a human kick. Aiming, power, balance and hitting the ball were learned from 5.7 million simulated attempts.
The recording comes from [RoboNaldo](https://github.com/OpenDriveLab/RoboNaldo) (OpenDriveLab, MIT licence) and is not part of this repository.

**Hardware:** RTX 2080 Ti (11 GB), Ryzen 9 3950X, 64 GB RAM, Windows 11 with WSL2 (Ubuntu 24.04).

## Results

![Goals by position](docs/img/goal_heatmap.png)

| Distance | Goals | Goals without a bounce | Distance from aim point | Ball speed | Falls |
|---|---:|---:|---:|---:|---:|
| 5 m | 99.7% | 98% | 20 cm | 13.2 m/s | 0.3% |
| 6 m | 100.0% | 98% | 20 cm | 13.5 m/s | 0.0% |
| 8 m | 99.9% | 96% | 23 cm | 14.0 m/s | 0.0% |
| 11 m | 97.3% | 94% | 31 cm | 14.7 m/s | 0.2% |
| 14 m | 95.3% | 90% | 42 cm | 15.4 m/s | 0.1% |
| 16.5 m | 96.9% | 81% | 48 cm | 15.7 m/s | 0.0% |
| 18 m | 96.0% | 67% | 51 cm | 16.0 m/s | 0.0% |
| 20 m | 97.2% | 57% | 54 cm | 16.4 m/s | 0.0% |
| **All** | **97.8%** | **85%** | | | **0.07%** |

| | |
|---|---|
| Test kicks | 11,200 (200 from each of 56 positions), into an empty goal |
| Kicks in training | 5,703,226 over all runs that led to this policy, 1,089,102 of them in the last run |
| Training time | 7.7 hours in total, 2.0 hours for the last run |
| With random ball mass, friction, motor strength, delays and sensor noise | 93.8% goals, 76.8% without a bounce, 0.28% falls |

"Distance from aim point" is the average over goals.

![Learning curves](docs/img/learning_curves.png)

These are the runs since the goal has its real size. The rates include the random noise used for exploration. The longest shots were added in `far` and the reward for shots without a bounce in `air`, so the curves do not
measure the same task all the way through. Every run is described in the [training log](docs/TRAINING_LOG.md).

**From the places in the videos.** All free kicks there are taken from outside the penalty area, 17 to 20 m from goal and up to 28° to either side:

| | Test kicks | Goals | Goals without a bounce | Falls |
|---|---:|---:|---:|---:|
| Free kicks from outside the box | 8,000 | 96.0% | 65% | 0.00% |
| Penalties, 11 m | 2,000 | 92.8% | 90% | 0.10% |

Penalties go in a little less often because about two thirds of them aim at a top corner: in the recording for the videos, all 11 misses of 128 penalties hit the crossbar.

**Curl.** Shots bend sideways by 6 cm from 5 to 7 m and 33 cm from 15 to 20 m (median). That is little: the ball turns about once or twice per second. The robot places the ball with the inside of the foot, but power and height paid more than spin.

**Is the kick physically possible?** The boot moves at about 13 m/s and the ball leaves at about 15 m/s after 10 ms of contact. No joint goes over its top speed, and the motors lose torque at speed as real ones do. Halving the physics step
changes these numbers by 1% or less.

**Limits**

- It has never run on a real robot. It is told exactly where the ball is, and it always uses the same run-up and the right foot.
- From 20 m only 57% of the shots reach the goal without a bounce. The weakest spot is 18 m, 15° to the right, with 87% goals.
- It always shoots at an empty goal and has not been trained against opponents. [Tests with some](docs/ENVIRONMENT.md#goalkeeper-and-wall) are in the notes.
- The standing foot slides about 5 cm before the ball is hit. The chest is about 30 cm behind the ball, further than a coach would like.
- The motors need about 3 kW for a moment. I did not check whether the battery can deliver that.

## Videos

| | |
|---|---|
| **[Highlight reel](media/highlights.mp4)** (90 s) | free kicks from outside the box, two penalties, slow motion and two misses |
| Free kicks | [centre, 18 m](media/center.mp4) · [from the left, 19 m](media/left_angle.mp4) · [from the right, 19 m](media/right_angle.mp4) · [wide left, 20 m](media/wide.mp4) · [centre, 20 m](media/long_range.mp4) · [top corner, 17 m](media/top_corner.mp4) |
| Penalties | [left](media/penalty_left.mp4) · [right](media/penalty_right.mp4) |
| Misses | [off the post from 18 m](media/miss_1.mp4) · [wide from 20 m](media/miss_2.mp4) |

Each shows the kick from several sides and in slow motion. The pitch has the markings of the Laws of the Game at full size. The goals shown were picked for good aim and for flying in without a bounce. The misses were picked at random.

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
5. **Profile first.** One stage, the prediction of the ball's flight, took 56% of the training time. Speeding it up mattered, and a much faster reward kernel did not.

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
python scripts/make_charts.py --runs
python scripts/check_physics.py policies/free_kick.pt --runup assets/motion/runup.npz --substeps 16    # is the kick plausible?
```

**Render** the videos:

```bash
RUNUP=assets/motion/runup.npz EVAL=docs/data/eval_set_pieces.json scripts/make_media.sh policies/free_kick.pt    # clips, highlight reel and GIF, into media/
```

**Train further** (inside `tmux`; checkpoints and `progress.jsonl` go to `logs/my_run/`). These are the settings of the last run:

```bash
python scripts/train.py --name my_run --resume logs/power/final.pt --reset-std 0.12 --entropy 0 --num-envs 8192 --kernels --randomize --obs-noise 0.005 \
    --style assets/motion/runup.npz --runup --technique 1 --style-weight 3 --swing-weight 2 --leg-free 0.3 --latest-start 0.12 --max-drift 0.5 --max-swing-gap 0.45 \
    --must-hit 3 --settle 3.6 --level 1 --set upright=0.2 swing=1 joint_acc=-5e-4 foot_slip=-3 --hours 3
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
- [Decisions](docs/DECISIONS.md): choices and reasons
- [Setup](docs/SETUP.md): installation and the problems I hit

The robot model is Unitree's `g1_23dof.xml` from [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco), BSD 3-Clause
([licence](assets/g1/LICENSE)), with simplified collision shapes.
