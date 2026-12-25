# g1-freekick

TODO_FINAL: GIF of the best shot

**A simulated Unitree G1 humanoid that learned to take football free kicks**, trained in
[Genesis](https://github.com/Genesis-Embodied-AI/genesis-world) on one desktop GPU, with custom CUDA kernels in the training loop.

The robot stands next to a still ball, 2 to 8 m from goal and up to 60° to either side. It is given a point near a post, low or in the
top corner, and has to hit it and stay on its feet.

The style of the kick is designed, and the movement is learned. The robot starts side-on to the shot, and separate rewards ask for a wind-up, the inside of the right
boot and curl. How to move 23 joints to do that and still score came from millions of simulated kicks.
TODO_FINAL: say whether the final policy also learned from a recorded human kick, with source and licence.

**Hardware:** RTX 2080 Ti (11 GB), Ryzen 9 3950X, 64 GB RAM, Windows 11 with WSL2 (Ubuntu 24.04).

## Results

TODO_FINAL: heatmap (docs/img/goal_heatmap.png)

TODO_FINAL: table by distance, with goals, distance from the aim point, ball speed and falls (printed by `scripts/make_charts.py`)

| | |
|---|---|
| Goals over the whole grid | TODO_FINAL |
| Falls | TODO_FINAL |
| Kicks in training | TODO_FINAL |
| Training time | TODO_FINAL |

Every position gets 200 kicks at full-height aim points.

![Learning curves](docs/img/learning_curves.png)

These are runs 6 to 9 of the [training log](docs/TRAINING_LOG.md). The rates include the random noise used for exploration. TODO_FINAL: add the later runs.

**All results up to run 9 come from a simulation with too much grip between boot and ball** (friction 1.0, not the intended 0.6). That makes the ball easier to
spin and steer. The later runs use the right value.

**Against opponents.** The policy never saw a goalkeeper or a wall in training. An earlier policy (run 8, old friction) was tested against both, with 450 kicks each:

| Opponent | All | 3 m | 4.5 m | 6 m |
|---|---:|---:|---:|---:|
| none | 92% | 99% | 89% | 88% |
| easy keeper | 87% | 99% | 90% | 72% |
| medium keeper | 64% | 99% | 76% | 18% |
| hard keeper | 50% | 98% | 50% | 1% |
| wall of 2 | 32% | 46% | 31% | 21% |
| wall of 2 and medium keeper | 27% | 47% | 29% | 5% |

It does not play around the wall: it scored with 5% of the kicks whose aim point was behind it. TODO_FINAL: the same with the final policy.

**Curl.** Shots from 6 m and more bent by 36-38 cm, and shots from 4 to 6 m by 11-12 cm (median, run 8, old friction). TODO_FINAL: bend of the final policy.

**Limits.** It always kicks right-footed from a standing start, it is told exactly where the ball is, and it has never run on a real robot. The ball's bounce and roll match
FIFA's turf tests, but the contact between boot and ball was never checked against a real kick. TODO_FINAL: weakest positions.

## Videos

TODO_FINAL: links to the highlight reel and to the clips for each position and camera

## CUDA kernels

Four kernels written for this project replace PyTorch maths, and each one is tested against the PyTorch version.
**They make training 3.9 to 4.3 times faster.** The loop went from 11,814 to 52,147 robot steps per second, which is 4.4x, but part of that is variation
between the two runs. Each configuration was measured once.

![Where the training time goes](docs/img/loop_profile.png)

| Kernel | Timed alone | In the training loop | Share of the PyTorch loop |
|---|---:|---:|---:|
| ball flight | 1,325× | 1,795× | 73.4% |
| reward | 110× | 16× | 0.6% |
| observation | 32× | 7.0× | 0.3% |

Inside the loop every call also pays for Python and for waiting on the GPU, so the small kernels gain less there. Nearly all of the benefit comes from ball flight, and
that comparison flatters the kernel: the PyTorch version always computes all 400 time steps, while the kernel stops when a ball has crossed the line.

The fourth kernel runs the policy network, on tensor cores in its FP16 version. Training does not use it, because the network is under 2% of the loop. TODO_FINAL: its timings
after the rewrite.

Two more changes came later. With 8,192 robots instead of 4,096 the loop reached 73,447 steps per second. Recording the PPO update as a CUDA Graph cut it from 238 to
189 ms in a separate test. TODO_FINAL: speed of the whole loop with both.

How the kernels work, all measurements and the Amdahl's law calculation are in [docs/KERNELS.md](docs/KERNELS.md).

## What I learned

1. **Check the physics the simulator really uses.** An early policy scored 97%, but its ball could bounce back faster than it arrived and rolled about twice too far. Much later I
   found that the boot had more grip than I had set, because Genesis takes the larger friction value of two touching parts.
2. **Technique had to be designed.** Standing square to the target, the robot poked the ball with the outside of its foot. It used the inside after I had turned the starting
   position by 34°, made the ball realistic and strengthened the swing and speed rewards. The wind-up appeared only once early kicks stopped earning technique points.
3. **Profile first.** One stage was 73% of the training time. Speeding it up mattered, and a reward kernel that is 110x faster on its own did not.
4. **Too much exploration hides progress.** The bonus for randomness kept growing the noise, and the goal rate stuck at about 84%. With a smaller bonus it reached about 95%,
   partly because the kicks were steadier.
5. **A speed test has to check that the work was done.** An FP16 version of the learner looked much faster, but every update in it had overflowed and been skipped.

The full history, including the runs that failed, is in [docs/TRAINING_LOG.md](docs/TRAINING_LOG.md).

## Run it

Installation is described in [docs/SETUP.md](docs/SETUP.md). Then, from the repository folder:

```bash
source env.sh
python setup.py build_ext --inplace        # CUDA kernels
python -m pytest tests
```

**Train** (inside `tmux`; checkpoints and `progress.jsonl` go to `logs/my_run/`):

```bash
python scripts/train.py --name my_run --num-envs 8192 --kernels --randomize --obs-noise 0.02 --hours 6
python scripts/train.py --name my_run_2 --num-envs 8192 --kernels --randomize --obs-noise 0.02 --resume logs/my_run/latest.pt    # continue
```

**Learn from a human kick** (optional). The recording is not part of this repository. This downloads it from
[RoboNaldo](https://github.com/OpenDriveLab/RoboNaldo) (OpenDriveLab, MIT licence), converts it to this robot's joints and trains with it:

```bash
mkdir -p assets/motion && curl -L -o assets/motion/right_kick.npz https://raw.githubusercontent.com/OpenDriveLab/RoboNaldo/b689531e0d0dea6574750557a5edf2a4705fdc22/motions/right_kick.npz
python scripts/make_reference.py assets/motion/right_kick.npz
python scripts/train.py --name human --num-envs 8192 --kernels --randomize --obs-noise 0.02 --style assets/motion/reference.npz --far-bias 0.7 --inswing 0.65 --entropy 0.002 --set joint_acc=-5e-4 foot_slip=-0.8 --hours 2
```

**Evaluate** on the 7 x 7 grid, then draw the charts and print the tables:

```bash
python scripts/evaluate.py logs/my_run/best.pt --out docs/data/eval.json --per-cell 200
python scripts/evaluate.py logs/my_run/best.pt --out docs/data/keeper.json --keeper medium --wall 2    # against opponents
python scripts/make_charts.py --runs my_run my_run_2
```

The trained policy in this repository: TODO_FINAL

**Watch a training run** at http://localhost:8765, with its numbers and a fresh clip every few minutes:

```bash
python scripts/live.py --runs human
```

**Render** the videos:

```bash
EVAL=docs/data/eval.json scripts/make_media.sh logs/my_run/best.pt    # single clips, highlight reel and GIF, into media/
```

**Measure speed** (with nothing else using the GPU):

```bash
python scripts/bench_kernels.py
python scripts/profile_loop.py logs/my_run/best.pt --ops torch --out docs/data/loop_profile.jsonl
python scripts/profile_loop.py logs/my_run/best.pt --ops cuda --out docs/data/loop_profile.jsonl
```

## Documentation

- [Environment](docs/ENVIRONMENT.md): observations, actions, rewards, curriculum, randomisation, ball physics, goalkeeper and wall
- [Kernels](docs/KERNELS.md): how each one works, tests, benchmarks
- [Training log](docs/TRAINING_LOG.md): every run and what came of it
- [Decisions](docs/DECISIONS.md): choices and reasons
- [Setup](docs/SETUP.md): installation and the problems I hit

The robot model is Unitree's `g1_23dof.xml` from [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco), BSD 3-Clause
([licence](assets/g1/LICENSE)), with simplified collision shapes.
