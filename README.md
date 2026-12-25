# g1-freekick

TODO_FINAL: GIF of the best shot

**A simulated Unitree G1 humanoid that learned to take football free kicks**, trained in
[Genesis](https://github.com/Genesis-Embodied-AI/genesis-world) on one desktop GPU, with custom CUDA kernels in the training loop.

The robot stands next to a still ball, 2 to 8 m from goal and up to 60° to either side. It is given a point near a post, low or in the
top corner, and has to hit it with the inside of its right boot, with a wind-up and some curl, and stay on its feet. Nothing about
the kick was animated or recorded. It came from trial and error, guided by rewards.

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

Every position gets 200 kicks. The aim points are the full-height ones used at the end of training. How training went:

![Learning curves](docs/img/learning_curves.png)

TODO_FINAL: redraw the learning curves for the final policy. The chart above ends before the last training runs.

What it cannot do: it always kicks right-footed from a standing start, it is told exactly where the ball is instead of seeing it, there is no
goalkeeper or wall, and it has never run on a real robot. TODO_FINAL: weakest positions and how well it hits the top corners.

## Videos

TODO_FINAL: links to the highlight reel and to the clips for each position and camera

## CUDA kernels

Four kernels written for this project replace PyTorch code in the training loop. Each one is tested against the PyTorch version.
At 4,096 robots:

| Kernel | PyTorch | Own kernel | Speedup |
|---|---:|---:|---:|
| Ball flight prediction | 597 ms | 0.451 ms | 1,325x |
| All rewards | 1.48 ms | 0.013 ms | 110x |
| All observations | 0.772 ms | 0.024 ms | 32x |
| Policy network, FP16 on tensor cores | 0.434 ms | 0.191 ms | 2.3x |
| Policy network, FP32 | 0.434 ms | 1.14 ms | 0.4x (slower) |

**The whole training loop went from 11,814 to 52,147 robot steps per second, 4.4x faster.**

![Where the training time goes](docs/img/loop_profile.png)

That number needs context. Nearly all of the gain comes from the flight predictor, which was a very inefficient loop in PyTorch. The reward
and observation kernels alone would have gained about 1%. The policy kernels are not used in training: PyTorch in FP16 is faster still
(0.105 ms), and the network is under 2% of the loop anyway. A small part of the 4.4x (the kernels explain 3.9x to 4.3x) is variation between the two
runs. Details and the Amdahl's law calculation are in [docs/KERNELS.md](docs/KERNELS.md).

**Two later changes.** Running 8,192 robots instead of 4,096 raised the loop to 73,447 steps per second (with rsl_rl's own PPO update). Recording that update as a
CUDA Graph cut it from 238 to 189 ms in a separate test at 4,096 robots. The final run uses both. TODO_FINAL: speed of the whole loop with both.

## What I learned

1. **A policy is only as good as its physics.** An early policy scored 97% in evaluation, but with an unrealistic ball: it could bounce back
   faster than it arrived and rolled about twice too far. I calibrated the ball against FIFA's turf tests and trained again from scratch.
2. **The starting position can matter as much as the reward.** Standing square to the target, the robot poked the ball with the outside of its
   foot. After turning the body 34° away from the shot, along with the new ball and stronger swing and speed rewards, it struck with the inside.
3. **Starting over worked where fine-tuning did not.** Continuing from a policy that snapped at the ball never produced a wind-up. A new run did, and
   goals from 7 m rose from 69% to 88%. It is not a clean comparison, because the rewards and the training time also differed.
4. **Profile before optimising.** One stage was 73% of the loop. Making it fast was worth 3.8x, while a 110x faster reward kernel was barely
   noticeable. Now physics is 62% of the time and faster maths would gain nothing.
5. **The robot does what is rewarded, not what is meant.** When high targets started only slightly above the low ones, it ignored them
   and shot low. They had to start clearly higher.
6. **A speed test has to check that the work was done.** The FP16 version of the learner looked much faster in the training loop, but every update in it had
   overflowed and been skipped. I deleted those numbers and trained in FP32.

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

**Evaluate** on the 7 x 7 grid, then draw the charts and print the tables:

```bash
python scripts/evaluate.py logs/my_run/best.pt --out docs/data/eval.json --per-cell 200
python scripts/make_charts.py --runs my_run my_run_2
```

The trained policy in this repository: TODO_FINAL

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

- [Environment](docs/ENVIRONMENT.md): observations, actions, rewards, curriculum, randomisation, ball physics
- [Kernels](docs/KERNELS.md): how each one works, tests, benchmarks
- [Training log](docs/TRAINING_LOG.md): every run and what came of it
- [Decisions](docs/DECISIONS.md): choices and reasons
- [Setup](docs/SETUP.md): installation and the problems I hit

The robot model is Unitree's `g1_23dof.xml` from [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco), BSD 3-Clause
([licence](assets/g1/LICENSE)), with simplified collision shapes.
