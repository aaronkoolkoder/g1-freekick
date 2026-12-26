# CUDA kernels

Four kernels replace the parts of the training loop that are plain batched maths. They are written in CUDA C++ as a
PyTorch extension for the RTX 2080 Ti (compute capability 7.5) and work directly on PyTorch's GPU tensors.

| Kernel | Code | Replaces |
|---|---|---|
| Reward | [csrc/reward.cu](../csrc/reward.cu) | `core.compute_rewards` |
| Observation | [csrc/observation.cu](../csrc/observation.cu) | `core.compute_obs` |
| Ball flight | [csrc/flight.cu](../csrc/flight.cu) | `core.predict_crossing` |
| Policy (FP32 and FP16) | [csrc/policy.cu](../csrc/policy.cu) | forward pass of the actor network |

The PyTorch versions in [g1fk/core.py](../g1fk/core.py) are the reference for the tests, and
[g1fk/kernels.py](../g1fk/kernels.py) has the same function signatures, so the environment can use either.

**Result: the kernels make training 2.2 times faster, or 2.25 times together with the [fast learner](#fast-learner).** Nearly all of it comes from the ball flight kernel. The rest of the time
is mostly physics, which no kernel here touches ([Amdahl's law](#amdahls-law)). The policy kernels are not used in training.

## What each kernel does

PyTorch runs `a * b + c` as two GPU launches, each of which reads its inputs from memory and writes its result back. For a few thousand robots
a launch has very little to do, so most of the time goes to starting it. Each kernel here starts once and keeps intermediate values
in registers.

**Reward.** One thread per robot computes all the reward terms (listed in [ENVIRONMENT.md](ENVIRONMENT.md)). A single
loop over the 23 joints feeds every term that depends on them. It writes each weighted term as well as the total, because the
training log needs them.

**Observation.** One thread per robot builds the 90 inputs of the policy: it rotates the world-frame quantities into the
robot's own frame, scales them and clamps them.

**Ball flight.** One thread per ball follows it in 10 ms steps until it reaches the goal line, for at most 5.5 s (550 steps).
Each step has gravity, drag, curl from spin, bounces, skidding and rolling. The result is where and when the ball crosses the
line, which is used to reward a shot shortly after contact.

**Policy.** The actor network is 90-512-256-128-23 with ELU activations. One block of 256 threads computes the whole network for a tile of
robots and keeps all activations in shared memory. The first version was slower than PyTorch in FP32, so it was rewritten the way
matrix libraries do it:
- *Packed weights.* The weights are stored in the order in which they are read, so each thread or warp reads one dense stream.
- *Register blocking.* An FP32 thread sums 8 neurons for 8 robots at once, so every number it loads is used eight times. The FP16 version does the
  same with 16x16 tiles on the tensor cores (NVIDIA's WMMA interface). Its products are FP16 and its sums FP32.
- *In-place layers.* Each layer overwrites its input. One buffer of 512 values per robot is enough, so a block can handle twice as many robots
  (32 in FP32, 64 in FP16) and the weights are read half as often.

## Tests

`python -m pytest tests/test_kernels.py` compares every kernel with its PyTorch version on random inputs, for a single
robot, an awkward number that does not fill a block, and about 4,096.

| Kernel | Allowed difference |
|---|---|
| Observation | 1e-5, absolute |
| Reward | 1e-4 relative for every term and for the total (plus 1e-5 and 1e-4 absolute) |
| Policy FP32 | 1e-5 of the largest output |
| Policy FP16 | 2e-2 of the largest output |
| Ball flight | same "reached the line" answer for over 99.9% of balls; median error under 0.1 mm; over 99.8% within 5 mm |

The flight test allows rare outliers because a ball that lands exactly on the threshold between bouncing and rolling can
go either way when the last digit is rounded differently.

## Speed of each kernel

At 8,192 robots, the size used for training:

![Kernel speedups alone and in the training loop](img/kernel_speedup.png)

| Kernel | Timed alone | In the training loop | Share of the PyTorch loop |
|---|---:|---:|---:|
| ball flight | 1,806× | 2,196× | 56.0% |
| reward | 64× | 14× | 0.5% |
| observation | 18× | 5.4× | 0.2% |

- **Timed alone** is the kernel call by itself, measured with CUDA events: the median of 200 calls (5 for the PyTorch flight
  predictor, which is very slow).
- **In the training loop** is what training gets. It also contains the Python call, collecting the arguments and waiting for the GPU. That
  overhead is about 0.1 ms per call, which is much more than the kernels themselves need, so the reward and observation speedups shrink. The ball flight
  even does slightly better in the loop than alone. The balls are different ones there, and the reason was not looked into.

**The flight comparison is not between equals.** The PyTorch version always runs all 550 steps for all balls, while a kernel thread stops when its ball has
crossed the line. The PyTorch version also starts a
separate launch for each of about 130 small operations per step, which is why its time grows so little: 760 ms for 1,024 balls and 718 ms for 16,384. A PyTorch version
that skipped finished balls would have been a stronger opponent. It was not written.

Milliseconds per call, timed alone:

| Kernel | Robots | PyTorch | Own kernel | Speedup |
|---|---:|---:|---:|---:|
| ball flight | 1,024 | 760 | 0.314 | 2,425× |
| ball flight | 4,096 | 932 | 0.438 | 2,126× |
| ball flight | 8,192 | 923 | 0.511 | 1,806× |
| ball flight | 16,384 | 718 | 0.434 | 1,652× |
| observation | 1,024 | 0.608 | 0.025 | 24× |
| observation | 4,096 | 0.784 | 0.029 | 27× |
| observation | 8,192 | 0.651 | 0.037 | 18× |
| observation | 16,384 | 0.689 | 0.162 | 4.3× |
| reward | 1,024 | 1.65 | 0.019 | 86× |
| reward | 4,096 | 2.16 | 0.020 | 108× |
| reward | 8,192 | 1.72 | 0.027 | 64× |
| reward | 16,384 | 1.75 | 0.135 | 13× |

**Policy network**, milliseconds per call (median):

| Version | 1,024 robots | 4,096 robots | 8,192 robots | 16,384 robots |
|---|---:|---:|---:|---:|
| PyTorch | 0.746 | 0.436 | 0.636 | 1.19 |
| torch.compile | 0.829 | 0.381 | 0.631 | 1.08 |
| PyTorch in a CUDA Graph | 0.152 | 0.328 | 0.587 | 1.19 |
| PyTorch FP16 | 0.069 | 0.105 | 0.192 | 0.371 |
| **own kernel, FP32** | 0.144 | 0.242 | 0.492 | 0.994 |
| **own kernel, FP16 on tensor cores** | 0.113 | 0.117 | 0.231 | 0.455 |

The FP32 kernel is faster than PyTorch's FP32 network at every size, 1.3 times at 8,192 robots. The FP16 kernel is 2.8 times faster than PyTorch's FP32 network there, but **slower than PyTorch in FP16**, which calls
NVIDIA's own matrix library: 0.23 against 0.19 ms. PyTorch is slower with 1,024 robots than with 4,096 in this table. Why was not looked into; the 1,024 row was measured first.

**No Nsight Compute profile.** NVIDIA's kernel profiler starts in WSL2 and connects to the program, but then stops with

```
ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0.
```

The performance counters are locked for normal users since a security issue in 2018, and the lock sits in the NVIDIA driver, which in WSL2 is the
Windows one. An administrator can open it in Windows with the NVIDIA App (System > Advanced > Developer > Manage GPU Performance Counters) or the older
NVIDIA Control Panel ([NVIDIA's page](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters)).
That was not done here, so all timings use CUDA events. They show how long a kernel takes, but not why: no cache hit rates or instruction counts.

## Effect on training

One training iteration is 24 steps of 8,192 robots plus the PPO update. `scripts/profile_loop.py` waits for the GPU around
every stage so the times add up. It uses the settings of the final training run: run-up, 8 physics substeps, random physics. Each version was measured twice, in turn, and the table shows the average.
The slow PyTorch version ran for 5 iterations each time, the others for 12.

![Where the training time goes](img/loop_profile.png)

| Stage, ms per iteration | Plain PyTorch | CUDA kernels | and the fast learner |
|---|---:|---:|---:|
| shot prediction | 5,599.3 (56.0%) | 2.5 (0.1%) | 2.7 (0.1%) |
| physics | 3,413.9 (34.1%) | 3,407.2 (75.5%) | 3,388.6 (76.2%) |
| PPO update | 409.0 (4.1%) | 414.9 (9.2%) | 362.4 (8.2%) |
| env glue | 198.6 (2.0%) | 210.7 (4.7%) | 212.1 (4.8%) |
| contacts and goals | 121.4 (1.2%) | 204.5 (4.5%) | 207.6 (4.7%) |
| resets | 76.0 (0.8%) | 133.7 (3.0%) | 135.9 (3.1%) |
| read state | 42.2 (0.4%) | 51.5 (1.1%) | 51.2 (1.2%) |
| reward maths | 49.8 (0.5%) | 3.5 (0.1%) | 3.6 (0.1%) |
| policy and critic | 41.9 (0.4%) | 42.3 (0.9%) | 42.2 (1.0%) |
| observation maths | 21.7 (0.2%) | 4.0 (0.1%) | 4.0 (0.1%) |
| observation glue | 10.6 (0.1%) | 11.2 (0.2%) | 11.2 (0.3%) |
| storage | 8.2 (0.1%) | 8.2 (0.2%) | 8.2 (0.2%) |
| returns | 3.7 (0.0%) | 3.8 (0.1%) | 3.7 (0.1%) |
| other | 11.3 (0.1%) | 11.7 (0.3%) | 12.1 (0.3%) |
| **total** | **10,008** | **4,510** | **4,446** |
| single measurements | 9,928 and 10,087 | 4,527 and 4,493 | 4,412 and 4,480 |
| **steps per second** | **19,646** | **43,594** | **44,225** |

## Amdahl's law

If a share *f* of the time is made *s* times faster, the whole becomes `1 / ((1 - f) + f / s)` times faster. However large *s*
gets, the limit is `1 / (1 - f)`.

The three replaced stages took 5,671 of 10,008 ms, so *f* = 56.7%. They now take 10.1 ms, so *s* = 559. The prediction is
1 / (0.433 + 0.567 / 559) = 2.30x.

| Stages replaced | Share of the loop | Speedup of that share | Predicted loop speedup | Limit |
|---|---:|---:|---:|---:|
| shot prediction | 56.0% | 2,196× | 2.27× | 2.27× |
| reward and observation | 0.7% | 9.4× | 1.01× | 1.01× |
| all three | 56.7% | 559× | 2.30× | 2.31× |

The measured speedup is 2.22x. The stages that no kernel touches took 4,337 ms in the PyTorch runs and 4,500 ms in the CUDA runs. A likely reason is that the first iterations have few finished kicks
to judge and reset, and they weigh more in the shorter PyTorch runs.

The three kernels now take 0.2% of an iteration and physics 76%, so only cheaper physics would make a large difference. The actor and critic together
are 0.9%, which is why training uses the normal PyTorch network and not the policy kernel.

**The same kernels used to give 4.4x.** That was measured on 24 December with 4,096 robots, 4 physics substeps and a standing kick ([data](data/loop_profile.jsonl)), where the flight prediction took 73% of the
time. Eight substeps and a run-up made the physics more expensive, so the kernels save a smaller share.

## Fast learner

[g1fk/fast_ppo.py](../g1fk/fast_ppo.py) is the same algorithm as rsl_rl's PPO update, but one minibatch (forward, backward, gradient clipping and Adam)
is recorded once as a CUDA Graph and then replayed without Python in between.

| Version, on made-up data | ms per update | Speedup |
|---|---:|---:|
| rsl_rl | 238.2 | 1.0× |
| CUDA Graph, FP32 | 188.9 | 1.3× |
| CUDA Graph, FP16 (before its scaling was fixed) | 88.6 | 2.7× |

Training uses the FP32 version from run 8 on. `tests/test_fast_ppo.py` checks that it moves the weights like rsl_rl's update does, and that checkpoints
can be exchanged between the two.

The FP16 version first looked much faster in the full loop as well (64,038 steps/s). But all 20 minibatches of the last update had overflowed
and were skipped, so nothing was being learned, and those measurements were deleted. FP16 cannot hold numbers above 65,504, and one scale for the loss did not
suit both the actor's gradients and the critic's much larger ones. Each network now has its own scale that adapts by itself. No minibatch was skipped in three
updates on real data with 512 robots, but this version has not been timed or used for a training run, so FP16 is off by default.

In the whole loop the FP32 version cuts the PPO update from 415 to 362 ms, and an iteration from 4,510 to 4,446 ms (1.01x).

## Batch size and physics settings

These are older measurements, from 24 December with 4 physics substeps and the standing kick, each made once. They led to the choice of 8,192 robots. From `scripts/profile_loop.py` with the CUDA kernels and rsl_rl's own update. The data is in [physics_sweep.jsonl](data/physics_sweep.jsonl) and
[loop_profile.jsonl](data/loop_profile.jsonl).

| Robots | ms per iteration | Steps per second | Compared with 4,096 | Goals in the profile |
|---|---:|---:|---:|---:|
| 4,096 | 1,885.1 | 52,147 | 1.00× | 80% |
| 6,144 | 2,191.4 | 67,287 | 1.29× | 71% |
| 8,192 | 2,676.9 | 73,447 | 1.41× | 81% |

Many stages take almost as long for 4,096 robots as for 8,192, so training moved to 8,192. Each iteration still makes only 20 gradient steps, so
more steps per second do not have to mean faster learning.

| Change | ms per iteration | Steps per second | Compared with the default | Goals in the profile |
|---|---:|---:|---:|---:|
| default | 1,885.1 | 52,147 | 1.00× | 80% |
| solver iterations: 5 | 1,760.7 | 55,833 | 1.07× | 73% |
| line search iterations: 10 | 1,897.8 | 51,798 | 0.99× | 87% |
| tolerance: 0.0001 | 1,910.5 | 51,454 | 0.99× | 86% |
| solver: CG | 1,923.8 | 51,099 | 0.98× | 83% |
| several contacts per pair: off | 1,943.4 | 50,584 | 0.97× | 86% |
| collision pairs: 16 | 1,926.3 | 51,032 | 0.98× | 87% |

Only 5 solver iterations gained anything. It was not adopted, because it also had the lowest goal rate at this batch size. That may be chance: the
profiles are short, and the one with 6,144 robots and default settings also gave 71%.
