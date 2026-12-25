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

**Result: the kernels make training 3.9 to 4.3 times faster.** The measured difference is 4.4x, but part of that is variation between the two
runs ([Amdahl's law](#amdahls-law)). Nearly all of it comes from the ball flight kernel. The policy kernels are not used in training.

## What each kernel does

PyTorch runs `a * b + c` as two GPU launches, each of which reads its inputs from memory and writes its result back. For 4,096 robots
a launch has very little to do, so most of the time goes to starting it. Each kernel here starts once and keeps intermediate values
in registers.

**Reward.** One thread per robot computes all the reward terms (listed in [ENVIRONMENT.md](ENVIRONMENT.md)). A single
loop over the 23 joints feeds every term that depends on them. It writes each weighted term as well as the total, because the
training log needs them.

**Observation.** One thread per robot builds the 90 inputs of the policy: it rotates the world-frame quantities into the
robot's own frame, scales them and clamps them.

**Ball flight.** One thread per ball follows it in 10 ms steps until it reaches the goal line, for at most 4 s (400 steps).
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

![Kernel speedups alone and in the training loop](img/kernel_speedup.png)

| Kernel | Timed alone | In the training loop | Share of the PyTorch loop |
|---|---:|---:|---:|
| ball flight | 1,325× | 1,795× | 73.4% |
| reward | 110× | 16× | 0.6% |
| observation | 32× | 7.0× | 0.3% |

- **Timed alone** is the kernel call by itself, measured with CUDA events: the median of 200 calls (5 for the PyTorch flight
  predictor, which is very slow).
- **In the training loop** is what training gets. It also contains the Python call, collecting the arguments and waiting for the GPU. That
  overhead is about 0.1 ms per call, which is much more than the kernels themselves need, so the reward and observation speedups shrink.

**The flight comparison is not between equals.** The PyTorch version always runs all 400 steps for all balls, while a kernel thread stops when its ball has
crossed the line. In the benchmark the balls that arrive take 123 steps (median), and 20% never arrive. The PyTorch version also starts a
separate launch for each of about 130 small operations per step, which is why it takes about as long for 1,024 balls as for 16,384. A PyTorch version
that skipped finished balls would have been a stronger opponent. It was not written.

Milliseconds per call, timed alone:

| Kernel | Robots | PyTorch | Own kernel | Speedup |
|---|---:|---:|---:|---:|
| ball flight | 1,024 | 445 | 0.246 | 1,810× |
| ball flight | 4,096 | 597 | 0.451 | 1,325× |
| ball flight | 16,384 | 437 | 0.364 | 1,198× |
| observation | 1,024 | 0.600 | 0.022 | 27× |
| observation | 4,096 | 0.772 | 0.024 | 32× |
| observation | 16,384 | 0.695 | 0.156 | 4.5× |
| reward | 1,024 | 1.53 | 0.015 | 105× |
| reward | 4,096 | 1.48 | 0.013 | 110× |
| reward | 16,384 | 2.54 | 0.084 | 30× |

The reward kernel had 22 terms when it was timed and has 25 now. The lead of the reward and observation kernels drops at 16,384 robots;
the reason was not investigated.

Policy kernels: TODO_FINAL (timings of the rewritten version on an idle card, against PyTorch, `torch.compile`, a CUDA Graph and PyTorch in FP16)

**No Nsight Compute profile.** NVIDIA's kernel profiler starts in WSL2 and connects to the program, but then stops with

```
ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0.
```

The performance counters are locked for normal users since a security issue in 2018, and the lock sits in the NVIDIA driver, which in WSL2 is the
Windows one. An administrator can open it in Windows with the NVIDIA App (System > Advanced > Developer > Manage GPU Performance Counters) or the older
NVIDIA Control Panel ([NVIDIA's page](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters)).
That was not done here, so all timings use CUDA events. They show how long a kernel takes, but not why: no cache hit rates or instruction counts.

## Effect on training

One training iteration is 24 steps of 4,096 robots plus the PPO update. `scripts/profile_loop.py` waits for the GPU around
every stage so the times add up. **Each configuration on this page was measured once**, so differences of a few percent mean nothing.

![Where the training time goes](img/loop_profile.png)

| Stage, ms per iteration | Plain PyTorch | CUDA kernels |
|---|---:|---:|
| shot prediction | 6,104.2 (73.4%) | 3.4 (0.2%) |
| physics | 1,365.0 (16.4%) | 1,168.0 (62.0%) |
| PPO update | 325.6 (3.9%) | 255.5 (13.6%) |
| resets | 158.7 (1.9%) | 177.8 (9.4%) |
| env glue | 78.3 (0.9%) | 72.9 (3.9%) |
| read state | 70.5 (0.8%) | 69.7 (3.7%) |
| contacts and goals | 68.7 (0.8%) | 64.2 (3.4%) |
| reward maths | 50.6 (0.6%) | 3.2 (0.2%) |
| policy and critic | 34.8 (0.4%) | 31.6 (1.7%) |
| observation maths | 25.8 (0.3%) | 3.7 (0.2%) |
| observation glue | 12.0 (0.1%) | 10.7 (0.6%) |
| storage | 9.3 (0.1%) | 8.2 (0.4%) |
| returns | 3.9 (0.0%) | 3.9 (0.2%) |
| other | 13.6 (0.2%) | 12.3 (0.7%) |
| **total** | **8,321.0** | **1,885.1** |
| **steps per second** | **11,814** | **52,147** |

## Amdahl's law

If a share *f* of the time is made *s* times faster, the whole becomes `1 / ((1 - f) + f / s)` times faster. However large *s*
gets, the limit is `1 / (1 - f)`.

The three replaced stages took 6,180.6 of 8,321.0 ms, so *f* = 74.3%. They now take 10.3 ms, so *s* = 600. The prediction is
1 / (0.257 + 0.743 / 600) = 3.87x.

| Stages replaced | Share of the loop | Speedup of that share | Predicted loop speedup | Limit |
|---|---:|---:|---:|---:|
| shot prediction | 73.4% | 1,795× | 3.75× | 3.75× |
| reward and observation | 0.9% | 11× | 1.01× | 1.01× |
| all three | 74.3% | 600× | 3.87× | 3.89× |

The measured speedup is 4.41x, more than the kernels can explain. The stages that no kernel touches took 2,140 ms in
the PyTorch run and 1,875 ms in the CUDA run, mostly because of physics (1,365 against 1,168 ms). The cause is unknown. Using the same time for the
untouched stages in both runs gives 3.9x (with the slower times) to 4.3x (with the faster ones).

The three kernels now take 0.5% of an iteration and physics 62%, so only cheaper physics would make a large difference. The actor and critic together
are 1.7%, which is why training uses the normal PyTorch network and not the policy kernel.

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

TODO_FINAL: speed of the whole loop with the FP32 version.

## Batch size and physics settings

From `scripts/profile_loop.py` with the CUDA kernels and rsl_rl's own update. The data is in [physics_sweep.jsonl](data/physics_sweep.jsonl) and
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
