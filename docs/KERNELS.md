# CUDA kernels

Four kernels replace the parts of the training loop that are plain batched maths. They are written in CUDA C++ as a
PyTorch extension for the RTX 2080 Ti (compute capability 7.5) and work directly on PyTorch's GPU tensors.

| Kernel | Code | Replaces |
|---|---|---|
| Reward | [csrc/reward.cu](../csrc/reward.cu) | `core.compute_rewards` |
| Observation | [csrc/observation.cu](../csrc/observation.cu) | `core.compute_obs` |
| Ball flight | [csrc/flight.cu](../csrc/flight.cu) | `core.predict_crossing` |
| Policy (FP32 and FP16) | [csrc/policy.cu](../csrc/policy.cu) | forward pass of the actor network |

The PyTorch versions in [g1fk/core.py](../g1fk/core.py) stay in the repository. They are the reference for the tests, and
[g1fk/kernels.py](../g1fk/kernels.py) has the same function signatures, so the environment can use either.

The short version: training is 4.4x faster end to end, nearly all of it from one kernel, and the policy kernel is not
used in training at all.

## Why one launch beats many

PyTorch runs `a * b + c` as two separate GPU launches, each of which reads its inputs from memory and writes its result
back. For 4,096 robots each launch has very little to do, so most of the time goes to starting it. A fused kernel
starts once, and each thread keeps its intermediate values in registers.

## What each kernel does

**Reward.** One thread per robot computes all the reward terms (listed in [ENVIRONMENT.md](ENVIRONMENT.md)). A single
loop over the 23 joints feeds the terms for pose, arms, smoothness, joint speed, joint acceleration, torque and joint limits. It writes every
weighted term as well as the total, because the training log needs them.

**Observation.** One thread per robot builds the 90 inputs of the policy: it rotates the world-frame quantities into the
robot's own frame, scales them and clamps them.

**Ball flight.** One thread per ball follows it in 10 ms steps until it reaches the goal line, for at most 4 s (400 steps).
Each step has gravity, drag, curl from spin, bounces, skidding and rolling. The result is where and when the ball crosses the
line, which is used to reward a shot shortly after contact. A thread stops as soon as its ball is across.

**Policy.** The actor network is 90-512-256-128-23 with ELU activations. One block of 256 threads handles a tile of
robots and keeps all activations in shared memory.
- *FP32:* 16 robots per block. Each thread computes one output neuron for the whole tile.
- *FP16:* 32 robots per block. The matrix products run on the tensor cores through NVIDIA's WMMA interface in 16x16 tiles.
  Products are FP16 and sums are FP32. Layers are padded to multiples of 16.

## Tests

`python -m pytest tests/test_kernels.py` compares every kernel with its PyTorch version on random inputs, for a single
robot, an awkward number that does not fill a block, and about 4,096. All 15 tests pass.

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

Median milliseconds per call, timed with CUDA events. The GPU queue is emptied before each call, so the cost of launching is
included. Every number is the median of 200 calls, except for the PyTorch flight predictor, which is so slow that it got 5. The reward
kernel was timed with 22 terms, before the three terms for natural motion were added. Regenerate with `scripts/bench_kernels.py`, then `scripts/make_charts.py` for the tables.

![Kernel speed compared with PyTorch](img/kernel_speedup.png)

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

| Policy version | 1,024 robots | 4,096 robots | 16,384 robots |
|---|---:|---:|---:|
| PyTorch | 0.201 | 0.434 | 1.15 |
| torch.compile | 0.306 | 0.391 | 1.06 |
| PyTorch in a CUDA Graph | 0.193 | 0.318 | 1.19 |
| PyTorch FP16 | 0.091 | 0.105 | 0.375 |
| own kernel, FP32 | 0.461 | 1.14 | 4.41 |
| own kernel, FP16 tensor cores | 0.090 | 0.191 | 0.748 |

**Why there is no Nsight Compute profile.** NVIDIA's kernel profiler starts in WSL2 and connects to the program, but then stops with

```
ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0.
```

The performance counters are locked for normal users since a security issue in 2018, and the lock sits in the NVIDIA driver, which in WSL2 is the
Windows one. An administrator can open it in Windows with the NVIDIA App (System > Advanced > Developer > Manage GPU Performance Counters) or the older
NVIDIA Control Panel ([NVIDIA's page](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters)).
That was not done here, so all timings use CUDA events. They show how long a kernel takes, but not why: no cache hit rates or instruction counts.

## Effect on training

One training iteration is 24 steps of 4,096 robots plus the PPO update. `scripts/profile_loop.py` waits for the GPU around
every stage so the times add up.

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

## Fast learner

With the kernels in place, the PPO update is the largest stage after physics. [g1fk/fast_ppo.py](../g1fk/fast_ppo.py) is the same algorithm as
rsl_rl's, but one minibatch (forward, backward, gradient clipping and Adam) is recorded once as a CUDA Graph and then replayed
without Python in between. It can also run the network layers in FP16 on the tensor cores.

| Version, on made-up data | ms per update | Speedup |
|---|---:|---:|
| rsl_rl | 238.2 | 1.0× |
| CUDA Graph, FP32 | 188.9 | 1.3× |
| CUDA Graph, FP16 (before its scaling was fixed) | 88.6 | 2.7× |

The final training run uses the FP32 version. `tests/test_fast_ppo.py` checks that it moves the weights like rsl_rl's update does, and that checkpoints
can be exchanged between the two.

**A fast result that was wrong.** The first full-loop profiles with FP16 looked excellent: 64,038 steps/s with 4,096 robots and 84,481 with 8,192.
But all 20 minibatches of the last update had overflowed and were skipped. FP16 cannot hold numbers above 65,504, so the loss is multiplied
by a scale that has to suit the gradients, and the critic's are far larger than the actor's. One shared scale did not fit both. The code
did the right thing by throwing the broken gradients away, which also meant that nothing was learned. The speed test on made-up data had not
shown it, because nothing overflowed there. Both rows were deleted. The lesson: **a speed test has to check that the work was done.**

Each network now has its own scale that adapts by itself, and no minibatch was skipped in three updates on real data with 512 robots. The
fixed version has not been timed or used for a training run, so FP16 is off by default.

TODO_FINAL: speed of the whole loop with the FP32 version.

## More robots per batch

| Robots | ms per iteration | Steps per second | Compared with 4,096 |
|---:|---:|---:|---:|
| 4,096 | 1,885.1 | 52,147 | 1.00× |
| 6,144 | 2,191.4 | 67,287 | 1.29× |
| 8,192 | 2,676.9 | 73,447 | 1.41× |

All three use the CUDA kernels and rsl_rl's own PPO update, and each was measured once. Many stages take almost as long for 4,096 robots as for 8,192, so
a larger batch is nearly free until physics dominates. Compared with the plain PyTorch loop (11,814 steps/s at 4,096 robots) this is 6.2×,
but part of that comes from the batch size and not from the kernels: the PyTorch loop was not measured with 8,192. More steps per second also do not have
to mean faster learning, because each iteration still makes only 20 gradient steps.

## Physics settings that did not help

At 4,096 robots, compared with 52,147 steps/s: a shorter line search (51,798), a looser tolerance (51,454), the CG solver (51,099), single-point contacts (50,584) and
fewer collision pairs (51,032) were all no faster. Only 5 solver iterations in place of 10 gained anything (55,833 steps/s, 7%). It was not adopted: the
goal rate in that profile was 73%, against 80-87% for the other settings at 4,096 robots. These profiles are short and one with 6,144 robots and 10 iterations also gave
71%, so the drop may be chance.

## Amdahl's law

If a share *f* of the time is made *s* times faster, the whole becomes `1 / ((1 - f) + f / s)` times faster. However large *s*
gets, the limit is `1 / (1 - f)`.

The three replaced stages took 6,104.2 + 50.6 + 25.8 = 6,180.6 of 8,321.0 ms, so *f* = 74.3%. They now take 10.3 ms, so
*s* = 600. The prediction is 1 / (0.257 + 0.743 / 600) = 3.87x, and even infinitely fast kernels would give only 3.89x.

| Stages replaced | Share of the loop | Speedup of that share | Predicted loop speedup | Limit |
|---|---:|---:|---:|---:|
| shot prediction | 73.4% | 1,795× | 3.75× | 3.75× |
| reward and observation | 0.9% | 11× | 1.01× | 1.01× |
| all three | 74.3% | 600× | 3.87× | 3.89× |

**The measured speedup is 4.41x, which is more than the kernels can explain.** The stages that no kernel touches took 2,140 ms in
the PyTorch run and 1,875 ms in the CUDA run, mostly because physics was faster (1,365 against 1,168 ms). Each version was
measured once, and the cause of that difference was not investigated. Using the same time for the
untouched stages in both runs puts the kernels' own contribution between 3.9x and 4.3x.

After the change the picture is reversed. The three kernels take 0.5% of an iteration, so making them faster still would
gain nothing. Physics is 62%: only a faster simulator, or fewer physics steps, would help much now.

## What the numbers do not say on their own

- **Most of the gain comes from replacing one badly shaped PyTorch loop.** The flight predictor in PyTorch is 400 steps of many
  small operations, always run to the end. Its time hardly depends on the number of balls (445 ms for 1,024 and 437 ms for
  16,384), so nearly all of it is launch overhead (about 130 launches per step). The timings themselves vary: 597 ms at 4,096 is
  higher than at both other sizes, and inside the training loop, where only the balls just kicked are predicted, the average was 254 ms per environment step. A smarter PyTorch version, for example one that stops once
  every ball has landed, would have narrowed the gap. It was not tried.
- **The reward and observation kernels are 110x and 32x faster and barely matter.** Together those stages were 0.9% of the loop.
- **The FP32 policy kernel is slower than PyTorch**, 1.14 against 0.434 ms at 4,096 robots. The likely reason is that every block
  reads the full set of weights again for only 16 robots, while PyTorch calls NVIDIA's tuned matrix library on the whole batch.
- **The tensor-core kernel beats FP32 PyTorch but not FP16 PyTorch.** At 1,024 robots they are level (0.090 and 0.091 ms). At 4,096
  plain `.half()` PyTorch needs 0.105 ms against 0.191 ms.
- **It would not matter if the policy kernel were faster.** The actor and critic together are 1.7% of the loop, so removing them
  completely would give 1.02x. Training therefore uses the normal PyTorch network.
- **The reward and observation kernels lose some of their lead at 16,384 robots.** The data may no longer fit in the GPU's
  cache. This was not investigated.
