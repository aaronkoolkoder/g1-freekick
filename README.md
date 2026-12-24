# g1-freekick

Training a simulated Unitree G1 humanoid to take free kicks in [Genesis](https://github.com/Genesis-Embodied-AI/genesis-world), on one RTX 2080 Ti.

Work in progress. Setup is in [docs/SETUP.md](docs/SETUP.md), choices and reasons in [docs/DECISIONS.md](docs/DECISIONS.md).

## Simulator throughput

Robot control steps per second (50 Hz control, 4 physics substeps, raw simulation without learning):

| Robots | Steps/s | GPU memory in use |
|---:|---:|---:|
| 1,024 | 31,700 | 2.1 GB |
| 2,048 | 55,300 | 2.7 GB |
| **4,096** | **75,200** | **3.9 GB** |
| 8,192 | 88,700 | 6.3 GB |
| 12,288 | 17,200 | 9.5 GB |

Memory includes about 1.5 GB used by Windows. Reproduce with `scripts/bench_sweep.sh`.
