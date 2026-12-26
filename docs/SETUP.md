# Setup

Machine: RTX 2080 Ti (11 GB, sm_75), Ryzen 9 3950X, 64 GB RAM, Windows 11 with WSL2 (Ubuntu 24.04).

WSL2 runs a real Linux system inside Windows and shares the Windows NVIDIA driver. Do not install a Linux
NVIDIA driver inside it.

## 1. Ubuntu

In Windows PowerShell, once:

```powershell
wsl --install Ubuntu-24.04 --location D:\WSL\Ubuntu-24.04
```

`--location` is only needed to keep it off the C: drive. Inside Ubuntu:

```bash
nvidia-smi    # must list the GPU; if not, update the NVIDIA driver in Windows
sudo apt install build-essential ninja-build git gh tmux ffmpeg python3.12-venv python3-dev libgl1 libegl1 pandoc
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## 2. CUDA compiler

Only the compiler and profiler are needed. They come from NVIDIA's `wsl-ubuntu` package repository, which has to be added first
(choose Linux, x86_64, WSL-Ubuntu, deb (network) on NVIDIA's CUDA 12.6 download page). The version must match the one PyTorch was built with.

```bash
sudo apt install --no-install-recommends cuda-nvcc-12-6 cuda-cudart-dev-12-6 cuda-nvml-dev-12-6 \
    cuda-nvtx-12-6 cuda-cupti-dev-12-6 cuda-nsight-compute-12-6
```

## 3. The project

Keep it in the Linux file system (for example `~/code`), not under `/mnt/c`, which is much slower.

```bash
uv venv --python 3.12 .venv
uv pip install torch==2.14.1+cu126 --index-url https://download.pytorch.org/whl/cu126
uv pip install "setuptools>=77"
uv pip install -e . torch==2.14.1+cu126
source env.sh                              # in every new shell, from the repository folder
python setup.py build_ext --inplace        # builds the CUDA kernels, about 35 s
python -m pytest tests                     # 73 tests, needs the GPU; 10 are skipped until the human kick is there (see README)
```

The versions that matter are PyTorch 2.14.1 (CUDA 12.6), Genesis 1.7.0 and rsl_rl 6.1.0. Without the compiled kernels, everything
still runs on the PyTorch versions, only slower ([KERNELS.md](KERNELS.md)).

## Long runs

Start training inside `tmux`, set Windows sleep to "Never", and keep one Ubuntu window open.

## Things that went wrong, and the fixes

- **Genesis says `Arch=cuda is not supported`** although PyTorch sees the GPU. Genesis looks for `libcuda.so`, but WSL
  only registers `libcuda.so.1`. Adding `/usr/lib/wsl/lib` to `LD_LIBRARY_PATH` fixes it (`env.sh`).
- **The simulator is sometimes 3-4x slower.** Genesis has two contact solvers, times both at start-up and keeps the winner, but on this
  card it often kept the slow one. `env.sh` forces the fast one ([DECISIONS.md](DECISIONS.md)).
- **PyTorch silently upgraded.** Installing rsl_rl on its own replaced the CUDA 12.6 build with a CUDA 13.2 one,
  and the extension would not compile. Name the exact torch build in every install command.
- **Background jobs die with the shell** in WSL. Long runs go in tmux, with one idle `wsl` process kept open.
- **The first run of each scene is slow** (about a minute) because Genesis compiles its physics kernels.
- **Other programs on the GPU slow training down.** A game running at the same time made it 2-5x slower.
