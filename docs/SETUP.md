# Setup notes

Machine: RTX 2080 Ti (11 GB, sm_75), Ryzen 9 3950X, 64 GB RAM, Windows 11 with WSL2 (Ubuntu 24.04).

WSL2 runs a real Linux system inside Windows and shares the Windows NVIDIA driver. Do not install a Linux
NVIDIA driver inside it.

```bash
# Windows PowerShell, once
wsl --install Ubuntu-24.04 --location D:\WSL\Ubuntu-24.04

# inside Ubuntu
sudo apt install build-essential ninja-build git gh tmux ffmpeg python3.12-venv python3-dev libgl1 libegl1 pandoc
curl -LsSf https://astral.sh/uv/install.sh | sh
# CUDA compiler and profiler only, from NVIDIA's wsl-ubuntu repository
sudo apt install --no-install-recommends cuda-nvcc-12-6 cuda-cudart-dev-12-6 cuda-nvml-dev-12-6 \
    cuda-nvtx-12-6 cuda-cupti-dev-12-6 cuda-nsight-compute-12-6

# in the repository
uv venv --python 3.12 .venv
uv pip install torch==2.14.1+cu126 --index-url https://download.pytorch.org/whl/cu126
uv pip install -e . torch==2.14.1+cu126
source env.sh
python setup.py build_ext --inplace
python -m pytest tests
```

Things that went wrong and their fixes:

- **Genesis: `Arch=cuda is not supported`** while PyTorch sees the GPU. Genesis looks for `libcuda.so`, but WSL
  only registers `libcuda.so.1`. Adding `/usr/lib/wsl/lib` to `LD_LIBRARY_PATH` fixes it (`env.sh`).
- **PyTorch silently upgraded.** Installing rsl_rl on its own replaced the CUDA 12.6 build with a CUDA 13.2 one,
  and the extension would not compile. Name the exact torch build in every install command.
- **Background jobs die with the shell** in WSL. Long runs go in tmux, with one idle `wsl` process kept open.
- **The first run of each scene is slow** (about a minute) because Genesis compiles its physics kernels.
