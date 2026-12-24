# source env.sh  -- run from the repository root before any script
# WSL keeps the NVIDIA driver library here, and Genesis only looks for libcuda.so on the library path.
[ -d /usr/lib/wsl/lib ] && export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.6}
export PATH=$HOME/.local/bin:$CUDA_HOME/bin:$PATH
# Genesis times two contact solvers at start-up and keeps the winner, but judges on two samples and sometimes keeps
# the one that is 3-4x slower on this card. Force the fast one (docs/DECISIONS.md).
export QD_PERFDISPATCH_FORCE=${QD_PERFDISPATCH_FORCE-solve_body:solve_decomposed}
source .venv/bin/activate
export PYTHONUNBUFFERED=1
