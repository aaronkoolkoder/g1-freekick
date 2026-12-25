"""Times only the policy kernels against PyTorch: python scripts/bench_policy.py [--reps N]"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from g1fk import kernels
from test_kernels import Actor

p = argparse.ArgumentParser()
p.add_argument("--reps", type=int, default=300)
a = p.parse_args()


def timeit(fn):
    out = []
    for i in range(a.reps + 20):
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record()
        e.synchronize()
        if i >= 20:
            out.append(s.elapsed_time(e))
    out.sort()
    return f"{out[len(out) // 2]:.4f} ({out[0]:.4f})"


print("median (minimum) ms per call")
with torch.inference_mode():
    for n in (1024, 4096, 16384):
        net, half, x = Actor().cuda(), Actor().cuda().half(), torch.randn(n, 90, device="cuda")
        xh, k32, k16 = x.half(), kernels.FusedPolicy(net), kernels.FusedPolicy(net, fp16=True)
        print(f"{n:6d} robots: pytorch {timeit(lambda: net(x))} | cuda {timeit(lambda: k32(x))} | "
              f"pytorch fp16 {timeit(lambda: half(xh))} | cuda fp16 {timeit(lambda: k16(x))}", flush=True)
