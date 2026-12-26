"""Times each CUDA kernel against its PyTorch version on the same inputs (run with the GPU otherwise idle)."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from g1fk import core, kernels
from test_kernels import Actor, reward_state

D = "cuda"


def timeit(fn, reps=200, warm=20):
    """Median milliseconds per call from CUDA events. The queue is drained around each call, so launch cost counts."""
    out = []
    for i in range(warm + reps):
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        if i >= warm:
            out.append(a.elapsed_time(b))
    return sorted(out)[len(out) // 2]


def cuda_graph(fn, x):
    static, g = x.clone(), torch.cuda.CUDAGraph()
    for _ in range(3):
        fn(static)
    with torch.cuda.graph(g):
        fn(static)
    return lambda: (static.copy_(x), g.replay())


rows = []


def add(kernel, n, **ms):
    ref = ms["pytorch"]
    rows.append(dict(kernel=kernel, robots=n, ms={k: round(v, 4) for k, v in ms.items()},
                     speedup={k: round(ref / v, 1) for k, v in ms.items() if k != "pytorch"}))
    print(rows[-1], flush=True)


with torch.inference_mode():
    for n in (1024, 4096, 8192, 16384):
        r = lambda *s: torch.randn(n, *s, device=D)
        s, w = reward_state(n), torch.tensor(list(core.REWARDS.values()), device=D)
        add("reward", n, pytorch=timeit(lambda: core.compute_rewards(s, w, 0.02)),
            cuda=timeit(lambda: kernels.compute_rewards(s, w, 0.02)))
        q = torch.nn.functional.normalize(r(4), dim=-1)
        obs = (r(3), q, r(3), r(23), r(23), r(23)[0], r(23), r(3), r(3), r(2, 3), r(2), r(), r() > 0)
        add("observation", n, pytorch=timeit(lambda: core.compute_obs(*obs)), cuda=timeit(lambda: kernels.compute_obs(*obs)))
        pos = torch.stack((-5 - 15 * torch.rand(n, device=D), r(), torch.full((n,), 0.11, device=D)), -1)
        vel = torch.stack((10 + 5 * torch.rand(n, device=D), r(), 6 * torch.rand(n, device=D)), -1)
        ang = torch.zeros_like(vel)
        add("ball flight", n, pytorch=timeit(lambda: core.predict_crossing(pos, vel, ang), reps=5, warm=1),
            cuda=timeit(lambda: kernels.predict_crossing(pos, vel, ang)))
        net, x = Actor().to(D), r(90)
        compiled = torch.compile(net)
        k32, k16 = kernels.FusedPolicy(net), kernels.FusedPolicy(net, fp16=True)
        half = Actor().to(D).half()
        xh = x.half()
        add("policy", n, pytorch=timeit(lambda: net(x)), torch_compile=timeit(lambda: compiled(x)),
            cuda_graph=timeit(cuda_graph(net, x)), pytorch_fp16=timeit(lambda: half(xh)),
            cuda_fp32=timeit(lambda: k32(x)), cuda_fp16_wmma=timeit(lambda: k16(x)))
Path("docs/data/kernel_bench.json").write_text(json.dumps(rows, indent=1))
