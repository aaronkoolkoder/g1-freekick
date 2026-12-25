import pytest
import torch

from g1fk import core

kernels = pytest.importorskip("g1fk.kernels")
D = "cuda"


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


@pytest.mark.parametrize("n", [1, 255, 4097])
def test_flight(n):
    pos = torch.rand(n, 3, device=D) * torch.tensor([-8.0, 4.0, 1.0], device=D) + torch.tensor([0.0, -2.0, 0.11], device=D)
    vel = torch.randn(n, 3, device=D) * torch.tensor([3.0, 1.0, 1.5], device=D) + torch.tensor([4.0, 0.0, 0.5], device=D)
    pos[n // 2:, 2], vel[n // 2:, 2] = 0.11, 0.0
    ang = 30 * torch.randn(n, 3, device=D)
    a, b = core.predict_crossing(pos, vel, ang), kernels.predict_crossing(pos, vel, ang)
    same = a[3] == b[3]
    assert same.float().mean() > 0.999
    for x, y in zip(a[:3], b[:3]):
        err = (x - y).abs()[same]
        # A ball that lands exactly on the bounce threshold can take the other branch, so allow rare outliers.
        assert err.median() < 1e-4 and (err < 5e-3).float().mean() > 0.998


@pytest.mark.parametrize("n", [1, 127, 4096])
def test_observation(n):
    r = lambda *s: torch.randn(n, *s, device=D)
    quat = torch.nn.functional.normalize(r(4), dim=-1)
    args = (r(3), quat, 5 * r(3), r(23), 10 * r(23), torch.randn(23, device=D), 4 * r(23), 3 * r(3), 5 * r(3), r(2, 3),
            r(2), torch.rand(n, device=D), torch.rand(n, device=D) > 0.5)
    want, got = core.compute_obs(*args), kernels.compute_obs(*args)
    assert got.shape == (n, core.OBS_DIM)
    assert (want - got).abs().max() < 1e-5


def reward_state(n):
    r = lambda *s: torch.randn(n, *s, device=D)
    flag = lambda p: torch.rand(n, device=D) < p
    q0 = torch.randn(23, device=D) * 0.3
    return dict(
        base_pos=r(3) * 0.05 + torch.tensor([-4.0, 0.0, 0.75], device=D), base_vel=0.5 * r(3), gravity=0.2 * r(3),
        q=q0 + 0.3 * r(23), dq=5 * r(23), last_dq=5 * r(23), default_q=q0, q_lo=q0 - 0.5, q_hi=q0 + 0.5, torque=30 * r(23), action=r(23),
        last_action=r(23), foot_pos=0.05 * r(2, 3) + torch.tensor([-3.8, 0.0, 0.05], device=D), foot_vel=2 * r(2, 3),
        ball_pos=0.1 * r(3) + torch.tensor([-3.6, 0.0, 0.11], device=D), target=0.5 * r(2),
        time=4 * torch.rand(n, device=D), cross_err=r().abs(), shot_speed=4 * r(), aim_dy=r().abs(), aim_dz=r().abs(),
        ready=flag(0.5).float(), backswing=r().abs(), inside=r(), sidespin=25 * r(), dq_max=torch.full((23,), 8.0, device=D),
        kicked=flag(0.5), shot=flag(0.3), scored=flag(0.3), body_touch=flag(0.1), fell=flag(0.1))


@pytest.mark.parametrize("n", [1, 127, 4096])
def test_rewards(n):
    s = reward_state(n)
    w = torch.tensor(list(core.REWARDS.values()), device=D)
    (total, terms), (ktotal, kterms) = core.compute_rewards(s, w, 0.02), kernels.compute_rewards(s, w, 0.02)
    assert kterms.shape == (n, len(core.REWARDS))
    assert torch.allclose(terms, kterms, rtol=1e-4, atol=1e-5)
    assert torch.allclose(total, ktotal, rtol=1e-4, atol=1e-4)


class Actor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from rsl_rl.modules import MLP, EmpiricalNormalization
        self.obs_normalizer = EmpiricalNormalization(90)
        self.mlp = MLP(90, 23, [512, 256, 128], "elu")

    def forward(self, x):
        return self.mlp(self.obs_normalizer(x))


@pytest.mark.parametrize("n", [1, 33, 4096])
@pytest.mark.parametrize("fp16", [False, True])
def test_policy(n, fp16):
    net = Actor().to(D)
    net.obs_normalizer.update(2 * torch.randn(1000, 90, device=D) + 0.5)
    x = 2 * torch.randn(n, 90, device=D) + 0.5
    with torch.no_grad():
        want = net(x)
    got = kernels.FusedPolicy(net, fp16)(x)
    assert (want - got).abs().max() < (2e-2 if fp16 else 1e-5) * want.abs().max().clamp_min(1.0)
