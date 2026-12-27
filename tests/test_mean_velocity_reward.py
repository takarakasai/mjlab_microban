"""Run: uv run python tests/test_mean_velocity_reward.py"""
import math
from types import SimpleNamespace as NS

import torch
from mjlab_microban.tasks.mdp import track_mean_velocity


def test_mean_counts_and_reset() -> None:
    yaw = torch.zeros(2, 3)
    cmd = torch.zeros(2, 3)
    env = NS(
        num_envs=2, device="cpu", step_dt=0.02,
        scene={"robot": NS(data=NS(root_link_ang_vel_b=yaw))},
        command_manager=NS(get_command=lambda _: cmd),
    )
    p = dict(std=1.0, command_name="twist", axes="yaw", window_s=0.4)
    term = track_mean_velocity(NS(params=p), env)
    for k in range(20):  # env 0 swings around 0, env 1 around 1 rad/s
        yaw[0, 2] = 3.0 * (-1) ** k
        yaw[1, 2] = 1.0 + 3.0 * (-1) ** k
        r = term(env, **p)
    torch.testing.assert_close(r, torch.tensor([1.0, math.exp(-1.0)]))
    term.reset(torch.tensor([1]))
    yaw[1, 2] = 0.0
    assert abs(term(env, **p)[1].item() - 1.0) < 1e-6


if __name__ == "__main__":
    test_mean_counts_and_reset()
    print("OK")
