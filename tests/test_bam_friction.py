"""The BAM backend must strip each joint's *own* friction force from its load torque.

Run: uv run python tests/test_bam_friction.py
In the air, away from the joint limits, joint friction is the only constraint force, so the
per-dof friction found by bam must equal MuJoCo's qfrc_constraint on every joint. (microban's
simulation once matched joint ids with dof ids and used another joint's force.)
"""

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import mjlab_microban.tasks  # noqa: F401


def test_own_friction_is_removed() -> None:
    cfg = load_env_cfg("Mjlab-Velocity-Microban")
    cfg.scene.num_envs = 4
    cfg.events["reset_base"].params["pose_range"]["z"] = (1.0, 1.0)
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    env.reset()
    for _ in range(3):  # 60 ms of free fall with random targets
        env.step(0.2 * torch.randn(4, env.action_manager.total_action_dim))
    robot = env.scene["robot"]
    (act,) = robot.actuators
    data = env.sim.data
    friction = act._dof_friction_force(data.qfrc_bias.shape[-1])[:, act._dof_ids]
    total = act._as_tensor(data.qfrc_constraint)[:, act._dof_ids]
    assert total.abs().max() > 0.01
    torch.testing.assert_close(friction, total, atol=1e-5, rtol=1e-4)
    # Friction loss is written per world and per joint
    assert act._as_tensor(env.sim.model.dof_frictionloss)[:, act._dof_ids].std(0).min() > 0
    assert torch.isfinite(robot.data.joint_pos).all()


if __name__ == "__main__":
    test_own_friction_is_removed()
    print("OK")
