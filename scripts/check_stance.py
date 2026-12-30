"""Hold the default pose and random small motions: standing height, which bodies have colliders, base contact force."""
import warp as wp
wp.config.enable_backward = False
import argparse, torch
from isaaclab.app import add_launcher_args, launch_simulation
import stealth_tasks  # noqa
from isaaclab_tasks.utils import resolve_task_config
p = argparse.ArgumentParser(); add_launcher_args(p); a = p.parse_args()
cfg, _ = resolve_task_config("Stealth-Walk-Go2", "rsl_rl_cfg_entry_point", play_mode=True, overrides=[])
cfg.scene.num_envs = 64
cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
with launch_simulation(cfg, a):
    import gymnasium as gym
    env = gym.make("Stealth-Walk-Go2", cfg=cfg); u = env.unwrapped; env.reset()
    r = u.scene["robot"]; c = u.scene.sensors["contact_forces"]
    print("RESULT bodies", r.body_names); print("RESULT joints", r.joint_names)
    print("RESULT default joints", [round(x, 2) for x in r.data.default_joint_pos.torch[0].tolist()])
    for i in range(100): env.step(torch.zeros(64, 12, device=u.device))
    print("RESULT height after 2 s holding default pose: %.3f" % r.data.root_pos_w.torch[:, 2].mean())
    f = c.data.net_forces_w.torch.norm(dim=-1).mean(0)
    print("RESULT contact force per body", {n: round(x, 1) for n, x in zip(c.body_names, f.tolist())})
    print("RESULT joint error", (r.data.joint_pos.torch - r.data.default_joint_pos.torch).mean(0).tolist())
    print("RESULT terms", u.reward_manager.active_terms, u.event_manager.active_terms)
    env.close()
