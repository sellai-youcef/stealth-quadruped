"""Test a Go2 velocity policy: fixed commands from a normal stance, 10 s per robot. Reports tracking error, drift and falls."""
import warp as wp
wp.config.enable_backward = False
import argparse, json, sys
import torch
from isaaclab.app import add_launcher_args, launch_simulation
import stealth_tasks  # noqa: F401
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config

p = argparse.ArgumentParser()
p.add_argument("--policy", required=True, help="rsl_rl checkpoint")
p.add_argument("--out", default=None)
p.add_argument("--jit_out", default=None, help="also export the policy as TorchScript to this path")
p.add_argument("--noise", action="store_true", help="keep the training sensor noise on (as in the navigation example)")
p.add_argument("--stochastic", action="store_true", help="sample actions as during training")
p.add_argument("--train_events", action="store_true", help="keep the training resets")
p.add_argument("--task", default="Isaac-Velocity-Flat-UnitreeGo2")
p.add_argument("--per_cmd", type=int, default=64)
add_launcher_args(p)
args = p.parse_args()

CMDS = [(0, 0, 0), (0.3, 0, 0), (0.6, 0, 0), (1, 0, 0), (-0.5, 0, 0), (-1, 0, 0), (0, 0.5, 0), (0, -1, 0),
        (0, 0, 1), (0, 0, -1), (0.7, 0.5, 0), (0.7, 0, 0.7), (1, 0, -1), (-0.5, -0.5, 0.5)]
n = len(CMDS) * args.per_cmd
env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=True,
                                         overrides=["physics=ovphysx"] if args.task.startswith("Isaac") else [])
if args.noise:
    env_cfg.observations.policy.enable_corruption = True
env_cfg.scene.num_envs = n
env_cfg.seed = 7
env_cfg.episode_length_s = 1000.0
if not args.train_events:
    env_cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    env_cfg.events.reset_base.params["velocity_range"] = {}
env_cfg.commands.base_velocity.debug_vis = False
env_cfg.commands.base_velocity.heading_command = False
env_cfg.commands.base_velocity.rel_standing_envs = 0.0

with launch_simulation(env_cfg, args):
    import gymnasium as gym
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner

    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    u = env.unwrapped
    runner = create_rsl_rl_runner(env, agent_cfg, inference=True)
    runner.load(args.policy, map_location=agent_cfg.device)
    policy = runner.get_inference_policy(device=u.device)
    if args.jit_out:
        import os
        runner.export_policy_to_jit(path=os.path.dirname(os.path.abspath(args.jit_out)), filename=os.path.basename(args.jit_out))
    cmd = torch.tensor(CMDS, dtype=torch.float32, device=u.device).repeat_interleave(args.per_cmd, 0)
    term = u.command_manager.get_term("base_velocity")
    robot = u.scene["robot"]
    with torch.inference_mode():
        env.reset()
        alive = torch.ones(n, dtype=torch.bool, device=u.device)
        fall_t = torch.full((n,), float("nan"), device=u.device)
        esum = torch.zeros(n, 3, device=u.device); vsum = torch.zeros(n, 3, device=u.device); cnt = torch.zeros(n, device=u.device)
        start = None
        T = 500
        for t in range(T):
            term.vel_command_b[:] = cmd
            obs = env.get_observations()
            _, _, dones, _ = env.step(runner.alg.actor(obs, stochastic_output=True) if args.stochastic else policy(obs))
            newly = alive & dones.bool()
            fall_t[newly] = (t + 1) * u.step_dt
            alive &= ~dones.bool()
            if t >= 100:
                v = torch.cat([robot.data.root_lin_vel_b.torch[:, :2], robot.data.root_ang_vel_b.torch[:, 2:3]], 1)
                esum += (v - cmd).abs() * alive[:, None]; vsum += v * alive[:, None]; cnt += alive
            if t == 100:
                start = robot.data.root_pos_w.torch[:, :2].clone()
        disp = (robot.data.root_pos_w.torch[:, :2] - start).norm(dim=1)
    rows = []
    for i, c in enumerate(CMDS):
        s = slice(i * args.per_cmd, (i + 1) * args.per_cmd)
        a = alive[s]
        e = (esum[s][a] / cnt[s][a, None]).mean(0).tolist(); v = (vsum[s][a] / cnt[s][a, None]).mean(0).tolist()
        f = fall_t[s]; f = f[~f.isnan()]
        rows.append(dict(cmd=c, falls=1 - a.float().mean().item(), early=(f < 1.0).float().sum().item() / args.per_cmd,
                         mean_vel=v, abs_err=e, disp_8s=disp[s][a].mean().item()))
        print("RESULT cmd (%.1f %.1f %.1f) falls %5.1f%% (in 1st s %5.1f%%) mean vel (%.2f %.2f %.2f) abs err (%.2f %.2f %.2f) moved %.2f m"
              % (*c, 100 * rows[-1]["falls"], 100 * rows[-1]["early"], *v, *e, rows[-1]["disp_8s"]), flush=True)
    if args.out:
        json.dump(rows, open(args.out, "w"), indent=1)
    env.close()
