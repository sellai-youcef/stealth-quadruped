"""Fixed-difficulty stealth evaluation. Counts exactly one (the first) episode per env, so short episodes are not over-counted.
--agent straight | random | <rsl_rl checkpoint>"""
import warp as wp
wp.config.enable_backward = False
import argparse, json, math, time
import torch
from isaaclab.app import add_launcher_args, launch_simulation
import stealth_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config

p = argparse.ArgumentParser()
p.add_argument("--agent", required=True)
p.add_argument("--d", type=float, nargs="+", default=[1.0], help="difficulty levels; envs are split evenly between them")
p.add_argument("--num", type=int, default=1024, help="episodes per level")
p.add_argument("--seed", type=int, default=123)
p.add_argument("--out", default=None)
p.add_argument("--vy", type=float, default=None, help="sideways speed limit the policy was trained with [m/s]")
p.add_argument("--rec_n", type=int, default=64)
p.add_argument("--record", default=None, help="save trajectories of the first 64 envs per level to this .pt file")
add_launcher_args(p)
args = p.parse_args()
L = len(args.d); n = args.num * L
cfg, agent_cfg = resolve_task_config("Stealth-Go2", "rsl_rl_cfg_entry_point", overrides=[])
cfg.scene.num_envs = n; cfg.seed = args.seed; cfg.commands.stealth.fixed = True
if args.vy: cfg.actions.walk.scale = (1.0, args.vy, 1.0)

with launch_simulation(cfg, args):
    import gymnasium as gym
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner
    from stealth_tasks import geometry as g

    env = RslRlVecEnvWrapper(gym.make("Stealth-Go2", cfg=cfg), clip_actions=agent_cfg.clip_actions)
    u = env.unwrapped; dev = u.device; s = u.command_manager.get_term("stealth"); tm = u.termination_manager
    s.d[:] = torch.tensor(args.d, device=dev).repeat_interleave(args.num)
    held = torch.zeros(n, 3, device=dev)

    def straight(obs, t):
        pos, yaw = s.pos(), s.yaw()
        err = g.wrap(torch.atan2(-pos[:, 1], -pos[:, 0]) - yaw)
        return torch.stack([torch.cos(err).clamp(0, 1), torch.zeros_like(err), (2 * err).clamp(-1, 1)], -1)

    def random(obs, t):
        if t % 5 == 0:
            held[:] = 2 * torch.rand(n, 3, device=dev) - 1
        return held

    if args.agent in ("straight", "random"):
        act = {"straight": straight, "random": random}[args.agent]
    else:
        runner = create_rsl_rl_runner(env, agent_cfg, inference=True)
        runner.load(args.agent, map_location=dev)
        pi = runner.get_inference_policy(device=dev)
        act = lambda obs, t: pi(obs)  # noqa: E731

    t0 = time.time()
    with torch.inference_mode():
        obs, _ = env.reset()
        live = torch.ones(n, dtype=torch.bool, device=dev)
        names = ["seen", "success", "fallen", "out_of_arena", "too_slow"]
        out = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in names}
        closest, start, dur = s.min_dist.clone(), s.start_dist.clone(), torch.zeros(n, device=dev)
        body_seen, touch = torch.zeros(n, dtype=torch.bool, device=dev), torch.zeros(n, device=dev)
        lay = {k: getattr(s, k).clone().cpu() for k in ("centers", "halfs", "active", "speed")}
        nb = s.active.sum(1).float()
        rec = []; ridx = torch.cat([torch.arange(args.rec_n) + i * args.num for i in range(L)]).to(dev) if args.record else None
        # keep the finished episode's closest distance: read it before the env resets the term
        real_finalize = s.finalize
        def finalize(ids):
            real_finalize(ids)
            first = ids[live[ids]]
            closest[first] = s.min_dist[first]
        s.finalize = finalize
        for t in range(u.max_episode_length + 1):
            if args.record:
                rec.append(torch.cat([s.pos()[ridx], s.yaw()[ridx, None], s.gaze[ridx, None], live[ridx, None].float()], -1).cpu())
            pos, yaw = s.pos(), s.yaw(); f = 0.28 * torch.stack([torch.cos(yaw), torch.sin(yaw)], -1)
            body_seen |= live & (s.visible(pos + f) | s.visible(pos - f))
            touch += live * (g.rect_distance(pos, s.centers, s.halfs, s.active) < 0.35) * u.step_dt
            obs, _, dones, _ = env.step(act(obs, t))
            end = live & dones.bool()
            for k in names:
                out[k] |= end & tm.get_term(k)
            dur[end] = (t + 1) * u.step_dt
            live &= ~end
            if not live.any():
                break
    res = []
    for i, d in enumerate(args.d):
        q = slice(i * args.num, (i + 1) * args.num)
        ok = out["success"][q]
        m = {k: out[k][q].float().mean().item() for k in names}
        sp, r, b = g.difficulty_params(torch.tensor(d))
        m.update(agent=args.agent, d=d, episodes=args.num, unfinished=int(live[q].sum()), sweep_deg_s=math.degrees(sp),
                 mean_start=start[q].mean().item(), boxes=nb[q].mean().item(), closest_mean=closest[q].mean().item(),
                 closest_median=closest[q].median().item(), duration_success=dur[q][ok].mean().item() if ok.any() else None,
                 body_peek_in_success=body_seen[q][ok].float().mean().item() if ok.any() else None, touch_s=touch[q].mean().item())
        res.append(m)
        print("RESULT d %.2f sweep %2.0f start %4.1f boxes %.1f | success %5.1f%% seen %5.1f%% fell %4.1f%% left %4.1f%% slow %4.1f%% | closest unseen mean %.2f median %.2f m | success time %s s | nose/tail peeked %s | near box %.1f s"
              % (d, m["sweep_deg_s"], m["mean_start"], m["boxes"], 100 * m["success"], 100 * m["seen"], 100 * m["fallen"], 100 * m["out_of_arena"],
                 100 * m["too_slow"], m["closest_mean"], m["closest_median"], "%.0f" % m["duration_success"] if ok.any() else "-",
                 "%.0f%%" % (100 * m["body_peek_in_success"]) if ok.any() else "-", m["touch_s"]), flush=True)
    print("RESULT wall time %.0f s for %d envs, %d steps" % (time.time() - t0, n, t + 1))
    if args.out: json.dump(res, open(args.out, "w"), indent=1)
    if args.record: torch.save(dict(traj=torch.stack(rec), d=args.d, outcome={k: v[ridx].cpu() for k, v in out.items()}, **{k: v[ridx.cpu()] for k, v in lay.items()}), args.record)
    env.close()
