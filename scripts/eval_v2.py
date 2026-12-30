"""Version 2 evaluation: every agent plays the same layouts, one episode per robot.
  eval_v2.py --agents v2=checkpoints/stealth_policy_v2.pt v1=checkpoints/stealth_policy.pt steer straight random --d 0 1 2
--boxes 0 | 1: version 1 or version 2 boxes.   --rule whole | centre | off: what counts as seen (off: nothing, a pure walking test)."""
import warp as wp
wp.config.enable_backward = False
import argparse, json, math, time
import torch
from isaaclab.app import add_launcher_args, launch_simulation
import stealth_tasks  # noqa: F401
from stealth_tasks import geometry as g
from stealth_tasks.baselines import BASELINES
from stealth_tasks.checkpoints import widen
from stealth_tasks.stealth_env_cfg import boxes_cfg
from isaaclab_tasks.utils import resolve_task_config

p = argparse.ArgumentParser()
p.add_argument("--agents", nargs="+", required=True, help="straight, steer, random or name=checkpoint")
p.add_argument("--d", type=float, nargs="+", default=[1.0]); p.add_argument("--num", type=int, default=1024, help="episodes per level")
p.add_argument("--seed", type=int, default=123); p.add_argument("--boxes", type=float, default=1.0)
p.add_argument("--rule", choices=["whole", "centre", "off"], default="whole"); p.add_argument("--out")
p.add_argument("--record", help="save the paths of all robots of the first agent to this .pt file")
add_launcher_args(p); a = p.parse_args()
L = len(a.d); n = a.num * L
cfg, agent_cfg = resolve_task_config("Stealth-Go2-V2", "rsl_rl_cfg_entry_point", overrides=[])
cfg.scene.num_envs = n; cfg.seed = a.seed; cfg.scene.boxes = boxes_cfg(a.boxes)
st = cfg.commands.stealth; st.fixed = True; st.whole_body = a.rule == "whole"; st.viewer_on = a.rule != "off"

with launch_simulation(cfg, a):
    import gymnasium as gym
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner
    env = RslRlVecEnvWrapper(gym.make("Stealth-Go2-V2", cfg=cfg), clip_actions=agent_cfg.clip_actions)
    u = env.unwrapped; dev = u.device; s = u.command_manager.get_term("stealth"); tm = u.termination_manager
    s.d[:] = torch.tensor(a.d, device=dev).repeat_interleave(a.num); s.b[:] = a.boxes
    runner = create_rsl_rl_runner(env, agent_cfg, inference=True); n_obs = env.get_observations()["policy"].shape[1]
    names = ["seen", "success", "fallen", "out_of_arena", "too_slow"]
    live = torch.ones(n, dtype=torch.bool, device=dev); closest = torch.zeros(n, device=dev); leak = torch.zeros_like(live); centre_seen = torch.zeros_like(live)
    dense = g.outline(80, dev); robot = s.robot
    leg = [robot.find_bodies(f".*_{k}")[0] for k in ("thigh", "calf", "foot")]

    def fine_points():
        """A much finer picture of the robot: 80 points around the body and 40 along the legs."""
        q = [s.links(i) for i in leg]; w = torch.linspace(0, 1, 5, device=dev)[:, None, None, None]
        legs = torch.cat([q[0] + w * (q[1] - q[0]), q[1] + w * (q[2] - q[1])]).permute(1, 0, 2, 3).flatten(1, 2)
        return torch.cat([g.body_points(s.pos(), s.yaw(), dense), legs], 1)

    # judge 50 times per second, exactly when the task does, with the finer picture
    real_advance, real_finalize = s.advance, s.finalize
    def advance(dt):
        running = live & ~s.seen & ~s.success
        leak.logical_or_(running & s.body_visible(fine_points()))
        real_advance(dt); leak.logical_and_(~s.seen)
    def finalize(ids):
        real_finalize(ids); ids = torch.arange(n, device=dev)[ids]; first = ids[live[ids]]; closest[first] = s.min_dist[first]
    s.advance, s.finalize = advance, finalize
    res, sig = [], None
    for spec in a.agents:
        name, _, path = spec.partition("="); t0 = time.time()
        if path:
            ck = f"/dev/shm/eval_{time.time_ns()}.pt"; torch.save(widen(torch.load(path, map_location="cpu", weights_only=False), n_obs), ck)
            runner.load(ck, map_location=dev); __import__("os").remove(ck)
            pi = runner.get_inference_policy(device=dev); act = lambda obs, t: pi(obs)  # noqa: E731
        else:
            act = BASELINES[name](s)
        with torch.inference_mode():
            live[:] = False; torch.manual_seed(a.seed); obs, _ = env.reset()
            live[:] = True; leak[:] = False; closest[:] = s.min_dist
            now = (s.centers.sum().item(), s.gaze.sum().item(), s.start_dist.sum().item()); sig = sig or now
            assert now == sig, "layouts differ between agents"
            out = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in names}; dur = torch.zeros(n, device=dev)
            start, sizes = s.start_dist.clone(), s.halfs.clone(); lay = {k: getattr(s, k).clone().cpu() for k in ("centers", "halfs", "active", "speed")}
            rec = []; hidden_t = torch.zeros(n, device=dev)
            for t in range(u.max_episode_length + 1):
                if a.record and spec == a.agents[0]:
                    rec.append(torch.cat([s.pos(), s.yaw()[:, None], s.gaze[:, None], live[:, None].float()], -1).cpu())
                hidden_t += live * (g.in_cone(s.body(), s.gaze[:, None]).any(-1) & ~s.seen) * u.step_dt
                obs, _, dones, _ = env.step(act(obs, t)); end = live & dones.bool()
                for k in names: out[k] |= end & tm.get_term(k)
                dur[end] = (t + 1) * u.step_dt; live &= ~end
                if not live.any(): break
        for i, d in enumerate(a.d):
            q = slice(i * a.num, (i + 1) * a.num); ok = out["success"][q]; sp, _, _ = g.difficulty_params(torch.tensor(d))
            m = {k: out[k][q].float().mean().item() for k in names}
            m.update(agent=name, d=d, layouts="%.3f %.3f %.3f" % sig, boxes=a.boxes, rule=a.rule, seed=a.seed, episodes=a.num, unfinished=int(live[q].sum()), sweep_deg_s=math.degrees(sp),
                     mean_start=start[q].mean().item(), closest_mean=closest[q].mean().item(), closest_median=closest[q].median().item(),
                     duration_success=dur[q][ok].mean().item() if ok.any() else None, dense_leak_in_success=leak[q][ok].float().mean().item() if ok.any() else None,
                     cover_seconds_in_success=hidden_t[q][ok].mean().item() if ok.any() else None)
            res.append(m)
            print("RESULT %-9s d %.2f | success %5.1f%% seen %5.1f%% fell %4.1f%% left %4.1f%% slow %4.1f%% | closest %5.2f (median %5.2f) m | success takes %s s, %s s in the cone behind cover | finer outline visible in %s of successes"
                  % (name, d, *(100 * m[k] for k in ("success", "seen", "fallen", "out_of_arena", "too_slow")), m["closest_mean"], m["closest_median"],
                     *(("%.0f" % m["duration_success"], "%.1f" % m["cover_seconds_in_success"], "%.1f%%" % (100 * m["dense_leak_in_success"])) if ok.any() else "---")), flush=True)
        print("RESULT %s took %.0f s, %d steps" % (name, time.time() - t0, t + 1), flush=True)
        if a.out: json.dump(res, open(a.out, "w"), indent=1)
        if rec: torch.save(dict(traj=torch.stack(rec), d=a.d, outcome={k: v.cpu() for k, v in out.items()}, **lay), a.record)
    env.close()
