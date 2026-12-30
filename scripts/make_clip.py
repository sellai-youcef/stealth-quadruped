"""Top-down video of one episode in the real simulation, with what the viewer can see drawn on the floor.
The drawn area is the cone minus the shadows of the boxes: yellow normally, red once the robot is seen.
  --task Stealth-Go2 (version 1) | Stealth-Go2-V2   --agent straight | steer | <checkpoint>   --scan: list good episodes instead of filming   --env K: which episode to film"""
import warp as wp
wp.config.enable_backward = False
import argparse, math, os, sys
import torch
from isaaclab.app import add_launcher_args, launch_simulation
import stealth_tasks  # noqa: F401
from stealth_tasks import geometry as g
from stealth_tasks.baselines import BASELINES
from isaaclab_tasks.utils import resolve_task_config

p = argparse.ArgumentParser()
p.add_argument("--task", default="Stealth-Go2"); p.add_argument("--agent", required=True); p.add_argument("--out", default="results/clip.mp4"); p.add_argument("--scan", action="store_true")
p.add_argument("--env", type=int, default=0); p.add_argument("--d", type=float, default=1.0); p.add_argument("--seed", type=int, default=5)
p.add_argument("--num", type=int, default=128); p.add_argument("--still", action="store_true", help="save a few PNG frames only")
add_launcher_args(p); a = p.parse_args()
W, H, SS = 1280, 960, 2
cfg, agent_cfg = resolve_task_config(a.task, "rsl_rl_cfg_entry_point", overrides=[])
cfg.scene.num_envs = a.num; cfg.seed = a.seed; cfg.commands.stealth.fixed = True; cfg.commands.stealth.init_difficulty = a.d
V2 = a.task.endswith("V2")
if not a.scan:
    from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
    from isaaclab.visualizers import VisualizerCfg
    from isaaclab_visualizers.newton import NewtonGLBackendCfg
    cfg.viewer.resolution = (W * SS, H * SS)
    cfg.sim.visualizer_cfgs = VisualizerCfg(backend=NewtonGLBackendCfg(), focal_length=22.0, enable_live_plots=False, enable_markers=False,
                                            visible_env_indices=[a.env])
    cfg.video_recorders = [VideoRecorderCfg(source="viz")]   # makes launch_simulation provide a headless viewer


def main():
    import gymnasium as gym
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner
    cfg.video_recorders = []
    env = RslRlVecEnvWrapper(gym.make(a.task, cfg=cfg), clip_actions=agent_cfg.clip_actions)
    u = env.unwrapped; dev = u.device; s = u.command_manager.get_term("stealth"); tm = u.termination_manager; K = a.env
    if V2:
        s.d[:] = a.d; s.b[:] = 1.0
    if a.agent in BASELINES:
        rule = BASELINES[a.agent](s); act = lambda obs: rule(obs, u.episode_length_buf[0].item())  # noqa: E731
    else:
        runner = create_rsl_rl_runner(env, agent_cfg, inference=True); runner.load(a.agent, map_location=dev)
        act = runner.get_inference_policy(device=dev)
    # what counts as the robot: its centre (version 1) or all checked points of the body (version 2)
    pts = s.body if V2 else (lambda: s.pos()[:, None])

    frames, trail = [], []
    if not a.scan:
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        viz = u.sim.visualizers[0]; o = u.scene.env_origins[K]
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 34)
        wv = lambda x: wp.from_torch(x.contiguous().float(), dtype=wp.vec3)  # noqa: E731

        def flat(name, pts, tri, z, color):
            pts = torch.cat([pts + o[:2], torch.full_like(pts[:, :1], z) + o[2]], -1)
            up = torch.zeros_like(pts); up[:, 2] = 1
            viz.log_mesh(name, wv(pts), wp.from_torch(tri.flatten().int().contiguous(), dtype=wp.int32), normals=wv(up), color=color,
                         backface_culling=False, dynamic=True, roughness=1.0)

        def fan(n):
            i = torch.arange(1, n, device=dev); return torch.stack([0 * i, i, i + 1], -1)

        ang = torch.linspace(0, 2 * math.pi, 49, device=dev); ring = torch.stack([torch.cos(ang), torch.sin(ang)], -1)
        disc = lambda r: torch.cat([ring[:1] * 0, ring * r])  # noqa: E731

        def draw():
            """Ray fan: each ray ends at the first box, or at the viewing range."""
            n = 361; th = s.gaze[K] + torch.linspace(-g.HALF_FOV, g.HALF_FOV, n, device=dev)
            d = torch.stack([torch.cos(th), torch.sin(th)], -1)[:, None]; d = torch.where(d.abs() < 1e-6, torch.full_like(d, 1e-6), d)
            c, h, on = s.centers[K][None], s.halfs[K][None], s.active[K][None]
            t1, t2 = (c - h) / d, (c + h) / d; lo, hi = torch.minimum(t1, t2).amax(-1), torch.maximum(t1, t2).amin(-1)
            r = lo.masked_fill(~((lo <= hi) & (hi > 0) & on), g.VIEW_RANGE).amin(-1).clamp(max=g.VIEW_RANGE)
            seen = bool(s.seen[K]); q17 = pts()[K:K + 1]
            if V2:                                  # red line from the viewer to the body part that was seen
                vis = g.in_cone(q17, s.gaze[K:K + 1, None])[0] & ~g.blocked_points(q17, c, h, on)[0]
                hit = q17[0, vis.int().argmax()] if seen and vis.any() else q17[0, 0] * 0 + 1e-3
                w = 0.05 * torch.nn.functional.normalize(torch.stack([-hit[1], hit[0]]), dim=0)
                flat("/ray", torch.stack([w, -w, hit - w, hit + w]), torch.tensor([[0, 1, 2], [0, 2, 3]], device=dev), 0.030, (0.55, 0.0, 0.0))
            flat("/cone", torch.cat([ring[:1] * 0, d[:, 0] * r[:, None]]), fan(n), 0.012, (0.85, 0.12, 0.10) if seen else (0.95, 0.78, 0.25))
            flat("/goal", disc(g.REACH_DIST), fan(49), 0.018, (0.35, 0.70, 0.45))
            q = s.pos()[K]; trail.append(q.clone())
            flat("/robot_spot", q + disc(0.5), fan(49), 0.022, (0.20, 0.45, 0.85))
            if len(trail) > 2:                      # thin strip along the path walked so far
                t = torch.stack(trail[::3] + [trail[-1]]); v = torch.diff(t, dim=0, append=t[-1:] * 2 - t[-2:-1])
                side = 0.035 * torch.nn.functional.normalize(torch.stack([-v[:, 1], v[:, 0]], -1), dim=-1); m = len(t)
                j = torch.arange(m - 1, device=dev)
                flat("/trail", torch.cat([t + side, t - side]), torch.cat([torch.stack([j, j + 1, j + m], -1), torch.stack([j + 1, j + m + 1, j + m], -1)]), 0.020, (0.20, 0.45, 0.85))
            flat("/viewer", disc(0.28), fan(49), 0.026, (0.15, 0.15, 0.18))
            viz.set_camera_view((o[0].item() + 6.3, o[1].item() - 1.2, 15.5), (o[0].item() + 6.3, o[1].item(), 0.0))
            im = Image.fromarray(np.asarray(viz.render_rgb_array())).resize((W, H), Image.LANCZOS)
            lit = bool(g.in_cone(q17, s.gaze[K:K + 1, None]).any()); cov = lit and not seen
            txt = "SEEN" if seen else "REACHED THE VIEWER" if bool(s.success[K]) else "behind cover" if cov else "unseen"
            ImageDraw.Draw(im).text((28, 22), txt, font=font, fill=(200, 25, 20) if seen else (30, 110, 60) if s.success[K] else (40, 40, 45))
            frames.append(im)

        real = u.scene.update; cnt = [0]
        def update(dt):
            real(dt=dt); cnt[0] += 1
            if cnt[0] % 8 == 0 and running[0]:      # 200 Hz physics -> 25 pictures per second
                draw()
        running = [False]
    with torch.inference_mode():
        obs, _ = env.reset(); torch.manual_seed(a.seed)
        if not a.scan:
            u.scene.update = update; running[0] = True
        live = torch.ones(a.num, dtype=torch.bool, device=dev); hid = torch.zeros(a.num, g.MAX_BOXES, device=dev)
        for t in range(u.max_episode_length):
            q = pts(); inside = g.in_cone(q, s.gaze[:, None]).any(-1) & live
            for b in range(g.MAX_BOXES):       # which box is hiding the robot right now
                one = torch.zeros_like(s.active); one[:, b] = s.active[:, b]
                hid[:, b] += (inside & g.blocked_points(q, s.centers, s.halfs, one).all(-1)) * u.step_dt
            hist = s.start_dist.clone()
            obs, _, dones, _ = env.step(act(obs)); end = live & dones.bool()
            for k in end.nonzero().flatten().tolist():
                why = next(n for n in tm.active_terms if tm.get_term(n)[k])
                if a.scan or k == K:
                    print("RESULT env %3d %-12s after %4.1f s, start %.1f m, hid behind %d boxes, %.1f s in total" % (k, why, (t + 1) * u.step_dt, hist[k], (hid[k] > 0.4).sum(), hid[k].sum()), flush=True)
            live &= ~end
            if not a.scan and not live[K]:
                break
            if not live.any():
                break
    if a.scan:
        return
    # the simulator resets on the last step, so finish on the last picture of the episode
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if a.still:
        for i in [0, len(frames) // 3, 2 * len(frames) // 3, len(frames) - 1]:
            frames[i].save(a.out.replace(".mp4", f"_{i}.png"))
        return
    import av
    out = av.open(a.out, "w"); st = out.add_stream("libx264", rate=25); st.width, st.height, st.pix_fmt = W, H, "yuv420p"; st.options = {"crf": "20", "preset": "slow"}
    for im in frames + [frames[-1]] * 40:
        out.mux(st.encode(av.VideoFrame.from_image(im)))
    out.mux(st.encode()); out.close(); print("RESULT saved", a.out, len(frames), "frames")


with launch_simulation(cfg, a):
    main(); sys.stdout.flush(); os._exit(0)
