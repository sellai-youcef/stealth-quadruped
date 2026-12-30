"""Success of saved version 2 checkpoints on the full version 2 task, to plot against the training iteration.
eval_checkpoints_v2.py OUT.json CKPT [CKPT ...]: every checkpoint gets the same 512 layouts, one episode each."""
import warp as wp
wp.config.enable_backward = False
import argparse, json, os, re
import torch
from isaaclab.app import add_launcher_args, launch_simulation
import stealth_tasks  # noqa: F401
from stealth_tasks.checkpoints import widen
from isaaclab_tasks.utils import resolve_task_config

p = argparse.ArgumentParser()
p.add_argument("out"); p.add_argument("ckpt", nargs="+")
p.add_argument("--num", type=int, default=512); p.add_argument("--seed", type=int, default=2002)
add_launcher_args(p); a = p.parse_args()
cfg, agent_cfg = resolve_task_config("Stealth-Go2-V2", "rsl_rl_cfg_entry_point", overrides=[])
cfg.scene.num_envs = a.num; cfg.seed = a.seed
cfg.commands.stealth.fixed = True; cfg.commands.stealth.init_difficulty = 2.0      # level 2: full sweep, small boxes
with launch_simulation(cfg, a):
    import gymnasium as gym
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner
    env = RslRlVecEnvWrapper(gym.make("Stealth-Go2-V2", cfg=cfg), clip_actions=agent_cfg.clip_actions)
    u = env.unwrapped; runner = create_rsl_rl_runner(env, agent_cfg, inference=True); res = []; tmp = f"/dev/shm/ck_{os.getpid()}.pt"
    for c in a.ckpt:
        torch.save(widen(torch.load(c, map_location="cpu", weights_only=False), env.get_observations()["policy"].shape[1]), tmp)
        runner.load(tmp, map_location=u.device); pi = runner.get_inference_policy(device=u.device)
        with torch.inference_mode():
            torch.manual_seed(a.seed); obs, _ = env.reset()
            live = torch.ones(a.num, dtype=torch.bool, device=u.device); win = ~live
            for t in range(u.max_episode_length + 1):
                obs, _, dones, _ = env.step(pi(obs))
                end = live & dones.bool(); win |= end & u.termination_manager.get_term("success"); live &= ~end
                if not live.any(): break
        res.append(dict(iteration=int(re.search(r"model_(\d+)", c).group(1)), run=c.split("/")[-2].split("_", 2)[2], success=win.float().mean().item()))
        print("RESULT", res[-1], flush=True); json.dump(res, open(a.out, "w"), indent=0)
    os.remove(tmp); env.close()
