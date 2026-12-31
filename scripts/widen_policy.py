"""Prepare an earlier policy (version 1, or one with fewer inputs) for more version 2 training: widen_policy.py IN.pt OUT.pt [smallest exploration noise] [number of inputs]"""
import sys, torch
from stealth_tasks.checkpoints import widen
c = widen(torch.load(sys.argv[1], map_location="cpu", weights_only=False), int(sys.argv[4]) if len(sys.argv) > 4 else 100 + 22 + 3 * 10 + 5 + 3 * 10); c["iter"] = 0
print("exploration noise was", c["actor_state_dict"]["distribution.std_param"].tolist())
if len(sys.argv) > 3:
    c["actor_state_dict"]["distribution.std_param"].clamp_(min=float(sys.argv[3]))
torch.save(c, sys.argv[2])
