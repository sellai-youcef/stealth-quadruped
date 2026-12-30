"""Prepare the version 1 policy for version 2 training: widen_policy.py IN.pt OUT.pt [exploration noise]"""
import sys, torch
from stealth_tasks.checkpoints import widen
c = widen(torch.load(sys.argv[1], map_location="cpu", weights_only=False), 100 + 22 + 3 * 10); c["iter"] = 0
print("exploration noise was", c["actor_state_dict"]["distribution.std_param"].tolist())
if len(sys.argv) > 3:
    c["actor_state_dict"]["distribution.std_param"].clamp_(min=float(sys.argv[3]))
torch.save(c, sys.argv[2])
