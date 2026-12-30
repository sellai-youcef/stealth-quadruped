from __future__ import annotations

import torch

from isaaclab.envs.mdp.commands import UniformVelocityCommandCfg
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.utils import configclass


class WalkCommand(UniformVelocityCommand):
    """Uniform velocity commands, plus a share of pure turns on the spot (uniform sampling almost never produces them)."""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = torch.arange(self.num_envs, device=self.device)[env_ids] if isinstance(env_ids, slice) else env_ids.long()
        turn = ids[torch.rand(len(ids), device=self.device) < self.cfg.turn_share]
        self.vel_command_b[turn, :2] = 0.0


@configclass
class WalkCommandCfg(UniformVelocityCommandCfg):
    class_type: type | str = WalkCommand
    turn_share: float = 0.15
