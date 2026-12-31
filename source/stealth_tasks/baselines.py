"""Hand-written high-level policies. Each returns act(obs, t) -> (forward, sideways, turn) in [-1, 1]."""
import torch

from . import geometry as g


def _walk_towards(heading, yaw):
    err = g.wrap(heading - yaw)
    return torch.stack([torch.cos(err).clamp(0, 1), torch.zeros_like(err), (2 * err).clamp(-1, 1)], -1)


def straight(s):
    """Turn towards the viewer and walk. Ignores boxes and cone."""
    def act(obs, t):
        pos = s.pos()
        return _walk_towards(torch.atan2(-pos[:, 1], -pos[:, 0]), s.yaw())
    return act


def steer(s):
    """Walk to the viewer and steer around the boxes. Ignores the cone."""
    last = [None]

    def act(obs, t):
        last[0] = g.steer_around(s.pos(), s.centers, s.halfs, s.active, last[0] if t else None)
        return _walk_towards(last[0], s.yaw())
    return act


def random(s):
    """A new random command every second."""
    held = torch.zeros(s.num_envs, 3, device=s.device)

    def act(obs, t):
        if t % 5 == 0:
            held[:] = 2 * torch.rand_like(held) - 1
        return held
    return act


BASELINES = {"straight": straight, "steer": steer, "random": random}
