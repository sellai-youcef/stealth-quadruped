"""Where and how do 'seen' episodes end? Uses a recording that covers all envs."""
import sys, torch
sys.path.insert(0, "source")
from stealth_tasks import geometry as g
R = torch.load(sys.argv[1]); T = R["traj"]; k = T.shape[1] // len(R["d"])
for i, d in enumerate(R["d"]):
    s = slice(i * k, (i + 1) * k); t = T[:, s]; seen = R["outcome"]["seen"][s]; n = t[..., 4].sum(0).long()
    j = torch.arange(k); last = t[(n - 1).clamp(min=0), j]; dist = last[:, :2].norm(dim=-1)[seen]; tm = n[seen] * 0.2
    b10 = (n - 11).clamp(min=0); p2 = t[b10, j]                              # 2 s before being seen
    hid = g.blocked(p2[:, :2], R["centers"][s], R["halfs"][s], R["active"][s])[seen]
    lastb = (last[:, :2].norm(dim=-1) - 0)[seen]
    rob = torch.atan2(last[:, 1], last[:, 0]); prev = t[(n - 2).clamp(min=0), j]
    nowhid = g.rect_distance(last[:, :2], R["centers"][s], R["halfs"][s], R["active"][s])[seen]
    print("d %.1f: seen %3d | first 5 s %3.0f%% | at distance <3 m %3.0f%%, 3-6 m %3.0f%%, >6 m %3.0f%% | was behind a box 2 s earlier %3.0f%% | within 0.6 m of a box when seen %3.0f%%"
          % (d, seen.sum(), 100 * (tm < 5).float().mean(), 100 * (dist < 3).float().mean(), 100 * ((dist >= 3) & (dist < 6)).float().mean(), 100 * (dist >= 6).float().mean(), 100 * hid.float().mean(), 100 * (nowhid < 0.6).float().mean()))
