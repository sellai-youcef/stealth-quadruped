"""Version 2 geometry checks: layouts, whole-body line of sight against brute force, and what share of layouts is solvable."""
import math, sys, time, torch
from stealth_tasks import geometry as g
torch.manual_seed(0); dev = "cuda"; N = 4096
one = torch.ones(N, device=dev)
# 1. layouts
for b in (0.0, 0.5, 1.0):
    L = g.sample_layout(2 * torch.rand(N, device=dev), b=b * one); c, h, a = L["centers"], L["halfs"], L["active"]
    sep = ((c[:, :, None] - c[:, None]).abs() - h[:, :, None] - h[:, None]).amax(-1)
    pair = a[:, :, None] & a[:, None] & ~torch.eye(g.MAX_BOXES, dtype=torch.bool, device=dev)
    near = sep.masked_fill(~pair, 1e3).amin(-1)[a]
    print("b %.1f: mean footprint %.2f m2, boxes %.1f (min %d), smallest gap %.2f m, mean gap to nearest box %.2f m, start in cone %d" % (
        b, (4 * h.prod(-1))[a].mean(), a.sum(1).float().mean(), a.sum(1).min(), sep[pair].min(), near.mean(), g.in_cone(L["start"], L["gaze"]).sum()))
# 2. whole-body line of sight: 9 points against sampling along each ray, and against a dense outline
p = torch.stack([12 * torch.rand(N, device=dev) + 1, 9 * torch.rand(N, device=dev) - 4.5], -1); yaw = 6.283 * torch.rand(N, device=dev)
P = g.body_points(p, yaw); fast = g.blocked_points(P, c, h, a)
slow = torch.zeros_like(fast)
for t in torch.linspace(0, 1, 3001, device=dev)[1:].split(50):
    q = P[:, :, None] * t[None, None, :, None]
    slow |= (((q[..., None, :] - c[:, None, None]).abs() <= h[:, None, None]).all(-1) & a[:, None, None]).any(-1).any(-1)
bad = fast != slow                        # a ray that only clips a corner can slip between two samples: measure the length inside the box
shrunk = g.blocked_points(P, c, h - 0.005, a)
print("whole-body rays: %d, disagree with brute force %d; of those, rays that only clip the outer 5 mm of a box %d" % (fast.numel(), bad.sum(), (bad & ~shrunk).sum()))
print("centre point agrees with the version 1 test:", bool((fast[:, 0] == g.blocked(p, c, h, a)).all()))
dense = g.blocked_points(g.body_points(p, yaw, g.outline(160, dev)), c, h, a)
hid9, hidd = fast.all(1), dense.all(1)
print("random poses: centre hidden %.1f%%, 9 points hidden %.1f%%, dense outline hidden %.1f%%; dense visible although 9 points hidden: %.2f%% of poses" % (
    100 * fast[:, 0].float().mean(), 100 * hid9.float().mean(), 100 * hidd.float().mean(), 100 * (hid9 & ~hidd).float().mean()))
# 3. solvable
n = 256; t0 = time.time()
for v in (1.0, 0.8):
    for b, wb in ((0.0, False), (0.0, True), (1.0, True)):
        r = []
        for d in (0.0, 0.5, 1.0, 1.5, 2.0):
            torch.manual_seed(1); L = g.sample_layout(torch.full((n,), d, device=dev), b=torch.full((n,), b, device=dev))
            r.append("%5.1f%%" % (100 * g.solvable(L, v, cell=0.2, whole_body=wb).float().mean()))
        print("%.1f m/s, %s boxes, %s: solvable at d 0/0.5/1/1.5/2:" % (v, "v2" if b else "v1", "whole body" if wb else "centre only"), " ".join(r), flush=True)
print("planner time %.0f s" % (time.time() - t0))
# 4. nearest_shadow: a robot that faces the viewer on such a point must be hidden whenever the function says that it fits
L = g.sample_layout(torch.ones(N, device=dev), b=one); c, h, a = L["centers"], L["halfs"], L["active"]
p = torch.stack([11 * torch.rand(N, device=dev) + 1.5, 9 * torch.rand(N, device=dev) - 4.5], -1); spot, room = g.nearest_shadow(p, c, h)
bad = tot = 0
for k in range(g.MAX_BOXES):
    q = spot[:, k]; use = a[:, k] & (room[:, k] > 0.02)
    hid = g.blocked_points(g.body_points(q, torch.atan2(-q[:, 1], -q[:, 0]), g.standing_points(dev)), c, h, a).all(1)
    tot += use.sum().item(); bad += (use & ~hid).sum().item()
print("shadow points: %d that should hide the robot, %d do not; wide enough for %.0f%% of boxes" % (tot, bad, 100 * tot / a.sum()))
