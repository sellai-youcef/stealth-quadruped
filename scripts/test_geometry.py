"""Check the fast geometry against slow brute-force versions, and measure what fraction of layouts is solvable."""
import math, torch, time
from stealth_tasks import geometry as g
torch.manual_seed(0); dev = "cuda"
N = 4096
d = 2 * torch.rand(N, device=dev)
L = g.sample_layout(d)
# 1. line of sight vs 4000 samples along the ray
p = torch.stack([13 * torch.rand(N, device=dev), 10 * torch.rand(N, device=dev) - 5], -1)
fast = g.blocked(p, L["centers"], L["halfs"], L["active"])
s = torch.linspace(0, 1, 4001, device=dev)[1:]
slow = torch.zeros(N, dtype=torch.bool, device=dev)
for c in s.split(200):
    q = p[:, None] * c[None, :, None]
    slow |= (((q[:, :, None] - L["centers"][:, None]).abs() <= L["halfs"][:, None]).all(-1) & L["active"][:, None]).flatten(1).any(1)
print("line of sight: %d rays, blocked %.2f, disagree %d" % (N, slow.float().mean(), (fast != slow).sum()))
# 2. time_to_change vs stepping the sweep
th = torch.atan2(p[:, 1], p[:, 0]); gz, dr = L["gaze"].clone(), L["direction"].clone()
gz = g.SWEEP_AMP * (2 * torch.rand(N, device=dev) - 1)
pred = g.time_to_change(th, gz, dr, L["speed"])
inside0 = (th - gz).abs() < g.HALF_FOV
t_sim = torch.full((N,), float("nan"), device=dev); dt = 0.005
for i in range(8000):
    gz, dr = g.advance_gaze(gz, dr, L["speed"], dt)
    ch = ((th - gz).abs() < g.HALF_FOV) != inside0
    t_sim = torch.where(t_sim.isnan() & ch, torch.full_like(t_sim, (i + 1) * dt), t_sim)
ok = ~t_sim.isnan()
err = (pred - t_sim)[ok].abs()
print("time to cone: errors above 0.02 s: %d; of those, edge only grazes the bearing (within 0.5 deg of the sweep limit): %d" % (
    (err > 0.02).sum(), ((err > 0.02) & ((th[ok].abs() - (g.SWEEP_AMP - g.HALF_FOV)).abs() < math.radians(0.5))).sum()))
print("time to cone: compared %d of %d, max error %.4f s" % (ok.sum(), N, (pred - t_sim)[ok].abs().max()))
# 3. layouts
b = th * 0 + torch.atan2(L["start"][:, 1], L["start"][:, 0])
print("start in cone:", int(g.in_cone(L["start"], L["gaze"]).sum()),
      " start inside/near box:", int((g.rect_distance(L["start"], L["centers"], L["halfs"], L["active"]) < 0.79).sum()),
      " viewer near box:", int((g.rect_distance(0 * L["start"], L["centers"], L["halfs"], L["active"]) < 1.29).sum()),
      " time before cone min %.2f mean %.2f s" % (g.time_to_change(b, L["gaze"], L["direction"], L["speed"]).min(),
                                                  g.time_to_change(b, L["gaze"], L["direction"], L["speed"]).mean()))
t0 = time.time()
for v in (1.0, 0.8):
    for dd in (0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0):
        L = g.sample_layout(torch.full((512,), dd, device=dev))
        sp, r, n = g.difficulty_params(torch.tensor(dd))
        print("d %.2f: sweep %2.0f deg/s, start %4.1f m, boxes asked %d placed %.1f (min %d) | solvable at %.1f m/s: %.1f%%"
              % (dd, math.degrees(sp), r, n, L["active"].sum(1).float().mean(), L["active"].sum(1).min(), v, 100 * g.solvable(L, v).float().mean()))
print("planner time %.0f s" % (time.time() - t0))
