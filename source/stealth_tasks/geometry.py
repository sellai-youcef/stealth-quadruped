"""Pure-torch geometry for the stealth task: sweep, vision cone, line of sight, random layouts. No simulator needed.

Arena frame (one per env): viewer at (0, 0), robot starts at +x. The gaze angle is measured from +x and sweeps between
-SWEEP_AMP and +SWEEP_AMP at constant speed. All angles in radians.
"""
import math

import torch

HALF_FOV = math.radians(45.0)      # cone is 90 degrees wide
SWEEP_AMP = math.radians(90.0)     # gaze swings +-90 degrees around +x
VIEW_RANGE = 12.0
REACH_DIST = 1.0
ARENA_X = (-1.0, 13.5)
ARENA_Y = (-5.5, 5.5)
BOX_SIZES = [(1.0, 1.0), (0.8, 1.4), (1.4, 0.8), (1.2, 1.2), (0.8, 1.0),
             (1.0, 1.6), (1.6, 0.9), (0.9, 0.9), (1.2, 0.8), (1.0, 1.2)]
BOX_HEIGHT = 0.9
MAX_BOXES = len(BOX_SIZES)
MIN_BOXES = 6
GAP = 0.6                          # smallest free space between two boxes in version 1

# Version 2: every box side is scaled by SMALL (45 % of the footprint) and boxes are at least GAP_WIDE apart.
# `b` in [0, 1] blends from version 1 boxes (0) to version 2 boxes (1).
SMALL = 0.67
GAP_WIDE = 1.2

# The robot seen from above: a rectangle around the body. Version 2 checks these points, plus the real positions of the knees
# and feet, which can stick out of the rectangle by up to 0.1 m while walking (see StealthTerm.body).
HALF_LENGTH, HALF_WIDTH = 0.35, 0.18
BODY_POINTS = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]   # centre, nose, tail, sides, corners


def box_scale(b):
    return 1 - (1 - SMALL) * b


def min_gap(b):
    return GAP + (GAP_WIDE - GAP) * b


def wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def advance_gaze(gaze, direction, speed, dt):
    """Move the gaze by speed*dt, bouncing at +-SWEEP_AMP. direction is +1 or -1."""
    g = gaze + direction * speed * dt
    over = g.abs() > SWEEP_AMP
    g = torch.where(over, torch.sign(g) * (2 * SWEEP_AMP) - g, g)
    return g, torch.where(over, -direction, direction)


def in_cone(pos, gaze):
    """Whether arena position pos (..., 2) is inside the cone, ignoring boxes."""
    bearing = torch.atan2(pos[..., 1], pos[..., 0])
    return (wrap(bearing - gaze).abs() < HALF_FOV) & (pos.norm(dim=-1) < VIEW_RANGE)


def blocked(pos, centers, halfs, active):
    """Whether the segment viewer (0,0) -> pos (N,2) crosses an active axis-aligned box (N,B,2). Slab test."""
    d = pos[:, None, :]
    d = torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
    t1, t2 = (centers - halfs) / d, (centers + halfs) / d
    tmin = torch.minimum(t1, t2).amax(-1)
    tmax = torch.maximum(t1, t2).amin(-1)
    return ((tmin <= tmax) & (tmax >= 0) & (tmin <= 1) & active).any(-1)


def blocked_points(pts, centers, halfs, active):
    """Same test for several points per env: pts (N,K,2) -> (N,K)."""
    d = pts[:, :, None, :]
    d = torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
    t1, t2 = (centers - halfs)[:, None] / d, (centers + halfs)[:, None] / d
    tmin = torch.minimum(t1, t2).amax(-1)
    tmax = torch.maximum(t1, t2).amin(-1)
    return ((tmin <= tmax) & (tmax >= 0) & (tmin <= 1) & active[:, None]).any(-1)


def body_points(pos, yaw, local=None):
    """Points on the robot's outline in the arena frame, (N,K,2). `local` holds (forward, left) offsets in metres."""
    if local is None:
        local = torch.tensor(BODY_POINTS, device=pos.device, dtype=pos.dtype) * torch.tensor([HALF_LENGTH, HALF_WIDTH], device=pos.device)
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    return pos[:, None] + torch.stack([c * local[:, 0] - s * local[:, 1], s * local[:, 0] + c * local[:, 1]], -1)


def standing_points(device="cpu"):
    """Fixed stand-in for the whole robot, for tests without a simulator: the rectangle plus the rear knees."""
    return torch.cat([torch.tensor(BODY_POINTS, device=device) * torch.tensor([HALF_LENGTH, HALF_WIDTH], device=device),
                      torch.tensor([[-0.40, 0.16], [-0.40, -0.16]], device=device)]).float()


def outline(n=80, device="cpu"):
    """n points spread evenly along the whole outline: a much finer check than BODY_POINTS, used to test it."""
    L, W = HALF_LENGTH, HALF_WIDTH
    u = torch.arange(n, device=device) / n * 4 * (L + W)
    x = torch.where(u < 2 * L, u - L, torch.where(u < 2 * L + 2 * W, L, torch.where(u < 4 * L + 2 * W, 3 * L + 2 * W - u, -L)))
    y = torch.where(u < 2 * L, -W, torch.where(u < 2 * L + 2 * W, u - 2 * L - W, torch.where(u < 4 * L + 2 * W, W, 4 * L + 3 * W - u)))
    return torch.stack([x, y], -1)


def time_to_change(bearing, gaze, direction, speed):
    """Seconds until the cone's edge crosses this bearing: until it arrives if outside the cone, until it leaves if inside."""
    A, h = SWEEP_AMP, HALF_FOV
    out = (bearing - gaze).abs() >= h
    # gaze value at which the edge meets the bearing, if the sweep keeps going (first) or bounces first (second)
    side = torch.sign(gaze - bearing)                      # outside: which side of the robot the gaze is on
    e_in = bearing + side * h
    toward = side * direction < 0
    to_limit = A - direction * gaze
    t_in = torch.where(toward, (gaze - e_in).abs(), to_limit + (direction * A - e_in).abs())
    e_out = bearing + direction * h
    e_out2 = bearing - direction * h
    t_out = torch.where(e_out.abs() <= A, (e_out - gaze).abs(), to_limit + (direction * A - e_out2).abs())
    return torch.where(out, t_in, t_out) / speed


def rect_distance(p, centers, halfs, active):
    """Distance from points p (N,2) to the nearest active box footprint (0 inside)."""
    q = ((p[:, None, :] - centers).abs() - halfs).clamp(min=0).norm(dim=-1)
    return q.masked_fill(~active, 1e3).amin(-1)


def difficulty_params(d):
    """d in [0, 1]: from an easy start to the full task. d in [1, 2]: full task with an even faster sweep."""
    a, b = d.clamp(0, 1), (d - 1).clamp(0, 1)
    speed = 10 + 20 * a + 30 * b                                    # deg/s: 10 -> 30 -> 60
    start = 5.5 + 5.5 * a                                           # mean start distance: 5.5 -> 11 m
    boxes = torch.round(MAX_BOXES - (MAX_BOXES - MIN_BOXES) * a)    # 10 -> 6
    return torch.deg2rad(speed), start, boxes.long()


def level_params(level):
    """Version 2 curriculum: 0 to 1 is the version 1 task from easy to full (d 0 to 1), 1 to 2 shrinks and spreads the boxes
    (b 0 to 1), 2 to 3 speeds up the sweep with the small boxes (d 1 to 2). Returns d, b."""
    return level.clamp(0, 1) + (level - 2).clamp(0, 1), (level - 1).clamp(0, 1)


def sample_layout(d, tries=64, b=None):
    """Random start, boxes and sweep for each entry of the difficulty tensor d (N,). b (N,): box size and spacing, see SMALL."""
    N, dev = d.shape[0], d.device
    U = lambda *s: torch.rand(*s, device=dev)  # noqa: E731
    speed, r_mean, n_boxes = difficulty_params(d)
    speed = speed * (0.85 + 0.3 * U(N))
    r = r_mean + 2 * U(N) - 1                                       # +-1 m, so 10-12 m at full difficulty
    th = torch.deg2rad(40 * U(N) - 20)
    start = torch.stack([r * torch.cos(th), r * torch.sin(th)], -1)
    yaw = 2 * math.pi * U(N) - math.pi

    sizes = torch.tensor(BOX_SIZES, device=dev) / 2
    b = torch.zeros(N, device=dev) if b is None else b
    halfs = sizes * box_scale(b)[:, None, None]
    centers = torch.zeros(N, MAX_BOXES, 2, device=dev)
    active = torch.zeros(N, MAX_BOXES, dtype=torch.bool, device=dev)
    order = U(N, MAX_BOXES).argsort(1)                              # which physical box is used k-th
    ar = torch.arange(N, device=dev)
    x_lo, x_hi = 2.0, start[:, 0] - 1.2
    for k in range(MAX_BOXES):
        idx = order[:, k]
        h = halfs[ar, idx]
        if k < MIN_BOXES:
            # cover along the way: one box per slice of the path, up to 3 m to either side of it
            x = x_lo + (x_hi - x_lo)[:, None] * (k + U(N, tries)) / MIN_BOXES
            y = start[:, 1:2] * x / start[:, 0:1] + 6 * U(N, tries) - 3
        else:
            # the rest go anywhere in the arena
            x, y = 2.0 + 10.7 * U(N, tries), 9 * U(N, tries) - 4.5
        # late tries for a path box widen to the whole arena, so that at least MIN_BOXES always fit
        wide = torch.arange(tries, device=dev) >= tries // 2
        x = torch.where(wide, 2.0 + 10.7 * U(N, tries), x)
        y = torch.where(wide, 9 * U(N, tries) - 4.5, y).clamp(-4.5, 4.5)
        c = torch.stack([x, y], -1)                                 # (N, tries, 2)
        # clearance: 0.6 to 1.2 m gap to other boxes, 0.8 m to the start, 1.3 m to the viewer
        gap = ((c[:, :, None] - centers[:, None]).abs() - halfs[:, None] - h[:, None, None]).amax(-1)
        gap = gap.masked_fill(~active[:, None], 1e3).amin(-1) - min_gap(b)[:, None]
        g_start = ((c - start[:, None]).abs() - h[:, None]).clamp(min=0).norm(dim=-1) - 0.8
        g_view = (c.abs() - h[:, None]).clamp(min=0).norm(dim=-1) - 1.3
        ok = torch.minimum(torch.minimum(gap, g_start), g_view)
        first = (ok >= 0).float().argmax(1)
        any_ok = (ok >= 0).any(1)
        centers[ar, idx] = c[ar, first]
        active[ar, idx] = any_ok & (k < n_boxes)

    # sweep phase: the robot must start unseen, with at least 2.5 s (or 70 % of the longest gap) before the cone arrives
    g = SWEEP_AMP * (2 * U(N, 64) - 1)
    s = torch.where(U(N, 64) < 0.5, -1.0, 1.0)
    t = time_to_change(th[:, None], g, s, speed[:, None])
    t = torch.where((th[:, None] - g).abs() >= HALF_FOV, t, torch.zeros_like(t))
    need = torch.minimum(torch.full_like(speed, 2.5), 0.7 * t.amax(1))
    pick = (t >= need[:, None]).float().argmax(1)
    return dict(start=start, yaw=yaw, centers=centers, halfs=halfs, active=active,
                gaze=g[ar, pick], direction=s[ar, pick], speed=speed)


def solvable(lay, v=1.0, cell=0.25, t_max=60.0, body=0.2, whole_body=False):
    """Rough upper bound on success: can a point moving at v m/s in any direction reach the viewer unseen? Grid search over
    (x, y, t). whole_body: the full outline must stay hidden, with the robot always facing the viewer (its narrowest side)."""
    N, dev = lay["start"].shape[0], lay["start"].device
    xs = torch.arange(ARENA_X[0], ARENA_X[1] + 1e-6, cell, device=dev)
    ys = torch.arange(ARENA_Y[0], ARENA_Y[1] + 1e-6, cell, device=dev)
    G = torch.stack(torch.meshgrid(xs, ys, indexing="ij"), -1)
    P = G.reshape(-1, 2)
    shape = (N, *G.shape[:2])
    box = (lay["centers"], lay["halfs"], lay["active"])
    Q = body_points(P, torch.atan2(-P[:, 1], -P[:, 0]), standing_points(dev)) if whole_body else P[:, None]                 # (cells, K, 2)
    los = torch.cat([blocked_points(q.reshape(1, -1, 2).expand(N, -1, 2), *box) for q in Q.split(256)], 1).view(*shape, -1)
    wall = torch.cat([rect_distance_points(q[None].expand(N, -1, 2), *box) for q in P.split(1024)], 1).view(shape) < body
    Q = Q.view(*G.shape[:2], -1, 2)
    bearing, near = torch.atan2(Q[..., 1], Q[..., 0]), Q.norm(dim=-1) < VIEW_RANGE
    goal = G.norm(dim=-1) <= REACH_DIST
    reach = ((G[None] - lay["start"][:, None, None]).norm(dim=-1) <= cell * 0.75)
    gaze, direc = lay["gaze"].clone(), lay["direction"].clone()
    done = torch.zeros(N, dtype=torch.bool, device=dev)
    k8 = torch.ones(1, 1, 3, 3, device=dev)
    k4 = k8.clone(); k4[0, 0, [0, 0, 2, 2], [0, 2, 0, 2]] = 0
    # alternating 4- and 8-neighbour steps approximates equal speed in all directions (2 steps reach 2 cells straight)
    dt = cell / v
    for i in range(int(t_max / dt)):
        gaze, direc = advance_gaze(gaze, direc, lay["speed"], dt)
        off = bearing[None] - gaze[:, None, None, None]
        off = off - 2 * math.pi * torch.round(off / (2 * math.pi))
        vis = ((off.abs() < HALF_FOV) & near & ~los).any(-1)
        r = torch.nn.functional.conv2d(reach[:, None].float(), k8 if i % 2 else k4, padding=1)[:, 0] > 0
        reach = r & ~wall & ~vis
        done |= (reach & goal).flatten(1).any(1)
    return done


def nearest_shadow(pos, centers, halfs, behind=0.5, half_width=0.20):
    """For each box, the point on the middle line of its shadow that is nearest to pos (N,2), at least `behind` metres behind the
    box. Returns the points (N,B,2) and the free space left on each side of a robot that faces the viewer there."""
    corner = torch.tensor([[1, 1], [1, -1], [-1, 1], [-1, -1]], device=pos.device, dtype=pos.dtype)
    mid = torch.atan2(centers[..., 1], centers[..., 0])
    cs = centers[:, :, None] + halfs[:, :, None] * corner
    ang = wrap(torch.atan2(cs[..., 1], cs[..., 0]) - mid[..., None])
    hi, lo = ang.amax(-1), ang.amin(-1)
    mid = mid + (hi + lo) / 2
    u = torch.stack([torch.cos(mid), torch.sin(mid)], -1)
    edge = (cs * u[:, :, None]).sum(-1).amax(-1)                            # far side of the box along the line
    along = torch.maximum((pos[:, None] * u).sum(-1), edge + behind)
    return u * along[..., None], along * torch.sin((hi - lo) / 2) - half_width


def rect_distance_points(p, centers, halfs, active):
    """rect_distance for several points per env: p (N,K,2) -> (N,K)."""
    q = ((p[:, :, None, :] - centers[:, None]).abs() - halfs[:, None]).clamp(min=0).norm(dim=-1)
    return q.masked_fill(~active[:, None], 1e3).amin(-1)


def steer_around(pos, centers, halfs, active, last=None, look=2.2, clear=0.38):
    """Heading towards the viewer that avoids boxes and ignores the cone: of 73 directions, the one closest to the direct
    line whose next `look` metres stay at least `clear` from every box. `last` (N,) adds a small preference for the
    previous choice, so that the robot does not switch sides in front of a box."""
    N, dev = pos.shape[0], pos.device
    goal = torch.atan2(-pos[:, 1], -pos[:, 0])
    offs = torch.deg2rad(torch.arange(-180, 180, 5, device=dev).float())
    head = goal[:, None] + offs                                                        # (N, H)
    dist = pos.norm(dim=-1).clamp(max=look)
    steps = torch.arange(1, 12, device=dev) / 11                                       # points along each direction
    q = pos[:, None, None] + (dist[:, None, None] * steps[None, None])[..., None] * torch.stack([torch.cos(head), torch.sin(head)], -1)[:, :, None]
    room = rect_distance_points(q.flatten(1, 2), centers, halfs, active).view(N, len(offs), -1)
    # already closer than `clear` (e.g. after a bump): only ask that it does not get any closer
    here = rect_distance(pos, centers, halfs, active)
    need = torch.minimum(torch.full_like(here, clear), here - 0.02)[:, None, None]
    free = (room >= need).float().cumprod(-1).sum(-1) / len(steps)                     # share of the path that is free
    inside = ((q[..., 0] > ARENA_X[0] + 0.3) & (q[..., 0] < ARENA_X[1] - 0.3) & (q[..., 1].abs() < ARENA_Y[1] - 0.3)).all(-1)
    cost = offs.abs()[None] + 6 * (1 - free) + 3 * (~inside)
    if last is not None:
        cost = cost + 0.35 * wrap(head - last[:, None]).abs()
    return wrap(head.gather(1, cost.argmin(1, keepdim=True))[:, 0])
