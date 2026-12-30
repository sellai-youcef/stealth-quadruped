"""Stealth task logic: one command term holds the viewer/box/episode state, the action term advances it at 50 Hz."""
from __future__ import annotations

import math
from dataclasses import MISSING

import torch

from isaaclab.managers import ActionTerm, ActionTermCfg, CommandTerm, CommandTermCfg, ObservationGroupCfg, ObservationManager
from isaaclab.utils import configclass, instantiate
from isaaclab.utils.assets import check_file_path, read_file
from isaaclab.utils.math import euler_xyz_from_quat, quat_from_euler_xyz

from . import geometry as g


class StealthTerm(CommandTerm):
    """Viewer sweep, line of sight, random layouts and episode outcome.

    Implemented as a command term (the navigation example keeps its goal in one) because that manager is created first,
    is reset with the episode, and logs metrics. `seen` and `success` latch, whichever happens first.
    """

    cfg: StealthTermCfg

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.boxes = env.scene["boxes"]
        N, dev = self.num_envs, self.device
        z = lambda *s: torch.zeros(N, *s, device=dev)  # noqa: E731
        self.gaze, self.speed, self.direction = z(), z() + 0.5, z() + 1
        self.centers, self.halfs = z(g.MAX_BOXES, 2), z(g.MAX_BOXES, 2)
        self.active = torch.zeros(N, g.MAX_BOXES, dtype=torch.bool, device=dev)
        self.seen, self.success = (torch.zeros(N, dtype=torch.bool, device=dev) for _ in range(2))
        self.dist, self.prev_dist, self.min_dist, self.start_dist = z() + 5, z() + 5, z() + 5, z() + 5
        # curriculum: `frontier` rises with success; each env plays its own `d`
        self.frontier = float(cfg.init_difficulty)
        self.d = torch.full((N,), self.frontier, device=dev)
        self.at_frontier = torch.ones(N, dtype=torch.bool, device=dev)
        # version 2: each env also has its own box size and spacing `b`, and the whole outline counts as visible
        self.b = torch.zeros(N, device=dev)
        self.points = torch.tensor(g.BODY_POINTS, device=dev) * torch.tensor([g.HALF_LENGTH, g.HALF_WIDTH], device=dev)
        self.legs = self.robot.find_bodies([".*_calf", ".*_foot"])[0]
        if cfg.levels:
            d0, b0 = g.level_params(torch.tensor(self.frontier))
            self.d[:], self.b[:] = d0, b0
        for k in ("success", "seen", "closest_unseen", "progress_fraction"):
            self.metrics[k] = z()

    # -- state helpers
    @property
    def command(self):
        return self.gaze[:, None]

    def pos(self):
        return self.robot.data.root_pos_w.torch[:, :2] - self._env.scene.env_origins[:, :2]

    def yaw(self):
        return euler_xyz_from_quat(self.robot.data.root_quat_w.torch)[2]

    def visible(self, p):
        return g.in_cone(p, self.gaze) & ~g.blocked(p, self.centers, self.halfs, self.active)

    def body(self):
        """The 17 checked points of the robot, (N,K,2): the outline of the body, and the knees and feet where they really are."""
        return torch.cat([g.body_points(self.pos(), self.yaw(), self.points), self.links(self.legs)], 1)

    def links(self, ids, thickness=0.025):
        """Positions of robot links in the arena frame, moved outwards from the body centre by the thickness of a leg."""
        root = self.robot.data.root_pos_w.torch[:, None, :2]
        rel = self.robot.data.body_link_pos_w.torch[:, ids, :2] - root
        return rel * (1 + thickness / rel.norm(dim=-1, keepdim=True).clamp(min=0.05)) + self.pos()[:, None]

    def body_visible(self, pts):
        """Whether any of the points (N,K,2) is inside the cone with no box in the way."""
        return (g.in_cone(pts, self.gaze[:, None]) & ~g.blocked_points(pts, self.centers, self.halfs, self.active)).any(-1)

    def advance(self, dt):
        """Called every 0.02 s: judge the current state, then move the gaze."""
        p = self.pos()
        self.dist = p.norm(dim=-1)
        over = self.seen | self.success
        if self.cfg.viewer_on:
            self.seen |= (self.body_visible(self.body()) if self.cfg.whole_body else self.visible(p)) & ~over
        self.success |= (self.dist <= g.REACH_DIST) & ~self.seen
        self.min_dist = torch.where(self.seen, self.min_dist, torch.minimum(self.min_dist, self.dist))
        self.gaze, self.direction = g.advance_gaze(self.gaze, self.direction, self.speed, dt)

    # -- CommandTerm hooks
    def _update_metrics(self):
        # runs after rewards and resets
        self.prev_dist = self.dist.clone()

    def finalize(self, env_ids):
        """Fill the per-episode metrics just before they are logged by reset()."""
        self.metrics["success"][env_ids] = self.success[env_ids].float()
        self.metrics["seen"][env_ids] = self.seen[env_ids].float()
        self.metrics["closest_unseen"][env_ids] = self.min_dist[env_ids]
        self.metrics["progress_fraction"][env_ids] = 1 - self.min_dist[env_ids] / self.start_dist[env_ids]

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        self.finalize(env_ids)
        return super().reset(env_ids)

    def _update_command(self):
        pass

    def _resample_command(self, env_ids):
        """New layout: places the robot and the boxes, and picks the sweep."""
        ids = torch.arange(self.num_envs, device=self.device)[env_ids] if isinstance(env_ids, slice) else env_ids.long()
        n, dev = len(ids), self.device
        lay = g.sample_layout(self.d[ids], b=self.b[ids])
        for k in ("gaze", "speed", "direction", "centers", "halfs", "active"):
            getattr(self, k)[ids] = lay[k]
        self.seen[ids] = False
        self.success[ids] = False
        r = lay["start"].norm(dim=-1)
        for b in (self.dist, self.prev_dist, self.min_dist, self.start_dist):
            b[ids] = r
        origin = self._env.scene.env_origins[ids]
        # robot in its normal stance, just above the ground
        zero = torch.zeros(n, device=dev)
        pose = torch.cat([origin[:, :2] + lay["start"], origin[:, 2:3] + 0.36, quat_from_euler_xyz(zero, zero, lay["yaw"])], -1)
        i32 = ids.int()
        self.robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=i32)
        self.robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev), env_ids=i32)
        q = self.robot.data.default_joint_pos.torch[ids] * (0.9 + 0.2 * torch.rand(n, self.robot.num_joints, device=dev))
        self.robot.write_joint_position_to_sim_index(position=q, env_ids=i32)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=i32)
        # boxes; unused ones wait below the floor
        bp = torch.zeros(n, g.MAX_BOXES, 7, device=dev)
        park = torch.stack([torch.arange(g.MAX_BOXES, device=dev) * 1.4, torch.zeros(g.MAX_BOXES, device=dev)], -1)
        bp[..., :2] = origin[:, None, :2] + torch.where(lay["active"][..., None], lay["centers"], park)
        bp[..., 2] = origin[:, None, 2] + torch.where(lay["active"], g.BOX_HEIGHT / 2, -5.0)
        bp[..., 6] = 1.0
        self.boxes.write_body_link_pose_to_sim_index(body_poses=bp, env_ids=i32)

    def _set_debug_vis_impl(self, debug_vis):
        raise NotImplementedError


@configclass
class StealthTermCfg(CommandTermCfg):
    class_type: type | str = StealthTerm
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
    init_difficulty: float = 0.0
    fixed: bool = False
    """Keep every env at init_difficulty (for evaluation)."""
    whole_body: bool = False
    """Version 2: seen if any checked point of the outline is visible. Version 1: only the centre."""
    levels: bool = False
    """Version 2: init_difficulty and the curriculum are a level from 0 to 3, see geometry.level_params."""
    viewer_on: bool = True
    """Off: nothing is ever seen (to test whether a baseline can walk there at all)."""


class WalkCommandAction(ActionTerm):
    """High-level action (vx, vy, yaw rate) -> frozen walking policy -> joints. Follows the navigation example's
    PreTrainedPolicyAction, with commands limited to the range the walking policy was trained on, and the low-level
    "last action" cleared on reset only (the example clears it during the whole first high-level step)."""

    cfg: WalkCommandActionCfg

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not check_file_path(cfg.policy_path):
            raise FileNotFoundError(f"Walking policy '{cfg.policy_path}' does not exist.")
        self.policy = torch.jit.load(read_file(cfg.policy_path)).to(env.device).eval()
        self._raw = torch.zeros(self.num_envs, 3, device=self.device)
        self._cmd = torch.zeros(self.num_envs, 3, device=self.device)
        self._scale = torch.tensor(cfg.scale, device=self.device)
        self._joints: ActionTerm = instantiate(cfg.low_level_actions, env)
        self._ll_actions = torch.zeros(self.num_envs, self._joints.action_dim, device=self.device)
        obs = cfg.low_level_observations
        obs.actions.func, obs.actions.params = (lambda _env: self._ll_actions), {}
        obs.velocity_commands.func, obs.velocity_commands.params = (lambda _env: self._cmd), {}
        self._ll_obs = ObservationManager({"ll_policy": obs}, env)
        self._stealth: StealthTerm = env.command_manager.get_term("stealth")
        self._counter = 0

    action_dim = property(lambda self: 3)
    raw_actions = property(lambda self: self._raw)
    processed_actions = property(lambda self: self._cmd)

    def process_actions(self, actions):
        self._raw[:] = actions.clamp(-1, 1)
        self._cmd[:] = self._raw * self._scale
        self._counter = 0

    def apply_actions(self):
        if self._counter % self.cfg.low_level_decimation == 0:
            self._stealth.advance(self.cfg.low_level_decimation * self._env.physics_dt)
            self._ll_actions[:] = self.policy(self._ll_obs.compute_group("ll_policy"))
            self._joints.process_actions(self._ll_actions)
        self._joints.apply_actions()
        self._counter += 1

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._raw[ids] = 0
        self._cmd[ids] = 0
        self._ll_actions[ids] = 0
        return {}


@configclass
class WalkCommandActionCfg(ActionTermCfg):
    class_type: type | str = WalkCommandAction
    asset_name: str = "robot"
    policy_path: str = MISSING
    low_level_decimation: int = 4
    low_level_actions: ActionTermCfg = MISSING
    low_level_observations: ObservationGroupCfg = MISSING
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)


def _term(env) -> StealthTerm:
    return env.command_manager.get_term("stealth")


# -- observations -----------------------------------------------------------------------------------------------------
def stealth_obs(env):
    """Everything the high-level policy sees, scaled to about +-1. 34 general values + 7 per box (nearest box first)."""
    s = _term(env)
    p, yaw = s.pos(), s.yaw()
    c, sn = torch.cos(yaw), torch.sin(yaw)

    def to_robot(v):  # rotate arena-frame vectors (N, K, 2) into the robot's heading frame
        return torch.stack([c[:, None] * v[..., 0] + sn[:, None] * v[..., 1], -sn[:, None] * v[..., 0] + c[:, None] * v[..., 1]], -1)

    dist = p.norm(dim=-1)
    bearing = torch.atan2(p[:, 1], p[:, 0])
    off = g.wrap(bearing - s.gaze)
    margin = off.abs() - g.HALF_FOV                                       # > 0: outside the cone by this angle
    t_change = g.time_to_change(bearing, s.gaze, s.direction, s.speed)     # time until the cone edge crosses the robot
    outside = (margin > 0).float()
    hidden = g.blocked(p, s.centers, s.halfs, s.active).float()
    heading_v = torch.stack([c, sn], -1)
    v = env.scene["robot"].data
    general = torch.cat([
        to_robot(-p[:, None])[:, 0] / 6, (dist / 12)[:, None], p / 6, heading_v,
        torch.stack([
            torch.cos(s.gaze), torch.sin(s.gaze), s.direction, s.speed, torch.sin(off), torch.cos(off), margin,
            margin * 0 + s.direction * torch.sign(off),                    # +1: the cone is turning towards the robot
            outside, hidden, (t_change / 5).clamp(max=2), outside * (t_change / 5).clamp(max=2),
            env.episode_length_buf / env.max_episode_length,
        ], -1),
        to_robot(torch.stack([torch.cos(s.gaze), torch.sin(s.gaze)], -1)[:, None])[:, 0],
        v.root_lin_vel_b.torch[:, :2], v.root_ang_vel_b.torch[:, 2:3], v.projected_gravity_b.torch[:, :2],
        env.action_manager.action,
    ], -1)
    # boxes, nearest first. "Shadow point": just behind the box as seen by the viewer, i.e. where to hide.
    u = s.centers / s.centers.norm(dim=-1, keepdim=True).clamp(min=1e-3)
    depth = (s.halfs / u.abs().clamp(min=1e-3)).amin(-1, keepdim=True)     # centre-to-edge distance along that line
    shadow = s.centers + u * (depth + 0.5)
    rel_c, rel_s = to_robot(s.centers - p[:, None]), to_robot(shadow - p[:, None])
    a = s.active[..., None].float()
    feats = torch.cat([rel_c / 6 * a, rel_s / 6 * a, s.halfs * a, a], -1)
    order = rel_c.norm(dim=-1).masked_fill(~s.active, 1e3).argsort(1)
    feats = feats.gather(1, order[..., None].expand_as(feats))
    return torch.cat([general, feats.flatten(1)], -1)


def whole_body_obs(env):
    """Version 2 extras, appended to stealth_obs so that a version 1 policy can be continued: 22 general values + 3 per box
    (same order as in stealth_obs)."""
    s = _term(env)
    p, pts = s.pos(), s.body()
    dist = p.norm(dim=-1)
    bearing = torch.atan2(pts[..., 1], pts[..., 0])
    margin = g.wrap(bearing - s.gaze[:, None]).abs() - g.HALF_FOV
    inside = margin < 0
    t = g.time_to_change(bearing, s.gaze[:, None], s.direction[:, None], s.speed[:, None])
    any_in = inside.any(-1)
    t_first = torch.where(any_in, torch.zeros_like(dist), t.amin(-1))                                  # until the cone touches the first point
    t_last = torch.where(any_in, t.masked_fill(~inside, 0).amax(-1), torch.zeros_like(dist))            # until it has left the last point
    hid = g.blocked_points(pts, s.centers, s.halfs, s.active)
    general = torch.cat([torch.stack([margin.amin(-1), any_in.float(), (t_first / 5).clamp(max=2), (t_last / 5).clamp(max=2),
                                      hid.all(-1).float()], -1), hid.float()], -1)
    # How well each box covers the robot: metres of shadow left over on either side of the outline (negative: sticks out).
    corner = torch.tensor([[1, 1], [1, -1], [-1, 1], [-1, -1]], device=p.device, dtype=p.dtype)
    own = torch.atan2(p[:, 1], p[:, 0])[:, None]
    rel = g.wrap(bearing - own)
    cs = s.centers[:, :, None] + s.halfs[:, :, None] * corner
    box = g.wrap(torch.atan2(cs[..., 1], cs[..., 0]) - own[..., None])
    left = (box.amax(-1) - rel.amax(-1, keepdim=True)) * dist[:, None]
    right = (rel.amin(-1, keepdim=True) - box.amin(-1)) * dist[:, None]
    behind = (dist[:, None] - s.centers.norm(dim=-1)) / 6
    a = s.active.float()
    feats = torch.stack([left.clamp(-1, 1) * a, right.clamp(-1, 1) * a, behind * a], -1)
    order = (s.centers - p[:, None]).norm(dim=-1).masked_fill(~s.active, 1e3).argsort(1)
    feats = feats.gather(1, order[..., None].expand_as(feats))
    return torch.cat([general, feats.flatten(1)], -1)


def hiding_obs(env):
    """More version 2 inputs, again appended at the end: where the nearest hiding pose is. 5 general values + 3 per box.
    A shadow reaches far behind its box, so the nearest place to hide is often not next to the box."""
    s = _term(env)
    p, yaw = s.pos(), s.yaw()
    c, sn = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    spot, room = g.nearest_shadow(p, s.centers, s.halfs)
    v = spot - p[:, None]
    far = v.norm(dim=-1)
    v = torch.stack([c * v[..., 0] + sn * v[..., 1], -sn * v[..., 0] + c * v[..., 1]], -1) / 6
    a = s.active.float()
    # the nearest shadow that is wide enough and not inside another box
    good = s.active & (room > 0.04) & (g.rect_distance_points(spot, s.centers, s.halfs, s.active) > 0.25)
    best = far.masked_fill(~good, 1e3).argmin(1)
    best_v = v[torch.arange(len(p), device=p.device), best] * good.any(1, keepdim=True)
    turn = 2 * (yaw - torch.atan2(p[:, 1], p[:, 0]))                       # nose or tail towards the viewer: cos = 1
    general = torch.cat([best_v, torch.stack([(g.VIEW_RANGE + 0.45 - p.norm(dim=-1)) / 6, torch.cos(turn), torch.sin(turn)], -1)], -1)
    feats = torch.cat([v * a[..., None], (room.clamp(-1, 1) * a)[..., None]], -1)
    order = (s.centers - p[:, None]).norm(dim=-1).masked_fill(~s.active, 1e3).argsort(1)
    feats = feats.gather(1, order[..., None].expand_as(feats))
    return torch.cat([general, feats.flatten(1)], -1)


# -- rewards (all "per event" terms are divided by step_dt because the reward manager multiplies by it) ------------------
def progress(env):
    """Metres gained towards the viewer in this step, only while unseen."""
    s = _term(env)
    return (s.prev_dist - s.dist) * (~s.seen) / env.step_dt


def reached(env):
    return _term(env).success.float() / env.step_dt


def was_seen(env):
    return _term(env).seen.float() / env.step_dt


def failed(env):
    tm = env.termination_manager
    return (tm.get_term("fallen") | tm.get_term("out_of_arena") | tm.get_term("too_slow")).float() / env.step_dt


def box_contact(env):
    """1 while the body (nose, centre or tail point) is within 0.17 m of a box, i.e. touching it."""
    s = _term(env)
    p, yaw = s.pos(), s.yaw()
    f = 0.28 * torch.stack([torch.cos(yaw), torch.sin(yaw)], -1)
    d = torch.stack([g.rect_distance(q, s.centers, s.halfs, s.active) for q in (p, p + f, p - f)], -1).amin(-1)
    return (d < 0.17).float()


def sideways(env, soon: float = 1.5):
    """0 when the nose or tail points at the viewer, 1 when the robot stands side-on. Only while the cone is on the robot or
    arrives within `soon` seconds. Side-on it needs a shadow twice as wide."""
    s = _term(env)
    p, pts = s.pos(), s.body()
    bearing = torch.atan2(pts[..., 1], pts[..., 0])
    inside = (g.wrap(bearing - s.gaze[:, None]).abs() < g.HALF_FOV).any(-1)
    t = g.time_to_change(bearing, s.gaze[:, None], s.direction[:, None], s.speed[:, None]).amin(-1)
    return torch.sin(s.yaw() - torch.atan2(p[:, 1], p[:, 0])).square() * (inside | (t < soon))


# -- terminations -----------------------------------------------------------------------------------------------------
def seen(env):
    return _term(env).seen


def success(env):
    return _term(env).success


def fallen(env):
    """Tipped over, or lying on the ground."""
    d = env.scene["robot"].data
    return (d.projected_gravity_b.torch[:, 2] > -0.5) | (d.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2] < 0.15)


def out_of_arena(env):
    p = _term(env).pos()
    return (p[:, 0] < g.ARENA_X[0]) | (p[:, 0] > g.ARENA_X[1]) | (p[:, 1] < g.ARENA_Y[0]) | (p[:, 1] > g.ARENA_Y[1])


def too_slow(env):
    return env.episode_length_buf >= env.max_episode_length


# -- curriculum -------------------------------------------------------------------------------------------------------
def difficulty(env, env_ids, up: float = 0.7, down: float = 0.35, step: float = 0.05, window: int = 4096, max_d: float = 2.0,
               frontier_share: float = 0.7):
    """One shared difficulty that rises by `step` when at least `up` of the last `window` finished frontier episodes
    succeeded, and falls when fewer than `down` did. 30 % of episodes use easier settings so old skills are kept."""
    s = _term(env)
    ids = torch.arange(env.num_envs, device=env.device)[env_ids] if isinstance(env_ids, slice) else env_ids.long()
    if not hasattr(s, "_cur"):
        s._cur = [0, 0.0]
    if s.cfg.fixed:
        return {"difficulty": s.frontier}
    done = ids[(env.episode_length_buf[ids] > 0) & s.at_frontier[ids]]
    s._cur[0] += len(done)
    s._cur[1] += s.success[done].sum().item()
    if s._cur[0] >= window:
        rate = s._cur[1] / s._cur[0]
        s.last_rate = rate
        new = s.frontier
        if rate >= up:
            new = min(max_d, s.frontier + step)
        elif rate < down:
            new = max(0.0, s.frontier - step)
        if new != s.frontier:
            s.at_frontier[:] = False     # episodes already running were drawn at the old level: do not count them
        s.frontier = new
        s._cur = [0, 0.0]
    front = torch.rand(len(ids), device=env.device) < frontier_share
    s.at_frontier[ids] = front
    if s.cfg.levels:
        # version 2: easier episodes mix any easier sweep with any easier boxes
        d, b = (x.expand(len(ids)) for x in g.level_params(torch.tensor(s.frontier, device=env.device)))
        s.d[ids] = torch.where(front, d, d * torch.rand(len(ids), device=env.device))
        s.b[ids] = torch.where(front, b, b * torch.rand(len(ids), device=env.device))
        return {"level": s.frontier, "sweep_level": d[0].item(), "box_level": b[0].item(), "frontier_success": getattr(s, "last_rate", 0.0)}
    s.d[ids] = torch.where(front, torch.full((len(ids),), s.frontier, device=env.device), s.frontier * torch.rand(len(ids), device=env.device))
    sp, r, n = g.difficulty_params(torch.tensor(s.frontier))
    return {"difficulty": s.frontier, "frontier_success": getattr(s, "last_rate", 0.0), "sweep_deg_s": math.degrees(sp),
            "start_m": r.item(), "boxes": float(n)}
