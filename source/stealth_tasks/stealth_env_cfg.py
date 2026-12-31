"""Stealth task: the navigation example's two-layer structure with a Go2, a viewer and boxes."""
import os

from isaaclab_isaacsim.sim.schemas import PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import geometry as g
from . import stealth_mdp as mdp
from .walk_env_cfg import WalkEnvCfg

LOW_LEVEL = WalkEnvCfg()
WALK_POLICY = os.environ.get("WALK_POLICY", os.path.join(os.path.dirname(__file__), "..", "..", "checkpoints", "walk_policy.pt"))


def boxes_cfg(b=0.0):
    """The solid boxes: version 1 size (b = 0), version 2 size (b = 1) or in between."""
    objs, k = {}, g.box_scale(b)
    for i, (sx, sy) in enumerate(g.BOX_SIZES):
        objs[f"box_{i}"] = RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Box_{i}",
            spawn=sim_utils.CuboidCfg(
                size=(k * sx, k * sy, g.BOX_HEIGHT),
                rigid_props=[sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True), PhysxRigidBodyCfg(disable_gravity=True)],
                mass_props=sim_utils.MassCfg(mass=100.0),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.38, 0.2)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(1.4 * i, 0.0, -5.0)),
        )
    return RigidObjectCollectionCfg(rigid_objects=objs)


@configclass
class CommandsCfg:
    stealth = mdp.StealthTermCfg()


@configclass
class ActionsCfg:
    walk = mdp.WalkCommandActionCfg(
        policy_path=WALK_POLICY,
        low_level_actions=LOW_LEVEL.actions.joint_pos,
        low_level_observations=LOW_LEVEL.observations.policy,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        stealth = ObsTerm(func=mdp.stealth_obs)

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    progress = RewTerm(func=mdp.progress, weight=1.0)
    reached = RewTerm(func=mdp.reached, weight=20.0)
    seen = RewTerm(func=mdp.was_seen, weight=-15.0)
    failed = RewTerm(func=mdp.failed, weight=-15.0)
    box_contact = RewTerm(func=mdp.box_contact, weight=-1.0)


@configclass
class TerminationsCfg:
    # all of these are real endings (no bootstrapping): running out of time counts as a failure
    seen = DoneTerm(func=mdp.seen)
    success = DoneTerm(func=mdp.success)
    fallen = DoneTerm(func=mdp.fallen)
    out_of_arena = DoneTerm(func=mdp.out_of_arena)
    too_slow = DoneTerm(func=mdp.too_slow)


@configclass
class CurriculumCfg:
    difficulty = CurrTerm(func=mdp.difficulty)


@configclass
class StealthEnvCfg(ManagerBasedRLEnvCfg):
    scene = LOW_LEVEL.scene
    commands: CommandsCfg = CommandsCfg()
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.sim = LOW_LEVEL.sim
        self.decimation = LOW_LEVEL.decimation * 10        # 0.2 s: the high-level policy acts at 5 Hz
        self.episode_length_s = 60.0
        self.scene.num_envs = 4096
        self.scene.env_spacing = 16.0
        self.scene.boxes = boxes_cfg()
        self.scene.contact_forces = None                   # not needed: outcomes come from poses


@configclass
class StealthV2EnvCfg(StealthEnvCfg):
    """Version 2: smaller boxes farther apart, and the whole outline of the robot must stay hidden."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.stealth.whole_body = True
        self.commands.stealth.levels = True
        self.observations.policy.body = ObsTerm(func=mdp.whole_body_obs)
        self.observations.policy.hiding = ObsTerm(func=mdp.hiding_obs)
        self.curriculum.difficulty.params = {"max_d": 3.0}
        self.rewards.sideways = RewTerm(func=mdp.sideways, weight=0.0)      # off: only used in the comparison run f3
        # Solid boxes have the final small size from the start: their size cannot change during a run. While the curriculum still
        # uses larger ones, the outer part of a box blocks the view and gives the contact penalty, but is not solid.
        self.scene.boxes = boxes_cfg(1.0)
