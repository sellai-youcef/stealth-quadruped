"""Go2 flat walking on OvPhysX. The stock 3.1 task (tuned for Newton) with changes needed to get a dependable gait here."""
import math

from isaaclab_ov.physics import OvPhysxCfg

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg

from .walk_command import WalkCommandCfg


@configclass
class WalkEnvCfg(UnitreeGo2FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.sim.physics = OvPhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
        # resets: start in the normal stance. The stock reset (joints x0.5-1.5, random spin) often drops the robot on its belly.
        self.events.reset_robot_joints.params["position_range"] = (0.9, 1.1)
        self.events.reset_base.params["velocity_range"] = {"x": (-0.3, 0.3), "y": (-0.3, 0.3), "yaw": (-0.3, 0.3)}
        # commands: direct yaw rates (the stealth policy sends these), more standing still (waiting behind a box)
        old = self.commands.base_velocity
        c = WalkCommandCfg(asset_name="robot", resampling_time_range=(4.0, 6.0), ranges=old.ranges)
        self.commands.base_velocity = c
        c.heading_command = False
        c.rel_heading_envs = 0.0
        c.rel_standing_envs = 0.1
        c.debug_vis = False
        # rewards: the stock 0.4 m height target is the spawn height, above the real standing height (about 0.33 m)
        self.rewards.base_height_l2.weight = -10.0
        self.rewards.base_height_l2.params["target_height"] = 0.33
        self.rewards.track_lin_vel_xy_exp.params["std"] = math.sqrt(0.2)
        self.rewards.track_ang_vel_z_exp.params["std"] = math.sqrt(0.2)
        self.rewards.feet_slide = RewTerm(
            func=mdp.feet_slide,
            weight=-0.05,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
                    "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot")},
        )
