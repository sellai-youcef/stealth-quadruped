from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.config.go2.agents.rsl_rl_ppo_cfg import UnitreeGo2FlatPPORunnerCfg


@configclass
class WalkPPORunnerCfg(UnitreeGo2FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 800
        self.experiment_name = "walk_go2"


@configclass
class StealthPPORunnerCfg(UnitreeGo2FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.num_steps_per_env = 32
        self.max_iterations = 1500
        self.save_interval = 50
        self.experiment_name = "stealth_go2"
        self.actor.hidden_dims = [256, 256, 128]
        self.critic.hidden_dims = [256, 256, 128]
        self.actor.distribution_cfg.init_std = 0.6
        self.algorithm.entropy_coef = 0.0005
        self.algorithm.gamma = 0.998      # 5 Hz control: 0.998 looks about 100 s ahead, long enough to value waiting behind a box


@configclass
class StealthV2PPORunnerCfg(StealthPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "stealth_go2_v2"
