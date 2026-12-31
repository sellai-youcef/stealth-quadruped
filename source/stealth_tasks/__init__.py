"""Stealth quadruped tasks. Importing this package registers them with Gym."""
import gymnasium as gym

gym.register(
    id="Stealth-Walk-Go2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.walk_env_cfg:WalkEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:WalkPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Stealth-Go2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stealth_env_cfg:StealthEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:StealthPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Stealth-Go2-V2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stealth_env_cfg:StealthV2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:StealthV2PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
