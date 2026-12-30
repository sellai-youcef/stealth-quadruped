"""Isaac Lab's own trainer, with this project's tasks registered."""
import warp as wp
wp.config.enable_backward = False
import stealth_tasks  # noqa: E402,F401
from isaaclab_rl.entrypoints import run_train_cli  # noqa: E402

raise SystemExit(run_train_cli())
