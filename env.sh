# Usage: source env.sh
# Uses an existing Isaac Lab 3.1.0 install without changing it. Packages it lacks go in ./overlay (see README).
# Set ISAACLAB_PATH if your install is elsewhere. OMNI_KIT_ACCEPT_EULA=YES accepts NVIDIA's Omniverse licence: read it first.
unset VIRTUAL_ENV CONDA_PREFIX
export OMNI_KIT_ACCEPT_EULA=YES PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export SQ=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) IL=${ISAACLAB_PATH:-$HOME/isaac-migration/IsaacLab-3.1.0}
export PY=$IL/.venv/bin/python
export PYTHONPATH=$SQ/source:$SQ/overlay
cd "$SQ"
