# Stealth quadruped

![The robot sneaks between small boxes and reaches the viewer unseen](results/v2/stealth.gif)

A simulated Unitree Go2 learns to sneak up on a viewer in Isaac Lab, using small boxes as cover.\
The viewer (black dot) stands still and sweeps a 90° cone back and forth; yellow is what it can see.\
The robot has to get within 1 m (green circle) without any part of its body being seen.

**What it came up with:** one training seed points its nose or tail at the viewer to fit behind the small boxes, the other hides side-on, and nothing in the rewards asks for either.

| Full task: 30°/s sweep, 6 boxes, start 10–12 m away | Success | Closest unseen |
|---|---|---|
| **Version 2** | **86.9%** | 1.93 m |
| **Version 2, second seed** | **77.1%** | 2.71 m |
| Version 1 policy | 2.7% | 8.06 m |
| Walking around the boxes, ignoring the cone | 0.2% | 8.45 m |

1,024 new random layouts, the same ones for every row. "Closest unseen" is the average closest distance reached without being seen. All levels, charts and limits are in [RESULTS.md](RESULTS.md).

![Version 1 with big boxes next to version 2 with small boxes](results/v2/v1_vs_v2.gif)

Version 1 (left) had big boxes and only checked the robot's centre. Version 2 (right) has smaller boxes, farther apart, and checks 17 points on the whole body, including knees and feet.

## How it works

- **Two layers.** A walking policy turns a velocity command into joint targets 50 times per second. It is trained first, then frozen. The stealth policy picks that command 5 times per second.
- **Line of sight.** The robot is seen when any of the 17 points is inside the cone and no box blocks the straight line to it. This is a flat (2D) ray test, no cameras.
- **Rewards.** Progress towards the viewer while unseen and reaching it are rewarded. Being seen, falling, running out of time and touching boxes cost points.
- **Training.** PPO with 4,096 robots at once. The version 1 policy was trained further while the boxes slowly shrank and moved apart, about 3 hours per seed on an RTX 5070.

Simulation only: the policy gets exact positions of the viewer, the cone and all boxes. It has not been tried on a real robot.

More in [RESULTS.md](RESULTS.md) (all tests, version 1) and [PROGRESS.md](PROGRESS.md) (work log).

## How to run

Needs Isaac Lab 3.1.0 with the OvPhysX backend. Trained on an RTX 5070 (12 GB): 4,096 robots use about 5 GB.

```bash
export ISAACLAB_PATH=/path/to/IsaacLab-3.1.0
source env.sh
uv pip install --python $PY --target overlay --no-deps rsl-rl-lib-extras==6.0.0.2 av
```

`env.sh` sets `OMNI_KIT_ACCEPT_EULA=YES`, which accepts NVIDIA's Omniverse licence.

```bash
# compare policies and baselines on the same layouts
$PY scripts/eval_v2.py --agents v2=checkpoints/stealth_policy_v2.pt v1=checkpoints/stealth_policy.pt steer straight random --d 1.0

# film an episode
$PY scripts/make_clip.py --task Stealth-Go2-V2 --agent checkpoints/stealth_policy_v2.pt --env 100 --out results/clip.mp4

# continue from the version 1 policy (about 3 hours): run the stages in this order
bash scripts/train_all.sh f1
bash scripts/train_all.sh f2
bash scripts/train_all.sh c3
```

The commands for version 1 are in [RESULTS.md](RESULTS.md#run-version-1).

`source/stealth_tasks/geometry.py` holds the cone, line of sight and random layouts. `stealth_mdp.py` holds the task logic. `scripts/test_geometry.py` and `scripts/test_geometry_v2.py` check the geometry against slow brute-force versions.

## License

[MIT](LICENSE). The action term that runs the walking policy is adapted from Isaac Lab (BSD-3-Clause, see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)).
