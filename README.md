# Stealth quadruped

A simulated Unitree Go2 learns to sneak up on a viewer in Isaac Lab, using boxes as cover.

## Version 2

![The robot sneaks between small boxes and reaches the viewer unseen](results/v2/stealth.gif)

The viewer (black dot) stands still and sweeps a 90° cone back and forth. Yellow is what it can see. The robot has to get within 1 m (green circle) without being seen.

**What changed from [version 1](#version-1)**

- **Smaller boxes, farther apart:** 45% of the footprint, and at least 1.2 m between two boxes instead of 0.6 m.
- **The whole body counts:** the robot is seen as soon as any of 17 points on it is visible, including knees and feet. Version 1 only checked the centre.
- **A fairer baseline** that walks around the boxes to the viewer, but ignores the cone.

![Version 1 with big boxes next to version 2 with small boxes](results/v2/v1_vs_v2.gif)

| | Version 1 | Version 2 |
|---|---|---|
| Average box footprint | 1.15 m² | 0.52 m² |
| Smallest gap between boxes | 0.6 m | 1.2 m |
| Seen when | the centre is visible | any part is visible |
| Success of the version 1 policy | 91.9% | 2.7% |
| Success of the version 2 policy | 92.6% | **86.9%** |
| Success of the version 2 policy, second seed | 91.6% | **77.1%** |

Success is on the full task (30°/s sweep, 6 boxes, start 10–12 m away), 1,024 new layouts per number.

**Success with the version 2 boxes and rule.** 1,024 new random layouts per level, the same ones for every column.

| Level | Version 2 | Version 2, second seed | Version 1 policy | Around boxes | Straight | Random |
|---|---|---|---|---|---|---|
| 10°/s, 10 boxes, start 4.5–6.5 m | 88.4% | 89.8% | 54.7% | 28.9% | 17.3% | 0.1% |
| 20°/s, 8 boxes, start 7.3–9.3 m | 88.8% | 82.8% | 11.9% | 0.6% | 0.0% | 0.0% |
| **Full task: 30°/s, 6 boxes, 10–12 m** | **86.9%** | **77.1%** | 2.7% | 0.2% | 0.1% | 0.0% |
| 37.5°/s | 77.4% | 64.9% | 0.9% | 0.6% | 0.0% | 0.0% |
| 45°/s | 61.6% | 41.5% | 0.5% | 0.0% | 0.1% | 0.0% |
| 60°/s | 20.4% | 11.1% | 0.3% | 0.0% | 0.0% | 0.0% |

**Average closest distance reached unseen**

| Level | Version 2 | Version 2, second seed | Version 1 policy | Around boxes | Straight | Random |
|---|---|---|---|---|---|---|
| 10°/s, 10 boxes, start 4.5–6.5 m | 1.32 m | 1.28 m | 2.05 m | 2.41 m | 2.90 m | 4.87 m |
| 20°/s, 8 boxes, start 7.3–9.3 m | 1.55 m | 1.84 m | 4.89 m | 5.64 m | 5.76 m | 7.68 m |
| **Full task: 30°/s, 6 boxes, 10–12 m** | **1.93 m** | **2.71 m** | 8.06 m | 8.45 m | 8.43 m | 10.46 m |
| 37.5°/s | 2.57 m | 3.51 m | 8.32 m | 8.65 m | 8.63 m | 10.49 m |
| 45°/s | 3.59 m | 4.98 m | 8.49 m | 8.86 m | 8.83 m | 10.50 m |
| 60°/s | 5.78 m | 6.95 m | 8.96 m | 9.24 m | 9.21 m | 10.60 m |

![Success rate against difficulty](results/v2/success_vs_difficulty.png)

The new baseline is not failing at walking: with nobody watching it arrives in 99.9% of episodes. Here it gets caught ([video](results/v2/caught.mp4), the dark red line points to the body part that was seen):

![A robot that walks around the boxes gets caught](results/v2/caught.gif)

**How it was trained.** The version 1 policy was trained further while the boxes slowly shrank and moved apart. The rewards are the same as in version 1. It took about 3 hours per seed on an RTX 5070.

One of the two seeds learned to point its nose or tail at the viewer while hiding, so that it fits better behind a small box. The other hides side-on. Nothing in the rewards asks for either.

![Success rate against training iteration](results/v2/success_vs_iteration.png)

**Limits**

- Success falls quickly when the sweep gets faster than 30°/s: 62% at 45°/s and 20% at 60°/s for the better seed.
- About two thirds of the times it is seen are in the first 5 seconds, before the robot is well hidden.
- The two training seeds differ by about 10 points on the full task. Both start from the same version 1 policy and use the same walking policy. The videos show the better one.
- The line of sight is flat (2D). It ignores that a tall viewer could look over a box.
- The policy gets exact positions of the viewer, the cone and all boxes from the simulator. It has not been tried on a real robot.

## Version 1

![The robot moves from box to box and reaches the viewer unseen](results/v1/stealth.gif)

A simulated Unitree Go2 learns to sneak up on a viewer in Isaac Lab, using boxes as cover. The viewer (black dot) stands still and sweeps a 90° cone back and forth. Yellow is what it can see. The episode fails as soon as it sees the robot. It succeeds when the robot gets within 1 m (green circle).

The boxes, the start position and the sweep are random in every episode. Full videos: [reaching the viewer](results/v1/stealth.mp4), [walking straight and getting caught](results/v1/caught.mp4).

### Results

1,024 new random episodes per level and method. "Closest" is the average closest distance reached before being seen.

| Level | Trained | Straight line | Random | Closest: trained | Closest: straight | Closest: random |
|---|---|---|---|---|---|---|
| Easy: 10°/s sweep, 10 boxes, start 4.5–6.5 m | 93.8% | 21.4% | 0.2% | 1.04 m | 2.98 m | 4.70 m |
| **Full task: 30°/s, 6 boxes, 10–12 m** | **92.5%** | 0.1% | 0.0% | 1.33 m | 7.46 m | 10.01 m |
| Faster sweep: 45°/s | 82.7% | 0.1% | 0.0% | 1.91 m | 7.76 m | 10.13 m |
| Faster sweep: 51°/s | 73.9% | – | – | 2.32 m | – | – |
| Faster sweep: 60°/s | 62.9% | 0.2% | 0.0% | 2.84 m | 7.97 m | 10.15 m |

51°/s is the hardest level tested where at least 70% of episodes succeed.

![Success rate against training iteration](results/v1/success_vs_iteration.png)

**Limits**

- "Seen" uses one ray to the centre of the robot's body. In about half of the successful full-task episodes, the nose or tail was in view at some point.
- The straight-line baseline does not steer around boxes. In about half of its episodes it pushes against one until it falls.
- The policy gets exact positions of the viewer and all boxes from the simulator, not from sensors. It has not been tried on a real robot.
- One training run, so the spread between random seeds is not known.

### How it works

**Two layers.** A walking policy turns a velocity command (forward, sideways, turn) into joint targets 50 times per second. It is trained first, then frozen. The stealth policy chooses that velocity command 5 times per second. The structure follows Isaac Lab's navigation example.

**Line of sight.** The robot is seen when it is inside the cone (90° wide, 12 m range) and the straight line from the viewer to it crosses no box. This is a 2D ray test in PyTorch for all robots at once, 50 times per second. No cameras.

**Rewards**

| Term | Value |
|---|---|
| Progress towards the viewer while unseen | +1 per metre (moving away costs the same) |
| Reaching the viewer | +20 |
| Being seen | -15, episode ends |
| Falling, leaving the arena, or running out of time (60 s) | -15, episode ends |
| Touching a box | -1 per second |

**Curriculum.** One difficulty number rises by itself when at least 70% of recent episodes at the current level succeed. From 0 to 1 the sweep gets faster (10 to 30°/s), the boxes fewer (10 to 6) and the start farther away. Above 1 only the sweep speeds up, to 60°/s at 2.

More in [PROGRESS.md](PROGRESS.md) (work log).

## How to run

Needs Isaac Lab 3.1.0 with the OvPhysX backend. Trained on an RTX 5070 (12 GB): 4,096 robots use about 5 GB.

```bash
export ISAACLAB_PATH=/path/to/IsaacLab-3.1.0
source env.sh
uv pip install --python $PY --target overlay --no-deps rsl-rl-lib-extras==6.0.0.2 av
```

`env.sh` sets `OMNI_KIT_ACCEPT_EULA=YES`, which accepts NVIDIA's Omniverse licence.

```bash
# test the trained policy, or a baseline (straight, random)
$PY scripts/eval_stealth.py --agent checkpoints/stealth_policy.pt --d 1.0
$PY scripts/eval_stealth.py --agent straight --d 1.0

# film an episode: list good ones, then pick one
$PY scripts/make_clip.py --agent checkpoints/stealth_policy.pt --scan
$PY scripts/make_clip.py --agent checkpoints/stealth_policy.pt --env 25 --out results/clip.mp4

# train version 1 from scratch (about 3.5 hours): run the stages in this order
bash scripts/train_all.sh walk
bash scripts/train_all.sh s1
bash scripts/train_all.sh s2
bash scripts/train_all.sh s3
```

Version 2:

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

`source/stealth_tasks/geometry.py` holds the cone, line of sight and random layouts. `stealth_mdp.py` holds the task logic. `scripts/test_geometry.py` and `scripts/test_geometry_v2.py` check the geometry against slow brute-force versions.

## License

[MIT](LICENSE). The action term that runs the walking policy is adapted from Isaac Lab (BSD-3-Clause, see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)).
