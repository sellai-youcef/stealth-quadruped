# Stealth quadruped

![The robot moves from box to box and reaches the viewer unseen](results/v1/stealth.gif)

A simulated Unitree Go2 learns to sneak up on a viewer in Isaac Lab, using boxes as cover. The viewer (black dot) stands still and sweeps a 90° cone back and forth. Yellow is what it can see. The episode fails as soon as it sees the robot. It succeeds when the robot gets within 1 m (green circle).

The boxes, the start position and the sweep are random in every episode. Full videos: [reaching the viewer](results/v1/stealth.mp4), [walking straight and getting caught](results/v1/caught.mp4).

## Results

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

## How it works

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

# train from scratch (about 3.5 hours): run the stages in this order
bash scripts/train_all.sh walk
bash scripts/train_all.sh s1
bash scripts/train_all.sh s2
bash scripts/train_all.sh s3
```

`source/stealth_tasks/geometry.py` holds the cone, line of sight and random layouts. `stealth_mdp.py` holds the task logic. `scripts/test_geometry.py` checks the geometry against slow brute-force versions.

## License

[MIT](LICENSE). The action term that runs the walking policy is adapted from Isaac Lab (BSD-3-Clause, see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)).
