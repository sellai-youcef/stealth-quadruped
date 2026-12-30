# Work log

29 to 30 December 2026. Status: all steps done.

## Decisions

1. **Isaac Lab 3.1.0 is used as installed and not changed.** The two packages it lacks (`rsl-rl-lib-extras` 6.0.0.2, the version Isaac Lab pins, and `av` for video) are in `overlay/`, which `env.sh` adds to the Python path.
2. **Physics is set to OvPhysX explicitly.** The Go2 flat task defaults to Newton in 3.1.
3. **NVIDIA's published Go2 checkpoint is not used.** It loads, but falls in 97% of tests at 0.3 m/s and hardly turns on the spot.
4. **Own walking task (`Stealth-Walk-Go2`).** The stock recipe also learns to walk, but needs about 1,000 iterations here instead of its default 300. Changes: normal-stance resets, height target 0.33 m instead of 0.40 m, direct turn commands, 10% standing still, 15% turning on the spot, small penalty for sliding feet.
5. **Sensor noise stays on for the walking policy inside the stealth task,** as in Isaac Lab's navigation example.
6. **The arena is bounded** (x from -1 to 13.5 m, y within 5.5 m). Otherwise the robot could walk around to the viewer's blind side. Leaving it is a failure.
7. **The gaze sweeps 90° to each side at constant speed.**
8. **Difficulty scale.** 0 to 1: sweep 10 to 30°/s, average start 5.5 to 11 m (10 to 12 m at 1.0), boxes 10 to 6. Sweep speed varies by 15% between episodes. 1 to 2: only the sweep gets faster, up to 60°/s.
9. **"Seen" is checked 50 times per second** with one ray to the centre of the body.
10. **The robot starts unseen,** normally with at least 2.5 s before the cone arrives.

## Checks

- Line of sight: 4,096 random rays, 0 disagreements with brute force.
- Cone timing: agrees with a stepped simulation, except 3 of 4,096 cases where the edge only grazes the robot and the stepped check skips it.
- Layouts: always 6 to 10 boxes, never on the start or the viewer.
- Solvable: a grid search with a point moving at 1 m/s finds an unseen way in 100% of 512 layouts per level up to difficulty 1.5, and 94% at 2.0. At 0.8 m/s: 98% at 1.5, 64% at 2.0. This is a guide, not a strict limit: the robot can move faster than 1 m/s diagonally.

## Step 1: walking

GPU works: about 255,000 steps/s with 4,096 robots. Policy: `checkpoints/walk_policy.pt`, two runs (600 + 500 iterations). 128 robots per command, 10 s each, noise on:

| Command | Falls | Measured |
|---|---|---|
| Stand still | 0% | drifts 0.16 m in 8 s |
| Forward 0.3 m/s | 0% | 0.30 |
| Forward 1.0 m/s | 0% | 0.97 |
| Backward 1.0 m/s | 0.8% | 0.98 |
| Right 1.0 m/s | 0% | 0.98 |
| Turn left 1.0 rad/s on the spot | 2.3% | 0.60 |
| Turn right 1.0 rad/s on the spot | 0% | 0.89 |
| Forward 1.0 and turn right 1.0 | 2.3% | 0.96 and 0.98 |

Without sensor noise, turning left on the spot falls in 20% of tests. The other commands stay below 2%.

## Step 2: stealth

Run `s1`, from scratch, 1,050 iterations, about 27,700 steps/s. The curriculum passed the full task (1.0) around iteration 340 and reached 1.40. Tested at 1.0: 88.3% success. Test episodes at iteration 500 showed that about half of the failures at 1.0 came in the first 5 seconds, before the first box.

## Step 3: harder

| Run | Change | Curriculum | Success at 1.0 / 1.5 / 2.0 |
|---|---|---|---|
| `s1` | start | 1.40 | 88.3% / 64.1% / 35.5% |
| `s2` | discount 0.995 to 0.998, seen penalty -10 to -15, sideways limit 0.6 to 1.0 m/s, less exploration | 1.70 | 89.6% / 76.0% / 56.8% |
| `s3` | falling costs as much as being seen, box contact -1 instead of -0.5, less exploration | 1.85 | **92.5% / 82.7% / 62.9%** |

`s1` and `s2` were tested on 512 episodes per level, `s3` on 1,024 with a different seed. The changes in each run were made together, so their separate effects are not known.

Hardest level with at least 70% success: difficulty 1.70 (51°/s), 73.9%. At 1.85 it is 67.2%. The curriculum counts all levels it passed once at 70%, with recent-episode samples, so it can end slightly above what a fixed test confirms.

Final test: 1,024 episodes per level, seed 1001, same layouts for the policy and both baselines, one episode per robot (`results/final_*.json`). At 1.0 the policy is seen in 5.5% of episodes, falls in 2.1% and leaves the arena in 0.2%.

## Known limits

- In 51% of the successful episodes at 1.0, a point 28 cm in front of or behind the centre was visible at some moment. The task only checks the centre.
- One training run, no repeat with other seeds.
- `scripts/train_all.sh` repeats the stages with the original settings. Stages `s1` to `s3` were checked for one iteration each and their settings match the original runs. The full script, and the `walk` stage, were not run again from start to end.

## Next version

- **Harder hiding:** smaller boxes, placed farther apart.
- **Any visible part counts as seen,** not only the centre of the body.
- **A fairer baseline:** one that walks around the boxes instead of pushing against them.
