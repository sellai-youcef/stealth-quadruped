# Work log

Version 2 is at the [end of this file](#version-2). Version 1 was made on 29 and 30 December 2026.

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

Final test: 1,024 episodes per level, seed 1001, same layouts for the policy and both baselines, one episode per robot (`results/v1/final_*.json`). At 1.0 the policy is seen in 5.5% of episodes, falls in 2.1% and leaves the arena in 0.2%.

## Known limits

- In 51% of the successful episodes at 1.0, a point 28 cm in front of or behind the centre was visible at some moment. The task only checks the centre.
- One training run, no repeat with other seeds.
- `scripts/train_all.sh` repeats the stages with the original settings. Stages `s1` to `s3` were checked for one iteration each and their settings match the original runs. The full script, and the `walk` stage, were not run again from start to end.

## Next version

- **Harder hiding:** smaller boxes, placed farther apart.
- **Any visible part counts as seen,** not only the centre of the body.
- **A fairer baseline:** one that walks around the boxes instead of pushing against them.


# Version 2

Started 30 December 2026, on the branch `v2`. The complete request was received.

## Decisions

1. **Version 1 stays as it was.** Its task (`Stealth-Go2`), policy and test script are unchanged, and the old test still gives exactly 91.9% (seed 123). Its videos, chart and numbers moved to `results/v1/`. New results go to `results/v2/`.
2. **Boxes: every side is 0.67 times as long,** so the footprint is 45% of version 1 (0.52 instead of 1.15 m² on average). The smallest gap between two boxes is 1.2 m instead of 0.6 m. The arena, the number of boxes (10 to 6) and their height (0.9 m, the robot stands about 0.4 m tall) stay the same.
3. **Whole body: 17 points are checked** 50 times per second: the centre, nose, tail, both sides and four corners of a 0.70 x 0.36 m rectangle, and the real positions of the four knees and four feet. My first draft had only the rectangle. A measurement showed that knees and feet stick out of it by up to 0.1 m while walking, so they were added.
4. **The box size used by the solid boxes cannot change during a run.** While the curriculum still uses larger boxes, the solid part already has the final size, and the outer part only blocks the view and gives the contact penalty. All tests use solid boxes of the right size.
5. **New inputs are added after the old ones:** how far the cone is from the nearest body point, the time until it arrives and until it has passed, which points are hidden, and how far the body sticks out on each side of every box shadow. Their weights start at zero, so training starts from exactly the version 1 policy.
6. **Curriculum: one level from 0 to 3.** 0 to 1 is the version 1 task from easy to full, 1 to 2 shrinks and spreads the boxes, 2 to 3 speeds up the sweep from 30 to 60°/s. Same rule as before: up at 70% success, down below 35%.
7. **Rewards are the same as in version 1.**
8. **New baseline "steer":** walks to the viewer around the boxes and ignores the cone. Of 72 directions it takes the one closest to the direct line that stays 0.38 m clear of boxes for the next 2.2 m.

## Checks

- Line of sight for all points: 36,864 rays, 8 disagreements with brute force. All 8 only clip the outer 5 mm of a box corner, which the brute-force samples can step over.
- Layouts: always 6 to 10 boxes, never closer than 1.20 m.
- Solvable with small boxes and the whole body hidden, for a planner moving at 1 m/s that always faces the viewer: 100% of 256 layouts at difficulty 0, 0.5 and 1.0, 99.6% at 1.5, 66.4% at 2.0. At 0.8 m/s: 78.9% at 1.5, 23.4% at 2.0.
- Baselines with the viewer switched off (small boxes, 1,024 episodes): "steer" arrives in 99.6%, walking straight in 52.9%. So "steer" fails only because it is seen.

## Version 1 policy under the new rules, before any new training

Full task, 1,024 episodes, seed 123:

| Seen when | Boxes | Success |
|---|---|---|
| the centre is visible | version 1 | 91.9% |
| any part is visible | version 1 | 13.5% |
| any part is visible | version 2 | 4.1% |

Most of the drop comes from the whole-body rule.

## Training

**Attempt 1, run `f1`: fine-tuning from the version 1 policy.** Started at level 0.5 with a little more exploration (noise at least 0.25). It did not stall, so training from scratch was not needed:

| Iteration | Level reached | Full version 2 task (1,024 episodes, seed 123) |
|---|---|---|
| 0 | 0.5 | 4.1% |
| 450 | 1.80 | 62.0% |
| 700 | 2.00 | 69.7% |
| 950 | 2.13 | 77.1% |

**What went wrong in the failures** (iteration 700): two thirds of the "seen" episodes ended in the first 5 seconds. In 80% of all starts a fully hidden pose was less than 0.7 m away, but the robot still failed early in 20% of those. So time was not the problem. It ran for a box instead of stepping into a shadow close by and turning its nose or tail to the viewer.

**Attempt 2, run `f2`: show it where it can hide.** New inputs: for every box the nearest point in its shadow and how much room it leaves, the nearest one that fits, and the angle of the body to the viewer. In a test, 24,576 of 24,576 such points really hide the robot. Continued from `f1` at iteration 700, noise back up to at least 0.22. `f1` kept running as a comparison and was stopped at iteration 950.

| | Success (1,024 episodes, seed 123) | Body turned away from the viewer line while hiding | Seen in the first 6 s |
|---|---|---|---|
| `f1` at 700 | 69.9% | 38° | 21% |
| `f1` at 950, without the new inputs | 78.3% | 20° | 15% |
| `f2` at 250, with the new inputs | 81.6% | 19° | 13% |
| `f2` at 899, end | 86.5% | 14° | 9% |

The new inputs helped little: about 3 points, with a standard error of about 1.8 points for the difference. Most of the gain came from training longer. The body also lines up with the viewer line without them. `f2` was continued because it was slightly better at both levels tested.

**No third attempt.** The full task works, and the success was still rising slowly at the end, so more iterations would probably help more than another change. The time went to a second seed instead.

**Second seed, runs `f1_seed2` and `f2_seed2`:** the same two stages with the same settings (`SEED=2 bash scripts/train_all.sh f1`, then `f2`). Both seeds start from the same version 1 policy and use the same walking policy, so this does not show how much those two vary.

**Mistake on the way:** four simulators next to a training were too many for the 12 GB of GPU memory. All output of that batch was thrown away and made again, one at a time. The training next to it had no errors in its log and kept its normal speed.
