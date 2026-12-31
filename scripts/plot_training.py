"""Success rate vs training iteration: saved checkpoints tested on the full task, and the curriculum difficulty during training."""
import glob, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as EA
INK, MUTE, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
ck = sorted((r for f in "abc" for r in json.load(open(f"results/v1/ck_{f}.json"))), key=lambda r: r["iteration"])
base = {n: next(r["success"] for r in json.load(open(f"results/v1/final_{n}.json")) if r["d"] == 1.0) for n in ("straight", "random")}
runs = [("s1", 0, 1050), ("s2", 1050, 1450), ("s3", 1450, 2450)]; dx, dy = [], []
for n, a, b in runs:
    e = EA(glob.glob(f"logs/rsl_rl/stealth_go2/*_{n}")[0], size_guidance={"scalars": 0}); e.Reload()
    for x in e.Scalars("Curriculum/difficulty/difficulty"):
        if a <= x.step < b: dx.append(x.step); dy.append(x.value)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE})
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.6), sharex=True, height_ratios=[3, 2]); fig.patch.set_facecolor("white")
a1.plot([r["iteration"] for r in ck], [100 * r["success"] for r in ck], "-o", color=BLUE, lw=2, ms=7, mec="white", mew=1.5, clip_on=False, zorder=3)
a1.set_title("Success on the full task (difficulty 1.0), 512 test episodes per point", loc="left", fontsize=12, pad=10)
a1.annotate("trained policy %.0f%%" % (100 * ck[-1]["success"]), (ck[-1]["iteration"], 100 * ck[-1]["success"]), xytext=(0, -20), textcoords="offset points", ha="right")
a1.axhline(100 * base["straight"], color=MUTE, lw=2, ls=(0, (4, 3)), zorder=2)
a1.text(2450, 4, "baselines: straight %.1f%%, random %.1f%%" % (100 * base["straight"], 100 * base["random"]), ha="right")
a1.set_ylim(0, 100); a1.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
a2.plot(dx, dy, color=BLUE, lw=2); a2.set_ylim(0, 2.1); a2.set_yticks([0, 0.5, 1, 1.5, 2])
a2.set_title("Difficulty the curriculum had reached during training", loc="left", fontsize=12, pad=10)
a2.axhline(1, color=MUTE, lw=1.2, ls=(0, (4, 3))); a2.text(2450, 0.86, "full task: 30°/s sweep, 6 boxes, 10–12 m start", ha="right", va="top")
a2.annotate("%.2f (%.1f°/s sweep)" % (dy[-1], 30 + 30 * (dy[-1] - 1)), (dx[-1], dy[-1]), xytext=(0, -17), textcoords="offset points", ha="right")
a2.set_xlabel("Training iteration (4,096 robots × 32 steps each)")
for ax in (a1, a2):
    ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True); ax.set_xlim(0, 2460)
    for k, v in ax.spines.items(): v.set_visible(k == "bottom"); v.set_color("#bbbbbb")
    ax.tick_params(length=0)
    for n, a, b in runs[1:]: ax.axvline(a, color="#bbbbbb", lw=1, zorder=1)
for n, a, b in runs: a2.text(a + (150 if a == 0 else 15), 0.08, "run " + n, color=MUTE, fontsize=10)
fig.tight_layout(h_pad=2); fig.savefig("results/v1/success_vs_iteration.png", dpi=130)
