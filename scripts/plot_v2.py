"""Version 2 charts: success against training iteration (both seeds), and success against difficulty (all agents)."""
import glob, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as EA
INK, MUTE, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#d9601a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE})
load = lambda pat: [r for f in sorted(glob.glob(f"results/v2/{pat}")) for r in json.load(open(f))]  # noqa: E731


def style(ax):
    ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True); ax.tick_params(length=0)
    for k, v in ax.spines.items(): v.set_visible(k == "bottom"); v.set_color("#bbbbbb")


levels = load("final_levels_*.json"); OFF = {"f1": 0, "f2": 700, "c3": 1600}; END = 2200      # iteration at which each stage starts
base = {r["agent"]: r["success"] for r in levels if r["d"] == 1.0}
# 1. against the training iteration
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.6), sharex=True, height_ratios=[3, 2]); fig.patch.set_facecolor("white")
for name, tag, col, mk in (("seed 1", "", BLUE, "o"), ("seed 2", "_seed2", ORANGE, "s")):
    ck = sorted((r["iteration"] + OFF[r["run"][:2]], r["success"]) for r in load(f"ck{tag}_[fc]*.json"))
    if not ck: continue
    a1.plot(*zip(*[(x, 100 * y) for x, y in ck]), "-", marker=mk, color=col, lw=2, ms=6.5, mec="white", mew=1.3, clip_on=False, zorder=3, label=name)
    xs, ys = [], []
    for stage, off, end in (("f1", 0, 700), ("f2", 700, 1600), ("c3", 1600, END)):
        e = EA(glob.glob(f"logs/rsl_rl/stealth_go2_v2/*_{stage}{tag}")[0], size_guidance={"scalars": 0}); e.Reload()
        for x in e.Scalars("Curriculum/difficulty/level"):
            if x.step + off < end: xs.append(x.step + off); ys.append(x.value)
    a2.plot(xs, ys, color=col, lw=2, label=name)
a1.axhline(100 * base["steer"], color=MUTE, lw=2, ls=(0, (4, 3)), zorder=2)
a1.text(END, 4, "baselines: around boxes %.1f%%, straight %.1f%%, random %.1f%%" % tuple(100 * base[k] for k in ("steer", "straight", "random")), ha="right")
a1.set_title("Success on the full version 2 task, 512 test episodes per point", loc="left", fontsize=12, pad=10)
a1.set_ylim(0, 100); a1.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)]); a1.legend(frameon=False, loc="center right")
a2.set_title("Level the curriculum had reached during training", loc="left", fontsize=12, pad=10); a2.set_ylim(0, 3); a2.set_yticks([0, 1, 2, 3])
for y, t in ((1, "1: full version 1 task, whole body counts"), (2, "2: full version 2 task, small boxes")):
    a2.axhline(y, color=MUTE, lw=1.2, ls=(0, (4, 3)), zorder=1); a2.text(END, y - 0.06, t, ha="right", va="top")
a2.set_xlabel("Training iteration (4,096 robots × 32 steps each)")
for ax in (a1, a2):
    style(ax); ax.set_xlim(0, END + 10); [ax.axvline(OFF[k], color="#bbbbbb", lw=1, zorder=1) for k in ("f2", "c3")]
a2.text(712, 0.1, "hiding-pose inputs added", color=MUTE, fontsize=10); a2.text(1612, 0.1, "trained longer", color=MUTE, fontsize=10)
fig.tight_layout(h_pad=2); fig.savefig("results/v2/success_vs_iteration.png", dpi=130)

# 2. against the difficulty
fig, ax = plt.subplots(figsize=(9, 4.4)); fig.patch.set_facecolor("white"); ds = sorted({r["d"] for r in levels}); xs = range(len(ds))
for ag, lab, col, mk, ls in (("v2", "version 2 policy, seed 1", BLUE, "o", "-"), ("v2_seed2", "version 2 policy, seed 2", "#7fb2ec", "s", "-"), ("v1", "version 1 policy", ORANGE, "^", "-"),
                             ("steer", "walks around boxes", MUTE, "D", "--"), ("straight", "walks straight", "#a5a5a5", "v", ":")):
    y = [next((100 * r["success"] for r in levels if r["agent"] == ag and r["d"] == d), None) for d in ds]
    if None not in y: ax.plot(xs, y, ls=ls, marker=mk, color=col, lw=2, ms=7, mec="white", mew=1.3, label=lab, clip_on=False, zorder=3)
for x, d in zip(xs, ds): ax.text(x, 100 * next(r["success"] for r in levels if r["agent"] == "v2" and r["d"] == d) + 4.5, "%.0f%%" % (100 * next(r["success"] for r in levels if r["agent"] == "v2" and r["d"] == d)), ha="center")
txt = {0.0: "10 boxes\n4.5–6.5 m", 0.5: "8 boxes\n7.3–9.3 m"}
ax.set_xticks(list(xs), ["%g°/s\n%s" % (round(next(r["sweep_deg_s"] for r in levels if r["d"] == d), 1), txt.get(d, "6 boxes\n10–12 m")) for d in ds])
ax.get_xticklabels()[ds.index(1.0)].set(color=INK, fontweight="bold")
ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)]); style(ax); ax.legend(frameon=False, loc="center", fontsize=10, bbox_to_anchor=(0.46, 0.33))
ax.set_title("Success with small boxes and the whole body visible, 1,024 episodes per point (bold: full task)", loc="left", fontsize=12, pad=12)
ax.set_xlabel("Sweep speed, number of boxes, start distance"); fig.tight_layout(); fig.savefig("results/v2/success_vs_difficulty.png", dpi=130)
