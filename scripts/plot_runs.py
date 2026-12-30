"""Top-down pictures (and optionally an animation) of recorded stealth episodes. plot_runs.py REC.pt OUT.png [--gif OUT.gif --env K]"""
import argparse, math
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, torch
from matplotlib.patches import Rectangle, Wedge
p = argparse.ArgumentParser(); p.add_argument("rec"); p.add_argument("png"); p.add_argument("--gif"); p.add_argument("--env", type=int)
p.add_argument("--level", type=int, default=0); a = p.parse_args()
R = torch.load(a.rec); T = R["traj"].numpy(); C, H, A = (R[k].numpy() for k in ("centers", "halfs", "active"))
out = {k: v.numpy() for k, v in R["outcome"].items()}

def scene(ax, e):
    for b in range(C.shape[1]):
        if A[e, b]:
            ax.add_patch(Rectangle(C[e, b] - H[e, b], *(2 * H[e, b]), color="#8c6239", zorder=2))
    ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, ls="--", color="#2a7d4f", zorder=3)); ax.plot(0, 0, "o", color="#c0392b", ms=7, zorder=4)
    ax.set_xlim(-1, 13.5); ax.set_ylim(-5.5, 5.5); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])

base = a.level * 64
fig, axs = plt.subplots(3, 4, figsize=(16, 9.6))
for ax, e in zip(axs.flat, range(base, base + 12)):
    n = int(T[:, e, 4].sum()); xy = T[:n, e, :2]
    scene(ax, e); ax.plot(xy[:, 0], xy[:, 1], color="#333", lw=0.8, zorder=3)
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=np.arange(n) * 0.2, s=9, cmap="viridis", zorder=4)
    name = next((k for k in out if out[k][e]), "running")
    ax.set_title(f"{name}, {n * 0.2:.0f} s", fontsize=10, color="#2a7d4f" if name == "success" else "#c0392b")
fig.colorbar(sc, ax=axs, shrink=0.6, label="time [s] (scale of the last panel)")
fig.suptitle(f"Difficulty {R['d'][a.level]}: robot path (dots every 0.2 s), viewer in red, boxes in brown"); fig.savefig(a.png, dpi=80); print("saved", a.png)
if a.gif:
    from matplotlib.animation import FuncAnimation, PillowWriter
    e = a.env if a.env is not None else next(i for i in range(base, base + 64) if out["success"][i])
    n = int(T[:, e, 4].sum()); fig, ax = plt.subplots(figsize=(8, 6.2)); scene(ax, e)
    w = Wedge((0, 0), 12, 0, 1, color="#f1c40f", alpha=0.3, zorder=1); ax.add_patch(w)
    ln, = ax.plot([], [], color="#333", lw=1, zorder=5); bd, = ax.plot([], [], color="#1f4e9c", lw=6, solid_capstyle="round", zorder=6); tt = ax.set_title("")
    def f(i):
        x, y, yaw, gz, _ = T[i, e]; dg = math.degrees(gz); w.set_theta1(dg - 45); w.set_theta2(dg + 45)
        ln.set_data(T[:i + 1, e, 0], T[:i + 1, e, 1]); dx, dy = 0.3 * math.cos(yaw), 0.3 * math.sin(yaw)
        bd.set_data([x - dx, x + dx], [y - dy, y + dy]); tt.set_text(f"difficulty {R['d'][a.level]}, t = {i * 0.2:.1f} s")
    FuncAnimation(fig, f, frames=n).save(a.gif, writer=PillowWriter(fps=10)); print("saved", a.gif)
