"""Plot per-qubit trajectories for an instruction log.

Outputs a single figure with two panels:
  - left: the actual movement paths (one colored line per qubit)
  - right: a heatmap of cell visit counts (where qubits spend time)

Usage:
  python trajectory_viz.py <log1> [<log2> ...] --out analysis_outputs/viz
"""

import argparse
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from movement_analyzer import parse_log, reconstruct_trajectories


def plot_log(path, out_dir, prefix=None):
    name = os.path.splitext(os.path.basename(path))[0]
    if prefix:
        name = f"{prefix}__{name}"
    steps = parse_log(path)
    traj = reconstruct_trajectories(steps)
    if not traj:
        print(f"  no trajectory in {path}")
        return None

    # Determine grid bounds
    xs = []
    ys = []
    for snaps in traj.values():
        for _, p in snaps:
            xs.append(p[1])
            ys.append(p[0])
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    ax_path, ax_heat = axes

    # Trajectory plot: one line per qubit, colored
    cmap = plt.colormaps["tab20"]
    for q in sorted(traj.keys()):
        snaps = traj[q]
        cs = [p[1] for _, p in snaps]
        rs = [p[0] for _, p in snaps]
        ax_path.plot(
            cs,
            rs,
            "-",
            alpha=0.45,
            color=cmap(q % 20),
            label=f"q{q}" if q < 20 else None,
            linewidth=1.2,
        )
        ax_path.scatter([cs[0]], [rs[0]], marker="o", s=40, color=cmap(q % 20))
        ax_path.scatter([cs[-1]], [rs[-1]], marker="x", s=40, color=cmap(q % 20))
    ax_path.set_title(f"{name} — qubit trajectories\n(o=start, x=end)")
    ax_path.set_xlabel("col")
    ax_path.set_ylabel("row")
    ax_path.invert_yaxis()
    ax_path.set_aspect("equal")
    ax_path.grid(True, alpha=0.3)
    if len(traj) <= 20:
        ax_path.legend(loc="upper right", fontsize=7, ncol=2)

    # Heatmap: visit counts
    R = int(ymax - ymin) + 1
    C = int(xmax - xmin) + 1
    grid = np.zeros((R, C))
    for snaps in traj.values():
        for _, p in snaps:
            r = int(p[0]) - int(ymin)
            c = int(p[1]) - int(xmin)
            if 0 <= r < R and 0 <= c < C:
                grid[r, c] += 1
    im = ax_heat.imshow(grid, cmap="hot", aspect="equal")
    ax_heat.set_title(f"{name} — visit count heatmap")
    plt.colorbar(im, ax=ax_heat, fraction=0.046)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{name}_trajectory.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"  wrote {out_path}")
    return out_path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("logs", nargs="+")
    p.add_argument("--out", default="analysis_outputs/viz")
    args = p.parse_args()
    for log in args.logs:
        plot_log(log, args.out)
