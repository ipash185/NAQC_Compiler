"""Generate the full V9 visualization bundle for every qft circuit.

Outputs (under analysis_outputs/v9_visualizations/):
  - reports/<circuit>_report.txt   movement analyzer text report
  - trajectories/<circuit>.png     per-qubit trajectories + visit heatmap
  - per_step_distance/<circuit>.png  bar chart of max-dist per shuttle op
  - comparison/<circuit>.png       V8 / V9 / DasAtom side-by-side trajectories
  - summary_metrics.csv            one row per circuit (V8 / V9 / DA metrics)
  - summary_bars.png               aggregate bar charts for the summary
"""

import argparse
import os
import sys
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Local imports
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from movement_analyzer import (
    parse_log,
    analyze,
    report,
    reconstruct_trajectories,
)
from trajectory_viz import plot_log


SRC = HERE.parent  # .venv/src
V9_LOGS = SRC / "instruction_logs/qft_ladder_rint2/9_dynamic_phase3"
V8_LOGS = SRC / "instruction_logs/qft_ladder_rint2/8_optimized_eviction"
DA_LOGS = SRC / "dasatom_instruction_logs_fresh"


def natural_key(name):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def per_step_distance_plot(name, stats, out_path):
    dists = stats["per_step_dists"]
    counts = stats["per_step_count"]
    if not dists:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    xs = np.arange(len(dists))
    ax.bar(xs, dists, color="#3a5fcd", alpha=0.85, label="max dist")
    ax2 = ax.twinx()
    ax2.plot(xs, counts, color="orange", marker=".", linewidth=1.0, label="num moves")
    ax.set_xlabel("shuttle op index")
    ax.set_ylabel("max move distance (cells)")
    ax2.set_ylabel("# qubits moved")
    ax.set_title(
        f"{name} — per-shuttle stats  "
        f"(ops={stats['movement_ops']}, total_dist={stats['total_distance']:.1f})"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def per_qubit_distance_plot(name, stats, out_path):
    pq = sorted(stats["per_qubit_dist"].items(), key=lambda kv: int(kv[0]))
    qs = [f"q{q}" for q, _ in pq]
    dists = [d for _, d in pq]
    moves = [stats["per_qubit_moves"].get(q, 0) for q, _ in pq]
    fig, ax = plt.subplots(figsize=(10, 4))
    xs = np.arange(len(qs))
    ax.bar(xs, dists, color="#3a8b3a", alpha=0.85, label="total distance")
    ax2 = ax.twinx()
    ax2.plot(xs, moves, color="firebrick", marker="o", linewidth=1.2, label="num moves")
    ax.set_xticks(xs)
    ax.set_xticklabels(qs, rotation=0, fontsize=8)
    ax.set_ylabel("total move distance (cells)")
    ax2.set_ylabel("# moves")
    ax.set_title(f"{name} — per-qubit movement breakdown")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def side_by_side_trajectories(circuit_stem, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, (label, log_dir) in zip(
        axes, [("V8", V8_LOGS), ("V9 (new)", V9_LOGS), ("DasAtom", DA_LOGS)]
    ):
        log_path = log_dir / f"{circuit_stem}_instructions.txt"
        if not log_path.exists():
            ax.text(0.5, 0.5, f"missing\n{log_path}", ha="center", va="center")
            ax.set_title(label)
            continue
        steps = parse_log(str(log_path))
        traj = reconstruct_trajectories(steps)
        cmap = plt.colormaps["tab20"]
        for q in sorted(traj.keys()):
            snaps = traj[q]
            cs = [p[1] for _, p in snaps]
            rs = [p[0] for _, p in snaps]
            ax.plot(cs, rs, "-", color=cmap(q % 20), alpha=0.45, linewidth=1.1)
            ax.scatter([cs[0]], [rs[0]], marker="o", s=30, color=cmap(q % 20))
            ax.scatter([cs[-1]], [rs[-1]], marker="x", s=30, color=cmap(q % 20))
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        # Compute summary stats for the title
        s = analyze(steps)
        ax.set_title(
            f"{label} — {circuit_stem}\n"
            f"ops={s['movement_ops']}  dist={s['total_distance']:.0f}  cycles={s['num_gate_cycles']}"
        )
    fig.suptitle(f"Trajectory comparison — {circuit_stem}", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def summary_bars(df, out_path):
    df = df.sort_values("nq")
    nq = df["nq"].values
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, key, ylabel in zip(
        axes,
        ["ops", "dist", "T"],
        ["Movement Ops", "Total Move Distance", "Total_T (us)"],
    ):
        ax.plot(nq, df[f"V8_{key}"], "o-", label="V8", color="firebrick")
        ax.plot(nq, df[f"V9_{key}"], "s-", label="V9 (new)", color="royalblue")
        ax.plot(nq, df[f"DA_{key}"], "^-", label="DasAtom", color="darkgreen")
        ax.set_xlabel("# qubits")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main(out_root):
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "reports").mkdir(exist_ok=True)
    (out_root / "trajectories").mkdir(exist_ok=True)
    (out_root / "per_step_distance").mkdir(exist_ok=True)
    (out_root / "per_qubit_distance").mkdir(exist_ok=True)
    (out_root / "comparison").mkdir(exist_ok=True)

    log_files = sorted(V9_LOGS.glob("*_instructions.txt"), key=lambda p: natural_key(p.name))
    if not log_files:
        print(f"[!] no V9 logs in {V9_LOGS}")
        return

    # Per-circuit artifacts
    for log_path in log_files:
        circuit_stem = log_path.stem.replace("_instructions", "")
        print(f"[*] {circuit_stem}")
        steps = parse_log(str(log_path))
        stats = analyze(steps)

        report(circuit_stem, steps, stats, out_dir=str(out_root / "reports"))
        plot_log(
            str(log_path),
            str(out_root / "trajectories"),
            prefix=None,
        )
        per_step_distance_plot(
            circuit_stem,
            stats,
            str(out_root / "per_step_distance" / f"{circuit_stem}.png"),
        )
        per_qubit_distance_plot(
            circuit_stem,
            stats,
            str(out_root / "per_qubit_distance" / f"{circuit_stem}.png"),
        )
        side_by_side_trajectories(
            circuit_stem,
            str(out_root / "comparison" / f"{circuit_stem}.png"),
        )

    # Summary CSV + bars (pulled from the actual benchmark CSVs)
    res_root = SRC / "results/qft_ladder_rint2"
    v8 = pd.read_csv(res_root / "qft_ladder_8_optimized_eviction.csv")
    v9 = pd.read_csv(res_root / "qft_ladder_9_dynamic_phase3.csv")
    da = pd.read_csv(res_root / "dasatom_qft_results.csv")

    def pick(d, prefix):
        return d[
            [
                "QASM File",
                "Num Movement Ops",
                "Total Move Distance",
                "Total_T (us)",
                "Fidelity (DasAtom Model)",
                "Num Gate Cycles",
            ]
        ].rename(
            columns={
                "Num Movement Ops": f"{prefix}_ops",
                "Total Move Distance": f"{prefix}_dist",
                "Total_T (us)": f"{prefix}_T",
                "Fidelity (DasAtom Model)": f"{prefix}_F",
                "Num Gate Cycles": f"{prefix}_cycles",
            }
        )

    m = pick(v8, "V8").merge(pick(v9, "V9"), on="QASM File").merge(pick(da, "DA"), on="QASM File")
    m["nq"] = m["QASM File"].str.extract(r"(\d+)").astype(int)
    m = m.sort_values("nq").reset_index(drop=True)
    m.to_csv(out_root / "summary_metrics.csv", index=False)
    summary_bars(m, str(out_root / "summary_bars.png"))

    print(f"\n[OK] All V9 visualizations written under {out_root}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out",
        default=str(HERE / "v9_visualizations"),
        help="output root directory",
    )
    args = p.parse_args()
    main(args.out)
