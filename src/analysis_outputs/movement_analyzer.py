"""Movement analyzer for compiler instruction logs.

Parses an instruction log and reports per-qubit and per-step movement
statistics so we can identify excess movement, ping-pong, and eviction
patterns. Usage:

    python movement_analyzer.py <instruction_log_path> [--out <prefix>]
"""

import argparse
import math
import os
import re
from collections import defaultdict


SHUTTLE_RE = re.compile(
    r"SHUTTLE qubit\s+(\d+)\s+from\s+\(([^)]*)\)\s+to\s+\(([^)]*)\)"
)
PLACE_RE = re.compile(
    r"PLACE\s+(?:idle|active)\s+qubit\s+(\d+)\s+at position\s+\(([^)]*)\)"
)
CZ_RE = re.compile(r"CZ\s+q\[(\d+)\],\s*q\[(\d+)\]")
EXEC_HDR = "[EXECUTE"
SHUTTLE_HDR = "[SHUTTLING]"


def _parse_pos(s):
    return tuple(float(x.strip()) for x in s.split(","))


def parse_log(path):
    """Return list of step dicts, in order:
        {kind: 'place'|'shuttle'|'execute', moves: [...], gates: [...], step_idx: i}
    Plus a list of per-qubit trajectory snapshots (positions at each gate cycle).
    """
    with open(path) as f:
        lines = f.read().splitlines()

    steps = []
    cur_step = None
    cur_kind = None  # 'place' (initial), 'shuttle', 'execute'
    pos = {}  # qubit -> current pos (after applying moves so far)

    placement_done = False
    for raw in lines:
        line = raw.strip()
        if line.startswith("[INITIAL PLACEMENT]"):
            cur_step = {"kind": "place", "moves": [], "gates": []}
            cur_kind = "place"
            steps.append(cur_step)
            continue
        if line.startswith(SHUTTLE_HDR):
            cur_step = {"kind": "shuttle", "moves": [], "gates": []}
            cur_kind = "shuttle"
            steps.append(cur_step)
            continue
        if line.startswith(EXEC_HDR):
            cur_step = {"kind": "execute", "moves": [], "gates": []}
            cur_kind = "execute"
            steps.append(cur_step)
            placement_done = True
            continue

        if cur_step is None:
            continue

        m = PLACE_RE.search(line)
        if m and cur_kind == "place":
            q = int(m.group(1))
            p = _parse_pos(m.group(2))
            pos[q] = p
            cur_step["moves"].append((q, None, p))
            continue
        m = SHUTTLE_RE.search(line)
        if m:
            q = int(m.group(1))
            src = _parse_pos(m.group(2))
            dst = _parse_pos(m.group(3))
            cur_step["moves"].append((q, src, dst))
            pos[q] = dst
            continue
        m = CZ_RE.search(line)
        if m and cur_kind == "execute":
            q1, q2 = int(m.group(1)), int(m.group(2))
            cur_step["gates"].append((q1, q2))

    return steps


def euclid(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def reconstruct_trajectories(steps):
    """Return per-qubit list of (cycle_idx_at_execute, position) snapshots.
    Cycle index increments at each EXECUTE step.
    """
    pos = {}
    traj = defaultdict(list)
    cycle = 0
    for step in steps:
        if step["kind"] == "place":
            for q, _, p in step["moves"]:
                pos[q] = p
        elif step["kind"] == "shuttle":
            for q, _, p in step["moves"]:
                pos[q] = p
        elif step["kind"] == "execute":
            cycle += 1
            for q, p in pos.items():
                traj[q].append((cycle, p))
    return traj


def analyze(steps):
    per_qubit_dist = defaultdict(float)
    per_qubit_moves = defaultdict(int)
    per_step_dists = []  # max dist per shuttle step
    per_step_count = []  # num qubits moved per shuttle step
    long_moves = []  # (step_idx, q, src, dst, dist)
    pingpong = []  # qubit moves to A then back close to where it was
    last_move_dst = {}
    last_move_src = {}
    movement_ops = 0
    total_moves = 0
    total_distance = 0.0
    num_gate_cycles = 0
    num_shuttle_steps = 0  # all shuttle steps including empty ones

    # for ping-pong: window over recent moves
    move_history = defaultdict(list)  # q -> list[(step_idx, src, dst)]

    step_idx = -1
    for step in steps:
        step_idx += 1
        if step["kind"] == "shuttle":
            num_shuttle_steps += 1
            if step["moves"]:
                movement_ops += 1
                step_max_d = 0.0
                for q, src, dst in step["moves"]:
                    if src is None:
                        continue
                    d = euclid(src, dst)
                    per_qubit_dist[q] += d
                    per_qubit_moves[q] += 1
                    total_distance += d
                    total_moves += 1
                    step_max_d = max(step_max_d, d)
                    if d >= 3.0:
                        long_moves.append((step_idx, q, src, dst, d))
                    move_history[q].append((step_idx, src, dst))
                    # ping-pong detection
                    h = move_history[q]
                    if len(h) >= 2:
                        # if we move back close to a previous source within 3 steps
                        prev_step, prev_src, prev_dst = h[-2]
                        if euclid(dst, prev_src) <= 1.5 and (
                            step_idx - prev_step <= 4
                        ):
                            pingpong.append(
                                (step_idx, q, prev_src, prev_dst, dst)
                            )
                per_step_dists.append(step_max_d)
                per_step_count.append(len(step["moves"]))
        elif step["kind"] == "execute":
            num_gate_cycles += 1

    return {
        "per_qubit_dist": dict(per_qubit_dist),
        "per_qubit_moves": dict(per_qubit_moves),
        "per_step_dists": per_step_dists,
        "per_step_count": per_step_count,
        "long_moves": long_moves,
        "pingpong": pingpong,
        "movement_ops": movement_ops,
        "total_moves": total_moves,
        "total_distance": total_distance,
        "num_gate_cycles": num_gate_cycles,
        "num_shuttle_steps": num_shuttle_steps,
    }


def report(name, steps, stats, out_dir=None):
    lines = []
    lines.append(f"=== Movement Report: {name} ===")
    lines.append(f"  num_gate_cycles      : {stats['num_gate_cycles']}")
    lines.append(f"  num_shuttle_steps    : {stats['num_shuttle_steps']}")
    lines.append(f"  movement_ops         : {stats['movement_ops']}")
    lines.append(f"  total_moves          : {stats['total_moves']}")
    lines.append(f"  total_distance       : {stats['total_distance']:.2f}")
    if stats['per_step_dists']:
        avg_d = sum(stats['per_step_dists']) / len(stats['per_step_dists'])
        lines.append(f"  avg max-dist per op  : {avg_d:.2f}")
        lines.append(f"  max  step max-dist   : {max(stats['per_step_dists']):.2f}")
    if stats['per_step_count']:
        avg_n = sum(stats['per_step_count']) / len(stats['per_step_count'])
        lines.append(f"  avg moves per op     : {avg_n:.2f}")
        lines.append(f"  max moves per op     : {max(stats['per_step_count'])}")

    lines.append("")
    lines.append("--- Per-qubit movement (sorted by total dist) ---")
    pq = sorted(stats['per_qubit_dist'].items(), key=lambda kv: -kv[1])
    for q, d in pq:
        n = stats['per_qubit_moves'][q]
        lines.append(f"  q{q:>3}: dist={d:7.2f}  moves={n:3d}  avg={d/max(n,1):5.2f}")

    lines.append("")
    lines.append(f"--- Long single moves (>=3.0 cells)  count={len(stats['long_moves'])} ---")
    for step_idx, q, src, dst, d in stats['long_moves'][:30]:
        lines.append(
            f"  step {step_idx:4d}: q{q:>3}  ({src[0]:.0f},{src[1]:.0f}) -> "
            f"({dst[0]:.0f},{dst[1]:.0f})  d={d:.2f}"
        )
    if len(stats['long_moves']) > 30:
        lines.append(f"  ... +{len(stats['long_moves'])-30} more")

    lines.append("")
    lines.append(f"--- Ping-pong patterns (return near prev src within 4 steps)  count={len(stats['pingpong'])} ---")
    for step_idx, q, prev_src, prev_dst, dst in stats['pingpong'][:20]:
        lines.append(
            f"  step {step_idx:4d}: q{q:>3}  prev ({prev_src[0]:.0f},{prev_src[1]:.0f}) -> "
            f"({prev_dst[0]:.0f},{prev_dst[1]:.0f})  now -> ({dst[0]:.0f},{dst[1]:.0f})"
        )
    if len(stats['pingpong']) > 20:
        lines.append(f"  ... +{len(stats['pingpong'])-20} more")

    text = "\n".join(lines)
    print(text)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"{name}_report.txt"), "w") as f:
            f.write(text + "\n")
    return text


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("log")
    p.add_argument("--out", default="analysis_outputs")
    args = p.parse_args()
    name = os.path.splitext(os.path.basename(args.log))[0]
    steps = parse_log(args.log)
    stats = analyze(steps)
    report(name, steps, stats, out_dir=args.out)
