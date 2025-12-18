import argparse
import glob
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

LADDER_ORDER = [
    "1_all_random",
    "2_greedy_nearest_idle_parking",
    "3_hungarian",
    "4_CoM_subset",
    "5_rft_idle_parking",
    "6_dynamic_slot_0q_move",
    "7_dynamic_slot_01q_move",
    "8_optimized_eviction",
    # "9_rft_hungarian_bias",
]

FEATURES_TO_PLOT = [
    "Num CZ Gates",
    "Circuit Depth",
    "Fidelity (DasAtom Model)",
    "Fidelity (Realistic)",
    "Movement Fidelity",
    "Num Movement Ops",
    "Num Transferred Qubits",
    "Num Moves",
    "Total Move Distance",
    "Num Partitions",
    "Num Gate Cycles",
    "Elapsed Time (s)",
    "Total_T (us)",
    "Idle Time (us)",
]


def naturalize_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().str.replace(
        r"\d+", lambda m: f"{int(m.group()):08d}", regex=True
    )


def load_ladder_csvs(dataset: str, csv_dir: str) -> Dict[str, pd.DataFrame]:
    pattern = os.path.join(csv_dir, f"{dataset}_ladder_*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No ladder CSVs found matching: {pattern}")

    out: Dict[str, pd.DataFrame] = {}
    for fp in files:
        base = os.path.basename(fp)
        # {dataset}_ladder_{variant}.csv
        variant = base[len(f"{dataset}_ladder_") : -len(".csv")]
        df = pd.read_csv(fp)
        out[variant] = df
    return out


def ensure_ladder_order(data: Dict[str, pd.DataFrame]) -> List[Tuple[str, pd.DataFrame]]:
    present = set(data.keys())
    ordered = [(v, data[v]) for v in LADDER_ORDER if v in present]
    missing = [v for v in LADDER_ORDER if v not in present]
    extras = [v for v in data.keys() if v not in set(LADDER_ORDER)]
    if missing:
        print("Warning: missing variants:", ", ".join(missing))
    if extras:
        print("Warning: extra variants (will be appended):", ", ".join(extras))
        ordered.extend([(v, data[v]) for v in sorted(extras)])
    return ordered


def coerce_numeric(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce")


def plot_boxplots_by_variant(
    ordered: List[Tuple[str, pd.DataFrame]],
    feature: str,
    dataset: str,
    out_dir: str,
):
    labels = []
    values = []

    for variant, df in ordered:
        if feature not in df.columns:
            continue
        y = coerce_numeric(df, feature).dropna().to_numpy()
        if y.size == 0:
            continue
        labels.append(variant)
        values.append(y)

    if not values:
        return

    plt.figure(figsize=(max(10, len(labels) * 1.2), 6))
    plt.boxplot(values, labels=labels, showmeans=True)
    plt.xticks(rotation=30, ha="right")
    plt.title(f"{dataset}: {feature} (by ladder variant)")
    plt.ylabel(feature)
    plt.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()

    safe = feature.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
    out_path = os.path.join(out_dir, f"{dataset}_ladder_box_{safe}.pdf")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_mean_line_by_variant(
    ordered: List[Tuple[str, pd.DataFrame]],
    feature: str,
    dataset: str,
    out_dir: str,
):
    labels = []
    means = []

    for variant, df in ordered:
        if feature not in df.columns:
            continue
        y = coerce_numeric(df, feature)
        y = y.dropna()
        if y.empty:
            continue
        labels.append(variant)
        means.append(float(y.mean()))
        print(f"Mean {feature} for {variant}: {means[-1]:.4f}")

    if not means:
        return

    plt.figure(figsize=(max(10, len(labels) * 1.2), 4))
    x = np.arange(len(labels))
    plt.plot(x, means, marker="o", linewidth=2)
    plt.xticks(x, labels, rotation=30, ha="right")
    plt.title(f"{dataset}: mean {feature} (ladder)")
    plt.ylabel(f"Mean {feature}")
    plt.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()

    safe = feature.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
    out_path = os.path.join(out_dir, f"{dataset}_ladder_mean_{safe}.pdf")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, help="e.g. qft or tetris")
    parser.add_argument("--csv-dir", type=str, default="results/qft_ladder")
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join("plots", f"{args.dataset}_ladder")
    os.makedirs(out_dir, exist_ok=True)

    data = load_ladder_csvs(args.dataset, args.csv_dir)
    ordered = ensure_ladder_order(data)

    # Consistent ordering of circuits inside each CSV (not required for box/mean plots, but keeps sanity)
    for _, df in ordered:
        if "QASM File" in df.columns:
            df.sort_values("QASM File", key=naturalize_series, inplace=True)

    for feature in FEATURES_TO_PLOT:
        plot_boxplots_by_variant(ordered, feature, args.dataset, out_dir)
        plot_mean_line_by_variant(ordered, feature, args.dataset, out_dir)

    print(f"Saved ladder plots to: {out_dir}")


if __name__ == "__main__":
    main()
