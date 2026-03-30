# rint_comparison_plot.py

import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import argparse
from typing import Dict, List, Tuple

# Features to plot
FEATURES_TO_PLOT = [
    'Num CZ Gates',
    'Circuit Depth',
    'Fidelity (DasAtom Model)', 
    'Fidelity (Realistic)',
    'Movement Fidelity',
    'Num Movement Ops',
    'Num Transferred Qubits',
    'Num Moves',
    'Total Move Distance',
    'Num Partitions',
    'Num Gate Cycles',
    'Elapsed Time (s)',
    'Total_T (us)',
    'Idle Time (us)'
]

def naturalize_series(s: pd.Series) -> pd.Series:
    """Return a series transformed for natural sorting (qft1, qft2, qft10)."""
    return s.astype(str).str.lower().str.replace(
        r'\d+', lambda m: f"{int(m.group()):08d}", regex=True
    )

def load_variant_comparisons(dataset: str, r_ints: List[int]) -> Dict[str, pd.DataFrame]:
    """
    Loads data for both r_int values and pairs them by variant.
    Returns:
        {
            "VariantName": pd.DataFrame (containing r_int=1 and r_int=2 data side by side or stacked)
        }
    """
    
    # Store aggregated data per variant
    # variant -> [df_r1, df_r2, ...]
    variant_data = {}

    for r in r_ints:
        result_dir = os.path.join("results", f"{dataset}_ladder_rint{r}")
        if not os.path.exists(result_dir):
            print(f"Warning: Results directory not found: {result_dir}")
            continue
        
        # Find all CSVs in this folder
        search_pattern = os.path.join(result_dir, f"{dataset}_ladder_*.csv")
        csv_files = glob.glob(search_pattern)
        
        for fp in csv_files:
            variant_name = os.path.basename(fp).replace(f"{dataset}_ladder_", "").replace(".csv", "")
            
            try:
                df = pd.read_csv(fp)
                if df.empty:
                    continue
                
                # Tag it
                df['r_int'] = r
                
                if variant_name not in variant_data:
                    variant_data[variant_name] = []
                variant_data[variant_name].append(df)
            except Exception as e:
                print(f"Error loading {fp}: {e}")

    # Combine lists into singular DataFrames per variant (so we have all r_int data for that variant)
    combined_variant_data = {}
    for v, dfs in variant_data.items():
        if not dfs:
            continue
        combined_df = pd.concat(dfs, ignore_index=True)
        combined_variant_data[v] = combined_df
        
    return combined_variant_data

def plot_rint_comparison(dataset: str, variant_data: Dict[str, pd.DataFrame], output_dir: str):
    """
    Generates side-by-side bar charts for each feature and each variant.
    Comparing r_int=1 vs r_int=2 AVERAGE (or total) across all circuits,
    OR plotting per-circuit if there aren't too many.
    
    Given the typical use case, we'll plot Aggregate Average metrics to give a clear high-level comparison.
    """
    
    os.makedirs(output_dir, exist_ok=True)
    
    # We want to compare r_int=1 vs r_int=2 for EACH variant.
    # Grouped Bar Chart:
    # X-Axis: Variants
    # Y-Axis: Metric Value
    # Hue: r_int
    
    # First, let's aggregate the data into one master summary DataFrame
    summary_rows = []
    
    for variant, df in variant_data.items():
        # Group by r_int and calculate mean of metrics
        # (ignoring non-numeric columns like 'QASM File')
        # We assume the circuits are the same for both runs, so mean is a fair comparison
        means = df.groupby('r_int')[FEATURES_TO_PLOT].mean().reset_index()
        
        for _, row in means.iterrows():
            r_val = row['r_int']
            for feat in FEATURES_TO_PLOT:
                if feat in row:
                    summary_rows.append({
                        'Variant': variant,
                        'r_int': f"r_int={int(r_val)}",
                        'Feature': feat,
                        'Value': row[feat]
                    })

    summary_df = pd.DataFrame(summary_rows)
    
    if summary_df.empty:
        print("No data found to plot.")
        return

    # Generate one plot per feature
    for feature in FEATURES_TO_PLOT:
        feat_df = summary_df[summary_df['Feature'] == feature]
        
        if feat_df.empty:
            continue
            
        # Pivot for plotting: Index=Variant, Columns=r_int, Values=Value
        pivot_df = feat_df.pivot(index='Variant', columns='r_int', values='Value')
        
        # Plot
        ax = pivot_df.plot(kind='bar', figsize=(14, 7), width=0.8)
        
        plt.title(f"{dataset.upper()} - {feature} (Average across circuits)", fontsize=14, fontweight='bold')
        plt.ylabel(feature, fontsize=12)
        plt.xlabel("Variant", fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.legend(title="Interaction Radius")
        plt.tight_layout()
        
        # Save
        safe_filename = feature.replace(' ', '_').replace('(', '').replace(')', '')
        out_path = os.path.join(output_dir, f"{dataset}_rint_comparison_{safe_filename}.png")
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Saved: {out_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="qft", help="Dataset name used in benchmark_runner")
    args = parser.parse_args()
    
    print(f"Loading data for dataset: {args.dataset}")
    
    # Load data for r_int=1, 3, 5
    data_map = load_variant_comparisons(args.dataset, [1, 3, 5])
    
    if not data_map:
        print("No data found. Make sure you have run the benchmark_runner.py first.")
        return

    out_dir = os.path.join("plots", f"{args.dataset}_rint_comparison")
    print(f"Generating plots in: {out_dir}")
    
    plot_rint_comparison(args.dataset, data_map, out_dir)
    print("Done.")

if __name__ == "__main__":
    main()
