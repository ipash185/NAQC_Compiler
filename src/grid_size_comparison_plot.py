#!/usr/bin/env python3
"""
Generate comparison plots for DasAtom and Method B across two grid sizes (11x11 and 35x35).
Creates 3 plots: Fidelity, Num Movement Ops, and Elapsed Time.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import argparse
import re


def naturalize_series(s: pd.Series) -> pd.Series:
    """Return a series transformed for natural sorting."""
    return s.astype(str).str.lower().str.replace(
        r'\d+', lambda m: f"{int(m.group()):08d}", regex=True
    )


def load_data(csv_path, label):
    """Load CSV and add a label column."""
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        df['Method'] = label
        return df
    return None


def plot_grid_comparison(data_dict, feature, output_dir):
    """Create a line plot comparing DasAtom and Method B across two grid sizes."""
    plt.figure(figsize=(14, 6))
    
    # Colors and markers for each method/grid combination
    style_map = {
        'DasAtom 11×11': {'color': '#1f77b4', 'marker': 'o', 'linestyle': '-'},
        'DasAtom 35×35': {'color': '#1f77b4', 'marker': 's', 'linestyle': '--'},
        'Method B 11×11': {'color': '#d62728', 'marker': '^', 'linestyle': '-'},
        'Method B 35×35': {'color': '#d62728', 'marker': 'D', 'linestyle': '--'},
    }
    
    # 1. Collect all unique QASM Files across all datasets
    all_qasm_files = set()
    for df in data_dict.values():
        if df is not None and 'QASM File' in df.columns:
            all_qasm_files.update(df['QASM File'].astype(str).tolist())
    
    if not all_qasm_files:
        print(f"No data for {feature}")
        plt.close()
        return
    
    # 2. Sort circuits naturally
    sorted_files = sorted(all_qasm_files, key=lambda x: (
        naturalize_series(pd.Series([x])).iloc[0]
    ))
    
    file_to_idx = {f: i for i, f in enumerate(sorted_files)}
    x_indices = np.arange(len(sorted_files))
    
    # 3. Plot each method/grid combination
    valid_series_count = 0
    for method_label, df in data_dict.items():
        if df is None or feature not in df.columns:
            continue
        
        # Build y_values array aligned with sorted_files
        y_values = [np.nan] * len(sorted_files)
        found_data = False
        
        for _, row in df.iterrows():
            fname = str(row['QASM File'])
            if fname in file_to_idx:
                val = pd.to_numeric(row[feature], errors='coerce')
                if not pd.isna(val):
                    y_values[file_to_idx[fname]] = val
                    found_data = True
        
        if not found_data:
            continue
        
        y = np.array(y_values)
        mask = ~np.isnan(y)
        
        if any(mask):
            valid_series_count += 1
            style = style_map.get(method_label, {'color': 'gray', 'marker': 'o', 'linestyle': '-'})
            plt.plot(x_indices[mask], y[mask], 
                    marker=style['marker'],
                    label=method_label,
                    color=style['color'],
                    linestyle=style['linestyle'],
                    linewidth=1.5,
                    markersize=6,
                    alpha=0.8)
    
    if valid_series_count == 0:
        plt.close()
        return
    
    # 4. Format plot
    plt.xticks(x_indices, sorted_files, rotation=45, ha='right', fontsize=9)
    plt.xlabel('Circuit', fontsize=11)
    plt.ylabel(feature, fontsize=11)
    plt.title(f'Grid Size Comparison: {feature}', fontsize=13, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    # 5. Save
    safe_filename = feature.replace(' ', '_').replace('(', '').replace(')', '')
    output_path = os.path.join(output_dir, f'grid_comparison_{safe_filename}.pdf')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="../../results")
    parser.add_argument("--output-dir", type=str, default="../../plots/grid_comparison")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load data for all method/grid combinations
    data_dict = {}
    
    # DasAtom 11x11
    dasatom_11 = load_data(
        os.path.join(args.results_dir, "qft_ladder_rint2/dasatom_qft_results.csv"),
        "DasAtom 11×11"
    )
    if dasatom_11 is not None:
        data_dict['DasAtom 11×11'] = dasatom_11
        print(f"Loaded DasAtom 11×11: {len(dasatom_11)} circuits")
    
    # DasAtom 35x35
    dasatom_35 = load_data(
        os.path.join(args.results_dir, "qft_35x35_ladder_rint2/dasatom_qft_35x35_results.csv"),
        "DasAtom 35×35"
    )
    if dasatom_35 is not None:
        data_dict['DasAtom 35×35'] = dasatom_35
        print(f"Loaded DasAtom 35×35: {len(dasatom_35)} circuits")
    
    # Method B 11x11
    method_b_11 = load_data(
        os.path.join(args.results_dir, "qft_ladder_rint2/qft_ladder_8_optimized_eviction.csv"),
        "Method B 11×11"
    )
    if method_b_11 is not None:
        data_dict['Method B 11×11'] = method_b_11
        print(f"Loaded Method B 11×11: {len(method_b_11)} circuits")
    
    # Method B 35x35
    method_b_35 = load_data(
        os.path.join(args.results_dir, "qft_35x35_ladder_rint2/qft_35x35_ladder_8_optimized_eviction.csv"),
        "Method B 35×35"
    )
    if method_b_35 is not None:
        data_dict['Method B 35×35'] = method_b_35
        print(f"Loaded Method B 35×35: {len(method_b_35)} circuits")
    
    if not data_dict:
        print("No data found to plot!")
        return
    
    # Generate the 3 plots
    features = [
        'Fidelity (DasAtom Model)',
        'Num Movement Ops',
        'Elapsed Time (s)',
    ]
    
    for feature in features:
        plot_grid_comparison(data_dict, feature, args.output_dir)
    
    print(f"\nAll plots saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
