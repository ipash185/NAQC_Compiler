#!/usr/bin/env python3
"""
Plot comparison for paper benchmarks: Enola vs DasAtom vs Method A vs Method B
Uses data from the paper table for Enola, and runs DasAtom/Methods A&B on available circuits.
Plotting style similar to final_plot.py with line plots and markers.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import argparse
import re

# Features to plot based on available paper data (only Enola's metrics)
PAPER_FEATURES = [
    'Fidelity (DasAtom Model)',
    'Num Movement Ops',
    'Elapsed Time (s)',
]

def normalize_circuit_name(name):
    """Normalize circuit name by removing .qasm extension and extracting base name."""
    name = str(name)
    # Remove .qasm extension
    if name.endswith('.qasm'):
        name = name[:-5]
    # Extract base name before any numbers (e.g., "4mod5-v1_22" -> "4mod5-v1")
    # Keep the name as-is for most cases, just removing numeric suffixes after underscore
    parts = name.split('_')
    if len(parts) > 1 and parts[-1].isdigit():
        # Check if this is a meaningful suffix (like qft_16) or just a count (like 4mod5-v1_22)
        # If the base part has a hyphen, likely it's a count suffix
        if '-' in parts[0] or any(c in parts[0] for c in ['mod', 'alu', 'adr', 'hwb', 'squar', 'sf_', 'rd', 'pm', 'radd', 'cm', 'con', 'cycle', 'dc', 'decod', 'misex', 'sym', 'wim', 'square', 'gt']):
            return parts[0]  # Return without the numeric suffix
    return name

def naturalize_series(s: pd.Series) -> pd.Series:
    """Return a series transformed for natural sorting (qft1, qft2, qft10)."""
    return s.astype(str).str.lower().str.replace(
        r'\d+', lambda m: f"{int(m.group()):08d}", regex=True
    )

def load_method_data(csv_dir, method_name):
    """Load data for a specific method (Enola, DasAtom, Method A, Method B)"""
    csv_path = os.path.join(csv_dir, f"{method_name}_results.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        return df
    return None

def plot_feature_comparison(data_dict, feature, output_dir, enola_circuits=None):
    """Create a line plot comparing all methods for a specific feature (similar to final_plot.py)
    
    Args:
        data_dict: Dictionary of method name -> DataFrame
        feature: Feature name to plot
        output_dir: Directory to save plots
        enola_circuits: Optional set of circuits to filter by (typically Enola's circuits)
    """
    plt.figure(figsize=(14, 6))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    markers = ['o', 's', '^', 'D']
    
    # 1. Collect unique QASM Files, filtered by Enola circuits if provided
    all_qasm_files = set()
    circuit_name_map = {}  # Map normalized name to original name
    
    for df in data_dict.values():
        if df is not None and 'QASM File' in df.columns:
            circuits = set(df['QASM File'].astype(str).tolist())
            # Filter to only include circuits in Enola dataset if provided
            if enola_circuits is not None:
                # Normalize and filter
                circuits = {c for c in circuits if normalize_circuit_name(c) in enola_circuits}
            
            # Build mapping of normalized names to original names
            for c in circuits:
                normalized = normalize_circuit_name(c)
                if normalized not in circuit_name_map:
                    circuit_name_map[normalized] = c
            
            all_qasm_files.update(circuits)
    
    if not all_qasm_files:
        print(f"No data for {feature}")
        plt.close()
        return
    
    # 2. Use normalized names for display and grouping
    normalized_files = sorted(set(normalize_circuit_name(f) for f in all_qasm_files), key=lambda x: (
        naturalize_series(pd.Series([x])).iloc[0]
    ))
    
    file_to_idx = {normalize_circuit_name(f): i for i, f in enumerate(normalized_files)}
    x_indices = np.arange(len(normalized_files))
    
    # 3. Plot each method as a line
    valid_series_count = 0
    for idx, (method_name, df) in enumerate(data_dict.items()):
        if df is None or feature not in df.columns:
            continue
        
        # Build y_values array aligned with normalized_files
        y_values = [np.nan] * len(normalized_files)
        found_data = False
        
        for _, row in df.iterrows():
            fname = str(row['QASM File'])
            normalized_fname = normalize_circuit_name(fname)
            if normalized_fname in file_to_idx:
                val = pd.to_numeric(row[feature], errors='coerce')
                if not pd.isna(val):
                    y_values[file_to_idx[normalized_fname]] = val
                    found_data = True
        
        if not found_data:
            continue
        
        y = np.array(y_values)
        mask = ~np.isnan(y)
        
        if any(mask):
            valid_series_count += 1
            plt.plot(x_indices[mask], y[mask], 
                    marker=markers[idx % len(markers)],
                    label=method_name, 
                    color=colors[idx % len(colors)],
                    linewidth=1.5, 
                    markersize=6, 
                    alpha=0.8)
    
    if valid_series_count == 0:
        plt.close()
        return
    
    # 4. Format plot with normalized names
    plt.xticks(x_indices, normalized_files, rotation=45, ha='right', fontsize=9)
    plt.xlabel('Circuit', fontsize=11)
    plt.ylabel(feature, fontsize=11)
    plt.title(f'Paper Benchmarks: {feature}', fontsize=13, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    # 5. Save
    safe_filename = feature.replace(' ', '_').replace('(', '').replace(')', '')
    output_path = os.path.join(output_dir, f'paper_comparison_{safe_filename}.pdf')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_path}')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-dir", type=str, default="results/qft_ladder_rint2")
    parser.add_argument("--output-dir", type=str, default="plots/paper_comparison")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load all available data
    data_dict = {}
    
    # Load Enola paper data
    enola_df = load_method_data(args.csv_dir, "enola_paper")
    enola_circuits = None
    if enola_df is not None:
        data_dict['Enola'] = enola_df
        # Normalize circuit names for matching
        enola_circuits = set(normalize_circuit_name(c) for c in enola_df['QASM File'].astype(str).tolist())
        print(f"Loaded Enola paper data: {len(enola_df)} circuits")
        print(f"Enola normalized circuit names: {sorted(list(enola_circuits))[:5]}...")  # Debug
    
    # Load DasAtom data if available
    dasatom_df = load_method_data(args.csv_dir, "dasatom_paper")
    if dasatom_df is not None:
        data_dict['DasAtom'] = dasatom_df
        print(f"Loaded DasAtom data: {len(dasatom_df)} circuits")
    
    # Load Method A/B data if available
    method_a_df = load_method_data(args.csv_dir, "method_a_paper")
    if method_a_df is not None:
        data_dict['Method A'] = method_a_df
        print(f"Loaded Method A data: {len(method_a_df)} circuits")
    
    method_b_df = load_method_data(args.csv_dir, "method_b_paper")
    if method_b_df is not None:
        data_dict['Method B'] = method_b_df
        print(f"Loaded Method B data: {len(method_b_df)} circuits")
    
    if not data_dict:
        print("No data found to plot!")
        return
    
    # Generate line plots for each feature (similar to final_plot.py)
    # Only plot circuits that exist in Enola dataset
    for feature in PAPER_FEATURES:
        plot_feature_comparison(data_dict, feature, args.output_dir, enola_circuits=enola_circuits)
    
    print(f"\nAll plots saved to: {args.output_dir}")

if __name__ == "__main__":
    main()
