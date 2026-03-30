#!/usr/bin/env python3
"""
Generate comparison plots for DasAtom and Method B across 11x11 and 35x35 grid sizes.
Creates 3 plots: Compilation Time, Fidelity, and Num Movement Ops.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import re


def naturalize_key(s):
    """Natural sorting for circuit names like qft_5, qft_10, qft_20."""
    return [int(text) if text.isdigit() else text.lower() 
            for text in re.split(r'(\d+)', str(s))]


def load_and_filter_data(csv_path, grid_label):
    """Load CSV and add grid size label."""
    if not os.path.exists(csv_path):
        print(f"Warning: {csv_path} not found")
        return None
    
    df = pd.read_csv(csv_path)
    df['Grid'] = grid_label
    return df


def plot_comparison(data_dict, metric, ylabel, output_path):
    """
    Create a comparison plot for a specific metric.
    
    Args:
        data_dict: Dictionary with keys like ('DasAtom', '11x11') -> DataFrame
        metric: Column name to plot (e.g., 'Elapsed Time (s)')
        ylabel: Label for y-axis
        output_path: Where to save the plot
    """
    plt.figure(figsize=(14, 6))
    
    # Colors and markers for each combination
    styles = {
        ('DasAtom', '11x11'): {'color': '#1f77b4', 'marker': 'o', 'label': 'DasAtom 11×11'},
        ('DasAtom', '35x35'): {'color': '#ff7f0e', 'marker': 's', 'label': 'DasAtom 35×35'},
        ('DasAtom', '1.2×√n'): {'color': '#17becf', 'marker': '*', 'label': 'DasAtom 1.2×√n'},
        ('Method A', '11x11'): {'color': '#2ca02c', 'marker': '^', 'label': 'Method A 11×11'},
        ('Method A', '35x35'): {'color': '#d62728', 'marker': 'D', 'label': 'Method A 35×35'},
        ('Method B', '11x11'): {'color': '#9467bd', 'marker': 'v', 'label': 'Method B 11×11'},
        ('Method B', '35x35'): {'color': '#8c564b', 'marker': 'p', 'label': 'Method B 35×35'},
    }
    
    # Collect all unique circuits
    all_circuits = set()
    for df in data_dict.values():
        if df is not None and 'QASM File' in df.columns:
            all_circuits.update(df['QASM File'].astype(str).tolist())
    
    if not all_circuits:
        print(f"No data for {metric}")
        plt.close()
        return
    
    # Sort circuits naturally
    sorted_circuits = sorted(all_circuits, key=naturalize_key)
    circuit_to_idx = {c: i for i, c in enumerate(sorted_circuits)}
    x_indices = np.arange(len(sorted_circuits))
    
    # Plot each method-grid combination
    valid_count = 0
    for key, df in data_dict.items():
        if df is None or metric not in df.columns:
            continue
        
        style = styles.get(key, {'color': 'gray', 'marker': 'o', 'label': str(key)})
        
        # Build y values aligned with sorted circuits
        y_values = [np.nan] * len(sorted_circuits)
        for _, row in df.iterrows():
            circuit = str(row['QASM File'])
            if circuit in circuit_to_idx:
                val = pd.to_numeric(row[metric], errors='coerce')
                if not pd.isna(val):
                    y_values[circuit_to_idx[circuit]] = val
        
        y = np.array(y_values)
        mask = ~np.isnan(y)
        
        if any(mask):
            valid_count += 1
            plt.plot(x_indices[mask], y[mask],
                    marker=style['marker'],
                    label=style['label'],
                    color=style['color'],
                    linewidth=1.5,
                    markersize=6,
                    alpha=0.8)
    
    if valid_count == 0:
        plt.close()
        return
    
    # Format plot
    plt.xticks(x_indices, sorted_circuits, rotation=45, ha='right', fontsize=9)
    plt.xlabel('Circuit', fontsize=11)
    plt.ylabel(ylabel, fontsize=11)
    plt.title(f'Grid Size Comparison: {ylabel}', fontsize=13, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    # Save
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_path}')


def main():
    # Paths to CSV files - use absolute paths from workspace root
    base_dir = r"D:\Quantum\Qiskit\results"
    
    csv_paths = {
        ('DasAtom', '11x11'): os.path.join(base_dir, "qft_step5_ladder_rint2", "dasatom_qft_step5_results.csv"),
        ('DasAtom', '35x35'): os.path.join(base_dir, "qft_step5_35x35_ladder_rint2", "dasatom_qft_step5_35x35_results.csv"),
        ('DasAtom', '1.2×√n'): os.path.join(base_dir, "qft_step5_ladder_rint2", "dasatom_qft_step5_1.2x_results.csv"),
        ('Method A', '11x11'): os.path.join(base_dir, "qft_step5_ladder_rint2", "qft_step5_ladder_4_CoM_subset.csv"),
        ('Method A', '35x35'): os.path.join(base_dir, "qft_step5_35x35_ladder_rint2", "qft_step5_35x35_ladder_4_CoM_subset.csv"),
        ('Method B', '11x11'): os.path.join(base_dir, "qft_step5_ladder_rint2", "qft_step5_ladder_8_optimized_eviction.csv"),
        ('Method B', '35x35'): os.path.join(base_dir, "qft_step5_35x35_ladder_rint2", "qft_step5_35x35_ladder_8_optimized_eviction.csv"),
    }
    
    # Load all data
    data_dict = {}
    for key, path in csv_paths.items():
        method, grid = key
        df = load_and_filter_data(path, grid)
        if df is not None:
            data_dict[key] = df
            print(f"Loaded {method} {grid}: {len(df)} circuits")
    
    if not data_dict:
        print("No data loaded!")
        return
    
    # Output directory - use absolute path
    output_dir = r"D:\Quantum\Qiskit\plots\grid_comparison_step5"
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate 4 plots
    metrics = [
        ('Elapsed Time (s)', 'Compilation Time (s)', 'grid_comparison_compilation_time.pdf'),
        ('Fidelity (DasAtom Model)', 'Fidelity (DasAtom Model)', 'grid_comparison_fidelity.pdf'),
        ('Num Movement Ops', 'Number of Movement Operations', 'grid_comparison_movement_ops.pdf'),
        ('Total_T (us)', 'Circuit Execution Time (μs)', 'grid_comparison_execution_time.pdf'),
    ]
    
    for metric_col, ylabel, filename in metrics:
        output_path = os.path.join(output_dir, filename)
        plot_comparison(data_dict, metric_col, ylabel, output_path)
    
    print(f"\nAll plots saved to: {output_dir}")


if __name__ == "__main__":
    main()
