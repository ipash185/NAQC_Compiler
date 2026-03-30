#!/usr/bin/env python3
"""
Generate comparison plots for QFT step5 circuits across different grid sizes.
Plots Method B and DasAtom for 11×11, 20×20, and 35×35 grids.
"""

import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np

def load_data():
    """Load all QFT data from different grid configurations."""
    base_path = r"D:\Quantum\Qiskit\results"
    
    data = {}
    
    # DasAtom 11×11
    dasatom_11_path = os.path.join(base_path, "qft_step5_ladder_rint2", "dasatom_qft_step5_results.csv")
    if os.path.exists(dasatom_11_path):
        data['DasAtom_11x11'] = pd.read_csv(dasatom_11_path)
    
    # DasAtom 35×35
    dasatom_35_path = os.path.join(base_path, "qft_step5_35x35_ladder_rint2", "dasatom_qft_step5_35x35_results.csv")
    if os.path.exists(dasatom_35_path):
        data['DasAtom_35x35'] = pd.read_csv(dasatom_35_path)
    
    # Method B 11×11
    method_b_11_path = os.path.join(base_path, "qft_step5_ladder_rint2", "qft_step5_ladder_8_optimized_eviction.csv")
    if os.path.exists(method_b_11_path):
        data['MethodB_11x11'] = pd.read_csv(method_b_11_path)
    
    # Method B 35×35
    method_b_35_path = os.path.join(base_path, "qft_step5_35x35_ladder_rint2", "qft_step5_35x35_ladder_8_optimized_eviction.csv")
    if os.path.exists(method_b_35_path):
        data['MethodB_35x35'] = pd.read_csv(method_b_35_path)
    
    return data

def normalize_circuit_name(name):
    """Extract circuit name from QASM filename."""
    return name.replace('.qasm', '').strip()

def prepare_plot_data(data):
    """Prepare data for plotting by circuit."""
    plot_data = {}
    
    for config_name, df in data.items():
        for _, row in df.iterrows():
            circuit = normalize_circuit_name(row['QASM File'])
            
            if circuit not in plot_data:
                plot_data[circuit] = {}
            
            plot_data[circuit][config_name] = {
                'compile_time': row['Elapsed Time (s)'],
                'execution_time': row['Total_T (us)'],
                'fidelity': row['Fidelity (DasAtom Model)'],
                'movement_ops': row['Num Movement Ops']
            }
    
    return plot_data

def create_comparison_plots(plot_data):
    """Create 4 comparison plots for compilation time, execution time, fidelity, and movement ops."""
    
    # Sort circuits by numeric suffix
    circuits = sorted(plot_data.keys(), key=lambda x: int(x.split('_')[1]) if '_' in x else 0)
    
    # Define configurations in desired order
    configs = ['DasAtom_11x11', 'DasAtom_35x35', 'MethodB_11x11', 'MethodB_35x35']
    labels = ['DasAtom 11×11', 'DasAtom 35×35', 'Method B 11×11', 'Method B 35×35']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    markers = ['o', 's', '^', 'D']
    
    metrics = [
        ('compile_time', 'Compilation Time (s)', 'compilation_time.pdf'),
        ('execution_time', 'Circuit Execution Time (μs)', 'execution_time.pdf'),
        ('fidelity', 'Fidelity (DasAtom Model)', 'fidelity.pdf'),
        ('movement_ops', 'Number of Movement Operations', 'movement_ops.pdf')
    ]
    
    output_dir = r"D:\Quantum\Qiskit\plots\qft_grid_comparison"
    os.makedirs(output_dir, exist_ok=True)
    
    for metric_key, ylabel, filename in metrics:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for config, label, color, marker in zip(configs, labels, colors, markers):
            x_values = []
            y_values = []
            
            for circuit in circuits:
                if circuit in plot_data and config in plot_data[circuit]:
                    # Extract numeric value from circuit name for x-axis
                    circuit_num = int(circuit.split('_')[1]) if '_' in circuit else 0
                    x_values.append(circuit_num)
                    y_values.append(plot_data[circuit][config][metric_key])
            
            if x_values:
                ax.plot(x_values, y_values, marker=marker, label=label, 
                       color=color, linewidth=2, markersize=8)
        
        ax.set_xlabel('QFT Circuit Size (number of qubits)', fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(f'{ylabel} vs Circuit Size', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10, loc='best')
        ax.grid(True, alpha=0.3)
        
        # Special handling for fidelity (log scale)
        if metric_key == 'fidelity':
            ax.set_yscale('log')
        
        plt.tight_layout()
        output_path = os.path.join(output_dir, filename)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
        plt.close()

def main():
    print("Loading QFT data...")
    data = load_data()
    
    print(f"Loaded {len(data)} configurations:")
    for config_name, df in data.items():
        print(f"  {config_name}: {len(df)} circuits")
    
    print("\nPreparing plot data...")
    plot_data = prepare_plot_data(data)
    print(f"Found {len(plot_data)} unique circuits")
    
    print("\nGenerating comparison plots...")
    create_comparison_plots(plot_data)
    
    print("\nDone! Plots saved to: D:\\Quantum\\Qiskit\\plots\\qft_grid_comparison")

if __name__ == "__main__":
    main()
