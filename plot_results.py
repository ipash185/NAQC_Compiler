# plot_results.py

import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_results(results_df):
    """Generates and saves plots from the results DataFrame."""
    if results_df.empty:
        print("The results DataFrame is empty. No plots will be generated.")
        return

    # 1. Scalability Plot: Compilation time vs. Number of Qubits
    plt.figure(figsize=(10, 6))
    plt.plot(results_df['num_qubits'], results_df['compilation_time'], marker='o', linestyle='--')
    plt.title('Compiler Scalability', fontsize=16)
    plt.xlabel('Number of Qubits', fontsize=12)
    plt.ylabel('Compilation Time (s)', fontsize=12)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.savefig("scalability_plot.png")
    print("Saved scalability_plot.png")
    plt.show()

    # 2. Overhead Plot: Shuttling count vs. Circuit
    plt.figure(figsize=(12, 7))
    plt.bar(results_df['circuit_name'], results_df['shuttle_count'], color='skyblue')
    plt.title('Shuttling Overhead per Benchmark Circuit', fontsize=16)
    plt.xlabel('Benchmark Circuit', fontsize=12)
    plt.ylabel('Total SHUTTLE Instructions', fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout() # Adjust layout to make room for rotated labels
    plt.savefig("overhead_plot.png")
    print("Saved overhead_plot.png")
    plt.show()

if __name__ == '__main__':
    results_file = "compiler_results_upgraded.csv"
    if os.path.exists(results_file):
        print(f"Loading results from {results_file}...")
        df = pd.read_csv(results_file)
        plot_results(df)
    else:
        print(f"Error: Results file '{results_file}' not found.")
        print("Please run 'python benchmark_runner.py' first to generate the results.")