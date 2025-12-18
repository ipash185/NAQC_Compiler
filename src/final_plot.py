import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
import re
import argparse
import glob
from typing import Optional

# Try optional Plotly import for interactive plots
try:
    import plotly.graph_objects as go
    import plotly.io as pio
    PLOTLY_AVAILABLE = True
except Exception:
    PLOTLY_AVAILABLE = False

# Define the CSV files for each category
qft_files = {
    # 'Original': 'results/qft_ladder/qft_compiler_results_original.csv',
    # 'O1': 'results/qft_ladder/qft_compiler_results_o1.csv',
    # 'O2': 'results/qft_ladder/qft_compiler_results_o2.csv',
    # 'O3': 'results/qft_ladder/qft_compiler_results_o3.csv',
    'Final': 'results/qft_ladder/qft_compiler_results_final2.csv',
    'Final_newparam_anticrowd': 'results/qft_ladder/qft_compiler_results_final_newparam_anticrowd.csv',
    'newparam_right_filled_dynamic_layout': 'results/qft_ladder/qft_compiler_results_newparam_right_filled_dynamic_layout.csv',
    'newparam_right_filled_dynamic_layout2': 'results/qft_ladder/qft_compiler_results_newparam_right_filled_dynamic_layout2.csv',
    # 'Final_1': 'results/qft_ladder/qft_compiler_results_final3.csv'
}

tetris_files = {
    # 'Original': 'results/tetris_ladder/tetris_compiler_results_original.csv',
    # 'O1': 'results/tetris_ladder/tetris_compiler_results_o1.csv',
    # 'O2': 'results/tetris_ladder/tetris_compiler_results_o2.csv',
    # 'O3': 'results/tetris_ladder/tetris_compiler_results_o3.csv',
    'Final': 'results/tetris_ladder/tetris_compiler_results_final2.csv',
    'Final_newparam_anticrowd': 'results/tetris_ladder/tetris_compiler_results_final_newparam_anticrowd.csv',
    'newparam_right_filled_dynamic_layout': 'results/tetris_ladder/tetris_compiler_results_newparam_right_filled_dynamic_layout.csv',
    'newparam_right_filled_dynamic_layout2': 'results/tetris_ladder/tetris_compiler_results_newparam_right_filled_dynamic_layout2.csv',
    # 'Final_1': 'results/tetris_ladder/tetris_compiler_results_final3.csv'
}

# Ladder ordering (variant names produced by benchmark_runner.py)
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

def pretty_ladder_label(variant: str) -> str:
    # Keep labels stable and readable in legends
    return variant

# Optional Excel summary files
qft_summary_excel = 'qft_summary.xlsx'
tetris_summary_excel = 'tetris_summary.xlsx'

# Features to plot (excluding QASM File and Num Qubit)
features_to_plot = [
    'Num CZ Gates', 'Circuit Depth', 'Fidelity (DasAtom Model)', 
    'Fidelity (Realistic)', 'Movement Fidelity', 'Num Movement Ops',
    'Num Transferred Qubits', 'Num Moves', 'Total Move Distance',
    'Num Partitions', 'Num Gate Cycles', 'Elapsed Time (s)',
    'Total_T (us)', 'Idle Time (us)'
]

def load_data(files_dict, csv_dir):
    """Load all CSV files for a category"""
    data_dict = {}
    for name, file in files_dict.items():
        filepath = os.path.join(csv_dir, file)
        if not os.path.exists(filepath):
            print(f"Warning: missing CSV: {filepath}")
            continue
        df = pd.read_csv(filepath)
        # Ensure fidelity columns exist if a single 'Fidelity' is provided
        df = ensure_fidelity_columns(df)
        data_dict[name] = df
    return data_dict


def load_ladder_files(dataset: str, csv_dir: str) -> dict:
    """Return a {label: filename} dict for ladder CSV outputs."""
    pattern = os.path.join(csv_dir, f"{dataset}_ladder_*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"Warning: no ladder CSVs found for '{dataset}' (pattern: {pattern})")
        return {}

    # Map variant -> filename
    variant_to_file = {}
    for fp in files:
        base = os.path.basename(fp)
        # {dataset}_ladder_{variant}.csv
        if not base.startswith(f"{dataset}_ladder_") or not base.endswith(".csv"):
            continue
        variant = base[len(f"{dataset}_ladder_") : -len(".csv")]
        variant_to_file[variant] = base

    # Order by ladder order then append any extras
    out = {}
    for v in LADDER_ORDER:
        if v in variant_to_file:
            out[pretty_ladder_label(v)] = variant_to_file[v]
    for v in sorted(set(variant_to_file.keys()) - set(LADDER_ORDER)):
        out[pretty_ladder_label(v)] = variant_to_file[v]
    return out

def naturalize_series(s: pd.Series) -> pd.Series:
    """Return a series transformed for natural sorting (qft1, qft2, qft10)."""
    return s.astype(str).str.lower().str.replace(
        r'\d+', lambda m: f"{int(m.group()):08d}", regex=True
    )

def ensure_fidelity_columns(df: pd.DataFrame) -> pd.DataFrame:
    """If a DataFrame has a single 'Fidelity' column, duplicate it into
    'Fidelity (DasAtom Model)' and 'Fidelity (Realistic)' when those are missing.
    Does not overwrite if the specific columns already exist.
    """
    if 'Fidelity' in df.columns:
        if 'Fidelity (DasAtom Model)' not in df.columns:
            df['Fidelity (DasAtom Model)'] = df['Fidelity']
        # if 'Fidelity (Realistic)' not in df.columns:
        #     df['Fidelity (Realistic)'] = df['Fidelity']
    return df

def plot_feature(data_dict, feature, category_name, output_dir):
    """Create a plot for a specific feature across all optimization levels"""
    plt.figure(figsize=(12, 6))
    
    # Use larger palettes to support more series (e.g., with Excel summary)
    colors = list(plt.cm.tab10.colors) + list(plt.cm.Set3.colors)
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'P', 'X', '*', 'h', 'H']
    
    for idx, (name, df) in enumerate(data_dict.items()):
        if feature in df.columns:
            # Sort by QASM file for consistent ordering (natural sort like qft1, qft2, qft10)
            if 'QASM File' in df.columns:
                df_sorted = df.sort_values('QASM File', key=naturalize_series)
            else:
                df_sorted = df.copy().reset_index(drop=True)

            # Coerce to numeric and drop non-numeric values for plotting
            y_series = pd.to_numeric(df_sorted[feature], errors='coerce')
            valid_mask = y_series.notna()
            y = y_series[valid_mask].to_numpy()
            if y.size == 0:
                # Nothing to plot for this series/feature
                continue
            x = np.arange(y.size)

            plt.plot(
                x,
                y,
                marker=markers[idx % len(markers)],
                label=name,
                color=colors[idx % len(colors)],
                linewidth=1.5,
                markersize=4,
                alpha=0.7,
            )
    
    plt.xlabel('Circuit Index', fontsize=11)
    plt.ylabel(feature, fontsize=11)
    plt.title(f'{category_name}: {feature}', fontsize=13, fontweight='bold')
    plt.legend(loc='best', fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save plot
    safe_filename = feature.replace(' ', '_').replace('(', '').replace(')', '')
    output_path = os.path.join(output_dir, f'{category_name.lower()}_{safe_filename}.pdf')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_path}')

def plot_feature_interactive(data_dict, feature, category_name, output_dir_html):
    """Create an interactive Plotly plot where series can be toggled on/off via legend."""
    if not PLOTLY_AVAILABLE:
        print("Plotly not installed; skipping interactive plot for:", category_name, feature)
        return

    fig = go.Figure()

    for idx, (name, df) in enumerate(data_dict.items()):
        if feature not in df.columns:
            continue

        # Natural sort by QASM File if present
        if 'QASM File' in df.columns:
            df_sorted = df.sort_values('QASM File', key=naturalize_series)
            qasm = df_sorted['QASM File'].astype(str)
        else:
            df_sorted = df.copy().reset_index(drop=True)
            qasm = pd.Series([f"{category_name.lower()}_{i}" for i in range(len(df_sorted))])

        y_series = pd.to_numeric(df_sorted[feature], errors='coerce')
        valid_mask = y_series.notna()
        if not valid_mask.any():
            continue
        y = y_series[valid_mask].to_numpy()
        x = np.arange(y.size)
        qasm_vals = qasm[valid_mask].astype(str).tolist()

        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode='lines+markers',
                name=name,
                hovertemplate='Circuit: %{customdata}<br>' + feature + ': %{y}<extra></extra>',
                customdata=np.array(qasm_vals),
            )
        )

    fig.update_layout(
        title=f"{category_name}: {feature}",
        xaxis_title='Circuit Index',
        yaxis_title=feature,
        legend_title='Series',
        template='plotly_white',
    )

    safe_filename = feature.replace(' ', '_').replace('(', '').replace(')', '')
    output_path = os.path.join(output_dir_html, f'{category_name.lower()}_{safe_filename}.html')
    try:
        pio.write_html(fig, file=output_path, include_plotlyjs='cdn', auto_open=False)
        print(f'Saved interactive: {output_path}')
    except Exception as e:
        print(f"Warning: Failed to save interactive plot {output_path}: {e}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-dir", type=str, default="results/qft_ladder")
    parser.add_argument("--mode", type=str, choices=["legacy", "ladder", "both"], default="both")
    parser.add_argument("--datasets", type=str, choices=["qft", "tetris", "both"], default="both")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    csv_dir = args.csv_dir
    out_dir = args.output_dir or (
        "plots/plots_ladder" if args.mode == "ladder" else "plots/plots_right_filled_dynamic_layout2"
    )
    os.makedirs(out_dir, exist_ok=True)
    interactive_output_dir = os.path.join(out_dir, "interactive")
    os.makedirs(interactive_output_dir, exist_ok=True)

    def build_files(dataset: str) -> dict:
        files = {}
        if args.mode in ("legacy", "both"):
            files.update(qft_files if dataset == "qft" else tetris_files)
        if args.mode in ("ladder", "both"):
            files.update(load_ladder_files(dataset, csv_dir))
        return files

    if args.datasets in ("qft", "both"):
        print("Loading QFT data...")
        qft_data = load_data(build_files("qft"), csv_dir)
        qft_excel_path = os.path.join(csv_dir, qft_summary_excel)
        if os.path.exists(qft_excel_path):
            try:
                qft_summary_df = pd.read_excel(qft_excel_path)
                qft_data["DasAtom"] = ensure_fidelity_columns(qft_summary_df)
            except Exception as e:
                print(f"Warning: Failed to load {qft_excel_path}: {e}")

        print("\nGenerating QFT plots...")
        for feature in features_to_plot:
            plot_feature(qft_data, feature, "QFT", out_dir)
            plot_feature_interactive(qft_data, feature, "QFT", interactive_output_dir)

    if args.datasets in ("tetris", "both"):
        print("Loading Tetris data...")
        tetris_data = load_data(build_files("tetris"), csv_dir)
        tetris_excel_path = os.path.join(csv_dir, tetris_summary_excel)
        if os.path.exists(tetris_excel_path):
            try:
                tetris_summary_df = pd.read_excel(tetris_excel_path)
                tetris_data["DasAtom"] = ensure_fidelity_columns(tetris_summary_df)
            except Exception as e:
                print(f"Warning: Failed to load {tetris_excel_path}: {e}")

        print("\nGenerating Tetris plots...")
        for feature in features_to_plot:
            plot_feature(tetris_data, feature, "Tetris", out_dir)
            plot_feature_interactive(tetris_data, feature, "Tetris", interactive_output_dir)

    print(f"\nAll plots saved to '{out_dir}' directory!")

if __name__ == '__main__':
    main()