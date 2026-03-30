import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import ladder_plot  # Importing from the same directory

def plot_feature_comparison(data_dict, feature, dataset_name, output_dir):
    """Create line plots like final_plot.py for comparing variants"""
    plt.figure(figsize=(14, 6))
    
    colors = list(plt.cm.tab10.colors)
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'P', 'X', '*']
    
    # Collect x-labels from the first valid dataframe
    x_labels = None
    
    for idx, (name, df) in enumerate(data_dict.items()):
        if feature in df.columns:
            # Sort by QASM file for consistent ordering
            if 'QASM File' in df.columns:
                df_sorted = df.sort_values('QASM File', key=ladder_plot.naturalize_series)
            else:
                df_sorted = df.copy().reset_index(drop=True)

            # Coerce to numeric and drop non-numeric values
            y_series = pd.to_numeric(df_sorted[feature], errors='coerce')
            valid_mask = y_series.notna()
            y = y_series[valid_mask].to_numpy()
            if y.size == 0:
                continue
            x = np.arange(y.size)
            
            # Get file names for x-axis labels (use first valid series)
            if x_labels is None and 'QASM File' in df_sorted.columns:
                x_labels = df_sorted['QASM File'][valid_mask].astype(str).tolist()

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
    
    # Set x-axis labels to file names if available
    if x_labels is not None:
        plt.xticks(np.arange(len(x_labels)), x_labels, rotation=45, ha='right', fontsize=8)
        plt.xlabel('Circuit', fontsize=11)
    else:
        plt.xlabel('Circuit Index', fontsize=11)
    
    plt.ylabel(feature, fontsize=11)
    plt.title(f'{dataset_name.upper()}: {feature}', fontsize=13, fontweight='bold')
    plt.legend(loc='best', fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    safe_filename = feature.replace(' ', '_').replace('(', '').replace(')', '').replace('/', '_')
    output_path = os.path.join(output_dir, f'{dataset_name}_comparison_{safe_filename}.pdf')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_path}')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root-dir", type=str, default="..", help="Directory containing the CSV files")
    parser.add_argument("--dataset", type=str, default="qft", help="e.g. qft or tetris")
    args = parser.parse_args()

    root_dir = os.path.abspath(args.root_dir)
    print(f"Looking for data in: {root_dir}")

    # 1. Load Variant 8
    variant8_files = [
        f"{args.dataset}_ladder_8_optimized_eviction.csv",
        f"{args.dataset}_ladder_8_ifpcp.csv"
    ]
    df_variant8 = None
    v8_name = "Variant 8"
    
    for fname in variant8_files:
        fpath = os.path.join(root_dir, fname)
        if os.path.exists(fpath):
            print(f"Found Variant 8: {fpath}")
            df_variant8 = pd.read_csv(fpath)
            v8_name = fname.replace(f"{args.dataset}_ladder_", "").replace(".csv", "")
            break
    
    if df_variant8 is None:
        print(f"Error: Could not find Variant 8 CSV in {root_dir}. Checked: {variant8_files}")

    # 2. Load DasAtom
    dasatom_file = f"dasatom_{args.dataset}_results.csv"
    df_dasatom = None
    fpath = os.path.join(root_dir, dasatom_file)
    if os.path.exists(fpath):
        print(f"Found DasAtom: {fpath}")
        df_dasatom = pd.read_csv(fpath)
    else:
        print(f"Warning: Could not find DasAtom CSV: {fpath}")
        alt_path = os.path.join(root_dir, f"{args.dataset}_ladder_dasatom.csv")
        if os.path.exists(alt_path):
             print(f"Found DasAtom (as ladder file): {alt_path}")
             df_dasatom = pd.read_csv(alt_path)

    # 3. Combine for plotting
    data_dict = {}
    if df_variant8 is not None:
        data_dict[v8_name] = df_variant8
    if df_dasatom is not None:
        data_dict["DasAtom"] = df_dasatom

    if not data_dict:
        print("No data loaded. Exiting.")
        return

    # Determine output directory
    out_dir = os.path.join(root_dir, "plots", f"{args.dataset}_comparison_v8_dasatom")
    os.makedirs(out_dir, exist_ok=True)

    # Sort circuits inside each dataframe for consistency
    for name, df in data_dict.items():
        if "QASM File" in df.columns:
            data_dict[name] = df.sort_values("QASM File", key=ladder_plot.naturalize_series).reset_index(drop=True)

    # Plot
    print(f"Plotting for variants: {list(data_dict.keys())}")
    for feature in ladder_plot.FEATURES_TO_PLOT:
        plot_feature_comparison(data_dict, feature, args.dataset, out_dir)

    print(f"Saved comparison plots to: {out_dir}")

if __name__ == "__main__":
    main()
