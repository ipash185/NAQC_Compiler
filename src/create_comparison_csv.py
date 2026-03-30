#!/usr/bin/env python3
"""
Create a consolidated comparison CSV combining data from Enola, DasAtom, Method A, and Method B.
"""

import pandas as pd
import os
import argparse


def normalize_circuit_name(name):
    """Normalize circuit name by removing .qasm extension and extracting base name."""
    name = str(name)
    # Remove .qasm extension
    if name.endswith('.qasm'):
        name = name[:-5]
    # Extract base name before any numbers (e.g., "4mod5-v1_22" -> "4mod5-v1")
    parts = name.split('_')
    if len(parts) > 1 and parts[-1].isdigit():
        # Check if this is a meaningful suffix (like qft_16) or just a count (like 4mod5-v1_22)
        if '-' in parts[0] or any(c in parts[0] for c in ['mod', 'alu', 'adr', 'hwb', 'squar', 'sf_', 'rd', 'pm', 'radd', 'cm', 'con', 'cycle', 'dc', 'decod', 'misex', 'sym', 'wim', 'square', 'gt']):
            return parts[0]  # Return without the numeric suffix
    return name


def load_method_data(csv_dir, method_name):
    """Load data for a specific method."""
    csv_path = os.path.join(csv_dir, f"{method_name}_results.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        # Add normalized circuit name
        df['Circuit'] = df['QASM File'].apply(normalize_circuit_name)
        return df
    return None


def create_comparison_csv(csv_dir, output_path):
    """Create consolidated comparison CSV."""
    
    # Load all method data
    enola_df = load_method_data(csv_dir, "enola_paper")
    dasatom_df = load_method_data(csv_dir, "dasatom_paper")
    method_a_df = load_method_data(csv_dir, "method_a_paper")
    method_b_df = load_method_data(csv_dir, "method_b_paper")
    
    if enola_df is None:
        print("Error: Enola data not found!")
        return
    
    print(f"Loaded Enola: {len(enola_df)} circuits")
    if dasatom_df is not None:
        print(f"Loaded DasAtom: {len(dasatom_df)} circuits")
    if method_a_df is not None:
        print(f"Loaded Method A: {len(method_a_df)} circuits")
    if method_b_df is not None:
        print(f"Loaded Method B: {len(method_b_df)} circuits")
    
    # Get list of circuits from Enola
    enola_circuits = sorted(enola_df['Circuit'].unique())
    
    # Columns to extract (only those used in plots)
    comparison_cols = [
        'Fidelity (DasAtom Model)',
        'Num Movement Ops',
        'Elapsed Time (s)',
    ]
    
    # Build comparison dataframe
    rows = []
    for circuit in enola_circuits:
        row = {'Circuit': circuit}
        
        # Extract Enola data
        enola_row = enola_df[enola_df['Circuit'] == circuit]
        if not enola_row.empty:
            for col in comparison_cols:
                if col in enola_row.columns:
                    row[f'Enola_{col}'] = enola_row[col].iloc[0]
                elif col == 'Num Movement Ops' and 'Num Moves' in enola_row.columns:
                    # Enola paper data uses "Num Moves" instead of "Num Movement Ops"
                    row[f'Enola_{col}'] = enola_row['Num Moves'].iloc[0]
        
        # Extract DasAtom data
        if dasatom_df is not None:
            dasatom_row = dasatom_df[dasatom_df['Circuit'] == circuit]
            if not dasatom_row.empty:
                for col in comparison_cols:
                    if col in dasatom_row.columns:
                        row[f'DasAtom_{col}'] = dasatom_row[col].iloc[0]
                    elif col == 'Num Qubits' and 'Num Qubit' in dasatom_row.columns:
                        row[f'DasAtom_{col}'] = dasatom_row['Num Qubit'].iloc[0]
        
        # Extract Method A data
        if method_a_df is not None:
            method_a_row = method_a_df[method_a_df['Circuit'] == circuit]
            if not method_a_row.empty:
                for col in comparison_cols:
                    if col in method_a_row.columns:
                        row[f'Method_A_{col}'] = method_a_row[col].iloc[0]
                    elif col == 'Num Qubits' and 'Num Qubit' in method_a_row.columns:
                        row[f'Method_A_{col}'] = method_a_row['Num Qubit'].iloc[0]
        
        # Extract Method B data
        if method_b_df is not None:
            method_b_row = method_b_df[method_b_df['Circuit'] == circuit]
            if not method_b_row.empty:
                for col in comparison_cols:
                    if col in method_b_row.columns:
                        row[f'Method_B_{col}'] = method_b_row[col].iloc[0]
                    elif col == 'Num Qubits' and 'Num Qubit' in method_b_row.columns:
                        row[f'Method_B_{col}'] = method_b_row['Num Qubit'].iloc[0]
        
        rows.append(row)
    
    # Create dataframe
    comparison_df = pd.DataFrame(rows)
    
    # Save to CSV
    comparison_df.to_csv(output_path, index=False)
    print(f"\nComparison CSV saved to: {output_path}")
    print(f"Total circuits: {len(comparison_df)}")
    print(f"Total columns: {len(comparison_df.columns)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-dir", type=str, default="../../results/qft_ladder_rint2")
    parser.add_argument("--output", type=str, default="../../results/qft_ladder_rint2/paper_comparison.csv")
    args = parser.parse_args()
    
    create_comparison_csv(args.csv_dir, args.output)


if __name__ == "__main__":
    main()
