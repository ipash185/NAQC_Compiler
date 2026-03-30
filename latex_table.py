import pandas as pd
import re

# ==============================================================================
#                 LaTeX TABLE GENERATOR FOR B.TECH REPORT (v3)
# ==============================================================================
#
# This version generates highly compact tables by abbreviating headers and
# reducing column separation to ensure they fit on a landscape page.
#
# ==============================================================================

# --- CONFIGURATION: SET YOUR FILENAMES HERE ---
OURS_QFT_CSV = 'qft_compiler_results_final2.csv'
OURS_TETRIS_CSV = 'tetris_compiler_results_final2.csv'
DASATOM_QFT_CSV = 'dasatom_qft_results.csv'
DASATOM_TETRIS_CSV = 'dasatom_tetris_results.csv'

# --- METRICS CONFIGURATION ---
METRICS_TO_COMPARE = [
    'Fidelity (DasAtom Model)',
    'Num Gate Cycles',
    'Total_T (us)',
    'Idle Time (us)',
    'Total Move Distance',
    'Num Moves',
    'Num Movement Ops',
    'Num Transferred Qubits',
    'Elapsed Time (s)'
]

# --- NEW: ABBREVIATED HEADER MAP ---
# These shorter names will prevent the header row from becoming too tall.
HEADER_MAP = {
    'Fidelity (DasAtom Model)': 'Fidelity',
    'Num Gate Cycles': 'Gate Cycles',
    'Total_T (us)': 'Q. Runtime (us)',
    'Idle Time (us)': 'Idle Time (us)',
    'Total Move Distance': 'Move Dist.',
    'Num Moves': 'Moves',
    'Num Movement Ops': 'Move Ops',
    'Num Transferred Qubits': 'Trans. Qubits',
    'Elapsed Time (s)': 'Comp. Time (s)'
}

def format_value(value):
    """Formats a number for clean presentation in the LaTeX table."""
    if isinstance(value, (int, float)):
        if pd.isna(value):
            return 'N/A'
        if abs(value) < 1e-4 and value != 0:
            return f"{value:.2E}"
        if abs(value) < 1:
            return f"{value:.4f}"
        if abs(value) < 100:
            return f"{value:.2f}"
        return f"{int(value):,}"
    return str(value)

def generate_latex_table(dasatom_df, ours_df, caption, label):
    """
    Generates the complete LaTeX code block, including commands to shrink the table.
    """
    merged_df = pd.merge(dasatom_df, ours_df, on='QASM File', suffixes=('_dasatom', '_ours'), how='inner')
    try:
        merged_df['sort_key'] = merged_df['QASM File'].apply(lambda x: int(re.findall(r'\d+', x)[-1]))
        merged_df = merged_df.sort_values(by='sort_key').drop(columns='sort_key')
    except (IndexError, TypeError):
        merged_df = merged_df.sort_values(by='QASM File')

    latex_string = []
   
    # --- NEW: Add commands to create a local scope and shrink the table ---
    latex_string.append(f"\\begingroup % Start a new scope to keep changes local")
    latex_string.append(f"\\setlength{{\\tabcolsep}}{{3pt}} % Reduce column separation (default is 6pt)")

    # Sidewaystable Header
    latex_string.append(f"\\begin{{sidewaystable}}[htbp]")
    latex_string.append(f"    \\centering")
    latex_string.append(f"    \\scriptsize % Use a very small font for this extra wide table")
    latex_string.append(f"    \\caption{{{caption}}}")
    latex_string.append(f"    \\label{{{label}}}")
   
    columns_def = '@{}l' + ' rr' * len(METRICS_TO_COMPARE) + '@{}'
    latex_string.append(f"    \\begin{{tabular}}{{{columns_def}}}")
    latex_string.append(f"        \\toprule")
   
    header1 = ['\\textbf{QASM File}']
    for metric in METRICS_TO_COMPARE:
        header1.append(f"\\multicolumn{{2}}{{c}}{{\\textbf{{{HEADER_MAP[metric]}}}}}")
    latex_string.append(' & '.join(header1) + ' \\\\')
   
    cmidrules = []
    for i in range(len(METRICS_TO_COMPARE)):
        cmidrules.append(f"\\cmidrule(lr){{{2*i+2}-{2*i+3}}}")
    latex_string.append(' '.join(cmidrules))

    header2 = ['']
    for _ in METRICS_TO_COMPARE:
        header2.extend(['\\textbf{DasAtom}', '\\textbf{Ours}'])
    latex_string.append(' & '.join(header2) + ' \\\\')
    latex_string.append(f"        \\midrule")

    # Table Body
    for _, row in merged_df.iterrows():
        qasm_name = row['QASM File'].replace('_', r'\_')
        row_data = [qasm_name]
        for metric in METRICS_TO_COMPARE:
            dasatom_val = format_value(row.get(f'{metric}_dasatom', 'N/A'))
            ours_val = format_value(row.get(f'{metric}_ours', 'N/A'))
            row_data.extend([dasatom_val, ours_val])
        latex_string.append(' & '.join(row_data) + ' \\\\')

    # Footer
    latex_string.append(f"        \\bottomrule")
    latex_string.append(f"    \\end{{tabular}}")
    latex_string.append(f"\\end{{sidewaystable}}")
   
    # --- NEW: End the local scope ---
    latex_string.append(f"\\endgroup")

    return '\n'.join(latex_string)


if __name__ == "__main__":
    try:
        df_dasatom_qft = pd.read_csv(DASATOM_QFT_CSV, sep='\t')
        df_ours_qft = pd.read_csv(OURS_QFT_CSV)
        df_dasatom_tetris = pd.read_csv(DASATOM_TETRIS_CSV, sep='\t')
        df_ours_tetris = pd.read_csv(OURS_TETRIS_CSV)
    except FileNotFoundError as e:
        print(f"ERROR: File not found -> {e}")
        print("\n*** Please ensure you have created the DasAtom CSV files and that all filenames are correct. ***")
        exit()

    # --- Generate QFT Table ---
    qft_caption = "Detailed Performance Comparison on QFT Benchmarks: DasAtom vs. Our Final Algorithm."
    qft_label = "tab:qft_detailed_comparison"
    qft_latex_code = generate_latex_table(df_dasatom_qft, df_ours_qft, qft_caption, qft_label)
   
    print("=" * 80)
    print("COPY AND PASTE THE CODE BELOW INTO YOUR LATEX FILE FOR THE QFT TABLE")
    print("=" * 80)
    print(qft_latex_code)
    print("\n" * 2)

    # --- Generate Q-Tetris Table (FULL - ALL 34 CIRCUITS) ---
    tetris_full_caption = "Detailed Performance Comparison on ALL Q-Tetris Benchmarks (34 circuits): DasAtom vs. Our Final Algorithm."
    tetris_full_label = "tab:tetris_full_comparison"
    tetris_full_latex_code = generate_latex_table(df_dasatom_tetris, df_ours_tetris, tetris_full_caption, tetris_full_label)
   
    print("=" * 80)
    print("FULL Q-TETRIS TABLE (ALL 34 CIRCUITS) - COPY TO YOUR LATEX FILE")
    print("=" * 80)
    print(tetris_full_latex_code)
    print("\n" * 3)

    # --- Generate Q-Tetris Table (REPRESENTATIVE SUBSET - 12 CIRCUITS) ---
    representative_circuits = [
        '4mod5-v1_22.qasm', 'bv_n16.qasm', '4gt13_92.qasm', 'qft_16.qasm',
        'rd84_142.qasm', 'con1_216.qasm', 'rd53_130.qasm', 'cm42a_207.qasm',
        'adr4_197.qasm', 'sym6_145.qasm', 'rd73_252.qasm', 'square_root_7.qasm'
    ]
    df_dasatom_tetris_subset = df_dasatom_tetris[df_dasatom_tetris['QASM File'].isin(representative_circuits)]
    df_ours_tetris_subset = df_ours_tetris[df_ours_tetris['QASM File'].isin(representative_circuits)]

    tetris_subset_caption = "Performance Comparison on Representative Q-Tetris Benchmarks (12 selected circuits)."
    tetris_subset_label = "tab:tetris_representative_comparison"
    tetris_subset_latex_code = generate_latex_table(df_dasatom_tetris_subset, df_ours_tetris_subset, tetris_subset_caption, tetris_subset_label)
   
    print("=" * 80)
    print("REPRESENTATIVE Q-TETRIS TABLE (12 CIRCUITS) - COPY TO YOUR LATEX FILE")
    print("=" * 80)
    print(tetris_subset_latex_code)
    print("\n" * 2)