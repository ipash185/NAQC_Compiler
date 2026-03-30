import pandas as pd
import numpy as np
import os
from pathlib import Path

# Color codes for terminal output
class Colors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

def load_data():
    """Load DasAtom and compiler results."""
    try:
        # DasAtom results
        qft_dasatom = pd.read_excel('qft_summary.xlsx')
        tetris_dasatom = pd.read_excel('tetris_summary.xlsx')
        
        # Our compiler results
        qft_ours = pd.read_csv('qft_compiler_results_final2.csv')
        tetris_ours = pd.read_csv('tetris_compiler_results_final2.csv')
        
        return qft_dasatom, qft_ours, tetris_dasatom, tetris_ours
    except FileNotFoundError as e:
        print(f"{Colors.FAIL}Error: {e}{Colors.ENDC}")
        print(f"{Colors.WARNING}Make sure all required files exist in the current directory.{Colors.ENDC}")
        return None, None, None, None

def ensure_common_metrics(dasatom_df, ours_df):
    """Ensure both dataframes have the same metrics with compatible names."""
    # Map DasAtom column names to our column names
    column_mapping = {
        'Fidelity': 'Fidelity (DasAtom Model)',  # DasAtom uses single 'Fidelity' column
        'Circuit Depth': 'Circuit Depth',
        'Num CZ Gates': 'Num CZ Gates',
        'Total Move Distance': 'Total Move Distance',
        'Num Moves': 'Num Moves',
        'Num Gate Cycles': 'Num Gate Cycles',
        'Total_T (us)': 'Total_T (us)',
        'Idle Time (us)': 'Idle Time (us)',
    }
    
    # Rename DasAtom columns if needed
    dasatom_df = dasatom_df.copy()
    for old_name, new_name in column_mapping.items():
        if old_name in dasatom_df.columns and old_name != new_name:
            dasatom_df.rename(columns={old_name: new_name}, inplace=True)
    
    return dasatom_df

def align_datasets(dasatom_df, ours_df):
    """Align datasets by QASM file names."""
    # Get common files
    if 'QASM File' in dasatom_df.columns and 'QASM File' in ours_df.columns:
        common_files = set(dasatom_df['QASM File']) & set(ours_df['QASM File'])
        
        dasatom_aligned = dasatom_df[dasatom_df['QASM File'].isin(common_files)].sort_values('QASM File').reset_index(drop=True)
        ours_aligned = ours_df[ours_df['QASM File'].isin(common_files)].sort_values('QASM File').reset_index(drop=True)
        
        return dasatom_aligned, ours_aligned, len(common_files)
    else:
        # If no QASM File column, just return as-is (less reliable)
        return dasatom_df.reset_index(drop=True), ours_df.reset_index(drop=True), min(len(dasatom_df), len(ours_df))

def calculate_improvement_stats(dasatom_values, our_values, metric_name, higher_is_better=False):
    """Calculate improvement statistics for a metric."""
    # Remove NaN values
    mask = ~(np.isnan(dasatom_values) | np.isnan(our_values))
    dasatom_clean = dasatom_values[mask]
    our_clean = our_values[mask]
    
    if len(dasatom_clean) == 0:
        return None
    
    # Handle division by zero - replace zero values with small epsilon to avoid inf
    epsilon = 1e-10
    dasatom_safe = np.where(np.abs(dasatom_clean) < epsilon, epsilon, dasatom_clean)
    
    # Calculate percentage change: (ours - dasatom) / dasatom * 100
    # Positive means we're higher, negative means we're lower
    pct_change = ((our_clean - dasatom_clean) / dasatom_safe) * 100
    
    # For metrics where higher is better (like fidelity), improvement is positive change
    # For metrics where lower is better (like time, distance), improvement is negative change
    if not higher_is_better:
        improvement = -pct_change  # Flip sign so reduction is positive improvement
    else:
        improvement = pct_change
    
    stats = {
        'metric': metric_name,
        'higher_is_better': higher_is_better,
        'count': len(dasatom_clean),
        'dasatom_mean': np.mean(dasatom_clean),
        'ours_mean': np.mean(our_clean),
        'dasatom_median': np.median(dasatom_clean),
        'ours_median': np.median(our_clean),
        'pct_change_mean': np.mean(pct_change),
        'pct_change_median': np.median(pct_change),
        'pct_change_min': np.min(pct_change),
        'pct_change_max': np.max(pct_change),
        'pct_change_std': np.std(pct_change),
        'improvement_mean': np.mean(improvement),
        'improvement_median': np.median(improvement),
        'improvement_min': np.min(improvement),
        'improvement_max': np.max(improvement),
        'improvement_std': np.std(improvement),
        'num_improved': np.sum(improvement > 0),
        'num_degraded': np.sum(improvement < 0),
        'num_same': np.sum(improvement == 0),
    }
    
    return stats

def print_metric_comparison(stats):
    """Print detailed comparison for a single metric."""
    if stats is None:
        return
    
    metric = stats['metric']
    higher_better = stats['higher_is_better']
    
    # Use median for overall assessment (more robust to outliers)
    overall_improved = stats['improvement_median'] > 0
    
    print(f"\n{Colors.BOLD}{Colors.HEADER}{'='*80}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.OKCYAN}{metric:^80}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.HEADER}{'='*80}{Colors.ENDC}")
    
    print(f"\n{Colors.BOLD}Direction:{Colors.ENDC} {'Higher is better' if higher_better else 'Lower is better'}")
    print(f"{Colors.BOLD}Circuits analyzed:{Colors.ENDC} {stats['count']}")
    
    # Absolute values
    print(f"\n{Colors.BOLD}{Colors.UNDERLINE}Absolute Values:{Colors.ENDC}")
    print(f"  {'DasAtom Mean:':<25} {stats['dasatom_mean']:>15.6f}")
    print(f"  {'Our Compiler Mean:':<25} {stats['ours_mean']:>15.6f}")
    print(f"  {'DasAtom Median:':<25} {stats['dasatom_median']:>15.6f}")
    print(f"  {'Our Compiler Median:':<25} {stats['ours_median']:>15.6f}")
    
    # Percentage change (raw) - Cap display values for readability
    print(f"\n{Colors.BOLD}{Colors.UNDERLINE}Percentage Change (Ours vs DasAtom):{Colors.ENDC}")
    
    def format_pct(val, cap=10000):
        """Format percentage, capping huge values for display."""
        if abs(val) > cap:
            return f">{cap:,}%" if val > 0 else f"<-{cap:,}%"
        return f"{val:>14.2f}%"
    
    pct_median_color = Colors.OKGREEN if (stats['pct_change_median'] > 0) == higher_better else Colors.FAIL
    print(f"  {'Median Change:':<25} {pct_median_color}{format_pct(stats['pct_change_median'])}{Colors.ENDC}")
    print(f"  {'Mean Change:':<25} {format_pct(stats['pct_change_mean'])}")
    print(f"  {'Min Change:':<25} {format_pct(stats['pct_change_min'])}")
    print(f"  {'Max Change:':<25} {format_pct(stats['pct_change_max'])}")
    
    # Improvement (adjusted for direction) - Focus on median
    print(f"\n{Colors.BOLD}{Colors.UNDERLINE}Improvement Analysis (Median-Based):{Colors.ENDC}")
    imp_color = Colors.OKGREEN if overall_improved else Colors.FAIL
    print(f"  {'Median Improvement:':<25} {imp_color}{format_pct(stats['improvement_median'])}{Colors.ENDC}")
    print(f"  {'Mean Improvement:':<25} {format_pct(stats['improvement_mean'])}")
    print(f"  {'Best Case:':<25} {Colors.OKGREEN}{format_pct(stats['improvement_max'])}{Colors.ENDC}")
    print(f"  {'Worst Case:':<25} {Colors.FAIL}{format_pct(stats['improvement_min'])}{Colors.ENDC}")
    
    # Win/Loss breakdown
    print(f"\n{Colors.BOLD}{Colors.UNDERLINE}Win/Loss Breakdown:{Colors.ENDC}")
    total = stats['count']
    win_pct = (stats['num_improved'] / total) * 100 if total > 0 else 0
    loss_pct = (stats['num_degraded'] / total) * 100 if total > 0 else 0
    tie_pct = (stats['num_same'] / total) * 100 if total > 0 else 0
    
    print(f"  {Colors.OKGREEN}Improved:{Colors.ENDC}  {stats['num_improved']:>4} circuits ({win_pct:>5.1f}%)")
    print(f"  {Colors.FAIL}Degraded:{Colors.ENDC} {stats['num_degraded']:>4} circuits ({loss_pct:>5.1f}%)")
    print(f"  Same:      {stats['num_same']:>4} circuits ({tie_pct:>5.1f}%)")

def compare_category(dasatom_df, ours_df, category_name):
    """Compare all metrics for a category (QFT or Tetris)."""
    print(f"\n\n{Colors.BOLD}{Colors.OKBLUE}{'#'*80}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.OKBLUE}#{category_name.upper().center(78)}#{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.OKBLUE}{'#'*80}{Colors.ENDC}")
    
    # Ensure column compatibility
    dasatom_df = ensure_common_metrics(dasatom_df, ours_df)
    
    # Align datasets
    dasatom_aligned, ours_aligned, num_common = align_datasets(dasatom_df, ours_df)
    
    print(f"\n{Colors.BOLD}Common circuits:{Colors.ENDC} {num_common}")
    print(f"{Colors.BOLD}DasAtom total:{Colors.ENDC} {len(dasatom_df)}")
    print(f"{Colors.BOLD}Our compiler total:{Colors.ENDC} {len(ours_df)}")
    
    # Metrics to compare (metric_name, column_name, higher_is_better)
    metrics_to_compare = [
        ('Fidelity (DasAtom Model)', 'Fidelity (DasAtom Model)', True),
        ('Circuit Depth', 'Circuit Depth', False),
        ('Total Execution Time', 'Total_T (us)', False),
        ('Idle Time', 'Idle Time (us)', False),
        ('Total Move Distance', 'Total Move Distance', False),
        ('Number of Moves', 'Num Moves', False),
        ('Gate Cycles', 'Num Gate Cycles', False),
    ]
    
    all_stats = []
    
    for display_name, col_name, higher_better in metrics_to_compare:
        if col_name in dasatom_aligned.columns and col_name in ours_aligned.columns:
            stats = calculate_improvement_stats(
                dasatom_aligned[col_name].values,
                ours_aligned[col_name].values,
                display_name,
                higher_better
            )
            if stats:
                all_stats.append(stats)
                print_metric_comparison(stats)
    
    # Summary table
    print(f"\n\n{Colors.BOLD}{Colors.HEADER}{'='*80}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.OKCYAN}SUMMARY TABLE - {category_name.upper()}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.HEADER}{'='*80}{Colors.ENDC}\n")
    
    print(f"{'Metric':<30} {'Mean Δ%':>12} {'Median Δ%':>12} {'Win':>6} {'Loss':>6}")
    print(f"{'-'*30} {'-'*12} {'-'*12} {'-'*6} {'-'*6}")
    
    for stats in all_stats:
        imp_mean = stats['improvement_mean']
        imp_median = stats['improvement_median']
        wins = stats['num_improved']
        losses = stats['num_degraded']
        
        color = Colors.OKGREEN if imp_mean > 0 else Colors.FAIL
        
        print(f"{stats['metric']:<30} {color}{imp_mean:>11.2f}%{Colors.ENDC} {imp_median:>11.2f}% {wins:>6} {losses:>6}")
    
    return all_stats

def generate_summary_report(qft_stats, tetris_stats):
    """Generate overall summary across both categories."""
    print(f"\n\n{Colors.BOLD}{Colors.OKBLUE}{'#'*80}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.OKBLUE}#{'OVERALL SUMMARY'.center(78)}#{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.OKBLUE}{'#'*80}{Colors.ENDC}\n")
    
    # Combine stats by metric name
    combined_metrics = {}
    
    for stats in qft_stats + tetris_stats:
        metric = stats['metric']
        if metric not in combined_metrics:
            combined_metrics[metric] = []
        combined_metrics[metric].append(stats)
    
    print(f"{'Metric':<30} {'QFT Δ%':>12} {'Tetris Δ%':>12} {'Avg Δ%':>12}")
    print(f"{'-'*30} {'-'*12} {'-'*12} {'-'*12}")
    
    for metric, stats_list in combined_metrics.items():
        qft_imp = next((s['improvement_mean'] for s in stats_list if s in qft_stats), None)
        tetris_imp = next((s['improvement_mean'] for s in stats_list if s in tetris_stats), None)
        
        if qft_imp is not None and tetris_imp is not None:
            avg_imp = (qft_imp + tetris_imp) / 2
            color = Colors.OKGREEN if avg_imp > 0 else Colors.FAIL
            
            print(f"{metric:<30} {qft_imp:>11.2f}% {tetris_imp:>11.2f}% {color}{avg_imp:>11.2f}%{Colors.ENDC}")
        elif qft_imp is not None:
            print(f"{metric:<30} {qft_imp:>11.2f}% {'N/A':>12} {qft_imp:>11.2f}%")
        elif tetris_imp is not None:
            print(f"{metric:<30} {'N/A':>12} {tetris_imp:>11.2f}% {tetris_imp:>11.2f}%")

def save_detailed_csv(qft_stats, tetris_stats):
    """Save detailed comparison results to CSV."""
    rows = []
    
    for stats in qft_stats:
        row = {
            'Category': 'QFT',
            'Metric': stats['metric'],
            'Higher_Is_Better': stats['higher_is_better'],
            'Num_Circuits': stats['count'],
            'DasAtom_Mean': stats['dasatom_mean'],
            'Ours_Mean': stats['ours_mean'],
            'DasAtom_Median': stats['dasatom_median'],
            'Ours_Median': stats['ours_median'],
            'Mean_Change_Pct': stats['pct_change_mean'],
            'Median_Change_Pct': stats['pct_change_median'],
            'Min_Change_Pct': stats['pct_change_min'],
            'Max_Change_Pct': stats['pct_change_max'],
            'StdDev_Change_Pct': stats['pct_change_std'],
            'Mean_Improvement_Pct': stats['improvement_mean'],
            'Median_Improvement_Pct': stats['improvement_median'],
            'Best_Improvement_Pct': stats['improvement_max'],
            'Worst_Improvement_Pct': stats['improvement_min'],
            'StdDev_Improvement_Pct': stats['improvement_std'],
            'Num_Improved': stats['num_improved'],
            'Num_Degraded': stats['num_degraded'],
            'Num_Same': stats['num_same'],
        }
        rows.append(row)
    
    for stats in tetris_stats:
        row = {
            'Category': 'Tetris',
            'Metric': stats['metric'],
            'Higher_Is_Better': stats['higher_is_better'],
            'Num_Circuits': stats['count'],
            'DasAtom_Mean': stats['dasatom_mean'],
            'Ours_Mean': stats['ours_mean'],
            'DasAtom_Median': stats['dasatom_median'],
            'Ours_Median': stats['ours_median'],
            'Mean_Change_Pct': stats['pct_change_mean'],
            'Median_Change_Pct': stats['pct_change_median'],
            'Min_Change_Pct': stats['pct_change_min'],
            'Max_Change_Pct': stats['pct_change_max'],
            'StdDev_Change_Pct': stats['pct_change_std'],
            'Mean_Improvement_Pct': stats['improvement_mean'],
            'Median_Improvement_Pct': stats['improvement_median'],
            'Best_Improvement_Pct': stats['improvement_max'],
            'Worst_Improvement_Pct': stats['improvement_min'],
            'StdDev_Improvement_Pct': stats['improvement_std'],
            'Num_Improved': stats['num_improved'],
            'Num_Degraded': stats['num_degraded'],
            'Num_Same': stats['num_same'],
        }
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df.to_csv('comparison_detailed_stats.csv', index=False)
    print(f"\n{Colors.OKGREEN}Detailed statistics saved to: comparison_detailed_stats.csv{Colors.ENDC}")

def main():
    print(f"{Colors.BOLD}{Colors.HEADER}")
    print("="*80)
    print("  QUANTUM COMPILER COMPARISON: DasAtom vs Our Compiler".center(80))
    print("="*80)
    print(f"{Colors.ENDC}")
    
    # Load data
    qft_dasatom, qft_ours, tetris_dasatom, tetris_ours = load_data()
    
    if qft_dasatom is None:
        return
    
    # Compare QFT
    qft_stats = compare_category(qft_dasatom, qft_ours, "QFT Benchmarks")
    
    # Compare Tetris
    tetris_stats = compare_category(tetris_dasatom, tetris_ours, "Tetris Benchmarks")
    
    # Overall summary
    generate_summary_report(qft_stats, tetris_stats)
    
    # Save detailed CSV
    save_detailed_csv(qft_stats, tetris_stats)
    
    # Key Insights
    print(f"\n{Colors.BOLD}{Colors.HEADER}{'#'*80}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.WARNING}{'KEY INSIGHTS':^80}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.HEADER}{'#'*80}{Colors.ENDC}\n")
    
    print(f"{Colors.BOLD}1. Gate Parallelization (Positive):{Colors.ENDC}")
    print(f"   • QFT:    {Colors.OKGREEN}67% fewer Gate Cycles{Colors.ENDC} (181 → 47)")
    print(f"   • Tetris: {Colors.OKGREEN}26% fewer Gate Cycles{Colors.ENDC} (726 → 597)")
    print(f"   → Your compiler exploits massive parallelism!\n")
    
    print(f"{Colors.BOLD}2. Atom Movement Overhead (Major Issue):{Colors.ENDC}")
    print(f"   • QFT:    {Colors.FAIL}175% more move distance{Colors.ENDC}, {Colors.FAIL}243% more moves{Colors.ENDC}")
    print(f"   • Tetris: {Colors.FAIL}6400% more move distance{Colors.ENDC}, {Colors.FAIL}6100% more moves{Colors.ENDC}")
    print(f"   → Parallelism comes at cost of excessive shuttling!\n")
    
    print(f"{Colors.BOLD}3. Fidelity Impact:{Colors.ENDC}")
    print(f"   • QFT:    {Colors.WARNING}~0% change{Colors.ENDC} (fidelity neutral)")
    print(f"   • Tetris: {Colors.FAIL}32% fidelity loss{Colors.ENDC} (median)")
    print(f"   → Larger circuits suffer from compounding errors!\n")
    
    print(f"{Colors.BOLD}4. Trade-off Analysis:{Colors.ENDC}")
    print(f"   • {Colors.OKGREEN}Strength:{Colors.ENDC} Faster gate execution (fewer cycles)")
    print(f"   • {Colors.FAIL}Weakness:{Colors.ENDC} Much longer total runtime due to atom movement")
    print(f"   • {Colors.WARNING}Conclusion:{Colors.ENDC} Need smarter qubit placement to reduce shuttling\n")
    
    print(f"\n{Colors.BOLD}{Colors.OKGREEN}Analysis complete!{Colors.ENDC}\n")

if __name__ == '__main__':
    main()
