"""
Quick Demo: Visualize Qubit Movement

This script runs the benchmark and generates visualizations of qubit movement.
"""

import subprocess
import sys
from pathlib import Path

def run_visualization_demo():
    print("="*70)
    print("QUBIT MOVEMENT VISUALIZATION DEMO")
    print("="*70)
    
    # Step 1: Run benchmark to generate hardware instructions
    print("\n[Step 1/3] Running benchmark to generate hardware instructions...")
    print("This will compile a single circuit and save the movement data.")
    
    try:
        result = subprocess.run(
            [sys.executable, "benchmark_runner.py"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            timeout=60
        )
        
        if result.returncode == 0:
            print("[OK] Benchmark completed successfully")
        else:
            print(f"[WARN] Benchmark had issues:\n{result.stderr}")
            return

    except subprocess.TimeoutExpired:
        print("[WARN] Benchmark timed out")
        return
    except Exception as e:
        print(f"[WARN] Error running benchmark: {e}")
        return

    # Step 2: Check if instructions file was created
    print("\n[Step 2/3] Checking for hardware instructions file...")

    if not Path("hardware_instructions.txt").exists():
        print("[WARN] hardware_instructions.txt not found!")
        print("Please ensure benchmark_runner.py ran successfully.")
        return

    print("[OK] Found hardware_instructions.txt")
    
    # Step 3: Generate visualizations
    print("\n[Step 3/3] Generating visualizations...")
    
    try:
        from visualize_movement import visualize_from_file
        visualize_from_file()
        
        print("\n" + "="*70)
        print("[DONE] VISUALIZATION COMPLETE!")
        print("="*70)
        print("\nGenerated files:")
        print("  - qubit_movement_static.png  : Grid of snapshots")
        print("  - qubit_heatmap.png          : Occupancy heatmap")
        print("  - qubit_movement.gif         : Animated timeline")
        print("\nOpen these files to analyze qubit movement patterns.")
        print("="*70)

    except Exception as e:
        print(f"[WARN] Error generating visualizations: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_visualization_demo()
