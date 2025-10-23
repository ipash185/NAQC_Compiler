# benchmark_runner.py

import os
import time
import pandas as pd
from qiskit.circuit.library import QFT
from qiskit import QuantumCircuit
from qiskit import qasm2  # <-- IMPORT THE NEW MODULE
import re
import numpy as np

# --- IMPORTANT: Import the functions from your compiler core ---
from compiler_core import (
    analyze_qasm_file,
    find_busiest_timestamp,
    sample_max_parallel,
    create_initial_mapping,
    generate_hardware_instructions
)

def generate_benchmarks(output_dir="benchmarks"):
    """Generates a set of QASM benchmark files for the experiment."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")
        
    # Generate QFT circuits of different sizes
    for num_qubits in [4, 5, 6, 7, 8]: # Add more sizes as needed
        filename = f"{output_dir}/qft_{num_qubits}q.qasm"
        if not os.path.exists(filename):
             # QFT with do_swaps=False is a common benchmark structure
             qft_circuit = QFT(num_qubits=num_qubits, do_swaps=False).decompose()
             
             # Use the new qasm2.dump method to write to a file
             with open(filename, "w") as f:
                 qasm2.dump(qft_circuit, f)
                 
             print(f"Generated {filename}")
             

def calculate_dasatom_metrics(final_instructions, num_qubits, num_cz_gates):
    """
    Calculates performance metrics using the exact models from the DasAtom paper.
    """
    # --- 1. Hardware Parameters from Table I ---
    params = {
        "T2": 1.5,           # Coherence time (s)
        "f_cz": 0.995,       # CZ gate fidelity
        "f_trans": 1.0,      # Atom transfer fidelity
        "t_cz": 0.2e-6,      # CZ gate duration (s)
        "t_trans": 20e-6,    # Atom transfer duration (s)
        "v": 0.55,           # Atom speed (um/us) -> same as (m/s)
    }

    # --- 2. Parse Instructions to get h, s, and D ---
    h_depth = 0
    s_shuttle_count = 0
    D_total_max_dist = 0.0

    for step in final_instructions:
        if "[EXECUTE" in step:
            h_depth += 1
        
        if "[SHUTTLING]" in step:
            shuttles_in_step = re.findall(r"SHUTTLE qubit \d+ from \((.*?)\) to \((.*?)\)", step)
            if not shuttles_in_step:
                continue
            
            max_dist_in_step = 0.0
            for start_str, target_str in shuttles_in_step:
                s_shuttle_count += 1
                start_coords = [float(c.strip()) for c in start_str.split(',')]
                target_coords = [float(c.strip()) for c in target_str.split(',')]
                
                # Euclidean distance in um (assuming coords are scaled by d=3um)
                dist = np.sqrt((start_coords[0] - target_coords[0])**2 + (start_coords[1] - target_coords[1])**2) * 3.0
                
                if dist > max_dist_in_step:
                    max_dist_in_step = dist
            
            D_total_max_dist += max_dist_in_step

    # --- 3. Calculate Derived Metrics using DasAtom Formulas ---
    # Total execution time T (in seconds)
    # Note: D is in um, v is in um/us. D/v gives time in us. Convert to s.
    T_total_time = (h_depth * params["t_cz"]) + (s_shuttle_count * params["t_trans"]) + ((D_total_max_dist / params["v"]) * 1e-6)
    
    # Qubit idle time T_idle (in seconds)
    T_idle = (num_qubits * T_total_time) - (num_cz_gates * params["t_cz"])
    
    # Fidelity P(C)
    m_cz_gates = num_cz_gates
    fidelity = np.exp(-T_idle / params["T2"]) * (params["f_cz"] ** m_cz_gates) * (params["f_trans"] ** s_shuttle_count)

    return {
        "depth": h_depth,
        "shuttle_count": s_shuttle_count,
        "das_fidelity": fidelity,
        "das_total_time_s": T_total_time,
        "das_idle_time_s": T_idle,
        "das_total_dist_um": D_total_max_dist
    }


# In benchmark_runner.py

def run_benchmark(qasm_file_path, R, C, r_int, r_blk):
    """
    UPDATED to use the DasAtom metrics for a valid comparison.
    """
    print(f"  Compiling {os.path.basename(qasm_file_path)}...")
    
    # --- Part 1: Run your compiler (no changes here) ---
    start_time = time.time()
    
    _, time_series, num_qubits = analyze_qasm_file(qasm_file_path)
    if time_series is None or time_series.empty: return None
    busiest_timestamp, busiest_pairs = find_busiest_timestamp(time_series)
    max_parallel, physical_layout = sample_max_parallel(R, C, r_int, r_blk, m=100)
    canonical_mapping = create_initial_mapping(busiest_pairs, physical_layout)
    final_instructions = generate_hardware_instructions(time_series, canonical_mapping, busiest_pairs, num_qubits, R, C)
    
    end_time = time.time()
    compilation_time = end_time - start_time
    
    # --- Part 2: Calculate metrics using the new function ---
    
    # We need the original number of CZ gates
    original_circuit = QuantumCircuit.from_qasm_file(qasm_file_path)
    num_cz_gates = original_circuit.count_ops().get('cz', 0)

    # Call the DasAtom metric calculator
    das_metrics = calculate_dasatom_metrics(final_instructions, num_qubits, num_cz_gates)
    
    # --- Part 3: Combine all stats for the report ---
    all_stats = {
        'circuit_name': os.path.splitext(os.path.basename(qasm_file_path))[0],
        'num_qubits': num_qubits,
        'original_cz_count': num_cz_gates,
        'compilation_time': compilation_time,
        'depth': das_metrics['depth'],
        'shuttle_count': das_metrics['shuttle_count'],
        'fidelity': das_metrics['das_fidelity'] # This is the new, comparable fidelity
    }
    
    return all_stats

# In benchmark_runner.py

def main_experiment():
    """UPDATED to display the new metric columns."""
    benchmark_dir = "../dasatom/DasAtom-main/Data/qiskit-bench/qft/qft_small"
    # ... (generate_benchmarks call is the same) ...
    results = []
    
    # ... (hardware params and loop are the same) ...
    for filename in sorted(os.listdir(benchmark_dir)):
        if filename.endswith(".qasm"):
            qasm_path = os.path.join(benchmark_dir, filename)
            # The run_benchmark function now returns all the correct stats
            stats = run_benchmark(qasm_path, R=15, C=15, r_int=1.5, r_blk=2.5)
            if stats:
                results.append(stats)
                
    df = pd.DataFrame(results)
    # Define the columns for the final report table
    report_columns = [
        'circuit_name', 
        'num_qubits', 
        'original_cz_count',
        'compilation_time', 
        'depth', 
        'shuttle_count', 
        'fidelity'
    ]
    df = df[report_columns]
    
    print("\n\n--- FINAL BENCHMARK RESULTS (using DasAtom Models) ---")
    print(df.to_string())
    
    df.to_csv("compiler_results.csv", index=False)
    print("\nResults saved to compiler_results.csv")

if __name__ == '__main__':
    main_experiment()