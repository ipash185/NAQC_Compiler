# benchmark_runner.py (Corrected to pass 'physical_layout')

import os
import time
import pandas as pd
import numpy as np
import re
from qiskit import QuantumCircuit, qasm2
from qiskit.compiler import transpile

# --- Import from compiler_core ---
from compiler_core import (
    analyze_qasm_file, find_busiest_timestamp, sample_max_parallel,
    create_initial_mapping, generate_hardware_instructions
)


def preprocess_circuit(transpiled_circuit: QuantumCircuit):
    num_qubits = transpiled_circuit.num_qubits
    preprocessed_circuit = QuantumCircuit(num_qubits)
    for instruction in transpiled_circuit.data:
        if instruction.operation.num_qubits == 2:
            qubit_indices = [transpiled_circuit.find_bit(q).index for q in instruction.qubits]
            preprocessed_circuit.cz(qubit_indices[0], qubit_indices[1])
    return preprocessed_circuit

def calculate_dasatom_metrics(final_instructions, transpiled_circuit, preprocessed_circuit):
    num_qubits = transpiled_circuit.num_qubits
    num_cz_gates = transpiled_circuit.count_ops().get('cz', 0)
    params_optimistic = {"T2": 1.5e6, "f_cz": 0.995, "f_trans": 1.0, "t_cz": 0.2, "t_trans": 20, "v": 0.55, "d_atom": 3.0}
    params_realistic = {**params_optimistic, "f_trans": 0.999}

    # --- Calculation Logic (no changes here) ---
    h_depth = 0; s_shuttle_count = 0; num_movement_ops = 0; D_total_max_dist = 0.0
    for step in final_instructions:
        if "[EXECUTE" in step: h_depth += 1
        if "[SHUTTLING]" in step:
            shuttles_in_step = re.findall(r"SHUTTLE qubit \d+ from \((.*?)\) to \((.*?)\)", step)
            if not shuttles_in_step: continue
            num_movement_ops += 1; max_dist_in_step = 0.0
            for start_str, target_str in shuttles_in_step:
                s_shuttle_count += 1
                start_coords = [float(c.strip()) for c in start_str.split(',')]; target_coords = [float(c.strip()) for c in target_str.split(',')]
                dist = np.sqrt((start_coords[0] - target_coords[0])**2 + (start_coords[1] - target_coords[1])**2) * params_optimistic["d_atom"]
                if dist > max_dist_in_step: max_dist_in_step = dist
            D_total_max_dist += max_dist_in_step
    t_move = (num_movement_ops * 4 * params_optimistic["t_trans"]) + (D_total_max_dist / params_optimistic["v"])
    T_total_time = (h_depth * params_optimistic["t_cz"]) + t_move
    T_idle = (num_qubits * T_total_time) - (num_cz_gates * params_optimistic["t_cz"])
    num_transfers = num_movement_ops * 4
    fidelity_optimistic = np.exp(-T_idle / params_optimistic["T2"]) * (params_optimistic["f_cz"] ** num_cz_gates) * (params_optimistic["f_trans"] ** num_transfers)
    fidelity_realistic = np.exp(-T_idle / params_realistic["T2"]) * (params_realistic["f_cz"] ** num_cz_gates) * (params_realistic["f_trans"] ** num_transfers)
    movement_fidelity = np.exp(-t_move / params_optimistic["T2"])
    return {
        "Circuit Depth": preprocessed_circuit.depth(),
        "Fidelity (DasAtom Model)": fidelity_optimistic,
        "Fidelity (Realistic)": fidelity_realistic,
        "Movement Fidelity": movement_fidelity, "Num Movement Ops": num_movement_ops,
        "Num Transferred Qubits": num_transfers, "Num Moves": s_shuttle_count, "Total Move Distance": D_total_max_dist,
        "Num Gate Cycles": h_depth, "Total_T (us)": T_total_time, "Idle Time (us)": T_idle
    }

def run_benchmark(qasm_file_path, R, C, r_int, r_blk):
    print(f"  Processing {os.path.basename(qasm_file_path)}...")
    original_circuit = QuantumCircuit.from_qasm_file(qasm_file_path)
    
    dasatom_basis = ['cz', 'h', 's', 't', 'rx', 'ry', 'rz']
    transpiled_circuit = transpile(original_circuit, basis_gates=dasatom_basis, optimization_level=0)
    
    preprocessed_circuit_for_compiler = preprocess_circuit(transpiled_circuit)
    if not preprocessed_circuit_for_compiler.data:
        print(f"    Skipping: No two-qubit gates after preprocessing.")
        return None
    qasm_string = qasm2.dumps(preprocessed_circuit_for_compiler)
    with open("temp_preprocessed.qasm", "w") as f: f.write(qasm_string)
    start_time = time.time()
    _, time_series, num_qubits = analyze_qasm_file("temp_preprocessed.qasm")
    if time_series is None or time_series.empty: 
        os.remove("temp_preprocessed.qasm"); return None
    busiest_timestamp, busiest_pairs = find_busiest_timestamp(time_series)
    
    # Generate single optimized layout
    max_parallel, physical_layout = sample_max_parallel(R, C, r_int, r_blk, m=100)
    
    canonical_mapping = create_initial_mapping(busiest_pairs, physical_layout)
    
    # Pass layout and blockade radius to compiler
    final_instructions = generate_hardware_instructions(time_series, canonical_mapping, busiest_pairs, num_qubits, R, C, physical_layout, r_blk)
    
    end_time = time.time()
    os.remove("temp_preprocessed.qasm")
    das_metrics = calculate_dasatom_metrics(final_instructions, transpiled_circuit, preprocessed_circuit_for_compiler)
    all_stats = {
        "QASM File": os.path.basename(qasm_file_path),
        "Num Qubit": num_qubits,
        "Num CZ Gates": transpiled_circuit.count_ops().get('cz', 0),
        **das_metrics,
        "Elapsed Time (s)": end_time - start_time,
        "instructions": final_instructions  # Save for visualization
    }
    return all_stats

def main_experiment(circuit_folder_path):
    if not os.path.isdir(circuit_folder_path):
        print(f"Error: Directory '{circuit_folder_path}' not found."); return
    results = []
    R, C, r_int, r_blk = 15, 15, 2, 4
    
    # Create instructions output directory
    instructions_dir = "instruction_logs"
    os.makedirs(instructions_dir, exist_ok=True)
    
    for filename in sorted(os.listdir(circuit_folder_path)):
        if filename.endswith(".qasm"):
            qasm_path = os.path.join(circuit_folder_path, filename)
            stats = run_benchmark(qasm_path, R, C, r_int, r_blk)
            if stats:
                # Save hardware instructions for this circuit
                if 'instructions' in stats:
                    circuit_name = os.path.splitext(filename)[0]
                    instruction_file = os.path.join(instructions_dir, f"{circuit_name}_instructions.txt")
                    with open(instruction_file, "w") as f:
                        f.write("\n".join(stats['instructions']))
                results.append(stats)
    if not results: print("No valid .qasm files processed."); return
    df = pd.DataFrame(results)
    report_columns = [
        "QASM File", "Num Qubit", "Num CZ Gates", "Circuit Depth", "Fidelity (DasAtom Model)", "Fidelity (Realistic)",
        "Movement Fidelity", "Num Movement Ops", "Num Transferred Qubits", "Num Moves",
        "Total Move Distance", "Num Gate Cycles", "Num Partitions", "Elapsed Time (s)", 
        "Total_T (us)", "Idle Time (us)"
    ]
    df["Num Partitions"] = df["Num Gate Cycles"]
    
    # Remove instructions column before saving CSV
    df = df[report_columns]
    df.to_csv("qft_compiler_results_newparam_right_filled_dynamic_layout_rft_hungarian.csv", index=False)
    print(f"\n✓ Results saved to qft_compiler_results_newparam_right_filled_dynamic_layout_rft_hungarian.csv")
    print(f"✓ Hardware instructions for {len(results)} circuits saved to '{instructions_dir}/' directory")

if __name__ == '__main__':
    user_qasm_folder = "../dasatom/DasAtom-main/Data/qiskit-bench/qft/qft_small"
    # user_qasm_folder = "../dasatom/DasAtom-main/Data/Q_Tetris"
    main_experiment(user_qasm_folder)