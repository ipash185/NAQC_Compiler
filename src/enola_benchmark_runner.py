#!/usr/bin/env python3
"""
Enola Benchmark Runner
Runs Enola compiler on QASM circuits and extracts metrics comparable to DasAtom and Method A/B.
"""

import os
import sys
import argparse
import json
import time
import pandas as pd
from pathlib import Path

# Add Enola to path
enola_path = Path(__file__).parent.parent.parent / "Enola-main"
sys.path.insert(0, str(enola_path))

from enola.enola import Enola
import qiskit.qasm2
from qiskit import transpile


def run_enola_on_qasm(qasm_file, arch_size=16, routing_strategy="maximalis_sorted", 
                      trivial_layout=False, r2i=False, use_window=False):
    """
    Run Enola compiler on a single QASM file.
    
    Returns:
        dict: Metrics including num gates, moves, fidelity, time, etc.
    """
    # Read QASM and extract two-qubit gates
    list_gate_two_qubit = []
    with open(qasm_file, 'r') as f:
        qasm_str = f.read()
        # Use QuantumCircuit.from_qasm_str which handles 'p' gate natively
        from qiskit import QuantumCircuit
        circuit = QuantumCircuit.from_qasm_str(qasm_str)
        num_qubits = circuit.num_qubits
        cz_circuit = transpile(circuit, basis_gates=['cz', 'rx', 'ry', 'rz', 'h', 't'])
        instruction = cz_circuit.data
        for ins in instruction:
            if ins.operation.num_qubits == 2:
                list_gate_two_qubit.append((ins.qubits[0]._index, ins.qubits[1]._index))
    
    num_cz_gates = len(list_gate_two_qubit)
    circuit_depth = cz_circuit.depth()
    
    # Create Enola instance
    filename = Path(qasm_file).stem
    
    # Create temp output dir
    temp_dir = Path(__file__).parent / "temp_enola_results"
    temp_dir.mkdir(exist_ok=True)
    
    enola = Enola(
        filename,
        dir=str(temp_dir) + "/",
        trivial_layout=trivial_layout,
        routing_strategy=routing_strategy,
        reverse_to_initial=r2i,
        dependency=True,
        use_window=use_window,
        full_code=True  # Need full code for detailed metrics
    )
    
    enola.setArchitecture([arch_size, arch_size, arch_size, arch_size])
    enola.setProgram(list_gate_two_qubit)
    
    # Run compilation
    start_time = time.time()
    program_list = enola.solve(save_file=True)
    elapsed_time = time.time() - start_time
    
    # Read timing info
    time_file = temp_dir / "time" / f"{filename}_time.json"
    timing_data = {}
    if time_file.exists():
        with open(time_file, 'r') as f:
            timing_data = json.load(f)
    
    # Parse code for detailed metrics
    code_file = temp_dir / "code" / f"{filename}_code_full.json"
    metrics = extract_metrics_from_code(code_file, num_qubits, num_cz_gates, circuit_depth)
    metrics['Elapsed Time (s)'] = elapsed_time
    metrics['QASM File'] = filename
    
    return metrics


def extract_metrics_from_code(code_file, num_qubits, num_cz_gates, circuit_depth):
    """
    Extract metrics from Enola's code output.
    Metrics should be comparable to DasAtom and Method A/B.
    """
    with open(code_file, 'r') as f:
        instructions = json.load(f)
    
    # Initialize counters
    num_rydberg_stages = 0
    num_gates_executed = 0
    num_activate = 0
    num_deactivate = 0
    num_moves = 0
    total_move_duration = 0
    num_transferred_qubits = 0
    total_duration = 0
    
    # Fidelity parameters (matching simulator.py defaults)
    fidelity_2q_gate = 0.995
    fidelity_2q_gate_idle = 1 - (1 - fidelity_2q_gate) / 2
    fidelity_atom_transfer = 0.999
    coherence_time = 1.5e6  # microseconds
    
    fid_2q = 1.0
    fid_2q_idle = 1.0
    fid_transfer = 1.0
    fid_coherence = 1.0
    
    qubit_idle_time = [0.0] * num_qubits
    
    for ins in instructions:
        duration = ins.get("duration", 0)
        total_duration += duration
        ins_type = ins["type"]
        
        if ins_type == "Init":
            continue
        
        elif ins_type == "Rydberg":
            num_rydberg_stages += 1
            gates = ins.get("gates", [])
            if len(gates) > 0:
                num_gates_executed += len(gates)
                # Fidelity from active gates
                fid_2q *= pow(fidelity_2q_gate, len(gates))
                # Fidelity from idle qubits during Rydberg
                num_idle = num_qubits - 2 * len(gates)
                fid_2q_idle *= pow(fidelity_2q_gate_idle, num_idle)
        
        elif ins_type == "Activate":
            num_activate += 1
            pickup_qs = ins.get("pickup_qs", [])
            num_transferred_qubits += len(pickup_qs)
            fid_transfer *= pow(fidelity_atom_transfer, len(pickup_qs))
            # Idle time for non-active qubits
            for i in range(num_qubits):
                if i not in pickup_qs:
                    qubit_idle_time[i] += duration
        
        elif ins_type == "Deactivate":
            num_deactivate += 1
            dropoff_qs = ins.get("dropoff_qs", [])
            num_transferred_qubits += len(dropoff_qs)
            fid_transfer *= pow(fidelity_atom_transfer, len(dropoff_qs))
            # Idle time for non-active qubits
            for i in range(num_qubits):
                if i not in dropoff_qs:
                    qubit_idle_time[i] += duration
        
        elif ins_type == "Move":
            if duration > 1e-4:
                num_moves += 1
                total_move_duration += duration
                # All qubits idle during move
                for i in range(num_qubits):
                    qubit_idle_time[i] += duration
    
    # Compute coherence fidelity
    for t in qubit_idle_time:
        fid_coherence *= (1 - t / coherence_time)
    
    # Total fidelity (realistic model)
    fidelity_realistic = fid_2q * fid_2q_idle * fid_transfer * fid_coherence
    
    # Movement fidelity
    movement_fidelity = fid_transfer
    
    metrics = {
        'Num CZ Gates': num_cz_gates,
        'Circuit Depth': circuit_depth,
        'Num Movement Ops': num_activate + num_deactivate,
        'Num Transferred Qubits': num_transferred_qubits,
        'Num Moves': num_moves,
        'Total Move Distance': total_move_duration,  # Use duration as proxy
        'Num Gate Cycles': num_rydberg_stages,
        'Fidelity (Realistic)': fidelity_realistic,
        'Fidelity (DasAtom Model)': fid_2q * fid_2q_idle,  # Similar to DasAtom's gate-only model
        'Movement Fidelity': movement_fidelity,
        'Total_T (us)': total_duration,
        'Idle Time (us)': sum(qubit_idle_time),
    }
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Run Enola benchmark on QASM circuits")
    parser.add_argument("--qasm-folder", type=str, required=True,
                        help="Folder containing QASM files")
    parser.add_argument("--output-dir", type=str, default="enola_results",
                        help="Output directory for results")
    parser.add_argument("--results-csv", type=str, default=None,
                        help="CSV file to save aggregate results")
    parser.add_argument("--dataset", type=str, default="qft",
                        help="Dataset name (e.g., qft, tetris)")
    parser.add_argument("--arch-size", type=int, default=16,
                        help="Architecture dimension (default: 16)")
    parser.add_argument("--routing-strategy", type=str, default="maximalis_sorted",
                        choices=["mis", "maximalis", "maximalis_sorted"],
                        help="Routing strategy")
    parser.add_argument("--trivial-layout", action="store_true",
                        help="Use trivial layout (no simulated annealing)")
    parser.add_argument("--r2i", action="store_true",
                        help="Return to initial mapping after each Rydberg stage")
    parser.add_argument("--window", action="store_true",
                        help="Restrict MIS vertex count to 1000")
    
    args = parser.parse_args()
    
    # Find all QASM files
    qasm_files = sorted(Path(args.qasm_folder).glob("*.qasm"))
    
    if not qasm_files:
        print(f"[ERROR] No QASM files found in {args.qasm_folder}")
        return
    
    print(f"[INFO] Found {len(qasm_files)} QASM files to process")
    
    results = []
    
    for qasm_file in qasm_files:
        print(f"\n[INFO] Processing {qasm_file.name}...")
        try:
            metrics = run_enola_on_qasm(
                str(qasm_file),
                arch_size=args.arch_size,
                routing_strategy=args.routing_strategy,
                trivial_layout=args.trivial_layout,
                r2i=args.r2i,
                use_window=args.window
            )
            results.append(metrics)
            print(f"[OK] Completed {qasm_file.name}")
            print(f"      Gates: {metrics['Num CZ Gates']}, "
                  f"Fidelity: {metrics['Fidelity (Realistic)']:.6f}, "
                  f"Time: {metrics['Elapsed Time (s)']:.2f}s")
        except Exception as e:
            print(f"[ERROR] Failed to process {qasm_file.name}: {e}")
            import traceback
            traceback.print_exc()
    
    # Save results to CSV
    if results:
        df = pd.DataFrame(results)
        
        # Determine output path
        if args.results_csv:
            csv_path = Path(args.results_csv)
        else:
            csv_path = Path(args.output_dir) / f"enola_{args.dataset}_results.csv"
        
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
        print(f"\n[OK] Results saved to {csv_path}")
        print(f"\nSummary Statistics:")
        print(df.describe())
    else:
        print("[ERROR] No results to save")


if __name__ == "__main__":
    main()
