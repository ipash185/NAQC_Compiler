import pandas as pd
from compiler_core import sample_max_parallel, analyze_qasm_file
import os
from qiskit import QuantumCircuit, qasm2
from qiskit.compiler import transpile

def preprocess_circuit(transpiled_circuit: QuantumCircuit):
    num_qubits = transpiled_circuit.num_qubits
    preprocessed_circuit = QuantumCircuit(num_qubits)
    for instruction in transpiled_circuit.data:
        if instruction.operation.num_qubits == 2:
            qubit_indices = [transpiled_circuit.find_bit(q).index for q in instruction.qubits]
            preprocessed_circuit.cz(qubit_indices[0], qubit_indices[1])
    return preprocessed_circuit

def check_qasm_demand(qasm_file, layout_capacity):
    print(f"\nChecking demand for: {qasm_file}")
    if not os.path.exists(qasm_file):
        print("  File not found.")
        return
    
    try:
        circuit = QuantumCircuit.from_qasm_file(qasm_file)
        # We must preprocess/transpile same as benchmark_runner to get accurate gate count
        transpiled = transpile(circuit, basis_gates=['cz', 'h', 's', 't', 'rx', 'ry', 'rz'], optimization_level=0)
        prep = preprocess_circuit(transpiled)
        
        qasm_string = qasm2.dumps(prep)
        with open("temp_diag.qasm", "w") as f: f.write(qasm_string)
        
        _, time_series, _ = analyze_qasm_file("temp_diag.qasm")
        os.remove("temp_diag.qasm")
        
        if time_series is None or time_series.empty:
            print("  No time series generated.")
            return

        max_demand = 0
        for col in time_series.columns:
            active = (time_series[col] == 'C').sum()
            if active > max_demand:
                max_demand = active
        
        print(f"  Max parallel gates required: {max_demand}")
        print(f"  Fits in layout ({layout_capacity})? {'YES' if max_demand <= layout_capacity else 'NO'}")
        
    except Exception as e:
        print(f"  Error analyzing: {e}")

def main():
    R, C = 11, 11
    r_blk = 4.0
    r_int = 2.0
    
    print(f"Grid: {R}x{C}, r_blk={r_blk}, r_int={r_int}")
    
    # 1. Check physical layout capacity
    print("Sampling max parallel slots (static layout MIS)...")
    num_slots, slots = sample_max_parallel(R, C, r_int, r_blk, m=1000)
    print(f"Max parallel slots found: {num_slots}")
    
    # 2. Check qft_20 demand
    check_qasm_demand("filtered_qft/qft_20.qasm", num_slots)
    check_qasm_demand("filtered_qft/qft_30.qasm", num_slots)
    check_qasm_demand("filtered_qft/qft_40.qasm", num_slots)

if __name__ == "__main__":
    main()
