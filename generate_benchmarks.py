# generate_benchmarks.py (Corrected Version)

import os
from qiskit import QuantumCircuit, qasm2
from qiskit.circuit.library import QFT, GroverOperator
from qiskit.compiler import transpile # <-- IMPORTANT IMPORT

def create_all_benchmarks(output_dir="benchmarks"):
    """
    Creates a directory and fills it with various QASM benchmark circuits,
    all transpiled to a standard 'cz' basis.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")

    # Define the basis gates for our compiler
    basis_gates = ['u', 'cz']

    # --- 1. Quantum Fourier Transform (QFT) Circuits ---
    print("\n--- Generating QFT Circuits ---")
    for num_qubits in [4, 5, 6, 7, 8]:
        filename = f"{output_dir}/qft_{num_qubits}q.qasm"
        if not os.path.exists(filename):
            circuit = QFT(num_qubits=num_qubits, do_swaps=False).decompose()
            
            # --- FIX: Transpile the circuit to the correct basis ---
            transpiled_circuit = transpile(circuit, basis_gates=basis_gates)
            
            with open(filename, "w") as f:
                qasm2.dump(transpiled_circuit, f)
            print(f"Generated {filename}")

    # --- 2. Grover's Algorithm Circuits ---
    print("\n--- Generating Grover's Algorithm Circuits ---")
    for num_qubits in [4, 5]:
        filename = f"{output_dir}/grover_{num_qubits}q.qasm"
        if not os.path.exists(filename):
            oracle = QuantumCircuit(num_qubits)
            oracle.mcx(list(range(num_qubits-1)), num_qubits-1)
            grover_op = GroverOperator(oracle).decompose()
            
            # --- FIX: Ensure Grover is also in the correct basis ---
            transpiled_circuit = transpile(grover_op, basis_gates=basis_gates)

            with open(filename, "w") as f:
                qasm2.dump(transpiled_circuit, f)
            print(f"Generated {filename}")

    # --- 3. Arithmetic Circuits (e.g., Adders) ---
    print("\n--- Generating Arithmetic Circuits ---")
    filename = f"{output_dir}/adder_4q.qasm"
    if not os.path.exists(filename):
        circuit = QuantumCircuit(4, 2)
        circuit.ccx(0, 1, 2); circuit.cx(0, 1)
        circuit.ccx(1, 2, 3); circuit.cx(1, 2)
        circuit.measure([2,3], [0,1])
        
        # --- FIX: Ensure Adder is also in the correct basis ---
        transpiled_circuit = transpile(circuit, basis_gates=basis_gates)
        
        with open(filename, "w") as f:
            qasm2.dump(transpiled_circuit, f)
        print(f"Generated {filename}")

    print("\nAll benchmark circuits have been regenerated successfully.")


if __name__ == '__main__':
    # It's a good idea to remove the old benchmarks first to avoid confusion
    if os.path.exists("benchmarks"):
        import shutil
        shutil.rmtree("benchmarks")
        print("Removed existing benchmarks directory to ensure fresh generation.")
        
    create_all_benchmarks()