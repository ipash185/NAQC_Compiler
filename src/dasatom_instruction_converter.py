"""
DasAtom Hardware Instruction Converter
Converts DasAtom's movement_list and embeddings into a text-based instruction format
compatible with our visualization tools.
"""

import os
import sys
import json
import math

# Add DasAtom to path (use relative join without a leading slash)
dasatom_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'dasatom', 'DasAtom-main'))

if dasatom_path not in sys.path:
    sys.path.insert(0, dasatom_path)

from DasAtom_fun import (
    CreateCircuitFromQASM, get_2q_gates_list, gates_list_to_QC,
    get_qubits_num, generate_grid_with_Rb, partition_from_DAG,
    get_embeddings, get_parallel_gates, compute_fidelity
)
from Enola.route import QuantumRouter


def convert_dasatom_to_instructions(qasm_path, output_file, R=15, C=15, r_int=2):
    """
    Process a QASM file using DasAtom and convert its output to our instruction format.
    
    Args:
        qasm_path: Path to the QASM file
        output_file: Path to save the instruction text file
        R, C: Grid dimensions
        r_int: Interaction radius
    """
    instructions = []
    
    # Extract circuit name
    circuit_name = os.path.splitext(os.path.basename(qasm_path))[0]
    
    # 1. Load and process circuit using DasAtom
    qasm_circuit = CreateCircuitFromQASM(os.path.basename(qasm_path), os.path.dirname(qasm_path))
    two_qubit_gates_list = get_2q_gates_list(qasm_circuit)
    
    if not two_qubit_gates_list:
        print(f"  ⚠ No CZ gates found in {circuit_name}")
        return False
    
    qc_object, dag_object = gates_list_to_QC(two_qubit_gates_list)
    num_qubits = get_qubits_num(two_qubit_gates_list)
    grid_size = math.ceil(math.sqrt(num_qubits))
    
    # 2. Generate coupling graph
    coupling_graph = generate_grid_with_Rb(grid_size, grid_size, r_int)
    
    # 3. Partition circuit
    partitioned_gates = partition_from_DAG(dag_object, coupling_graph)
    
    # 4. Generate embeddings
    embeddings, extended_positions = get_embeddings(
        partitioned_gates,
        coupling_graph,
        num_qubits,
        grid_size,
        r_int
    )
    
    # Update grid size if extended
    if extended_positions:
        grid_size += len(extended_positions)
    
    # 5. Setup router to get movements
    router = QuantumRouter(
        num_qubits, embeddings, partitioned_gates, [grid_size, grid_size]
    )
    router.run()
    
    # 6. Generate parallel gates for each partition
    parallel_gate_groups = []
    for i in range(len(partitioned_gates)):
        gates = get_parallel_gates(
            partitioned_gates[i],
            coupling_graph,
            embeddings[i],
            r_int * 2
        )
        parallel_gate_groups.append(gates)
    
    # 7. Convert to instruction format
    timestamp_counter = 1
    
    # Process each partition
    for partition_idx in range(len(embeddings)):
        # Get current embedding (qubit positions)
        current_embedding = embeddings[partition_idx]
        
        # Initial placement for first partition
        if partition_idx == 0:
            instructions.append(f"--- Processing Time {timestamp_counter} ---")
            instructions.append("[INITIAL PLACEMENT]")
            for qubit_idx, pos in enumerate(current_embedding):
                r, c = pos
                instructions.append(f"  PLACE qubit {qubit_idx} at position ({r}, {c})")
            timestamp_counter += 1
        
        # Execute gates for this partition - EACH parallel group is a separate timestep
        for gate_group in parallel_gate_groups[partition_idx]:
            instructions.append(f"--- Processing Time {timestamp_counter} ---")
            instructions.append(f"[EXECUTE Time {timestamp_counter}]")
            for gate in gate_group:
                q1, q2 = gate
                pos1 = current_embedding[q1]
                pos2 = current_embedding[q2]
                instructions.append(f"  CZ q[{q1}], q[{q2}] (at locations {tuple(pos1)}, {tuple(pos2)})")
            timestamp_counter += 1
        
        # Movement to next partition (if not the last partition)
        if partition_idx < len(router.movement_list) and router.movement_list[partition_idx]:
            movements = router.movement_list[partition_idx]
            
            # Process each movement batch (each batch is a separate timestep)
            for move_batch in movements:
                instructions.append(f"--- Processing Time {timestamp_counter} ---")
                instructions.append("[SHUTTLING]")
                for move in move_batch:
                    qubit_id = move[0]
                    from_pos = move[1]
                    to_pos = move[2]
                    instructions.append(f"  SHUTTLE qubit {qubit_id} from {from_pos} to {to_pos}")
                timestamp_counter += 1
    
    # Save to file
    with open(output_file, 'w') as f:
        f.write('\n'.join(instructions))
    
    return True


def process_all_circuits(qasm_folder, output_dir='dasatom_instruction_logs'):
    """
    Process all QASM files in a folder and generate instruction files for each.
    
    Args:
        qasm_folder: Folder containing QASM files
        output_dir: Directory to save instruction files
    """
    os.makedirs(output_dir, exist_ok=True)
    
    qasm_files = sorted([f for f in os.listdir(qasm_folder) if f.endswith('.qasm')])
    
    if not qasm_files:
        print(f"❌ No QASM files found in {qasm_folder}")
        return
    
    print(f"🔍 Found {len(qasm_files)} QASM files to process...\n")
    
    success_count = 0
    for qasm_file in qasm_files:
        circuit_name = os.path.splitext(qasm_file)[0]
        qasm_path = os.path.join(qasm_folder, qasm_file)
        output_file = os.path.join(output_dir, f"{circuit_name}_instructions.txt")
        
        print(f"Processing: {circuit_name}...", end=' ')
        
        try:
            if convert_dasatom_to_instructions(qasm_path, output_file):
                print("✓")
                success_count += 1
            else:
                print("⚠ Skipped")
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print(f"\n✅ Successfully processed {success_count}/{len(qasm_files)} circuits")
    print(f"✓ Instructions saved to '{output_dir}/' directory")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Convert DasAtom outputs to instruction format")
    parser.add_argument('--qasm-folder', type=str, 
                       default='../dasatom/DasAtom-main/Data/qiskit-bench/qft/qft_small',
                       help='Path to folder containing QASM files')
    parser.add_argument('--output-dir', type=str, default='dasatom_instruction_logs',
                       help='Directory to save instruction files')
    
    args = parser.parse_args()
    
    print("="*70)
    print("  DASATOM INSTRUCTION CONVERTER")
    print("="*70 + "\n")
    
    process_all_circuits(args.qasm_folder, args.output_dir)
