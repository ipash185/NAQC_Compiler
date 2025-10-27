import pandas as pd
from qiskit.circuit import QuantumCircuit
from qiskit.converters import circuit_to_dag
from itertools import combinations
import os
import random
import math
from qiskit.quantum_info import Statevector, state_fidelity  # <-- state_fidelity is new
import re  # <-- This is new
import numpy as np
from scipy.optimize import linear_sum_assignment  # <-- NEW: For bipartite matching


# --- All helper functions (analyze_qasm_file, sample_max_parallel, etc.) ---
# --- No changes are needed in these functions. They are included for completeness. ---
def analyze_qasm_file(qasm_file_path: str):
    try:
        circuit = QuantumCircuit.from_qasm_file(qasm_file_path)
    except Exception as e: return None, None, 0
    num_qubits = circuit.num_qubits
    if num_qubits < 2: return pd.DataFrame(), pd.DataFrame(), num_qubits
    qubit_pairs = list(combinations(range(num_qubits), 2))
    pair_strings = [f"({min(i, j)}, {max(i, j)})" for i, j in qubit_pairs]
    time_series_columns = []
    dag = circuit_to_dag(circuit)
    for time_step, layer in enumerate(list(dag.layers())):
        op_nodes = layer['graph'].op_nodes()
        if not op_nodes: continue
        current_time_step_data = pd.Series('0', index=pair_strings, name=f"Time {time_step + 1}")
        for op_node in op_nodes:
            gate_qubits = [circuit.qubits.index(q) for q in op_node.qargs]
            if len(gate_qubits) > 1:
                for q1, q2 in combinations(gate_qubits, 2):
                    current_time_step_data.loc[f"({min(q1, q2)}, {max(q1, q2)})"] = 'C'
        time_series_columns.append(current_time_step_data)
    time_series_df = pd.concat(time_series_columns, axis=1) if time_series_columns else pd.DataFrame(index=pd.Index(pair_strings, name='Qubit Pair'))
    return None, time_series_df, num_qubits

def euclid_dist(p1, p2): return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def sample_max_parallel(R, C, r_int, r_blk, m=1000):
    print(f"Packing max pair slots with m={m} trials...")
    random.seed(42)
    best_num, best_slots = 0, []
    for _ in range(m):
        occupied_pos, current_slots = set(), []
        all_starts = [(r, c) for r in range(R) for c in range(C)]; random.shuffle(all_starts)
        for p1 in all_starts:
            if p1 in occupied_pos: continue
            candidates_p2 = [p for p in [(p1[0]+dr, p1[1]+dc) for dr in [-1,0,1] for dc in [-1,0,1] if not (dr==0 and dc==0)] if 0<=p[0]<R and 0<=p[1]<C and euclid_dist(p1,p)<=r_int and p not in occupied_pos]
            if not candidates_p2: continue
            p2 = random.choice(candidates_p2)
            if not any(euclid_dist(p, op) < r_blk for p in [p1,p2] for op in occupied_pos):
                current_slots.append([p1, p2]); occupied_pos.add(p1); occupied_pos.add(p2)
        if len(current_slots) > best_num: best_num, best_slots = len(current_slots), current_slots.copy()
    print(f"Max parallel slots: {best_num} (best config: {best_slots})"); return best_num, best_slots

def find_busiest_timestamp(time_series_table):
    c_counts = time_series_table[time_series_table == 'C'].count()
    if c_counts.empty: return None, []
    busiest_timestamp_name = c_counts.idxmax()
    return busiest_timestamp_name, get_c_pairs_for_timestamp(time_series_table, busiest_timestamp_name)

def create_initial_mapping(busiest_timestamp_pairs, physical_layout):
    return {pair: physical_layout[i] for i, pair in enumerate(busiest_timestamp_pairs) if i < len(physical_layout)}

def get_c_pairs_for_timestamp(time_series_table, timestamp_name):
    if timestamp_name not in time_series_table.columns: return []
    return [tuple(map(int, i.strip('()').split(','))) for i, v in time_series_table[timestamp_name].items() if v == 'C']

# --- PASTE THE NEW FUNCTION HERE ---
def validate_compilation(original_circuit: QuantumCircuit, hardware_instructions: list):
    """
    Validates that the compiled instructions are logically equivalent to the original circuit.
    """
    num_qubits = original_circuit.num_qubits
    
    # 1. Build a new circuit from the compiled instructions
    compiled_circuit = QuantumCircuit(num_qubits)
    for step in hardware_instructions:
        # Find all CZ gate instructions in this step
        cz_gates = re.findall(r"CZ q\[(\d+)\], q\[(\d+)\]", step)
        for q1, q2 in cz_gates:
            compiled_circuit.cz(int(q1), int(q2))
            
    # 2. Simulate both circuits
    original_sv = Statevector(original_circuit)
    compiled_sv = Statevector(compiled_circuit)
    
    # 3. Compare the statevectors
    fidelity = state_fidelity(original_sv, compiled_sv)
    
    print(f"\n--- Validation Result ---")
    print(f"Fidelity between original and compiled circuit: {fidelity:.5f}")
    
    return np.isclose(fidelity, 1.0)

def generate_safe_shuttle_instructions(current_positions, target_positions, R, C):
    instructions = []
    sim_positions = current_positions.copy()
    pos_to_qubit = {v: k for k, v in sim_positions.items()}
    moves_todo = {q: t for q, t in target_positions.items() if sim_positions.get(q) != t}
    while moves_todo:
        clear_moves = {q: t for q, t in moves_todo.items() if t not in pos_to_qubit}
        if clear_moves:
            for qubit, target_pos in clear_moves.items():
                start_pos = sim_positions[qubit]
                instructions.append(f"  SHUTTLE qubit {qubit} from {start_pos} to {target_pos}")
                sim_positions[qubit] = target_pos; pos_to_qubit.pop(start_pos); pos_to_qubit[target_pos] = qubit; moves_todo.pop(qubit)
        elif moves_todo:
            all_grid_pos = set((r, c) for r in range(R) for c in range(C))
            available_temp_spots = all_grid_pos - set(pos_to_qubit.keys())
            if not available_temp_spots:
                instructions.append("  ERROR: No free temporary spot to break movement cycle!"); break
            temp_pos = next(iter(available_temp_spots))
            q_to_break_cycle = next(iter(moves_todo.keys()))
            start_pos = sim_positions[q_to_break_cycle]
            instructions.append(f"  SHUTTLE qubit {q_to_break_cycle} from {start_pos} to {temp_pos} (to break cycle)")
            sim_positions[q_to_break_cycle] = temp_pos; pos_to_qubit.pop(start_pos); pos_to_qubit[temp_pos] = q_to_break_cycle
    return instructions


# --- MODIFIED MAIN FUNCTION (generate_hardware_instructions) ---
# Changes: Added physical_layout arg; replaced random assignment with bipartite matching.
def generate_hardware_instructions(time_series_table, initial_mapping, busiest_pairs, num_qubits, R, C, physical_layout):
    hardware_instructions = []
    current_qubit_positions = {}
    is_first_placement = True

    for timestamp_name in time_series_table.columns:
        instructions_for_this_step = [f"--- Processing {timestamp_name} ---"]
        active_logical_pairs = get_c_pairs_for_timestamp(time_series_table, timestamp_name)
        if not active_logical_pairs:
            instructions_for_this_step.append("No two-qubit 'C' gates in this timestamp. Skipping.")
            hardware_instructions.append("\n".join(instructions_for_this_step)); continue

        # This will be the complete, valid map of where every qubit should end up.
        final_target_positions = {}

        # 1. Determine target positions for ACTIVE qubits (MODIFIED: Look-ahead bias + Bipartite matching)
        active_qubit_targets = {}
        num_active_pairs_to_map = min(len(active_logical_pairs), len(physical_layout))
        
        # NEW: Look-ahead to bias slot selection (next 1-2 layers)
        # Get column index for current timestamp (assuming columns are ordered Time 1,2,... )
        col_idx = list(time_series_table.columns).index(timestamp_name)
        next_cols = time_series_table.columns[col_idx + 1 : col_idx + 3]  # Next 2 columns
        slot_scores = {j: 0 for j in range(len(physical_layout))}
        
        for next_col in next_cols:
            if next_col not in time_series_table.columns: continue
            future_pairs = get_c_pairs_for_timestamp(time_series_table, next_col)
            for j, slot in enumerate(physical_layout):
                slot_pos_set = set(slot)  # {pos1, pos2}
                # Score by overlap: how many future qubits' current pos match this slot
                overlap = sum(1 for pair in future_pairs for q in pair if current_qubit_positions.get(q, (0,0)) in slot_pos_set)
                slot_scores[j] += overlap
        
        # Sort slots by score descending, then sample top for available_slots (bias + random)
        sorted_slot_indices = sorted(slot_scores, key=slot_scores.get, reverse=True)
        biased_slots = [physical_layout[j] for j in sorted_slot_indices[:num_active_pairs_to_map]]
        available_slots = random.sample(biased_slots, num_active_pairs_to_map)  # Keep diversity
        
        active_pairs_to_map = active_logical_pairs[:num_active_pairs_to_map]

        # Build cost matrix (from #1)
        cost_matrix = np.zeros((num_active_pairs_to_map, num_active_pairs_to_map))
        for i, logical_pair in enumerate(active_pairs_to_map):
            q1, q2 = logical_pair
            curr_p1 = current_qubit_positions.get(q1, (0,0))
            curr_p2 = current_qubit_positions.get(q2, (0,0))
            for j, phys_slot in enumerate(available_slots):
                p1, p2 = phys_slot
                cost_matrix[i, j] = euclid_dist(curr_p1, p1) + euclid_dist(curr_p2, p2)

        # Solve assignment (from #1)
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        # Assign based on matching (from #1)
        for i, j in zip(row_ind, col_ind):
            logical_pair = active_pairs_to_map[i]
            phys_slot = available_slots[j]
            active_qubit_targets[logical_pair[0]] = phys_slot[0]
            active_qubit_targets[logical_pair[1]] = phys_slot[1]
        
        final_target_positions.update(active_qubit_targets)

        if is_first_placement:
            instructions_for_this_step.append("[INITIAL PLACEMENT]")
            for qubit, pos in final_target_positions.items():
                instructions_for_this_step.append(f"  PLACE active qubit {qubit} at position {pos}")
            
            idle_qubits = set(range(num_qubits)) - set(final_target_positions.keys())
            available_positions = list(set((r, c) for r in range(R) for c in range(C)) - set(final_target_positions.values()))
            
            chosen_idle_positions = random.sample(available_positions, len(idle_qubits))
            for i, qubit in enumerate(idle_qubits):
                final_target_positions[qubit] = chosen_idle_positions[i]
                instructions_for_this_step.append(f"  PLACE idle qubit {qubit} at position {chosen_idle_positions[i]}")
            
            is_first_placement = False
        else:
            instructions_for_this_step.append("[SHUTTLING]")
            
            # 2. Handle IDLE qubits: find who is displaced and who can stay. (from #2)
            idle_qubits = set(range(num_qubits)) - set(active_qubit_targets.keys())
            evicted_qubits = set()
            
            for q in idle_qubits:
                current_pos = current_qubit_positions[q]
                if current_pos in active_qubit_targets.values():
                    evicted_qubits.add(q)
                else:
                    final_target_positions[q] = current_pos
            
            # 3. Find new homes for the evicted idle qubits (from #2: Greedy closest parking)
            if evicted_qubits:
                all_grid_pos = set((r, c) for r in range(R) for c in range(C))
                available_parking_spots = list(all_grid_pos - set(final_target_positions.values()))
                
                if len(available_parking_spots) < len(evicted_qubits):
                    instructions_for_this_step.append("  ERROR: Not enough free space to move evicted idle qubits!")
                else:
                    def dist_to_closest_evicted(spot):
                        min_d = min(euclid_dist(current_qubit_positions[q], spot) for q in evicted_qubits)
                        return min_d
                    
                    available_parking_spots.sort(key=dist_to_closest_evicted)
                    chosen_parking_spots = available_parking_spots[:len(evicted_qubits)]
                    
                    evicted_list = sorted(evicted_qubits)
                    for i, qubit in enumerate(evicted_list):
                        final_target_positions[qubit] = chosen_parking_spots[i]
                        instructions_for_this_step.append(f"  PARK evicted qubit {qubit} at closest position {chosen_parking_spots[i]}")

            # 4. Generate shuttle moves (unchanged)
            shuttle_instructions = generate_safe_shuttle_instructions(current_qubit_positions, final_target_positions, R, C)
            if not shuttle_instructions: instructions_for_this_step.append("  No shuttling required.")
            else: instructions_for_this_step.extend(shuttle_instructions)

        current_qubit_positions = final_target_positions
        instructions_for_this_step.append(f"[EXECUTE {timestamp_name}]")
        for pair in active_logical_pairs:
            instructions_for_this_step.append(f"  CZ q[{pair[0]}], q[{pair[1]}] (at locations {current_qubit_positions.get(pair[0])}, {current_qubit_positions.get(pair[1])})")
        
        hardware_instructions.append("\n".join(instructions_for_this_step))

    return hardware_instructions

if __name__ == '__main__':
    qasm_content = """
        OPENQASM 2.0; include "qelib1.inc"; qreg q[5];
        cz q[0],q[1]; cz q[3],q[4];
        cz q[1],q[2];
        cz q[2],q[3]; cz q[1],q[4];
        cz q[0],q[2]; cz q[3],q[4];
    """
    file_name = "circuit.qasm"
    with open(file_name, "w") as file: file.write(qasm_content)
    print(f"Created a sample QASM file: '{file_name}'")
    _, time_series_table, num_qubits = analyze_qasm_file(file_name)

    if time_series_table is not None:
        print("\nTime-Series Table:"); print(time_series_table)
        busiest_timestamp, busiest_pairs = find_busiest_timestamp(time_series_table)
        print(f"\nBusiest timestamp: {busiest_timestamp} with pairs: {busiest_pairs}")
        R, C = 10, 10; r_int = 1.5; r_blk = 2.5
        max_parallel, physical_layout = sample_max_parallel(R, C, r_int, r_blk)
        canonical_mapping = create_initial_mapping(busiest_pairs, physical_layout)
        print("\nCanonical Mapping:"); print(canonical_mapping)
        # <-- MODIFIED: Pass physical_layout to function
        final_instructions = generate_hardware_instructions(time_series_table, canonical_mapping, busiest_pairs, num_qubits, R, C, physical_layout)
        for instruction_set in final_instructions:
            print("\n" + instruction_set)
        
        # 1. Load the original circuit object from the QASM file again
        print("\n\n==============================================")
        print("      PERFORMING COMPILATION VALIDATION")
        print("==============================================")
        original_circuit = QuantumCircuit.from_qasm_file(file_name)

        # 2. Call the validation function
        is_correct = validate_compilation(original_circuit, final_instructions)

        # 3. Print a clear, final message
        if is_correct:
            print("\n[SUCCESS] The compiled circuit is logically equivalent to the original circuit.")
        else:
            print("\n[FAILURE] The compiled circuit is NOT logically equivalent. There is a bug in the gate ordering.")