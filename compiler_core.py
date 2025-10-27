# compiler_core.py (UPGRADED: Intelligent Planner Version)

import pandas as pd
from qiskit.circuit import QuantumCircuit
from qiskit.converters import circuit_to_dag
from itertools import combinations
import os
import random
import math
import numpy as np
from scipy.optimize import linear_sum_assignment # <-- The key import for intelligent assignment

# --- All helper functions (analyze_qasm_file, etc.) are unchanged ---
# ... (These functions are standard and do not need modification) ...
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
            # Handle potential Qiskit version differences in qubit access
            try:
                gate_qubits = [circuit.find_bit(q).index for q in op_node.qargs]
            except:
                gate_qubits = [q.index for q in op_node.qargs]

            if len(gate_qubits) > 1:
                for q1, q2 in combinations(gate_qubits, 2):
                    current_time_step_data.loc[f"({min(q1, q2)}, {max(q1, q2)})"] = 'C'
        time_series_columns.append(current_time_step_data)
    time_series_df = pd.concat(time_series_columns, axis=1) if time_series_columns else pd.DataFrame(index=pd.Index(pair_strings, name='Qubit Pair'))
    return None, time_series_df, num_qubits

def euclid_dist(p1, p2): return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def sample_max_parallel(R, C, r_int, r_blk, m=1000):
    # print(f"Packing max pair slots with m={m} trials...")
    random.seed(42) # Ensure determinism for this part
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
    # print(f"Max parallel slots: {best_num} (best config: {best_slots})")
    return best_num, best_slots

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

def generate_safe_shuttle_instructions(current_positions, target_positions, R, C):
    # This routing logic is unchanged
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


# --- THIS IS THE FULLY UPGRADED, STATE-OF-THE-ART COMPILER LOGIC ---
def generate_hardware_instructions(time_series_table, canonical_mapping, busiest_pairs, num_qubits, R, C, physical_layout):
    hardware_instructions = []
    current_qubit_positions = {}
    is_first_placement = True

    for timestamp_name in time_series_table.columns:
        instructions_for_this_step = [f"--- Processing {timestamp_name} ---"]
        active_logical_pairs = get_c_pairs_for_timestamp(time_series_table, timestamp_name)
        if not active_logical_pairs:
            instructions_for_this_step.append("No two-qubit 'C' gates in this timestamp. Skipping.")
            hardware_instructions.append("\n".join(instructions_for_this_step)); continue

        final_target_positions = {}
        active_qubit_targets = {}
        
        num_active_pairs_to_map = min(len(active_logical_pairs), len(physical_layout))
        active_pairs_to_map = active_logical_pairs[:num_active_pairs_to_map]

        # --- TIER 2 UPGRADE: Cost-Aware Lookahead ---
        slot_scores = {j: 0 for j in range(len(physical_layout))}
        if not is_first_placement:
            col_idx = list(time_series_table.columns).index(timestamp_name)
            lookahead_depth = 3
            weights = [1.0, 0.5, 0.25] # Give more weight to more immediate future layers

            for i in range(lookahead_depth):
                if col_idx + 1 + i >= len(time_series_table.columns): break
                next_col = time_series_table.columns[col_idx + 1 + i]
                future_pairs = get_c_pairs_for_timestamp(time_series_table, next_col)

                for j, slot in enumerate(physical_layout):
                    s1, s2 = slot
                    # Score is higher for slots that are CHEAPER to move future gates into
                    for q_pair in future_pairs:
                        qA, qB = q_pair
                        posA = current_qubit_positions.get(qA, (R/2, C/2)) # Default to center if not placed
                        posB = current_qubit_positions.get(qB, (R/2, C/2))
                        
                        cost = min(euclid_dist(posA, s1) + euclid_dist(posB, s2), 
                                   euclid_dist(posA, s2) + euclid_dist(posB, s1))
                        
                        # Add inverse cost (higher score for lower cost)
                        score = 1 / (cost + 0.1) 
                        slot_scores[j] += weights[i] * score
        
        sorted_slot_indices = sorted(slot_scores, key=slot_scores.get, reverse=True)
        candidate_slots = [physical_layout[i] for i in sorted_slot_indices[:num_active_pairs_to_map]]

        # --- TIER 1 UPGRADE: Intelligent Assignment (Hungarian Algorithm) ---
        cost_matrix = np.zeros((num_active_pairs_to_map, num_active_pairs_to_map))
        for i, logical_pair in enumerate(active_pairs_to_map):
            q1, q2 = logical_pair
            curr_p1 = current_qubit_positions.get(q1, (R/2, C/2))
            curr_p2 = current_qubit_positions.get(q2, (R/2, C/2))
            for j, phys_slot in enumerate(candidate_slots):
                s1, s2 = phys_slot
                cost1 = euclid_dist(curr_p1, s1) + euclid_dist(curr_p2, s2)
                cost2 = euclid_dist(curr_p1, s2) + euclid_dist(curr_p2, s1)
                cost_matrix[i, j] = min(cost1, cost2)

        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        for i, j in zip(row_ind, col_ind):
            logical_pair = active_pairs_to_map[i]
            phys_slot = candidate_slots[j]
            # Check which orientation is cheaper for the final assignment
            q1, q2 = logical_pair
            curr_p1 = current_qubit_positions.get(q1, (R/2, C/2))
            curr_p2 = current_qubit_positions.get(q2, (R/2, C/2))
            s1, s2 = phys_slot
            if euclid_dist(curr_p1, s1) + euclid_dist(curr_p2, s2) < euclid_dist(curr_p1, s2) + euclid_dist(curr_p2, s1):
                active_qubit_targets[q1], active_qubit_targets[q2] = s1, s2
            else:
                active_qubit_targets[q1], active_qubit_targets[q2] = s2, s1
        
        final_target_positions.update(active_qubit_targets)

        if is_first_placement:
            # Initial placement is the same, but now benefits from the optimal assignment
            instructions_for_this_step.append("[INITIAL PLACEMENT]")
            for qubit, pos in final_target_positions.items():
                instructions_for_this_step.append(f"  PLACE active qubit {qubit} at position {pos}")
            
            idle_qubits = set(range(num_qubits)) - set(final_target_positions.keys())
            available_positions = list(set((r, c) for r in range(R) for c in range(C)) - set(final_target_positions.values()))
            # For first placement, random assignment of idle qubits is fine
            chosen_idle_positions = random.sample(available_positions, len(idle_qubits))
            for i, qubit in enumerate(idle_qubits):
                final_target_positions[qubit] = chosen_idle_positions[i]
                instructions_for_this_step.append(f"  PLACE idle qubit {qubit} at position {chosen_idle_positions[i]}")
            
            is_first_placement = False
        else:
            instructions_for_this_step.append("[SHUTTLING]")
            
            idle_qubits = set(range(num_qubits)) - set(active_qubit_targets.keys())
            evicted_qubits = set()
            for q in idle_qubits:
                current_pos = current_qubit_positions[q]
                if current_pos in active_qubit_targets.values(): evicted_qubits.add(q)
                else: final_target_positions[q] = current_pos
            
            # --- UPGRADE: Optimal Parking for Idle Qubits ---
            if evicted_qubits:
                all_grid_pos = set((r, c) for r in range(R) for c in range(C))
                available_parking_spots = list(all_grid_pos - set(final_target_positions.values()))
                
                if len(available_parking_spots) < len(evicted_qubits):
                    instructions_for_this_step.append("  ERROR: Not enough free space for evicted qubits!")
                else:
                    evicted_list = list(evicted_qubits)
                    # For simplicity, if we have enough spots, we find the best one for each
                    # A full bipartite matching here is possible but adds complexity
                    for qubit in evicted_list:
                        if not available_parking_spots: break
                        best_spot = min(available_parking_spots, key=lambda spot: euclid_dist(current_qubit_positions[qubit], spot))
                        final_target_positions[qubit] = best_spot
                        available_parking_spots.remove(best_spot)

            shuttle_instructions = generate_safe_shuttle_instructions(current_qubit_positions, final_target_positions, R, C)
            if not shuttle_instructions: instructions_for_this_step.append("  No shuttling required.")
            else: instructions_for_this_step.extend(shuttle_instructions)

        current_qubit_positions = final_target_positions
        instructions_for_this_step.append(f"[EXECUTE {timestamp_name}]")
        for pair in active_logical_pairs:
            instructions_for_this_step.append(f"  CZ q[{pair[0]}], q[{pair[1]}] (at locations {current_qubit_positions.get(pair[0])}, {current_qubit_positions.get(pair[1])})")
        
        hardware_instructions.append("\n".join(instructions_for_this_step))

    return hardware_instructions