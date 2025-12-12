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
    """
    Generates a single optimized layout using random sampling.
    Returns the best configuration found.
    """
    random.seed(42) # Ensure determinism
    
    best_num, best_slots = 0, []
    for _ in range(m):
        occupied_pos, current_slots = set(), []
        all_starts = [(r, c) for r in range(R) for c in range(C)]
        random.shuffle(all_starts)
        for p1 in all_starts:
            if p1 in occupied_pos: continue
            candidates_p2 = [p for p in [(p1[0]+dr, p1[1]+dc) for dr in [-1,0,1] for dc in [-1,0,1] if not (dr==0 and dc==0)] 
                            if 0<=p[0]<R and 0<=p[1]<C and euclid_dist(p1,p)<=r_int and p not in occupied_pos]
            if not candidates_p2: continue
            p2 = random.choice(candidates_p2)
            if not any(euclid_dist(p, op) < r_blk for p in [p1,p2] for op in occupied_pos):
                current_slots.append([p1, p2]); occupied_pos.add(p1); occupied_pos.add(p2)
        if len(current_slots) > best_num: 
            best_num, best_slots = len(current_slots), current_slots.copy()
    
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

def is_slot_compatible(slot_A, slot_B, r_blk):
    """
    Checks if two slots (edges) can be active simultaneously without violating r_blk.
    slot_A = (p1, p2), slot_B = (p3, p4)
    """
    p1, p2 = slot_A
    p3, p4 = slot_B
    
    # Check all 4 cross-distances
    if euclid_dist(p1, p3) < r_blk: return False
    if euclid_dist(p1, p4) < r_blk: return False
    if euclid_dist(p2, p3) < r_blk: return False
    if euclid_dist(p2, p4) < r_blk: return False
    return True

def get_neighbors(pos, R, C):
    """
    Returns all valid neighboring grid positions (up, down, left, right).
    """
    r, c = pos
    neighbors = []
    for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < R and 0 <= nc < C:
            neighbors.append((nr, nc))
    return neighbors

def build_right_filled_table(time_series_table, num_qubits):
    """
    Builds the Right-Filled Table that propagates future 'C' (Close) events backwards.
    Returns: {timestamp: {(q1, q2): ('C', distance) or None}}
    
    The table tells each qubit pair:
    - If they have a future gate at distance D: ('C', D)
    - If no future interaction: None
    """
    qubit_pairs = list(time_series_table.index)
    timestamps = list(time_series_table.columns)
    
    # Create right-filled table
    filled_table = {}
    
    for pair_str in qubit_pairs:
        # Parse pair string "(q1, q2)"
        q1, q2 = tuple(map(int, pair_str.strip('()').split(',')))
        
        last_event = None  # ('C', original_position)
        
        # Iterate backwards
        for i in range(len(timestamps) - 1, -1, -1):
            ts = timestamps[i]
            val = time_series_table.at[pair_str, ts]
            
            if val == 'C':
                # Found a gate at this timestamp
                last_event = (i, 'C')  # Store position and type
                if ts not in filled_table:
                    filled_table[ts] = {}
                filled_table[ts][(q1, q2)] = ('C', 0)  # Distance 0 at the gate itself
            elif val == '0' and last_event:
                # Propagate the future event backwards
                event_pos, event_type = last_event
                distance = event_pos - i
                if ts not in filled_table:
                    filled_table[ts] = {}
                filled_table[ts][(q1, q2)] = (event_type, distance)
            else:
                if ts not in filled_table:
                    filled_table[ts] = {}
                filled_table[ts][(q1, q2)] = None
    
    # Build per-qubit view: {timestamp: {qubit: [(partner, distance), ...]}}
    qubit_view = {}
    for ts in timestamps:
        qubit_view[ts] = {q: [] for q in range(num_qubits)}
        
        if ts in filled_table:
            for (q1, q2), info in filled_table[ts].items():
                if info and info[0] == 'C':  # Only care about 'Close' events
                    _, distance = info
                    qubit_view[ts][q1].append((q2, distance))
                    qubit_view[ts][q2].append((q1, distance))
    
    return qubit_view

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
def generate_hardware_instructions(time_series_table, canonical_mapping, busiest_pairs, num_qubits, R, C, physical_layout, r_blk):
    """
    Dynamic Active-First Strategy:
    - Tries to keep adjacent pairs in place if blockade-compatible
    - Falls back to static layout for pairs that need movement
    - Has full-revert fallback if dynamic slots block the grid
    """
    hardware_instructions = []
    current_qubit_positions = {}
    is_first_placement = True
    
    # Pre-compute right-filled table for smart idle parking
    right_filled_table = build_right_filled_table(time_series_table, num_qubits)

    for timestamp_name in time_series_table.columns:
        instructions_for_this_step = [f"--- Processing {timestamp_name} ---"]
        active_logical_pairs = get_c_pairs_for_timestamp(time_series_table, timestamp_name)
        
        # Get right-filled info for this timestamp
        current_future_partners = right_filled_table.get(timestamp_name, {})

        if not active_logical_pairs:
            instructions_for_this_step.append("No two-qubit 'C' gates in this timestamp. Skipping.")
            hardware_instructions.append("\n".join(instructions_for_this_step)); continue

        final_target_positions = {}
        active_qubit_targets = {}
        
        num_active_pairs_to_map = len(active_logical_pairs)
        active_pairs_to_map = active_logical_pairs

        # --- PHASE 1: WISHLIST GENERATION ---
        # Priority 0: Already adjacent (stay put)
        # Priority 1: Can become adjacent with 1-step move
        # Priority 2: Needs full routing (fallback)
        wishlist_slots = []  # (priority, slot_coords, pair_index, move_dict)
        # move_dict: {qubit_id: target_pos} for qubits that need to move
        
        occupied_positions = set(current_qubit_positions.values())
        
        for i, (q1, q2) in enumerate(active_pairs_to_map):
            p1 = current_qubit_positions.get(q1)
            p2 = current_qubit_positions.get(q2)
            
            if not p1 or not p2:
                continue

            dist = euclid_dist(p1, p2)
            
            # Priority 0: Already Adjacent (Stay Put)
            if abs(dist - 1.0) < 1e-6:
                wishlist_slots.append((0, (p1, p2), i, {}))
                continue
            
            # Priority 1: Try to move ONE qubit to an empty neighbor of the other
            # Find empty neighbors of p2
            neighbors_p2 = [n for n in get_neighbors(p2, R, C) if n not in occupied_positions]
            # Find empty neighbors of p1
            neighbors_p1 = [n for n in get_neighbors(p1, R, C) if n not in occupied_positions]
            
            candidate_found = False
            
            # Option A: Move q1 -> neighbor of p2
            if neighbors_p2:
                # Pick the neighbor closest to q1's current pos to minimize travel
                best_n = min(neighbors_p2, key=lambda n: euclid_dist(n, p1))
                slot = (best_n, p2)
                wishlist_slots.append((1, slot, i, {q1: best_n}))
                candidate_found = True
            
            # Option B: Move q2 -> neighbor of p1 (only if Option A didn't work)
            if not candidate_found and neighbors_p1:
                best_n = min(neighbors_p1, key=lambda n: euclid_dist(n, p2))
                slot = (p1, best_n)
                wishlist_slots.append((1, slot, i, {q2: best_n}))
                candidate_found = True
            
            # If neither worked, it falls to Priority 2 (implicit, handled later)

        # --- PHASE 2: GREEDY VALIDATION ---
        # Sort by priority: 0 (Stay) -> 1 (Move 1 step)
        wishlist_slots.sort(key=lambda x: x[0])
        
        accepted_dynamic_slots = []  # List of slot coords
        accepted_pair_indices = set()
        claimed_empty_spots = set()  # Track spots claimed by Priority 1 moves
        
        # Store the specific targets for accepted pairs
        accepted_moves = {}  # pair_idx -> move_dict
        
        for priority, slot, idx, move_dict in wishlist_slots:
            # Check 1: Physical Collision (Target spot availability)
            collision = False
            for target_pos in move_dict.values():
                if target_pos in claimed_empty_spots:
                    collision = True
                    break
            if collision:
                continue

            # Check 2: Blockade Compatibility
            is_compatible = True
            for existing_slot in accepted_dynamic_slots:
                if not is_slot_compatible(slot, existing_slot, r_blk):
                    is_compatible = False
                    break
            
            if is_compatible:
                accepted_dynamic_slots.append(slot)
                accepted_pair_indices.add(idx)
                accepted_moves[idx] = move_dict
                for target_pos in move_dict.values():
                    claimed_empty_spots.add(target_pos)
        
        # Identify who is left for the static layout
        pairs_needing_movement = [i for i in range(num_active_pairs_to_map) if i not in accepted_pair_indices]

        # --- PHASE 3: FILLING THE GAPS (Hybrid with Static Layout) ---
        compatible_static_slots = []
        if pairs_needing_movement:
            # Filter static layout for compatibility with accepted dynamic slots
            for static_slot in physical_layout:
                is_compatible = True
                for dyn_slot in accepted_dynamic_slots:
                    if not is_slot_compatible(tuple(static_slot), dyn_slot, r_blk):
                        is_compatible = False
                        break
                if is_compatible:
                    compatible_static_slots.append(static_slot)
            
            # --- FALLBACK TRIGGER ---
            if len(compatible_static_slots) < len(pairs_needing_movement):
                # Dynamic slots blocked the grid. Revert to full static layout.
                accepted_dynamic_slots = []
                accepted_pair_indices = set()
                pairs_needing_movement = list(range(num_active_pairs_to_map))
                compatible_static_slots = physical_layout

        # --- PHASE 4: ASSIGNMENT ---
        # A. Assign accepted dynamic pairs (Priority 0 & 1)
        for idx in accepted_pair_indices:
            q1, q2 = active_pairs_to_map[idx]
            move_dict = accepted_moves.get(idx, {})
            
            # Default: Stay at current pos
            active_qubit_targets[q1] = current_qubit_positions[q1]
            active_qubit_targets[q2] = current_qubit_positions[q2]
            
            # Override if there is a move (Priority 1)
            if q1 in move_dict:
                active_qubit_targets[q1] = move_dict[q1]
            if q2 in move_dict:
                active_qubit_targets[q2] = move_dict[q2]
            
        # B. Assign movers (Hungarian)
        if pairs_needing_movement:
            movers = [active_pairs_to_map[i] for i in pairs_needing_movement]
            
            # Calculate CoM for movers
            mover_qubits = [q for pair in movers for q in pair]
            if mover_qubits and current_qubit_positions:
                avg_r = sum(current_qubit_positions.get(q, (R/2, C/2))[0] for q in mover_qubits) / len(mover_qubits)
                avg_c = sum(current_qubit_positions.get(q, (R/2, C/2))[1] for q in mover_qubits) / len(mover_qubits)
                center_of_mass = (avg_r, avg_c)
            else:
                center_of_mass = (R/2, C/2)
            
            # Sort and select candidate slots
            candidate_slots = sorted(compatible_static_slots, key=lambda s: 
                euclid_dist(s[0], center_of_mass) + euclid_dist(s[1], center_of_mass)
            )[:len(movers)]
            
            # Build cost matrix
            cost_matrix = np.zeros((len(movers), len(candidate_slots)))
            for i, (q1, q2) in enumerate(movers):
                curr_p1 = current_qubit_positions.get(q1, (R/2, C/2))
                curr_p2 = current_qubit_positions.get(q2, (R/2, C/2))
                
                for j, phys_slot in enumerate(candidate_slots):
                    s1, s2 = phys_slot
                    cost_A = euclid_dist(curr_p1, s1) + euclid_dist(curr_p2, s2)
                    cost_B = euclid_dist(curr_p1, s2) + euclid_dist(curr_p2, s1)
                    cost_matrix[i, j] = min(cost_A, cost_B)
            
            # Solve Hungarian
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            
            for r, c in zip(row_ind, col_ind):
                q1, q2 = movers[r]
                s1, s2 = candidate_slots[c]
                
                curr_p1 = current_qubit_positions.get(q1, (R/2, C/2))
                curr_p2 = current_qubit_positions.get(q2, (R/2, C/2))
                
                dist_A = euclid_dist(curr_p1, s1) + euclid_dist(curr_p2, s2)
                dist_B = euclid_dist(curr_p1, s2) + euclid_dist(curr_p2, s1)
                
                if dist_A < dist_B:
                    active_qubit_targets[q1], active_qubit_targets[q2] = tuple(s1) if isinstance(s1, list) else s1, tuple(s2) if isinstance(s2, list) else s2
                else:
                    active_qubit_targets[q1], active_qubit_targets[q2] = tuple(s2) if isinstance(s2, list) else s2, tuple(s1) if isinstance(s1, list) else s1
        else:
            # Need center_of_mass for idle placement even if no movers
            active_qubits = [q for pair in active_pairs_to_map for q in pair]
            if active_qubits and current_qubit_positions:
                avg_r = sum(current_qubit_positions.get(q, (R/2, C/2))[0] for q in active_qubits) / len(active_qubits)
                avg_c = sum(current_qubit_positions.get(q, (R/2, C/2))[1] for q in active_qubits) / len(active_qubits)
                center_of_mass = (avg_r, avg_c)
            else:
                center_of_mass = (R/2, C/2)
        
        final_target_positions.update(active_qubit_targets)

        if is_first_placement:
            # Initial placement is the same, but now benefits from the optimal assignment
            instructions_for_this_step.append("[INITIAL PLACEMENT]")
            for qubit, pos in final_target_positions.items():
                instructions_for_this_step.append(f"  PLACE active qubit {qubit} at position {pos}")
            
            idle_qubits = set(range(num_qubits)) - set(final_target_positions.keys())
            available_positions = list(set((r, c) for r in range(R) for c in range(C)) - set(final_target_positions.values()))
            
            # Smart idle placement using right-filled table
            for qubit in idle_qubits:
                if not available_positions:
                    break
                
                # Find this qubit's nearest future partners
                future_partners = current_future_partners.get(qubit, [])
                
                if future_partners:
                    # Sort by distance (closest first)
                    future_partners = sorted(future_partners, key=lambda x: x[1])
                    partner, dist = future_partners[0]
                    
                    # If partner already placed, drift towards them (but not aggressively)
                    if partner in final_target_positions and dist <= 3:
                        partner_pos = final_target_positions[partner]
                        # Find available spot closest to partner (attraction)
                        best_pos = min(available_positions, key=lambda p: euclid_dist(p, partner_pos))
                    else:
                        # Default: stay near center of mass
                        best_pos = min(available_positions, key=lambda p: euclid_dist(p, center_of_mass))
                else:
                    # No future partner info, use center of mass
                    best_pos = min(available_positions, key=lambda p: euclid_dist(p, center_of_mass))
                
                final_target_positions[qubit] = best_pos
                available_positions.remove(best_pos)
                instructions_for_this_step.append(f"  PLACE idle qubit {qubit} at position {best_pos}")
            
            is_first_placement = False
        else:
            instructions_for_this_step.append("[SHUTTLING]")
            
            idle_qubits = set(range(num_qubits)) - set(active_qubit_targets.keys())
            evicted_qubits = set()
            for q in idle_qubits:
                current_pos = current_qubit_positions[q]
                if current_pos in active_qubit_targets.values(): evicted_qubits.add(q)
                else: final_target_positions[q] = current_pos
            
            # --- Park evicted qubits (Smart parking using right-filled table) ---
            if evicted_qubits:
                all_grid_pos = set((r, c) for r in range(R) for c in range(C))
                available_parking_spots = list(all_grid_pos - set(final_target_positions.values()))
                
                if len(available_parking_spots) < len(evicted_qubits):
                    instructions_for_this_step.append("  ERROR: Not enough free space for evicted qubits!")
                else:
                    evicted_list = list(evicted_qubits)
                    for qubit in evicted_list:
                        if not available_parking_spots: break
                        
                        # Check if this qubit has near-future partners
                        future_partners = current_future_partners.get(qubit, [])
                        
                        if future_partners:
                            # Sort by distance
                            future_partners = sorted(future_partners, key=lambda x: x[1])
                            partner, dist = future_partners[0]
                            
                            # Only drift towards partner if it's very near future (dist <= 2)
                            if partner in final_target_positions and dist <= 2:
                                partner_pos = final_target_positions[partner]
                                # Weighted cost: stay near current + slight drift to partner
                                best_spot = min(available_parking_spots, key=lambda spot: 
                                    euclid_dist(current_qubit_positions[qubit], spot) + 
                                    euclid_dist(spot, partner_pos)
                                )
                            else:
                                # Too far future, just park nearby
                                best_spot = min(available_parking_spots, key=lambda spot: 
                                    euclid_dist(current_qubit_positions[qubit], spot)
                                )
                        else:
                            # No future info, park nearby
                            best_spot = min(available_parking_spots, key=lambda spot: 
                                euclid_dist(current_qubit_positions[qubit], spot)
                            )
                        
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