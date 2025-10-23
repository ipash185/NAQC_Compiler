import random
import math
import time
import os
from collections import defaultdict
from itertools import combinations
import pandas as pd
from qiskit.circuit import QuantumCircuit
from qiskit.converters import circuit_to_dag


def euclid_dist(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)







def manhattan_dist(p1, p2):
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

# Default number of qubits (can be overridden by caller)
NUM_QUBITS = 5

def get_zone_pref(deg):
    if deg <= 1:
        return 'corner'
    if deg <= 3:
        return 'edge'
    return 'center'

def is_valid_zone(p, zone, R, C):
    r, c = p
    if zone == 'corner':
        return r in (0, R-1) and c in (0, C-1)
    if zone == 'edge':
        return r in (0, R-1) or c in (0, C-1)
    return True

def sample_place_pair(qi, qj, active_config, r_int, r_blk, threshold, degrees, parallel_groups, R, C, retry_eviction=False):
    """
    Sample a nearby slot for pair (qi,qj) with simple randomized search.
    Returns tuple((pi,pj)) or None on failure. This is a lightweight copy of
    the sampler used in the main grok compiler so progress.py can run standalone.
    """
    attempts = 0
    while attempts < 2:
        best_score = -math.inf
        best_pos = None
        zone_i = get_zone_pref(degrees.get(qi, 0))
        zone_j = get_zone_pref(degrees.get(qj, 0))
        for s in range(max(10, threshold)):
            ri = random.randint(0, R-1)
            ci = random.randint(0, C-1)
            pi = (ri, ci)
            if pi in list(active_config.values()):
                continue
            if not is_valid_zone(pi, zone_i, R, C):
                continue
            dr = random.choice([-1, 0, 1])
            dc = random.choice([-1, 0, 1])
            if dr == 0 and dc == 0:
                continue
            rj = ri + dr
            cj = ci + dc
            if not (0 <= rj < R and 0 <= cj < C):
                continue
            pj = (rj, cj)
            if pj in list(active_config.values()):
                continue
            if not is_valid_zone(pj, zone_j, R, C):
                continue
            if euclid_dist(pi, pj) > r_int:
                continue
            valid_blk = True
            for group in parallel_groups:
                for gq in group:
                    if gq in active_config:
                        gp = active_config[gq]
                        if euclid_dist(pi, gp) < r_blk or euclid_dist(pj, gp) < r_blk:
                            valid_blk = False
                            break
                if not valid_blk:
                    break
            if valid_blk:
                score = -euclid_dist(pi, pj) + 0.2 * (1 if is_valid_zone(pi, zone_i, R, C) else 0) + 0.2 * (1 if is_valid_zone(pj, zone_j, R, C) else 0)
                if score > best_score:
                    best_score = score
                    best_pos = (pi, pj)
        if best_pos:
            active_config[qi] = best_pos[0]
            active_config[qj] = best_pos[1]
            return best_pos
        attempts += 1
        if retry_eviction and attempts < 2:
            conflicting = [k for k in active_config if euclid_dist(active_config[k], (R//2, C//2)) < r_blk]
            if conflicting:
                q_e = conflicting[0]
                active_config[q_e] = (0,0)
    return None









def sample_max_parallel(R, C, r_int, r_blk, m=1000):
    """
    Run m simulations to pack max anonymous pair positions on grid.
    Each trial: Add pairs sequentially (close within r_int, >= r_blk between all qubits of groups).
    Returns max_placed (int), pair_slots (list of [[pos1, pos2], ...] from best trial).
    No NUM_QUBITS dependency; caps at grid capacity (R*C // 2).
    """
    print(f"Packing max pair slots with m={m} trials...")
    random.seed(42)  # Repro
    best_num = 0
    best_slots = []
    max_per_trial = (R * C) // 2  # Upper bound: half grid cells for pairs
    
    for trial in range(m):
        occupied_pos = set()  # Track all placed qubit pos for blockade
        current_slots = []  # [[p1, p2], ...]
        failure_streak = 0
        
        while failure_streak < 3 and len(current_slots) < max_per_trial:
            # Random pos for first qubit of pair
            ri = random.randint(0, R-1)
            ci = random.randint(0, C-1)
            p1 = (ri, ci)
            if p1 in occupied_pos: continue  # Rare, retry
            
            # Second qubit within r_int "circle" (approx adj/diagonal for grid)
            candidates_p2 = []
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr == 0 and dc == 0: continue
                    r2, c2 = ri + dr, ci + dc
                    if 0 <= r2 < R and 0 <= c2 < C:
                        p2 = (r2, c2)
                        if euclid_dist(p1, p2) <= r_int and p2 not in occupied_pos:
                            candidates_p2.append(p2)
            if not candidates_p2:  # No room for p2
                failure_streak += 1
                continue
            p2 = random.choice(candidates_p2)
            
            # Check blockade to all existing (full group)
            valid_blk = True
            for existing_p in occupied_pos:
                if euclid_dist(p1, existing_p) < r_blk or euclid_dist(p2, existing_p) < r_blk:
                    valid_blk = False
                    break
            if not valid_blk:
                failure_streak += 1
                continue
            
            # Success: Add slot
            current_slots.append([p1, p2])
            occupied_pos.add(p1)
            occupied_pos.add(p2)
            failure_streak = 0
            # print(f"Trial {trial}: Placed slot {len(current_slots)}: {p1}-{p2}")
        
        num_placed = len(current_slots)
        if num_placed > best_num:
            best_num = num_placed
            best_slots = current_slots.copy()  # From best trial
            print(f"New best: {best_num} slots in trial {trial}")
    
    print(f"Max parallel slots: {best_num} (best config: {best_slots})")
    return best_num, best_slots

def initial_mapping(table_t, degrees, pair_slots, R, C, r_int, r_blk):
    """Assign C0 to central slots, then priority-grouped Ci pairs (blockade per level), then random park singles."""
    active_config = {}
    parallel_groups = []  # All groups across levels (for general use)
    all_placed_qs = set()
    
    # 1. C0: High priority, assign to central slots (as before)
    c0_pairs = []
    for p in sorted(table_t.keys()):
        typ = table_t[p]
        if typ == 'C0':
            i, j = map(int, p[1:-1].split(','))
            deg_sum = degrees.get(i, 0) + degrees.get(j, 0)
            c0_pairs.append(((i, j), deg_sum))
    
    # Sort C0 by deg_sum desc
    c0_pairs.sort(key=lambda x: x[1], reverse=True)
    print(f"C0 pairs sorted by deg_sum: {[(p[0], p[1]) for p in c0_pairs]}")
    
    # Sort slots: Central first (low dist to center)
    center = (R // 2, C // 2)
    sorted_slots = sorted(pair_slots, key=lambda slot: min(manhattan_dist(center, slot[0]), manhattan_dist(center, slot[1])))
    print(f"Slots sorted by centrality: {sorted_slots}")
    
    assigned = 0
    for ((qi, qj), _) in c0_pairs:
        if assigned < len(sorted_slots):
            slot = sorted_slots[assigned]
            active_config[qi] = slot[0]
            active_config[qj] = slot[1]
            all_placed_qs.update([qi, qj])
            parallel_groups.append({qi, qj})  # C0 group
            print(f"Assigned C0 {qi}-{qj} (deg_sum={degrees.get(qi,0)+degrees.get(qj,0)}) to slot {assigned}: {slot}")
            assigned += 1
        else:
            print(f"C0 overflow: {qi}-{qj} deferred")
            break
    
    # 2. Group remaining Ci pairs by priority (C1 > C2 > ...)
    priority_groups = defaultdict(list)  # prio -> list of ((qi,qj), deg_sum)
    for p in sorted(table_t.keys()):
        typ = table_t[p]
        if 'C' in typ and not typ.endswith('0'):  # Ci, i>0
            i, j = map(int, p[1:-1].split(','))
            if i not in all_placed_qs and j not in all_placed_qs:  # Unplaced pair
                deg_sum = degrees.get(i, 0) + degrees.get(j, 0)
                prio = int(typ[1:])  # e.g., 1 for C1
                priority_groups[prio].append(((i, j), deg_sum))
    
    # Process priorities desc (C1 first)
    for prio in sorted(priority_groups, reverse=True):  # 1,2,3...
        level_pairs = priority_groups[prio]
        level_pairs.sort(key=lambda x: x[1], reverse=True)  # Deg_sum desc
        print(f"\n--- Placing C{prio} level ({len(level_pairs)} pairs) ---")
        
        level_groups = []  # Only same-level for blockade
        for ((qi, qj), _) in level_pairs:
            print(f"Attempting C{prio} {qi}-{qj}")
            # Sample, but only blockade vs level_groups (ignore other levels)
            best_pos = sample_place_pair(qi, qj, active_config, r_int, r_blk, SAMPLING_THRESHOLD, degrees, level_groups, R, C, retry_eviction=True)
            if best_pos and qi in active_config and qj in active_config and euclid_dist(active_config[qi], active_config[qj]) <= r_int:
                level_groups.append({qi, qj})
                parallel_groups.append({qi, qj})  # Add to all
                all_placed_qs.update([qi, qj])
                print(f"C{prio} {qi}-{qj} placed (dist {euclid_dist(active_config[qi], active_config[qj]):.2f})")
            else:
                print(f"C{prio} {qi}-{qj} failed; defer to random/park")
                break  # Stop level on failure (greedy max subset)
    
    # 3. Park remaining unmapped singles randomly (no blockade)
    remaining_qs = [q for q in range(NUM_QUBITS) if q not in all_placed_qs]
    for q in remaining_qs:
        free_spot = None
        for r in range(R):
            for c in range(C):
                p = (r, c)
                if p not in list(active_config.values()):
                    free_spot = p
                    break
            if free_spot: break
        if free_spot:
            active_config[q] = free_spot
            print(f"Random parked {q} at {free_spot}")
    
    print(f"Initial mapping complete: {len(active_config)} qubits placed")
    return active_config, parallel_groups  # Return groups for later use


def analyze_qasm_file(qasm_file_path: str):
    """
    Analyzes a quantum circuit from a QASM file to determine qubit proximity 
    and generate a time-series table.

    Args:
        qasm_file_path: The file path to the .qasm file.

    Returns:
        A tuple containing:
            - A pandas DataFrame representing the proximity table.
            - A pandas DataFrame representing the time-series table.
    """
    try:
        circuit = QuantumCircuit.from_qasm_file(qasm_file_path)
    except Exception as e:
        print(f"Error loading QASM file: {e}")
        return None, None
        
    num_qubits = circuit.num_qubits
    if num_qubits < 2:
        print("Circuit must have at least 2 qubits for pair analysis.")
        return pd.DataFrame(), pd.DataFrame()

    qubit_indices = list(range(num_qubits))
    qubit_pairs = list(combinations(qubit_indices, 2))
    pair_strings = [f"({min(i, j)}, {max(i, j)})" for i, j in qubit_pairs]

    # Initialize Proximity Table
    proximity_df = pd.DataFrame(
        {'C': 0, 'A': 0},
        index=pd.Index(pair_strings, name='Qubit Pair')
    )

    # *** FIX STARTS HERE ***
    # Dynamically build the time-series table column by column
    # instead of pre-allocating based on circuit.depth()
    time_series_columns = []

    dag = circuit_to_dag(circuit)
    layers = list(dag.layers())

    for time_step, layer in enumerate(layers):
        op_nodes = layer['graph'].op_nodes()
        if not op_nodes:
            continue

        # Initialize the column for the current time step with a default value
        current_time_step_data = pd.Series('0', index=pair_strings, name=f"Time {time_step + 1}")
        
        gates_in_layer = []
        for op_node in op_nodes:
            gate_qubits = [circuit.qubits.index(q) for q in op_node.qargs]
            gates_in_layer.append(gate_qubits)

        # Update for "Close" interactions
        for gate in gates_in_layer:
            if len(gate) > 1:
                for q1, q2 in combinations(gate, 2):
                    pair_str = f"({min(q1, q2)}, {max(q1, q2)})"
                    proximity_df.loc[pair_str, 'C'] += 1
                    current_time_step_data.loc[pair_str] = 'C'

        # Update for "Apart" (A) interactions
        for i in range(len(gates_in_layer)):
            for j in range(i + 1, len(gates_in_layer)):
                for q1 in gates_in_layer[i]:
                    for q2 in gates_in_layer[j]:
                        pair_str = f"({min(q1, q2)}, {max(q1, q2)})"
                        if current_time_step_data.loc[pair_str] == '0':
                            current_time_step_data.loc[pair_str] = 'A'
        
        time_series_columns.append(current_time_step_data)

    # Assemble the final time-series DataFrame from the collected columns
    if time_series_columns:
        time_series_df = pd.concat(time_series_columns, axis=1)
    else:
        time_series_df = pd.DataFrame(index=pd.Index(pair_strings, name='Qubit Pair'))
    # *** FIX ENDS HERE ***


    # Update the "Apart" count in the proximity table from the time-series table
    for pair_str in proximity_df.index:
        if not time_series_df.empty:
            apart_count = (time_series_df.loc[pair_str] == 'A').sum()
            proximity_df.loc[pair_str, 'A'] = apart_count

    return proximity_df, time_series_df




# --- Example Usage ---

# 1. Define the QASM content that might cause the error
qasm_content = """
    OPENQASM 2.0;
    include "qelib1.inc";

    // Declare a quantum register with 5 qubits
    qreg q[5];

    // Apply a series of CZ gates
    // Layer 1
    cz q[0],q[1];
    cz q[3],q[4];

    // Layer 2
    cz q[1],q[2];

    // Layer 3
    cz q[2],q[3];
    cz q[1],q[4];

    // Layer 4
    cz q[0],q[2];
    cz q[3],q[4];
"""

# 2. Write the content to a file
file_name = "circuit.qasm"
with open(file_name, "w") as file:
    file.write(qasm_content)

print(f"Created a sample QASM file: '{file_name}'")

# 3. Analyze the circuit from the QASM file
proximity_table, time_series_table = analyze_qasm_file(file_name)

# 4. Print the results
if proximity_table is not None and time_series_table is not None:
    print("\n--- Analysis Results ---")
    
    circuit = QuantumCircuit.from_qasm_file(file_name)
    print(f"\nCircuit Depth from circuit.depth(): {circuit.depth()}")
    print(f"Number of Layers from DAG: {len(list(circuit_to_dag(circuit).layers()))}\n")
    
    print("\nQuantum Circuit loaded from QASM:")
    print(circuit)

    print("\nProximity Table:")
    print(proximity_table)

    print("\nTime-Series Table:")
    print(time_series_table)

    # --- Right-fill zeros into a new table ---
    def fill_zeros_from_right(df: pd.DataFrame) -> pd.DataFrame:
        """
        For each row, iterate from the rightmost column to the left and
        replace '0' with the nearest non-'0' value to its right, if any.

        Example: A 0 0 C 0 A 0  ->  A C C C A A 0

        Notes:
        - Only exact string '0' is considered empty.
        - The rightmost column is never modified (no values to its right).
        """
        if df is None or df.empty:
            return df.copy() if df is not None else df

        filled = df.copy()
        # Work on rows independently
        for idx in filled.index:
            last = None
            # iterate from right to left across columns
            for col in reversed(filled.columns):
                val = filled.at[idx, col]
                # track the last seen non-'0' value to the right
                if isinstance(val, str) and val != '0' and val != '':
                    last = val
                elif val == '0' or (isinstance(val, str) and val.strip() == '0'):
                    if last is not None:
                        filled.at[idx, col] = last
                else:
                    # Non-string or NaN/None handling: treat as '0'
                    if pd.isna(val) and last is not None:
                        filled.at[idx, col] = last
        return filled

    filled_time_series_table = fill_zeros_from_right(time_series_table)

    print("\nRight-Filled Time-Series Table (propagate from right to left):")
    print(filled_time_series_table)

    # Also create a right-filled table that tags values with the origin timestamp
    def fill_zeros_from_right_with_origin(df: pd.DataFrame) -> pd.DataFrame:
        """
        Like fill_zeros_from_right, but annotate any propagated value with the
        timestamp (column number) it originated from. Original non-'0' cells
        remain unchanged.

        Column names are expected in the format 'Time N' where N is 1-based.
        Example row: A 0 0 C 0 A 0  ->  A C4 C4 C A6 A 0
        """
        if df is None or df.empty:
            return df.copy() if df is not None else df

        def _parse_time_index(col_name: str):
            try:
                # Expecting 'Time N'
                return int(str(col_name).split()[-1])
            except Exception:
                return None

        tagged = df.copy()
        for idx in tagged.index:
            last_symbol = None
            last_origin = None
            for col in reversed(tagged.columns):
                val = tagged.at[idx, col]
                sym = None if pd.isna(val) else str(val)
                if sym and sym != '0':
                    # Update the last seen non-zero symbol and its origin time index
                    last_symbol = sym
                    last_origin = _parse_time_index(col)
                    # Do not tag original placements
                else:
                    if last_symbol is not None and last_origin is not None:
                        tagged.at[idx, col] = f"{last_symbol}{last_origin}"
                    # else leave as '0' or NaN
        return tagged

    filled_time_series_table_tagged = fill_zeros_from_right_with_origin(time_series_table)

    print("\nRight-Filled Time-Series Table with origin (e.g., C4 means from Time 4):")
    print(filled_time_series_table_tagged)

    # Optionally store CSVs next to the input base name
    base = os.path.splitext(file_name)[0]
    try:
        filled_time_series_table.to_csv(f"{base}_time_series_right_filled.csv")
        filled_time_series_table_tagged.to_csv(f"{base}_time_series_right_filled_with_origin.csv")
        print(f"\nSaved CSVs: '{base}_time_series_right_filled.csv' and '{base}_time_series_right_filled_with_origin.csv'")
    except Exception as e:
        print(f"\nWarning: Could not save CSVs due to: {e}")

    # --- Right-fill with distance from first occurrence to the right ---
    def fill_zeros_from_right_with_distance(df: pd.DataFrame) -> pd.DataFrame:
        """
        For each row, scan from right to left. When a non-'0' symbol is found,
        mark it as symbol0 (distance 0). For any '0' to its left (until another
        non-zero is encountered), fill with symbol{d}, where d is the distance
        to that nearest symbol on the right.

        Example: C 0 0 C 0 0 A 0 0 C 0 -> C0 C2 C1 C0 A2 A1 A0 C2 C1 C0 0
        """
        if df is None or df.empty:
            return df.copy() if df is not None else df

        # Use column order as the time position (1-based), regardless of the name
        col_pos = {col: i for i, col in enumerate(df.columns, start=1)}
        out = df.copy()
        for idx in out.index:
            last_sym = None
            last_pos = None
            for col in reversed(out.columns):
                val = out.at[idx, col]
                sym = None if pd.isna(val) else str(val)
                pos = col_pos[col]
                if sym and sym != '0':
                    last_sym = sym
                    last_pos = pos
                    out.at[idx, col] = f"{sym}0"
                else:
                    if last_sym is not None and last_pos is not None:
                        dist = last_pos - pos
                        out.at[idx, col] = f"{last_sym}{dist}"
                    else:
                        # keep as '0' if nothing to the right
                        out.at[idx, col] = '0'
        return out

    filled_time_series_table_distance = fill_zeros_from_right_with_distance(time_series_table)
    print("\nRight-Filled Time-Series Table with distance (e.g., C2 means 2 steps from the C to the right):")
    print(filled_time_series_table_distance)

    try:
        filled_time_series_table_distance.to_csv(f"{base}_time_series_right_filled_with_distance.csv")
        print(f"Saved CSV: '{base}_time_series_right_filled_with_distance.csv'")
    except Exception as e:
        print(f"Warning: Could not save distance CSV due to: {e}")

# 5. Clean up the created file
os.remove(file_name)
print(f"\nCleaned up sample file: '{file_name}'")

# Testing the Simulation
# Configs
R, C = 4, 5
r_int = 1.0
r_blk = math.sqrt(2)
SAMPLING_THRESHOLD = 100

sample_max_parallel(R, C, r_int, r_blk, SAMPLING_THRESHOLD)
for t in range(NUM_LAYERS):
    print(f"\n--- Timestamp {t+1} ---")
    table_t = right_filled[t]
    pairs_order = sorted([ (eval(p), table_t[p]) for p in sorted(table_t.keys()) ], key=lambda x: (x[0][0], x[0][1]))
    
    if t == 0:
        active_config, parallel_groups = initial_mapping(table_t, degrees, pair_slots, R, C, r_int, r_blk)
        split = False  # t=0 assumes fit; overflow logged but no split here
        current_subset = []  # From C0 extract if needed
    else:
        active_config = dict(prev_config)
        parallel_groups = []