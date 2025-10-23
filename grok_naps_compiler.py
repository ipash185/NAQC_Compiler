# Simple Qubit Mapping for Neutral Atom 2D Grid (With Qiskit Table Generation)
# Requires: pip install qiskit pandas
# Run: python grok_naps_compiler.py [optional_external_qasm_file]

import sys
import math
import random
from collections import defaultdict
import tempfile
import os
import pandas as pd
from qiskit.circuit import QuantumCircuit
from qiskit.converters import circuit_to_dag
from itertools import combinations

# Configs
R, C = 5, 5
r_int = 1.0
r_blk = math.sqrt(2)
SAMPLING_THRESHOLD = 100
NUM_QUBITS = 5
NUM_LAYERS = 4  # Will be overridden by DAG

DEFAULT_QASM_CONTENT = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[5];
cz q[0],q[1];
cz q[3],q[4];
cz q[1],q[2];
cz q[2],q[3];
cz q[1],q[4];
cz q[0],q[2];
cz q[3],q[4];
"""

def euclid_dist(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def manhattan_dist(p1, p2):
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

def analyze_qasm_file(qasm_file_path: str):
    """
    Analyzes a quantum circuit from a QASM file to determine qubit proximity 
    and generate a time-series table.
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

    proximity_df = pd.DataFrame(
        {'C': 0, 'A': 0},
        index=pd.Index(pair_strings, name='Qubit Pair')
    )

    time_series_columns = []

    dag = circuit_to_dag(circuit)
    layers = list(dag.layers())

    for time_step, layer in enumerate(layers):
        op_nodes = layer['graph'].op_nodes()
        if not op_nodes:
            continue

        current_time_step_data = pd.Series('0', index=pair_strings, name=f"Time {time_step + 1}")
        
        gates_in_layer = []
        for op_node in op_nodes:
            gate_qubits = [circuit.qubits.index(q) for q in op_node.qargs]
            gates_in_layer.append(gate_qubits)

        for gate in gates_in_layer:
            if len(gate) > 1:
                for q1, q2 in combinations(gate, 2):
                    pair_str = f"({min(q1, q2)}, {max(q1, q2)})"
                    proximity_df.loc[pair_str, 'C'] += 1
                    current_time_step_data.loc[pair_str] = 'C'

        for i in range(len(gates_in_layer)):
            for j in range(i + 1, len(gates_in_layer)):
                for q1 in gates_in_layer[i]:
                    for q2 in gates_in_layer[j]:
                        pair_str = f"({min(q1, q2)}, {max(q1, q2)})"
                        if current_time_step_data.loc[pair_str] == '0':
                            current_time_step_data.loc[pair_str] = 'A'
        
        time_series_columns.append(current_time_step_data)

    if time_series_columns:
        time_series_df = pd.concat(time_series_columns, axis=1)
    else:
        time_series_df = pd.DataFrame(index=pd.Index(pair_strings, name='Qubit Pair'))

    for pair_str in proximity_df.index:
        if not time_series_df.empty:
            apart_count = (time_series_df.loc[pair_str] == 'A').sum()
            proximity_df.loc[pair_str, 'A'] = apart_count

    return proximity_df, time_series_df

def compute_degrees(right_filled):
    """Compute degrees from C entries in right_filled (list of dicts)"""
    degrees = {q: set() for q in range(NUM_QUBITS)}
    for t in right_filled:
        for pair, val in t.items():
            if val.startswith('C'):
                try:
                    i, j = map(int, pair[1:-1].split(','))
                    degrees[i].add(j)
                    degrees[j].add(i)
                except:
                    pass
    return {q: len(s) for q, s in degrees.items()}

def fill_zeros_from_right_with_distance(df: pd.DataFrame) -> pd.DataFrame:
    """
    Right-fill with distance.
    """
    if df is None or df.empty:
        return df.copy() if df is not None else df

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
                    out.at[idx, col] = '0'
    return out

def df_to_dicts(time_series_df, distance_df):
    """Convert DataFrame to list of dicts per timestamp (pair_str: val)"""
    num_t = len(time_series_df.columns)
    dicts = []
    for t in range(num_t):
        col_name = time_series_df.columns[t]
        dict_t = {pair: distance_df.at[pair, col_name] for pair in time_series_df.index}
        dicts.append(dict_t)
    return dicts

def get_zone_pref(deg):
    if deg <= 1: return 'corner'
    if deg <= 3: return 'edge'
    return 'center'

def is_valid_zone(p, zone, R, C):
    r, c = p
    if zone == 'corner': return r in (0, R-1) and c in (0, C-1)
    if zone == 'edge': return r in (0, R-1) or c in (0, C-1)
    return True

def sample_place_pair(qi, qj, active_config, r_int, r_blk, threshold, degrees, parallel_groups, R, C, retry_eviction=False):
    attempts = 0
    while attempts < 2:
        best_score = -math.inf
        best_pos = None
        zone_i = get_zone_pref(degrees.get(qi, 0))
        zone_j = get_zone_pref(degrees.get(qj, 0))
        for s in range(threshold):
            ri = random.randint(0, R-1)
            ci = random.randint(0, C-1)
            pi = (ri, ci)
            if pi in list(active_config.values()): continue
            if not is_valid_zone(pi, zone_i, R, C): continue
            dr = random.choice([-1, 0, 1])
            dc = random.choice([-1, 0, 1])
            if dr == 0 and dc == 0: continue
            rj = ri + dr
            cj = ci + dc
            if not (0 <= rj < R and 0 <= cj < C): continue
            pj = (rj, cj)
            if pj in list(active_config.values()): continue
            if not is_valid_zone(pj, zone_j, R, C): continue
            if euclid_dist(pi, pj) > r_int: continue
            valid_blk = True
            for group in parallel_groups:
                for gq in group:
                    if gq in active_config:
                        gp = active_config[gq]
                        if euclid_dist(pi, gp) < r_blk or euclid_dist(pj, gp) < r_blk:
                            valid_blk = False
                            break
                if not valid_blk: break
            if valid_blk:
                score = -euclid_dist(pi, pj) + 0.2 * (1 if is_valid_zone(pi, zone_i, R, C) else 0) + 0.2 * (1 if is_valid_zone(pj, zone_j, R, C) else 0)
                if score > best_score:
                    best_score = score
                    best_pos = (pi, pj)
        if best_pos:
            print(f"Sampled {qi}-{qj} at {best_pos} (dist {euclid_dist(best_pos[0], best_pos[1]):.2f})")
            active_config[qi] = best_pos[0]
            active_config[qj] = best_pos[1]
            return best_pos
        attempts += 1
        if retry_eviction and attempts < 2:
            print(f"Sampling failed for {qi}-{qj}; retry with eviction")
            conflicting = [k for k in active_config if euclid_dist(active_config[k], (2,2)) < r_blk]
            if conflicting:
                q_e = conflicting[0]
                active_config[q_e] = (0,0)
                threshold *= 2
    print(f"Sampling failed for {qi}-{qj} after retries")
    return None

def validate_and_adjust_a0(new_group, prev_groups, active_config, r_blk, table_t, R, C):
    for pg in prev_groups:
        for qi in new_group:
            for qj in pg:
                pair_str = f"({min(qi,qj)},{max(qi,qj)})"
                if table_t.get(pair_str, '0') == 'A0':
                    if qi in active_config and qj in active_config:
                        if euclid_dist(active_config[qi], active_config[qj]) < r_blk:
                            print(f"Adjusting A0 {qi}-{qj}: Moving {qj} away")
                            far_p = (R-1, C-1) if active_config[qj] != (R-1, C-1) else (0,0)
                            active_config[qj] = far_p

def enforce_active_a0(parallel_groups, active_config, r_blk, table_t):
    for i in range(len(parallel_groups)):
        for j in range(i+1, len(parallel_groups)):
            g1, g2 = parallel_groups[i], parallel_groups[j]
            for qi in g1:
                for qj in g2:
                    pair_str = f"({min(qi,qj)},{max(qi,qj)})"
                    if table_t.get(pair_str, '0') == 'A0':
                        if qi in active_config and qj in active_config:
                            if euclid_dist(active_config[qi], active_config[qj]) < r_blk:
                                print(f"WARNING: Active A0 violated {qi}-{qj} - enforcing adjust")
                                validate_and_adjust_a0([qi], [qj], active_config, r_blk, table_t, R, C)

def get_priority(typ):
    if typ == '0': return math.inf
    num_str = typ[1:]
    if num_str.isdigit():
        return int(num_str)
    return 0

def try_place_lower(pair_tuple, active_config, r_blk, threshold, degrees, same_prio_groups, R, C):
    qi, qj, typ = pair_tuple
    return sample_place_pair(qi, qj, active_config, r_int, r_blk, threshold, degrees, same_prio_groups, R, C, retry_eviction=False)

def park_idles(active_config, R, C, r_blk, parallel_groups):
    placed = set(active_config.keys())
    for q in range(NUM_QUBITS):
        if q not in placed:
            found = False
            for r in range(R):
                for c in range(C):
                    p = (r, c)
                    if p not in list(active_config.values()):
                        valid = True
                        for group in parallel_groups:
                            for gq in group:
                                if gq in active_config:
                                    if euclid_dist(p, active_config[gq]) < r_blk:
                                        valid = False
                                        break
                            if not valid: break
                        if valid:
                            active_config[q] = p
                            print(f"Parked {q} at {p}")
                            found = True
                            break
                if found: break

def full_shuttle_cost(prev_config, active_config):
    total_hops = 0
    all_qs = set(prev_config.keys()) | set(active_config.keys())
    for q in all_qs:
        p_old = prev_config.get(q, (0,0))
        p_new = active_config.get(q, (0,0))
        hops = manhattan_dist(p_old, p_new)
        total_hops += hops
        if hops > 0:
            print(f"Full shuttle {q}: {p_old} -> {p_new} ({hops} hops)")
    return total_hops

def sample_max_parallel(R, C, r_int, r_blk, threshold, degrees):
    print("Sampling initial template...")
    random.seed(42)
    best_num = 0
    best_config = {}
    pairs_template = [(0,1), (2,3), (0,4)]
    for _ in range(threshold):
        temp_config = {}
        num_placed = 0
        groups = []
        for qi, qj in pairs_template:
            pos = sample_place_pair(qi, qj, temp_config, r_int, r_blk, 10, degrees, groups, R, C, retry_eviction=True)
            if pos:
                num_placed += 1
                groups.append({qi, qj})
        if num_placed > best_num:
            best_num = num_placed
            best_config = temp_config.copy()
    print(f"Initial max: {best_num}")
    return best_num, best_config

# Main
def main(qasm_file=None):
    # Create temp for default
    use_temp = False
    if not qasm_file:
        file_name = "circuit.qasm"
        with open(file_name, "w") as file:
            file.write(DEFAULT_QASM_CONTENT)
        qasm_file = file_name
        use_temp = True
        print(f"Created sample QASM file: '{file_name}'")
    
    proximity_df, time_series_df = analyze_qasm_file(qasm_file)
    
    if use_temp:
        os.remove(file_name)
        print(f"Cleaned up sample file: '{file_name}'")
    
    if proximity_df is None or time_series_df is None:
        print("Failed to generate tables; exiting")
        return
    
    # Print tables for verification
    print("\n--- Analysis Results ---")
    print(f"Circuit Depth: {time_series_df.shape[1]} layers")
    print("\nProximity Table:")
    print(proximity_df)
    print("\nTime-Series Table:")
    print(time_series_df)
    
    # Right-filled distance
    distance_df = fill_zeros_from_right_with_distance(time_series_df)
    print("\nRight-Filled Distance Table:")
    print(distance_df)
    
    # Convert to dicts (global right_filled)
    global right_filled
    right_filled = df_to_dicts(time_series_df, distance_df)
    global NUM_LAYERS
    NUM_LAYERS = len(right_filled)
    
    degrees = compute_degrees(right_filled)  # Reuse as list of dicts
    max_parallel, template_config = sample_max_parallel(R, C, r_int, r_blk, SAMPLING_THRESHOLD, degrees)
    
    total_cost = 0
    num_splits = 0
    prev_config = template_config
    for t in range(NUM_LAYERS):
        print(f"\n--- Timestamp {t+1} ---")
        table_t = right_filled[t]
        pairs_order = sorted([ (eval(p), table_t[p]) for p in sorted(table_t.keys()) ], key=lambda x: (x[0][0], x[0][1]))
        active_config = dict(prev_config) if t > 0 else dict(template_config)
        parallel_groups = []
        split = False
        current_subset = []
        
        c0_idx = 0
        while c0_idx < len(pairs_order):
            entry = pairs_order[c0_idx]
            qi, qj = entry[0]
            typ = entry[1]
            if typ != 'C0':
                c0_idx += 1
                continue
            print(f"Attempting C0 {qi}-{qj}")
            best_pos = sample_place_pair(qi, qj, active_config, r_int, r_blk, SAMPLING_THRESHOLD, degrees, parallel_groups, R, C, retry_eviction=True)
            if best_pos:
                if qi in active_config and qj in active_config and euclid_dist(active_config[qi], active_config[qj]) <= r_int:
                    parallel_groups.append({qi, qj})
                    current_subset.append((qi, qj, typ))
                    validate_and_adjust_a0({qi, qj}, parallel_groups[:-1], active_config, r_blk, table_t, R, C)
                    print(f"C0 {qi}-{qj} verified (dist {euclid_dist(active_config[qi], active_config[qj]):.2f})")
                    c0_idx += 1
                else:
                    print(f"C0 {qi}-{qj} placement invalid; forcing split")
                    split = True
                    break
            else:
                print(f"C0 {qi}-{qj} sampling failed; forcing split")
                split = True
                break
        
        if split:
            num_splits += 1
            print(f"Split at C0 {c0_idx}; subset size {len(current_subset)}")
            for idx in range(c0_idx, len(pairs_order)):
                entry = pairs_order[idx]
                qi, qj = entry[0]
                typ = entry[1]
                if 'C' in typ and not typ.endswith('0'):
                    prio = get_priority(typ)
                    same_prio = []
                    try_place_lower((qi, qj, typ), active_config, r_blk, SAMPLING_THRESHOLD // 10, degrees, same_prio, R, C)
        else:
            print("All C0 fit and verified")
            for entry in pairs_order:
                qi, qj = entry[0]
                typ = entry[1]
                if 'C' in typ and not typ.endswith('0'):
                    prio = get_priority(typ)
                    same_prio = []
                    try_place_lower((qi, qj, typ), active_config, r_blk, SAMPLING_THRESHOLD // 10, degrees, same_prio, R, C)
        
        enforce_active_a0(parallel_groups, active_config, r_blk, table_t)
        park_idles(active_config, R, C, r_blk, parallel_groups)
        
        print(f"Config t{t+1}: {active_config}")
        
        if t > 0:
            hops = full_shuttle_cost(prev_config, active_config)
            total_cost += hops
        
        total_cost += 1 if split else 0
        prev_config = dict(active_config)
    
    print(f"\n--- Summary ---")
    print(f"Total Cost: {total_cost}, Splits: {num_splits}")

if __name__ == "__main__":
    qasm = sys.argv[1] if len(sys.argv) > 1 else None
    main(qasm)